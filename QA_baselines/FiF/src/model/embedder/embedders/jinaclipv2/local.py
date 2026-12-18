"""
Local jina-clip-v2 embedder for FiF.

Query vs. document handling (follows jina-clip-v2's intended use):
    encode_online / encode_list_online   -> queries:   text with task="retrieval.query"
    encode_file_offline                  -> documents: text without a task prompt, images as pixels

Items with image_paths (documents only):
    image_text_fusion: "none"  -> the image vector alone
    image_text_fusion: "mean"  -> normalize(normalize(text_vec) + normalize(image_vec))
FiF/LILaC embed an image as ONE vector from its text (title, caption, summary) and its pixels together
(MM-Embed takes both in one pass). jina-clip-v2 has separate text and image towers, so "mean" is the
closest equivalent: both towers share one space, and the mean of the two unit vectors keeps both signals.
If no image of an item can be opened, the item falls back to its text and is counted; nothing is
silently replaced by zeros.

Vectors are L2-normalised, as FiF's FAISS IndexFlatIP expects for cosine similarity.
"""

from __future__ import annotations

import os
import time
from typing import List, Optional, Tuple

import torch
from PIL import Image
from tqdm import tqdm

import src.utils.file_io as IOUtils
from src.model.embedder.data_structure.input import EncodingInput, EncodingParameters, OfflineEncodingInput
from src.model.embedder.data_structure.output import EncodingOutput, EncMetadata, TIME_MULTIPLIER_MS
from src.model.embedder.embedders.jinaclipv2._base import JinaClipV2


QUERY_TASK = "retrieval.query"


def _pick_device(requested: str, cuda_num) -> str:
    if requested not in (None, "", "auto"):
        return requested
    if torch.cuda.is_available():
        return f"cuda:{cuda_num}" if cuda_num not in (None, "auto") else "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class JinaClipV2Local(JinaClipV2):

    def __init__(self, cuda_num: int | str = "auto", **kwargs):
        super().__init__(**kwargs)
        self._device_str = _pick_device(self._model_cfg.get("device", "auto"), cuda_num)
        self._model = None
        self._default_parameters = EncodingParameters(
            show_progress = True,
            batch_size    = 32,
            max_length    = 512,
            world_size    = 1,
            rank          = 0,
            write_file    = False,
            filepath      = None,
        )
        self.last_image_fallbacks: List[list] = []
        self._fusion = str(self._model_cfg.get("image_text_fusion", "none"))
        if self._fusion not in ("none", "mean"):
            raise ValueError(f"image_text_fusion must be 'none' or 'mean', got {self._fusion!r}")
        return

    # ------------------------------------------------------------ lifecycle

    def initiate(self) -> None:
        from transformers import AutoModel

        source = self._local_path if os.path.isdir(self._local_path) else self._model_cfg["huggingface_name"]
        kwargs = {"trust_remote_code": True}
        if source == self._model_cfg["huggingface_name"]:
            if self._model_cfg.get("revision"):
                kwargs["revision"] = self._model_cfg["revision"]
            if self._model_cfg.get("code_revision"):
                kwargs["code_revision"] = self._model_cfg["code_revision"]

        self._model = AutoModel.from_pretrained(source, **kwargs)
        self._model.to(self._device_str)
        self._model.eval()
        print(f"\n[JinaClipV2Local] Model loaded from {source} on {self._device_str}.\n")
        return

    def free(self) -> None:
        self._model = None
        if self._device_str.startswith("cuda"):
            torch.cuda.empty_cache()
        elif self._device_str == "mps":
            torch.mps.empty_cache()
        print("\n[JinaClipV2Local] Model deleted successfully.\n")
        return

    # ------------------------------------------------------------ core

    @torch.no_grad()
    def _encode(
        self,
        input_list: List[EncodingInput],
        parameters: EncodingParameters,
        as_query: bool,
    ) -> Tuple[EncodingOutput, EncMetadata]:

        if self._model is None:
            raise RuntimeError("Model not loaded. Call initiate() first.")

        if not parameters:
            parameters = EncodingParameters()
        parameters += self._default_parameters

        start = time.time()
        metadata = EncMetadata(
            time = 0.0, time_preprocess = 0.0, time_infer = 0.0, time_postprocess = 0.0,
            num_inputs = len(input_list), batch_size = parameters.batch_size, batch_iterations = 0,
        )

        # Slice for distributed encoding (same convention as the other FiF embedders)
        s, e = self._get_slice_indices(len(input_list), parameters.world_size, parameters.rank)
        input_list = input_list[s:e]

        # Split into image items and text items, keeping positions. Images are opened per batch.
        image_pos = [p for p, it in enumerate(input_list) if it.image_paths]
        text_pos  = [p for p, it in enumerate(input_list) if not it.image_paths]
        self.last_image_fallbacks = []

        t_inf = time.time()
        bs = int(parameters.batch_size)
        out = torch.zeros((len(input_list), self._vector_dim), dtype=torch.float32)
        task = QUERY_TASK if as_query else None

        def text_vecs(positions: List[int]) -> torch.Tensor:
            vecs = self._model.encode_text(
                [(input_list[p].text or "").strip() for p in positions],
                task=task, batch_size=len(positions), convert_to_tensor=True,
                max_length=int(parameters.max_length), device=self._device_str,
            )
            return torch.as_tensor(vecs, dtype=torch.float32).cpu()

        def encode_texts(positions: List[int]) -> None:
            out[positions] = text_vecs(positions)

        def open_first_image(item: EncodingInput):
            for path in item.image_paths:
                try:
                    return Image.open(path).convert("RGB")
                except Exception as exc:
                    print(f"[JinaClipV2Local] Warning: cannot open image {path}: {exc}")
            return None

        def batches(positions: List[int], desc: str):
            rng = range(0, len(positions), bs)
            if parameters.show_progress and len(positions) > bs:
                rng = tqdm(rng, desc=desc, total=(len(positions) + bs - 1) // bs)
            for i in rng:
                metadata.batch_iterations += 1
                yield positions[i:i + bs]
                # The MPS allocator keeps a buffer per padded batch shape and never returns them, so on
                # long runs with varied text lengths it grows until the Mac swaps (seen: 24 GB on the
                # FB15K-237 table shard). Releasing the cache per batch changes memory use only.
                if self._device_str == "mps":
                    torch.mps.empty_cache()

        for chunk in batches(text_pos, "jina text"):
            encode_texts(chunk)

        fallback_pos: List[int] = []
        for chunk in batches(image_pos, "jina image"):
            ok_pos, imgs = [], []
            for p in chunk:
                img = open_first_image(input_list[p])
                if img is None:
                    fallback_pos.append(p)
                    self.last_image_fallbacks.append(input_list[p].id)
                else:
                    ok_pos.append(p); imgs.append(img)
            if imgs:
                vecs = self._model.encode_image(imgs, batch_size=len(imgs), convert_to_tensor=True, device=self._device_str)
                img_v = torch.as_tensor(vecs, dtype=torch.float32).cpu()
                if self._fusion == "mean" and not as_query:
                    norm = torch.nn.functional.normalize
                    img_v = norm(norm(img_v, dim=1) + norm(text_vecs(ok_pos), dim=1), dim=1)
                out[ok_pos] = img_v
        for chunk in [fallback_pos[i:i + bs] for i in range(0, len(fallback_pos), bs)]:
            encode_texts(chunk)
        metadata.time_infer = (time.time() - t_inf) * TIME_MULTIPLIER_MS

        t_post = time.time()
        out = torch.nn.functional.normalize(out, p=2, dim=1)
        index = {str(i): list(item.id) if isinstance(item.id, (list, tuple)) else item.id
                 for i, item in enumerate(input_list)}
        if self.last_image_fallbacks:
            print(f"[JinaClipV2Local] {len(self.last_image_fallbacks)} image items had no loadable image; embedded their text instead.")
        metadata.time_postprocess = (time.time() - t_post) * TIME_MULTIPLIER_MS
        metadata.time = (time.time() - start) * TIME_MULTIPLIER_MS

        if parameters.write_file and parameters.filepath:
            torch.save(out, parameters.filepath)

        return EncodingOutput(tensors=out, index=index), metadata

    # ------------------------------------------------------------ BaseEmbedder API

    def encode_online(self, input: EncodingInput, parameters: EncodingParameters = None):
        """Queries (FiF calls this for subquery embedding at retrieval time)."""
        return self._encode([input], parameters, as_query=True)

    def encode_list_online(self, input_list: List[EncodingInput], parameters: EncodingParameters = None):
        """Queries."""
        return self._encode(input_list, parameters, as_query=True)

    def encode_file_offline(self, file_info: OfflineEncodingInput, parameters: EncodingParameters = None) -> None:
        """Corpus/documents from a serialization file -> .pt + .json index."""
        file_info.sanity_check()
        if not parameters:
            parameters = EncodingParameters()
        parameters += self._default_parameters

        inputs = self._parse_file(file_info.in_filepath, parameters)
        output, _ = self._encode(inputs, parameters, as_query=False)

        emb_path, idx_path = file_info.out_embeddings_path, file_info.out_index_path
        if parameters.world_size > 1:
            emb_path = self._add_rank_suffix(emb_path, parameters.world_size, parameters.rank)
            idx_path = self._add_rank_suffix(idx_path, parameters.world_size, parameters.rank)

        torch.save(output.tensors, emb_path)
        IOUtils.write_json_file(output.index, idx_path)
        print(f"[JinaClipV2Local] Saved {tuple(output.tensors.shape)} to {emb_path}")
        return
