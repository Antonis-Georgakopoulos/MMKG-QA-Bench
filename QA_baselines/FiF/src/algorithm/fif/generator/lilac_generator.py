from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import multiprocessing as mp
from typing import Any, Dict, List, Optional, Set, Tuple

from tqdm import tqdm

import src.utils.directory as DirUtils
import src.utils.file_io as IOUtils
from src.algorithm.fif.data_structure.query.query import Query
from src.algorithm.fif.data_structure.io.artifact_manager import ArtifactManager
from src.algorithm.fif.data_structure.layered_component_graph.component._component import Component
from src.algorithm.fif.data_structure.layered_component_graph.graph import LayeredComponentGraph
from src.algorithm.fif.data_structure.layered_component_graph.node import Type_NID
from src.algorithm.fif.failure_is_feedback.data_structure.time_usage import TimeUsage
from src.algorithm.fif.generator.prompts import (
    INSTRUCTION_PROMPT_NONIMAGE_CONCISE,
    INSTRUCTION_PROMPT_IMAGE_CONCISE,
    INSTRUCTION_PROMPT_NONIMAGE_VERBOSE,
    INSTRUCTION_PROMPT_IMAGE_VERBOSE,
    DEMONSTRATION_PROMPT_CONCISE,
    DEMONSTRATION_PROMPT_VERBOSE,
)
from src.dataset.registry import DATASET_REGISTRY, BaseDataset
from src.model.mllm.data_structure.input import (
    APIParameters,
    GenerationInput,
    GenerationParameters,
)
from src.model.mllm.utils.constants import LoadMode
from src.model.mllm.data_structure.output import APIUsage
from src.model.registry import MODEL_REGISTRY, BaseMLLM


DEFAULT_CONFIG_PATH = os.path.join(
    DirUtils.algorithm_config_dir(),
    "fif",
    "generator_baseline.yaml",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LILaC generator (FiF prompts) using retrieval JSONL results.")

    parser.add_argument("--run_name", type=str, help="Name for this generation run.")
    parser.add_argument("--retrieval_run_name", type=str, help="Retrieval run name whose jsonl file will be read.")
    parser.add_argument("--mode", type=str, choices=["file", "online", "load"], help="Whether to load memories from files or accept them directly.")
    parser.add_argument("--verbosity_mode", type=str, choices=["concise", "verbose"], help="Verbosity of generated answers.")
    parser.add_argument("--overwrite", type=str, choices=["overwrite", "append", "abort"], help="Overwrite handling for the output directory.")

    parser.add_argument("--target_dataset", type=str, help="Target dataset name (e.g., _01_multimodalqa).")
    parser.add_argument("--sample_seed", type=int, help="Random seed for sampling.")
    parser.add_argument("--sample_num", type=str, help="Number/percentage of samples (e.g., '100p' or '50n').")
    parser.add_argument("--target_qids", type=str, help="Path to JSON/JSONL file with a list of QIDs to process.")

    parser.add_argument("--num_workers", type=int, help="Number of parallel workers.")
    parser.add_argument("--mllm_model", type=str, help="Name of the MLLM model to use.")
    parser.add_argument("--top_k_components", type=int, help="Number of components to keep from the retrieval memory.")

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    generator = LilacGenerator(args=args)
    generator.generate_from_file()
    return


class LilacGenerator:
    """
    Generator that reads LILaC retrieval jsonl files, serializes the top-k components,
    and queries an MLLM for the final answer using the FiF prompting format.
    """

    def __init__(
        self,
        args: argparse.Namespace = None,
        cfg_override: Dict[str, Any] = None,
        is_worker: bool = False,
    ) -> None:

        self._results_algorithm_name: str = "fif"
        self._artifact_algorithm_name: str = "fif"
        self._args = args
        self._cfg_override = cfg_override or {}
        self._is_worker = bool(is_worker)
        self._retrieval_results_cache: Optional[Dict[str, List[Any]]] = None

        init_start = time.time()
        t = self._log_init_step("Loading config")
        self._cfg: Dict[str, Any] = self._load_config()
        self._log_init_done("Loading config", t)

        self._run_name: str = self._cfg.get("run_name")
        self._retrieval_run_name: str = self._cfg.get("retrieval_run_name")
        self._mode: str = self._cfg.get("mode", "file")

        self._target_dataset: str = self._cfg.get("target_dataset")
        self._sample_seed: Optional[int] = self._cfg.get("sample", {}).get("seed")
        self._sample_num: Optional[str] = self._cfg.get("sample", {}).get("num")
        self._target_qids_path: Optional[str] = self._cfg.get("target_qids")
        self._overwrite_mode: str = self._cfg.get("overwrite", "append")

        self._num_workers: int = int(self._cfg.get("num_workers", 1) or 1)
        self._mllm_model: str = self._cfg.get("mllm_model", "chatgpt5")

        self._top_k_components: int = int(self._cfg.get("top_k_components", 0) or 0)
        self._verbosity_mode: str = str(self._cfg.get("verbosity_mode", "concise") or "concise").lower()

        if not self._target_dataset:
            raise ValueError("target_dataset must be provided.")
        if self._mode == "file" and not self._retrieval_run_name:
            raise ValueError("retrieval_run_name must be provided to locate retrieval results.")
        if self._top_k_components <= 0:
            raise ValueError("top_k_components must be a positive integer.")

        t = self._log_init_step("Initializing dataset")
        self._dataset: BaseDataset = self._init_dataset()
        self._log_init_done("Initializing dataset", t)

        t = self._log_init_step("Building artifact manager")
        self._artifact_manager: ArtifactManager = ArtifactManager(
            algorithm_name=self._artifact_algorithm_name,
            dataset=self._dataset,
        )
        self._log_init_done("Building artifact manager", t)

        t = self._log_init_step("Loading graph")
        self._graph: LayeredComponentGraph = self._load_graph()
        self._log_init_done("Loading graph", t)

        t = self._log_init_step("Initializing MLLM client")
        self._llm: BaseMLLM = self._build_llm()
        self._log_init_done("Initializing MLLM client", t)

        self._output_directory: str = os.path.join(
            DirUtils.mnt_algorithm_results_dir(),
            self._results_algorithm_name,
            self._target_dataset,
            "generation",
            self._run_name,
        )
        self._output_jsonl: str = os.path.join(
            self._output_directory, f"{self._run_name}.jsonl"
        )

        if not self._is_worker:
            t = self._log_init_step("Preparing output directory")
            self._prepare_output_directory()
            self._log_init_done("Preparing output directory", t)

        self._retrieval_results_path: str = self._build_retrieval_results_path()
        if self._mode in {"file"} and self._retrieval_results_path and not IOUtils.check_file_exists(self._retrieval_results_path):
            raise FileNotFoundError(f"Retrieval results file not found: {self._retrieval_results_path}")

        total = time.time() - init_start
        print(f"[Generator][init] Ready in {total:.2f}s → output: {self._output_jsonl}")

    # ------------------------------------------------------------------ #
    # Initialization helpers
    # ------------------------------------------------------------------ #
    def _log_init_step(self, label: str) -> float:
        print(f"[Generator][init] {label} ...")
        return time.time()

    def _log_init_done(self, label: str, start_ts: float) -> None:
        elapsed = time.time() - start_ts
        print(f"[Generator][init] {label} done ({elapsed:.2f}s)")

    def _load_config(self) -> Dict[str, Any]:
        cfg: Dict[str, Any] = IOUtils.read_yaml(DEFAULT_CONFIG_PATH) or {}

        cfg.update(self._cfg_override or {})

        if self._args is not None:
            arg_map = {
                "run_name": self._args.run_name,
                "retrieval_run_name": getattr(self._args, "retrieval_run_name", None),
                "mode": self._args.mode,
                "target_dataset": self._args.target_dataset,
                "overwrite": self._args.overwrite,
                "target_qids": self._args.target_qids,
                "num_workers": self._args.num_workers,
                "mllm_model": self._args.mllm_model,
                "top_k_components": self._args.top_k_components,
                "qid": getattr(self._args, "qid", None),
                "memory_path": getattr(self._args, "memory_path", None),
                "verbosity_mode": getattr(self._args, "verbosity_mode", None),
            }
            for key, val in arg_map.items():
                if val is not None:
                    cfg[key] = val

            if getattr(self._args, "sample_seed", None) is not None:
                cfg.setdefault("sample", {})
                cfg["sample"]["seed"] = self._args.sample_seed
            if getattr(self._args, "sample_num", None) is not None:
                cfg.setdefault("sample", {})
                cfg["sample"]["num"] = self._args.sample_num

        cfg.setdefault("mode", "file")
        cfg.setdefault("run_name", f"{cfg.get('mllm_model', 'chatgpt5')}_baseline")
        cfg.setdefault("retrieval_run_name", None)
        cfg.setdefault("target_dataset", None)
        cfg.setdefault("overwrite", "append")
        cfg.setdefault("target_qids", None)
        cfg.setdefault("num_workers", 1)
        cfg.setdefault("mllm_model", "chatgpt5")
        cfg.setdefault("top_k_components", 5)
        cfg.setdefault("verbosity_mode", "concise")
        cfg.setdefault("sample", {})
        cfg["sample"].setdefault("seed", None)
        cfg["sample"].setdefault("num", None)

        return cfg

    def _init_dataset(self) -> BaseDataset:
        dataset_cls = DATASET_REGISTRY.get(self._target_dataset)
        if dataset_cls is None:
            raise ValueError(f"Unknown dataset: {self._target_dataset}")
        dataset: BaseDataset = dataset_cls()
        dataset.initiate_dataset()
        return dataset

    def _load_graph(self) -> LayeredComponentGraph:
        # Knowledge-graph datasets (DB15K): graph built from the KG, not from documents.
        from src.algorithm.fif.data_structure.kg_graph.fif_loader import is_kg_dataset, load_kg_graph
        if is_kg_dataset(self._dataset):
            return load_kg_graph(self._dataset, self._artifact_manager.cache_path)

        graph_path = os.path.join(self._artifact_manager.cache_path, "graph.pickle")
        if IOUtils.check_file_exists(graph_path):
            try:
                return IOUtils.load_pickle(graph_path)
            except Exception:
                pass

        graph = LayeredComponentGraph(
            dataset=self._dataset,
            artifact_manager=self._artifact_manager,
        )
        graph.generate_from_files()
        IOUtils.generate_directory(os.path.dirname(graph_path))
        try:
            IOUtils.save_pickle(graph, graph_path)
        except Exception:
            pass
        return graph

    def _build_llm(self) -> BaseMLLM:
        model_factory = MODEL_REGISTRY[self._mllm_model]
        factory_instance = model_factory() if isinstance(model_factory, type) else model_factory
        llm = factory_instance.create(mode=LoadMode.REMOTE)
        llm.initiate()
        return llm

    def _prepare_output_directory(self) -> None:
        mode = self._overwrite_mode or "append"
        if mode == "overwrite":
            IOUtils.ensure_output_dir(self._output_directory, force_overwrite=True)
        elif mode == "abort":
            if os.path.exists(self._output_directory):
                raise FileExistsError(
                    f"Output directory already exists: {self._output_directory}"
                )
            IOUtils.generate_directory(self._output_directory)
        else:
            IOUtils.generate_directory(self._output_directory)

        cfg_to_save = dict(self._cfg)
        cfg_to_save["overwrite"] = mode
        cfg_to_save["retrieval_results_path"] = self._build_retrieval_results_path()
        config_save_path = os.path.join(self._output_directory, "config.yaml")
        IOUtils.write_yaml(cfg_to_save, config_save_path)
        return

    def _build_retrieval_results_path(self) -> str:
        if not self._retrieval_run_name:
            return ""
        return os.path.join(
            DirUtils.mnt_algorithm_results_dir(),
            self._results_algorithm_name,
            self._target_dataset,
            "retrieval",
            self._retrieval_run_name,
            f"{self._retrieval_run_name}.jsonl",
        )

    # ------------------------------------------------------------------ #
    # File mode
    # ------------------------------------------------------------------ #
    def generate_from_file(self) -> None:
        all_qids = self._dataset.get_qid_list()
        sampled_qids = self._sample_qids(all_qids)
        filtered_qids, start_idx_offset = self._filter_qids(sampled_qids)

        if not filtered_qids:
            print("[Generator] No QIDs to process.")
            return

        retrieval_map = self._load_retrieval_results_map()
        if not retrieval_map:
            print("[Generator] No retrieval results loaded.")
            return

        tasks: List[Tuple[int, str, List[Any]]] = []
        for idx, qid in enumerate(filtered_qids, start=1):
            comp_list = retrieval_map.get(str(qid)) or retrieval_map.get(qid)
            if not comp_list:
                print(f"[Generator] Warning: no retrieval results for qid={qid}")
                continue
            tasks.append((start_idx_offset + idx, str(qid), comp_list))

        if not tasks:
            print("[Generator] No tasks constructed.")
            return

        if self._num_workers <= 1:
            for _, qid, comp_list in tqdm(tasks, desc="Generating"):
                result = self._lilac_single_generation(qid=qid, components=comp_list)
                if result is None:
                    continue
                IOUtils.append_to_jsonl_file(result, self._output_jsonl)
            return

        cfg_payload = dict(self._cfg)
        cfg_payload["overwrite"] = self._overwrite_mode
        worker_tasks = [{"qid": qid, "components": comp_list} for _, qid, comp_list in tasks]

        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=self._num_workers,
            initializer=_init_worker_generator,
            initargs=(cfg_payload,),
        ) as pool:
            iterator = pool.imap_unordered(_worker_generate_single, worker_tasks, chunksize=1)
            for result in tqdm(iterator, desc="Generating", total=len(worker_tasks)):
                if result is None:
                    continue
                IOUtils.append_to_jsonl_file(result, self._output_jsonl)
        return

    # ------------------------------------------------------------------ #
    # Online mode
    # ------------------------------------------------------------------ #
    def generate_online(
        self,
        qid: str,
        question: "Query",
        retrieved_components: List[Any],
        write_output: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """
        Public entrypoint for reusing a single generator instance across multiple
        online generations without reloading heavy assets.
        """
        if not qid:
            raise ValueError("qid must be provided for online generation.")
        if question is None:
            raise ValueError("question must be provided for online generation.")
        if retrieved_components is None:
            raise ValueError("retrieved_components must be provided for online generation.")

        result = self._lilac_single_generation(
            qid=qid,
            components=retrieved_components,
            question=question,
        )
        if result is not None and write_output and not self._is_worker:
            IOUtils.append_to_jsonl_file(result, self._output_jsonl)
        return result

    # ------------------------------------------------------------------ #
    # Core processing
    # ------------------------------------------------------------------ #
    def _lilac_single_generation(
        self,
        qid: str,
        components: Optional[List[Any]] = None,
        question: Optional[Query] = None,
    ) -> Optional[Dict[str, Any]]:
        if not components:
            print(f"[Generator] Missing retrieval results for qid={qid}")
            return None

        question_text: Optional[str] = None
        if question is not None:
            try:
                question_text = question.get_question()
            except Exception:
                question_text = None
            try:
                question_qid = question.get_qid()
                if question_qid is not None and str(question_qid) != str(qid):
                    print(
                        f"[Generator] Warning: provided question qid ({question_qid}) does not match requested qid ({qid}); proceeding with provided qid."
                    )
            except Exception:
                pass

        if not question_text:
            question_text = self._dataset.get_question_by_qid(qid)
        if not question_text:
            print(f"[Generator] Missing question text for qid={qid}")
            return None

        t0 = time.time()
        prompt, image_paths = self._build_generation_prompt(
            question=question_text,
            components=components,
            top_k=self._top_k_components,
        )
        serialization_time = (time.time() - t0) * 1000.0

        if not prompt:
            print(f"[Generator] Failed to build prompt for qid={qid}")
            return None

        gen_input = GenerationInput(
            text_prompt=prompt,
            system_prompt=None,
            image_paths=image_paths,
        )
        gen_params = GenerationParameters(
            api_parameters=APIParameters(effort="medium"),
        )

        t1 = time.time()
        output, metadata = self._llm.infer(gen_input, parameters=gen_params)
        generation_time = (time.time() - t1) * 1000.0

        raw_answer = getattr(output, "text", "") if output is not None else ""
        predicted_answer = self._postprocess_answer(raw_answer)

        llm_time_usage = TimeUsage(
            embedding=0.0,
            vector_searching=0.0,
            llm_reasoning=generation_time,
        )
        api_usage_obj = self._normalize_api_usage(getattr(metadata, "api_usage", None))

        return {
            "qid": qid,
            "question": question_text,
            "time": llm_time_usage.to_dict(),
            "serialization_time_ms": serialization_time,
            "generation_time_ms": generation_time,
            "predicted_answer": predicted_answer,
            "original_generation_result": raw_answer,
            "retrieval_run_name": self._retrieval_run_name,
            "top_k_components": self._top_k_components,
            "APIUsage": api_usage_obj.to_dict() if api_usage_obj else {},
        }

    # ------------------------------------------------------------------ #
    # Sampling/filtering utilities
    # ------------------------------------------------------------------ #
    def _sample_qids(self, qids: List[str]) -> List[str]:
        if self._sample_seed is None or self._sample_num is None:
            return qids
        random.seed(self._sample_seed)
        shuffled = qids.copy()
        random.shuffle(shuffled)
        s = str(self._sample_num).strip()
        if s.endswith("p"):
            try:
                p = int(s[:-1])
                p = max(0, min(100, p))
                n = int(len(shuffled) * p / 100.0)
                return shuffled[:n]
            except ValueError:
                return qids
        if s.endswith("n"):
            try:
                n = int(s[:-1])
                n = max(0, n)
                return shuffled[: min(n, len(shuffled))]
            except ValueError:
                return qids
        return qids

    def _load_target_qids(self) -> Optional[Set[str]]:
        if not self._target_qids_path:
            return None
        try:
            data = IOUtils.read_json_or_jsonl(self._target_qids_path)
            if isinstance(data, list):
                return set(str(q) for q in data)
        except Exception as exc:
            print(f"[Generator] Failed to read target_qids file: {exc}")
        return None

    def _load_completed_qids(self) -> Set[str]:
        completed: Set[str] = set()
        if not os.path.exists(self._output_jsonl):
            return completed
        try:
            with open(self._output_jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except Exception:
                        continue
                    qid = record.get("qid")
                    if qid is not None:
                        completed.add(str(qid))
        except Exception as exc:
            print(f"[Generator] Warning: failed to read existing results: {exc}")
        return completed

    def _filter_qids(self, sampled_qids: List[str]) -> Tuple[List[str], int]:
        qids = list(sampled_qids)
        start_idx_offset = 0

        target_set = self._load_target_qids()
        if target_set is not None:
            before = len(qids)
            qids = [qid for qid in qids if qid in target_set]
            removed = before - len(qids)
            if removed:
                print(f"[Generator] Target filter removed {removed} QIDs.")

        if self._overwrite_mode == "append":
            completed_qids = self._load_completed_qids()
            start_idx_offset = len(completed_qids)
            if completed_qids:
                before = len(qids)
                qids = [qid for qid in qids if qid not in completed_qids]
                skipped = before - len(qids)
                if skipped:
                    print(f"[Generator] Append mode: skipping {skipped} already completed QIDs.")
        return qids, start_idx_offset

    # ------------------------------------------------------------------ #
    # Serialization helpers
    # ------------------------------------------------------------------ #
    def _build_generation_prompt(
        self,
        *,
        question: str,
        components: List[Any],
        top_k: int,
    ) -> Tuple[str, List[str]]:
        normalized_components = self._normalize_components_list(components, top_k)
        if not normalized_components:
            return "", []

        serialized_parts: List[str] = [f"Question: {question}"]
        image_paths: List[str] = []
        next_image_idx = 1

        for idx, (nid, score) in enumerate(normalized_components, start=1):
            docname, cid = nid
            display_doc = docname.replace(".json", "")
            try:
                node = self._graph.get_node_by_nid(docname, cid)
                comp: Component = node.get_component()
                serialized_text, cmp_images, next_image_idx = comp.serialize_into_prompt(
                    next_image_idx
                )
            except Exception:
                serialized_text = None
                cmp_images = []

            header = f"Component {idx}: ({display_doc}, {cid})"
            if score is not None:
                try:
                    header += f" score={float(score):.4f}"
                except Exception:
                    pass

            serialized_parts.append("")
            serialized_parts.append(header)
            if serialized_text:
                serialized_parts.append(serialized_text)
            if cmp_images:
                image_paths.extend(cmp_images)

        if not serialized_parts:
            return "", image_paths

        if self._verbosity_mode == "verbose":
            instruction_prompt = (
                INSTRUCTION_PROMPT_IMAGE_VERBOSE if image_paths else INSTRUCTION_PROMPT_NONIMAGE_VERBOSE
            )
        else:
            instruction_prompt = (
                INSTRUCTION_PROMPT_IMAGE_CONCISE if image_paths else INSTRUCTION_PROMPT_NONIMAGE_CONCISE
            )
        demo_prompt = (
            DEMONSTRATION_PROMPT_VERBOSE
            if self._verbosity_mode == "verbose"
            else DEMONSTRATION_PROMPT_CONCISE
        )

        prompt = (
            instruction_prompt
            + demo_prompt
            + "\n"
            + "\n".join(serialized_parts)
            + "\n"
            + f"Question = {question}\nThe answer is: "
        )
        return prompt, image_paths

    def _normalize_components_list(
        self,
        components: List[Any],
        top_k: int,
    ) -> List[Tuple[Type_NID, Optional[float]]]:
        normalized: List[Tuple[Type_NID, Optional[float]]] = []
        seen: Set[Type_NID] = set()

        for item in components or []:
            try:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    docname = str(item[0])
                    cid = str(item[1])
                    score_val = item[2] if len(item) > 2 else None
                else:
                    continue
            except Exception:
                continue

            if not docname.endswith(".json"):
                docname = f"{docname}.json"
            nid: Type_NID = (docname, cid)
            if nid in seen:
                continue
            seen.add(nid)
            score: Optional[float]
            try:
                score = float(score_val) if score_val is not None else None
            except Exception:
                score = None
            normalized.append((nid, score))
            if len(normalized) >= top_k:
                break
        return normalized

    @staticmethod
    def _postprocess_answer(raw_answer: str) -> Any:
        if raw_answer is None:
            return ""

        if "herefore, the answer is:" in raw_answer:
            raw_answer = raw_answer.split("herefore, the answer is:")[1].strip()

        if "answer is:" in raw_answer:
            raw_answer = raw_answer.split("answer is:")[1].strip()

        pattern_col = r"f_answers\((.*?)\)"
        try:
            raw_answer = re.findall(pattern_col, raw_answer, re.S)[0].strip()
        except Exception:
            pass

        try:
            raw_answer = json.loads(raw_answer)
        except json.JSONDecodeError:
            pass

        return raw_answer

    @staticmethod
    def _normalize_api_usage(api_usage: Any) -> Optional[APIUsage]:
        if api_usage is None:
            return None
        if isinstance(api_usage, APIUsage):
            return api_usage
        if isinstance(api_usage, dict):
            return APIUsage(
                model=api_usage.get("model", ""),
                rate_info=api_usage.get("rate_info"),
                input_tokens=int(api_usage.get("input_tokens", 0) or 0),
                output_tokens=int(api_usage.get("output_tokens", 0) or 0),
                cached_input_tokens=int(api_usage.get("cached_input_tokens", 0) or 0),
                estimated_cost_usd=float(api_usage.get("estimated_cost_usd", 0.0) or 0.0),
            )
        return None

    # ------------------------------------------------------------------ #
    # Retrieval helpers
    # ------------------------------------------------------------------ #
    def _load_retrieval_results_map(self) -> Dict[str, List[Any]]:
        if self._retrieval_results_cache is not None:
            return self._retrieval_results_cache
        if not self._retrieval_results_path:
            return {}
        if not IOUtils.check_file_exists(self._retrieval_results_path):
            print(f"[Generator] Retrieval results file not found: {self._retrieval_results_path}")
            return {}

        mapping: Dict[str, List[Any]] = {}
        try:
            raw_results = IOUtils.read_json_or_jsonl(self._retrieval_results_path)
        except Exception as exc:
            print(f"[Generator] Failed to parse retrieval results: {exc}")
            return {}

        for entry in raw_results:
            qid = str(entry.get("qid", ""))
            if not qid:
                continue
            components: List[Any] = []
            seen: Set[Tuple[str, str]] = set()
            for unit in entry.get("retrieved_units", []):
                score = unit.get("score")
                for node in unit.get("nodes", []):
                    if len(node) >= 2:
                        key = (node[0], node[1])
                        if key not in seen:
                            seen.add(key)
                            components.append((node[0], node[1], score))
            mapping[qid] = components
        self._retrieval_results_cache = mapping
        return mapping


# ------------------------------------------------------------------ #
# Multiprocessing helpers
# ------------------------------------------------------------------ #
_WORKER_GENERATOR: Optional[LilacGenerator] = None


def _init_worker_generator(cfg_dict: Dict[str, Any]) -> None:
    global _WORKER_GENERATOR
    if _WORKER_GENERATOR is None:
        _WORKER_GENERATOR = LilacGenerator(
            args=None,
            cfg_override=cfg_dict,
            is_worker=True,
        )
        proc = mp.current_process()
        print(f"[LilacGenerator worker init] Process {proc.name} (pid={proc.pid}) ready.")


def _worker_generate_single(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    global _WORKER_GENERATOR
    if _WORKER_GENERATOR is None:
        raise RuntimeError("Worker generator not initialized")
    qid = payload.get("qid")
    components = payload.get("components")
    return _WORKER_GENERATOR._lilac_single_generation(qid=qid, components=components)


if __name__ == "__main__":
    main()
