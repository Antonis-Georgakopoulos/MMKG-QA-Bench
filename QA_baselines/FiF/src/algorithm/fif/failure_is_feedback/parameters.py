"""
FiF Algorithm Parameters
"""
from dataclasses import dataclass
import src.utils.file_io as IOUtils


@dataclass
class FIFParameters:

    top_k_edges: int
    hop_mode: str
    beam_width: int
    num_iterations: int

    verifier_candidates_k: int
    verifier_top_k: int

    llm_model: str
    llm_reasoning_effort: str
    component_char_limit: int
    llm_gpu_num: int

    embedder_model: str
    embedding_gpu_num: int

    index_gpu_num: int

    # Slots in the first search (tree/full_knn_search) reserved for images found by an
    # image-only search. 0 = original FiF behaviour. Used for DB15K, where image scores
    # (text query vs. picture) run lower than text scores and would otherwise be crowded out.
    full_search_image_slots: int = 0


    def __init__(
        self,
        cfg_path: str
    ) -> None:

        params_dict = IOUtils.read_yaml(cfg_path)

        self.top_k_edges            = params_dict["parameters"]["top_k_edges"]
        self.hop_mode               = params_dict["parameters"]["hop_mode"]
        self.beam_width             = params_dict["parameters"]["beam_width"]
        self.num_iterations         = params_dict["parameters"]["num_iterations"]

        self.verifier_candidates_k  = params_dict["parameters"]["verifier_candidates_k"]
        self.verifier_top_k         = params_dict["parameters"]["verifier_top_k"]

        self.llm_model              = params_dict["parameters"]["reasoning_model"]
        self.llm_reasoning_effort   = params_dict["parameters"]["reasoning_effort"]
        self.component_char_limit   = params_dict["parameters"]["component_char_limit"]
        self.llm_gpu_num            = params_dict["parameters"]["reasoning_gpu_num"]

        self.embedder_model         = params_dict["parameters"]["embedding_model"]
        self.embedding_gpu_num      = params_dict["parameters"]["embedding_gpu_num"]

        self.index_gpu_num          = params_dict["parameters"]["index_gpu_num"]

        self.full_search_image_slots = int(params_dict["parameters"].get("full_search_image_slots", 0))

        return
