

from __future__ import annotations

import os
import time
import json
import argparse
import random
import pytz
import sys
import multiprocessing as mp
import torch
from datetime import datetime
from tqdm import tqdm
from typing import List, Dict, Tuple, Any, Optional, Set



from src.dataset.registry                                                           import DATASET_REGISTRY, BaseDataset

from src.algorithm.fif.data_structure.query.query                                   import Query, QueryManager
from src.algorithm.fif.data_structure.io.artifact_manager                           import ArtifactManager
from src.algorithm.fif.data_structure.layered_component_graph.graph                 import LayeredComponentGraph
from src.algorithm.fif.data_structure.layered_component_graph.node                  import Node, Type_NID
from src.algorithm.fif.data_structure.indexer.client                                import NodeIndexerClient, TreeIndexerClient

from src.algorithm.fif.failure_is_feedback.agent.subquery_planner                         import SubqueryPlanner
from src.algorithm.fif.failure_is_feedback.agent.orchestrator                             import Orchestrator
from src.algorithm.fif.failure_is_feedback.agent.reranker                                 import Reranker
from src.algorithm.fif.failure_is_feedback.agent.multistrategy_retriever                  import MultiStrategyRetriever
from src.algorithm.fif.failure_is_feedback.agent.evaluator                                import RetrievalEvaluator

from src.algorithm.fif.failure_is_feedback.parameters                                     import FIFParameters
from src.algorithm.fif.failure_is_feedback.cfg                                            import RetrieverConfig

from src.algorithm.fif.failure_is_feedback.data_structure.memory                          import RetrievalMemory
from src.algorithm.fif.failure_is_feedback.data_structure.tool_usage_iteration                            import ToolUsageIteration
from src.algorithm.fif.failure_is_feedback.data_structure.action_decision                 import ActionDecision
from src.algorithm.fif.failure_is_feedback.data_structure.retrieval_result                import CandidateGeneratorResult, ComponentSearcherResult, EvaluatorResult
from src.algorithm.fif.failure_is_feedback.data_structure.retrieval_result                import RetrievalResult
from src.algorithm.fif.failure_is_feedback.data_structure.subtasks                        import Subtask, SubtasksList, SubtaskPrediction
from src.algorithm.fif.failure_is_feedback.data_structure.time_usage                      import TimeUsage

from src.model.mllm.data_structure.output                                           import APIUsage
from src.model.embedder.data_structure.input                                        import EncodingInput, EncodingParameters



from src.model.mllm.utils.constants                                                 import LoadMode
from src.model.registry                                                             import MODEL_REGISTRY, BaseMLLM, BaseEmbedder

import src.utils.directory                                                          as DirUtils
import src.utils.file_io                                                            as IOUtils


_WORKER_RETRIEVER: Optional[ProStraRetriever] = None



def main():
    args = parse_arguments()
    retriever = ProStraRetriever(args)
    retriever.run_for_dataset()



def parse_arguments():

    parser = argparse.ArgumentParser(description="FiF Verifier Retriever with configurable parameters")

    # Top-level config
    parser.add_argument("--run_name",               type = str, help = "Name for this run")
    parser.add_argument("--target_dataset",         type = str, help = "Target dataset name")
    parser.add_argument("--sample_seed",            type = int, help = "Random seed for sampling")
    parser.add_argument("--sample_num",             type = str, help = "Number/percentage of samples (e.g., '100p' or '50n')")
    parser.add_argument("--overwrite",              type = str, choices = ["overwrite", "append", "abort"])
    parser.add_argument("--target_qids",            type = str, help = "Path to JSON file with list of QIDs to process (optional)")
    parser.add_argument("--num_workers",            type = int, help = "Number of parallel workers for retrieval")

    # Retrieval parameters
    parser.add_argument("--top_k_edges",            type = int, help = "Number of top edges to retrieve")
    parser.add_argument("--beam_width",             type = int, help = "Beam width for search")
    parser.add_argument("--num_iterations",         type = int, help = "Number of iterations")
    parser.add_argument("--hop_mode",               type = str, help = "Hop mode (e.g., '1_hop')")

    # Model parameters
    parser.add_argument("--reasoning_model",        type = str, help = "Reasoning model name")
    parser.add_argument("--reasoning_effort",       type = str, help = "Reasoning effort level")
    parser.add_argument("--component_char_limit",   type = int, help = "Character limit for components")
    parser.add_argument("--embedding_model",        type = str, help = "Embedding model name")
    parser.add_argument("--embedding_gpu_num",      type = int, help = "GPU number for embedding")

    args = parser.parse_args()

    return args




class ProStraRetriever:


    def __init__(
        self,
        args = None,
        cfg_dict: Optional[Dict[str, Any]] = None,
        is_worker: bool = False,
    ) -> None:

        self._algorithm_name:       str                     = "fif"
        self._run_name:             str                     = None

        self._target_dataset_name:  str                     = None
        self._dataset:              BaseDataset             = None

        self._sample_seed:          int                     = None
        self._sample_num:           str                     = None
        self._overwrite_mode:       str                     = None
        self._num_workers:          int                     = 1
        self._is_worker:            bool                    = bool(is_worker)
        self._target_qids_path:     Optional[str]           = None

        self._artifacts_manager:    ArtifactManager         = None
        self._parameters:           FIFParameters           = None

        self._output_directory:     str                     = None
        self._details_dir:          str                     = None
        self._log_path:             str                     = None

        self._questions_manager:    QueryManager            = None

        # Memory-heavy graph
        self._lcg:                  LayeredComponentGraph   = None

        # GPU-heavy indexers & embedder
        # GPU 0
        self._embedder:             BaseEmbedder            = None
        # GPU n
        self._node_indexer:         NodeIndexerClient       = None
        self._tree_indexer:         TreeIndexerClient       = None

        # GPU-light agents (API calls)
        self._llm:                  BaseMLLM                = None
        self._subtask_updater:      SubqueryPlanner          = None
        self._orchestrator:         Orchestrator           = None
        self._reranker:             Reranker                = None
        self._gradual_retriever:    MultiStrategyRetriever        = None
        self._evaluator:            RetrievalEvaluator      = None

        self._args = args
        self._cfg:                  RetrieverConfig         = None
        self._cfg_override:         Optional[Dict[str, Any]] = cfg_dict

        self._initialize()

        return




    def _initialize(self) -> None:

        # Load config and merge with argparse arguments
        if self._cfg_override is not None:
            self._cfg = RetrieverConfig(self._cfg_override)
        else:
            default_config_path = os.path.join(
                DirUtils.algorithm_config_dir(),
                self._algorithm_name,
                "retriever_agentic_naive.yaml"
            )
            self._cfg = RetrieverConfig.from_file(default_config_path)
            self._cfg += self._args  # Merge argparse overrides using += operator

        # If instantiated explicitly as worker, honor the flag; else infer from args/config override.
        self._is_worker = bool(self._is_worker) or (self._args is None and self._cfg_override is not None)

        # Extract values needed for initial setup
        self._run_name              = self._cfg["run_name"]
        self._target_dataset_name   = self._cfg["target_dataset"]
        self._sample_seed           = self._cfg.get_nested("sample", "seed")
        self._sample_num            = self._cfg.get_nested("sample", "num")
        self._overwrite_mode        = self._resolve_overwrite_mode()
        self._num_workers           = int(self._cfg.get("num_workers", 1) or 1)
        self._target_qids_path      = self._args.target_qids if self._args is not None else None

        # Initialize dataset (needed for output path)
        self._dataset: BaseDataset  = DATASET_REGISTRY[self._target_dataset_name]()
        self._dataset.initiate_dataset()

        # Create output directory structure
        self._output_directory      = os.path.join(DirUtils.mnt_algorithm_results_dir(), self._algorithm_name, self._dataset.name, "retrieval", self._run_name)
        self._details_dir           = os.path.join(self._output_directory, "details")
        self._log_path: str         = os.path.join(DirUtils.logs_dir(), f"{self._run_name}.log")
        IOUtils.generate_directory(os.path.dirname(self._log_path))

        # Prepare output dirs according to overwrite mode (non-destructive in worker processes)
        self._prepare_output_directory(self._cfg.to_dict())

        # Write merged config to output directory FIRST (main process only)
        self._config_save_path = os.path.join(self._output_directory, "config.yaml")
        if not self._is_worker:
            config_dict = self._cfg.to_dict()
            config_dict["overwrite"] = self._overwrite_mode
            if "force_overwrite" in config_dict:
                config_dict.pop("force_overwrite", None)
            IOUtils.write_yaml(config_dict, self._config_save_path)
            print(f"[FiF] Merged config saved to {self._config_save_path}")

        # Initialize artifacts manager and parameters from the saved merged config
        self._artifacts_manager = ArtifactManager(
            algorithm_name      = self._algorithm_name,
            dataset             = self._dataset
        )
        self._parameters: FIFParameters = FIFParameters(self._config_save_path)

        # Questions manager
        self._questions_manager: QueryManager    = QueryManager(
            dataset             = self._dataset,
            artifacts_manager   = self._artifacts_manager,
            parameters          = self._parameters
        )

        # Graph
        self._lcg: LayeredComponentGraph = self._init_graph()

        # Indexer clients (remote)
        self._node_indexer, self._tree_indexer = self._init_index_clients()

        # LLM & Embedder
        self._llm: BaseMLLM             = self._build_llm(      self._parameters.llm_model,     LoadMode.REMOTE)
        self._embedder: BaseEmbedder    = self._build_embedder( self._parameters.embedder_model, LoadMode.REMOTE)

        # Agents
        self._orchestrator: Orchestrator = Orchestrator(
            llm                     = self._llm,
            reasoning_effort        = self._parameters.llm_reasoning_effort,
            log_path                = self._log_path,
        )
        self._gradual_retriever: MultiStrategyRetriever = MultiStrategyRetriever(
            graph                   = self._lcg,
            tree_indexer            = self._tree_indexer,
            embedder                = self._embedder,
            llm                     = self._llm,
            reasoning_effort        = self._parameters.llm_reasoning_effort,
            component_char_limit    = self._parameters.component_char_limit,
            log_path                = self._log_path,
        )
        self._subtask_updater: SubqueryPlanner = SubqueryPlanner(
            llm                     = self._llm,
            reasoning_effort        = self._parameters.llm_reasoning_effort,
            log_path                = self._log_path,
        )
        self._evaluator: RetrievalEvaluator = RetrievalEvaluator(
            llm                     = self._llm,
            reasoning_effort        = self._parameters.llm_reasoning_effort,
            component_char_limit    = self._parameters.component_char_limit,
            log_path                = self._log_path,
        )
        self._reranker: Reranker = Reranker(
            llm                     = self._llm,
            reasoning_effort        = self._parameters.llm_reasoning_effort,
            component_char_limit    = self._parameters.component_char_limit,
            log_path                = self._log_path,
        )

        return


    def _init_graph(self) -> None:

        # Knowledge-graph datasets (DB15K): graph built from the KG, not from documents.
        from src.algorithm.fif.data_structure.kg_graph.fif_loader import is_kg_dataset, load_kg_graph
        if is_kg_dataset(self._dataset):
            return load_kg_graph(self._dataset, self._artifacts_manager.cache_path)

        graph_path = os.path.join(
            self._artifacts_manager.cache_path,
            "graph.pickle"
        )

        if IOUtils.check_file_exists(graph_path):
            print(f"[FiF] Loading graph from {graph_path} ...")
            try:
                return IOUtils.load_pickle(graph_path)
            except Exception:
                print("[FiF] Failed to load cached graph; rebuilding.")

        print("[FiF] Graph not found in artifacts. Building new graph under artifacts ...")
        graph: LayeredComponentGraph = LayeredComponentGraph(
            dataset          = self._dataset,
            artifact_manager = self._artifacts_manager
        )
        graph.generate_from_files()
        IOUtils.generate_directory(os.path.dirname(graph_path))
        try:
            IOUtils.save_pickle(graph, graph_path)
            print(f"[FiF] Graph saved to {graph_path}")
        except Exception:
            print("[FiF] Failed to save graph cache.")

        return graph


    def _embed_query_vector(
        self,
        subtask: str
    ) -> torch.Tensor:

        if self._embedder is None:
            raise ValueError("embedder must be provided as an initialized BaseEmbedder instance.")
        enc_input = EncodingInput(
            id          = "subtask_query",
            text        = subtask,
            image_paths = [],
        )
        enc_params = EncodingParameters()
        output, _ = self._embedder.encode_online(enc_input, enc_params)
        if output is None or output.tensors is None or output.tensors.numel() == 0:
            raise ValueError("Embedder returned empty embedding for subtask.")
        if output.tensors.ndim == 1:
            return output.tensors

        return output.tensors[0]


    def _init_index_clients(self) -> Tuple[NodeIndexerClient, TreeIndexerClient]:

        """Initialize remote indexer clients based on dataset-specific host/port."""
        node_client = NodeIndexerClient(dataset_name=self._target_dataset_name)
        tree_client = TreeIndexerClient(dataset_name=self._target_dataset_name)

        return node_client, tree_client


    def _build_llm(self, llm_model: str, load_mode: LoadMode) -> BaseMLLM:

        model_factory = MODEL_REGISTRY[llm_model]
        factory_instance = model_factory() if isinstance(model_factory, type) else model_factory
        llm = factory_instance.create(mode = load_mode)
        llm.initiate()

        return llm


    def _build_embedder(self, embedder_model: str, load_mode: LoadMode) -> BaseEmbedder:

        model_factory = MODEL_REGISTRY[embedder_model]
        factory_instance = model_factory() if isinstance(model_factory, type) else model_factory

        # Embedders without a server (jina-clip-v2) run in-process for query encoding.
        if load_mode not in getattr(factory_instance, "_registry", {load_mode: None}):
            print(f"[FiF] {embedder_model} has no {load_mode.value} mode; loading it locally.")
            load_mode = LoadMode.LOCAL
        embedder = factory_instance.create(mode = load_mode)
        embedder.initiate()

        return embedder



    # ----------------------------
    # Run
    # ----------------------------
    def run_for_dataset(self) -> None:

        self._log_run_info()
        all_qids     = self._questions_manager.get_qid_list()
        sampled_qids = self._sample_qids(all_qids)
        print(f"[VerifierRetriever] Total QIDs: {len(all_qids)}, Sampled: {len(sampled_qids)}")

        sampled_qids, start_idx_offset = self._filter_qids(sampled_qids[1:])
        if not sampled_qids:
            print("[FiF] No QIDs to process after filtering.")
            return

        if self._num_workers <= 1:
            for idx, qid in enumerate(tqdm(sampled_qids, desc="Retrieving"), 1):
                question = self._questions_manager.get_question_instance_by_qid(qid)
                self.retrieve(start_idx_offset + idx, question)
            return

        tasks = [
            {"qidx": start_idx_offset + idx, "qid": qid}
            for idx, qid in enumerate(sampled_qids, 1)
        ]

        cfg_payload = self._cfg.to_dict()
        cfg_payload["overwrite"] = self._overwrite_mode

        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes   = self._num_workers,
            initializer = _init_worker_retriever,
            initargs    = (cfg_payload,),
        ) as pool:
            iterator = pool.imap_unordered(
                _worker_agentic_retrieval,
                tasks,
                chunksize = 1,
            )
            for _ in tqdm(iterator, desc = "Retrieving", total = len(tasks)):
                pass

        return



    def retrieve(
        self,
        qidx: int,
        question: Query
    ) -> None:

        qid: str                    = question.get_qid()
        question_text: str          = question.get_question()


        # Initialize data structures
        memory:          RetrievalMemory = RetrievalMemory()
        subtask_list: SubtasksList  = SubtasksList()
        memory.set_subtask_list(subtask_list)



        # 1-1. Initial subtask splitting
        initial_prediction: SubtaskPrediction = self._subtask_updater.initial_split(
            query               = question_text,
            subtask_list     = subtask_list
        )

        # 1-2. Initial retrieval based on first subtask or full question
        first_subtask: str = self._get_subtask_text(subtask_list.subtasks[0]) if subtask_list.subtasks else question_text
        initial_retrieval_result: RetrievalResult = self._initial_vector_retrieval(
            original_query      = question_text,
            retrieval_task      = first_subtask,
            subtask_list     = subtask_list,
        )
        memory.append_step(ToolUsageIteration(
            retrieval_subtask   = initial_prediction,
            action_decision     = None,
            retrieval_result    = initial_retrieval_result,
        ))

        # 2. Iterative retrieval with dynamic planning
        max_iters: int = int(self._parameters.num_iterations)
        for _ in range(max(0, max_iters - 1)):

            replan_prediction: SubtaskPrediction = None

            # (A) Decide next action (stop / search / replan)
            action_decision: ActionDecision = self._orchestrator.decide_next_action(
                original_query      = question_text,
                subtask_list     = subtask_list,
                memory              = memory,
                graph               = self._lcg,
            )

            # (B) Execute decision
            stop_requested: bool = (action_decision.next_action == "stop")
            replan_requested: bool = (action_decision.next_action == "replan")
            retry_requested: bool = (action_decision.next_action == "retry")

            if stop_requested:
                target_subtask = action_decision.retrieval_task or ""
                retrieval_result = RetrievalResult(
                    subquery_task = target_subtask,
                    final_status = "not answerable",
                )

            elif replan_requested:
                replan_prediction = self._subtask_updater.replan(
                    original_query   = question_text,
                    memory           = memory,
                    subtask_list  = subtask_list,
                    graph            = self._lcg,
                )
                retrieval_result = RetrievalResult(subquery_task = "", final_status = "not answerable")

            elif retry_requested:
                # Retry: reuse previous subtask with evaluator's escalated modes
                last_step = memory.get_last_step()
                prev_result = last_step.get_retrieval_result() if last_step else None
                prev_decision = last_step.get_action_decision() if last_step else None

                # Get subtask from previous step
                target_subtask = ""
                if prev_result and prev_result.subquery_task:
                    target_subtask = prev_result.subquery_task
                elif prev_decision and prev_decision.retrieval_task:
                    target_subtask = prev_decision.retrieval_task
                if not target_subtask:
                    target_subtask = self._get_subtask_text(subtask_list.subtasks[0]) if subtask_list and subtask_list.subtasks else question_text

                # Previous step's actual modes
                prev_cand_mode = prev_decision.document_search_mode if prev_decision else "vector search"
                prev_dec_mode = prev_decision.component_search_mode if prev_decision else "vector search"

                # Get evaluator's suggested escalation modes
                eval_suggestion = memory.get_last_step_evaluator_suggestion()
                if eval_suggestion:
                    retry_cand_mode = eval_suggestion.get("candidate_mode") or prev_cand_mode
                    retry_dec_mode = eval_suggestion.get("decider_mode") or prev_dec_mode
                else:
                    retry_cand_mode = prev_cand_mode
                    retry_dec_mode = prev_dec_mode

                # Enforce escalation: suggested modes must be strictly more thorough
                # than previous modes. If not, force escalation.
                retry_cand_mode, retry_dec_mode = self._ensure_mode_escalation(
                    prev_cand_mode  = prev_cand_mode,
                    prev_dec_mode   = prev_dec_mode,
                    next_cand_mode  = retry_cand_mode,
                    next_dec_mode   = retry_dec_mode,
                )

                # Anchor to previous step's documents
                anchor_docnames = memory.get_last_step_docnames()

                replan_prediction = SubtaskPrediction(retrieval_subtasks=[target_subtask] if target_subtask else [])
                retrieval_result = self._gradual_retriever.multistrategy_retrieval(
                    original_query          = question_text,
                    subquery_task           = target_subtask,
                    memory                  = memory,
                    subtask_list         = subtask_list,
                    max_iters               = 1,
                    initial_candidate_mode  = retry_cand_mode,
                    initial_decider_mode    = retry_dec_mode,
                    anchor_document_names   = anchor_docnames,
                    vector_granularity      = prev_decision.vector_granularity or "document" if prev_decision else "document",
                )

            else:

                target_subtask = action_decision.retrieval_task \
                                    or (self._get_subtask_text(subtask_list.subtasks[0]) if subtask_list and subtask_list.subtasks else question_text)

                if replan_prediction is None:
                    replan_prediction = SubtaskPrediction(retrieval_subtasks = [target_subtask] if target_subtask else [])

                anchor_docnames: List[str] = self._get_anchor_docnames(memory, action_decision.anchor)
                retrieval_result = self._gradual_retriever.multistrategy_retrieval(
                    original_query          = question_text,
                    subquery_task           = target_subtask,
                    memory                  = memory,
                    subtask_list         = subtask_list,
                    max_iters               = 1,
                    initial_candidate_mode  = action_decision.document_search_mode,
                    initial_decider_mode    = action_decision.component_search_mode,
                    anchor_document_names   = anchor_docnames,
                    vector_granularity      = action_decision.vector_granularity or "document",
                )


            # Append step to memory
            memory.append_step(ToolUsageIteration(
                action_decision     = action_decision,
                retrieval_subtask   = replan_prediction,
                retrieval_result    = retrieval_result,
            ))

            if stop_requested:
                break




        # 3. Rerank final nodes with LLM reranker
        retrieved_nid_scores: List[Tuple[Type_NID, float]] = memory.collect_selected_components()
        rerank_result: RetrievalResult = self._reranker.rerank_nodes(
            memory = memory,
            query  = question_text,
            graph  = self._lcg,
            cut    = len(retrieved_nid_scores) if retrieved_nid_scores else None,
        )
        reranked_components: List[Tuple[Type_NID, float]] = []
        reranked_components = rerank_result.get_selected_components() if rerank_result else []

        if reranked_components:

            retrieved_nid_scores = []
            for idx, entry in enumerate(reranked_components):
                try:
                    nid, score_val = entry
                except Exception:
                    continue
                nid_key = tuple(nid) if isinstance(nid, list) else nid
                score = float(score_val) if score_val is not None else float(len(reranked_components) - idx)
                retrieved_nid_scores.append((nid_key, score))

            memory.append_step(ToolUsageIteration(
                retrieval_subtask   = None,
                action_decision     = None,
                retrieval_result    = rerank_result,
            ))



        # Limit the total number of nodes recorded in the result object.
        max_result_nodes = 200
        retrieved_nid_scores = retrieved_nid_scores[:max_result_nodes]

        retrieved_units = []
        for nid, score in retrieved_nid_scores:
            fn, cid = nid
            retrieved_units.append({
                "nodes":            [[fn, cid]],
                "edges":            [],
                "score":            float(score),
                "specific_scores":  {},
                "type":             "node"
            })

        # 4. Save results
        memory.aggregate_usage()
        time_usage, api_usage, llm_call_num = memory.get_usage_summary()
        agent_usage = memory.get_agent_usage()

        serialized_subtasks = [subtask.to_dict() for subtask in memory.get_subtasks()]
        result_obj = {
            "qid":              qid,
            "retrieved_units":  retrieved_units,
            "time":             time_usage.to_dict(),
            "api_usage":        api_usage.to_dict() if api_usage else {},
            "llm_calls":        llm_call_num,
            "agent_usage":      agent_usage,
        }
        IOUtils.append_to_jsonl_file(result_obj, os.path.join(self._output_directory, self._run_name + ".jsonl"))

        details = {
            "qid":              qid,
            "question":         question_text,
            "retrieval_tasks":  serialized_subtasks,
            "retrieved_nids":   retrieved_nid_scores,
            "memory":           memory.to_dict(),
            "agent_usage":      agent_usage,
        }
        IOUtils.write_json_file(details, os.path.join(self._details_dir, f"{qidx}.json"))

        return



    def _initial_vector_retrieval(
        self,
        original_query: str,
        retrieval_task: str,
        subtask_list: SubtasksList,
    ) -> RetrievalResult:

        t0 = time.time()
        query_vec = self._embed_query_vector(retrieval_task)
        embed_time = (time.time() - t0) * TimeUsage.TIME_MULTIPLIER

        t1 = time.time()
        ranked_nids = self._tree_indexer.full_component_search(query_vec=query_vec, top_k=30)
        vector_time = (time.time() - t1) * TimeUsage.TIME_MULTIPLIER

        scored = []
        max_eval_nodes = 30
        nodes_for_eval: List[Node] = []
        seen = set()

        for idx, nid in enumerate(ranked_nids):
            nid_tuple   = tuple(nid) if isinstance(nid, list) else nid
            score       = float(len(ranked_nids) - idx)
            scored.append((nid_tuple, score))

            if len(nodes_for_eval) < max_eval_nodes and nid_tuple not in seen:
                seen.add(nid_tuple)
                try:
                    fn, cid = nid_tuple
                    node = self._lcg.get_node_by_nid(fn, cid)
                    if node is not None:
                        nodes_for_eval.append(node)
                except Exception:
                    continue

        candidate_result: CandidateGeneratorResult = CandidateGeneratorResult(
            mode                = "",
            parsed_output       = "",
            candidate_documents = [],
            time                = TimeUsage(),
            api_usage           = APIUsage(),
        )
        component_result: ComponentSearcherResult = ComponentSearcherResult(
            mode                = "initial_vector",
            parsed_output       = "",
            selected_components = scored,
            time                = TimeUsage(embedding = embed_time, vector_searching = vector_time, llm_reasoning = 0.0),
            api_usage           = APIUsage(),
        )
        evaluation_result: EvaluatorResult = self._evaluator.evaluate_initial_retrieval(
            original_query  = original_query,
            subtask_list = subtask_list,
            retrieved_nodes = nodes_for_eval,
        )


        return RetrievalResult(
            subquery_task     = retrieval_task or "",
            final_status      = evaluation_result.get_status(),
            candidate_result  = candidate_result,
            component_result  = component_result,
            evaluator_result  = evaluation_result,
        )


    # Thoroughness orderings for mode escalation enforcement.
    _CANDIDATE_MODE_ORDER = ["neighbors", "vector search", "llm reasoning"]
    _DECIDER_MODE_ORDER   = ["vector search", "llm reasoning"]

    @classmethod
    def _mode_rank(cls, mode: str, order: List[str]) -> int:
        """Return the index of a mode in its thoroughness order, or -1 if unknown."""
        m = (mode or "").strip().lower()
        try:
            return order.index(m)
        except ValueError:
            return -1

    @classmethod
    def _ensure_mode_escalation(
        cls,
        *,
        prev_cand_mode: str,
        prev_dec_mode: str,
        next_cand_mode: str,
        next_dec_mode: str,
    ) -> Tuple[str, str]:
        """Ensure the retry modes are strictly more thorough than the previous modes.

        If the evaluator's suggestion does not escalate beyond the previous step,
        force escalation following the paired ladder:
            (neighbors, vector search) -> (vector search, llm reasoning) -> (llm reasoning, llm reasoning)
        """
        prev_cand_rank = cls._mode_rank(prev_cand_mode, cls._CANDIDATE_MODE_ORDER)
        prev_dec_rank  = cls._mode_rank(prev_dec_mode, cls._DECIDER_MODE_ORDER)
        next_cand_rank = cls._mode_rank(next_cand_mode, cls._CANDIDATE_MODE_ORDER)
        next_dec_rank  = cls._mode_rank(next_dec_mode, cls._DECIDER_MODE_ORDER)

        # Check if at least one mode is strictly higher
        escalated = (next_cand_rank > prev_cand_rank) or (next_dec_rank > prev_dec_rank)

        if escalated:
            # Ensure monotonicity: neither mode should be lower than previous
            if next_cand_rank < prev_cand_rank:
                next_cand_mode = prev_cand_mode
            if next_dec_rank < prev_dec_rank:
                next_dec_mode = prev_dec_mode
            return next_cand_mode, next_dec_mode

        # Not escalated — force escalation via the paired ladder.
        # Step 1: push decider to "llm reasoning" first (if not already)
        if prev_dec_rank < len(cls._DECIDER_MODE_ORDER) - 1:
            return prev_cand_mode, "llm reasoning"

        # Step 2: decider already at max — escalate candidate one step
        if prev_cand_rank < len(cls._CANDIDATE_MODE_ORDER) - 1:
            return cls._CANDIDATE_MODE_ORDER[prev_cand_rank + 1], "llm reasoning"

        # Both already at maximum — return as-is (caller will treat this as terminal)
        return "llm reasoning", "llm reasoning"

    def _get_anchor_docnames(
        self,
        memory: Optional[RetrievalMemory],
        anchor: Optional[int],
    ) -> List[str]:
        """
        Reuse candidate documents from a prior retrieval step indicated by anchor.
        """
        if memory is None or anchor is None:
            return []
        steps = memory.get_steps()
        if not isinstance(anchor, int) or anchor < 0 or anchor >= len(steps):
            return []
        step = steps[anchor]
        retrieval_result: Optional[RetrievalResult] = step.get_retrieval_result()
        if retrieval_result is None:
            return []
        doc_entries = retrieval_result.get_candidate_documents()
        docnames: List[str] = []
        for entry in doc_entries:
            try:
                doc, _score = entry
            except Exception:
                continue
            if doc is not None:
                docnames.append(doc)
        return docnames



    def _get_subtask_text(
        self,
        subtask_entry: Any
    ) -> str:
        return SubtasksList.get_subtask_text(subtask_entry)


    def _extract_subtask_texts(
        self,
        plan: Optional[SubtasksList]
    ) -> List[str]:

        if plan is None or not plan.has_subtasks():
            return []

        return plan.extract_subtask_texts()


    @staticmethod
    def _normalize_status_value(status: Any) -> Optional[bool]:

        if isinstance(status, bool):
            return status
        if isinstance(status, str):
            normalized = status.strip().lower()
            if normalized == "answerable":
                return True
            if normalized == "not answerable":
                return False

        return None


    def _is_answerable_entry(
        self,
        entry: Any
    ) -> bool:

        status: Any = None
        if isinstance(entry, Subtask):
            status = entry.answerability
        elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
            status = entry[1]
        normalized = self._normalize_status_value(status)

        return bool(normalized)


    def _should_replan(
        self,
        subtask_list:    SubtasksList,
        current_index:      int
    ) -> bool:

        """
        Trigger replan only after traversing all subtasks and when at least one remains unanswerable.
        """
        if subtask_list is None or not subtask_list.has_unanswerable():
            return False
        if subtask_list.last_answerable_index() == (len(subtask_list.get_subtasks()) - 1):
            return False
        if current_index is None:
            return False

        return current_index >= len(subtask_list.get_subtasks()) - 1



    def _find_subtask_index(
        self,
        plan: Optional[SubtasksList],
        retrieval_task: Optional[str]
    ) -> Optional[int]:

        if plan is None or not retrieval_task:
            return None
        tasks = plan.get_subtasks() if plan.has_subtasks() else []
        target = retrieval_task.strip().lower()
        for idx, entry in enumerate(tasks):
            if self._get_subtask_text(entry).strip().lower() == target:
                return idx

        return None


    def _collect_nodes_for_subtask_eval(
        self,
        retrieval_result: Optional[RetrievalResult],
        limit: int = 10,
    ) -> List[Node]:
        if retrieval_result is None or limit <= 0:
            return []
        return retrieval_result.collect_nodes_for_eval(self._lcg, limit=limit)

    def _get_prior_strategy(self, memory: Optional[RetrievalMemory]) -> str:
        """
        Serialize the latest action decision for planner prompting.
        """
        if memory is None:
            return ""
        last_step = memory.get_last_step()
        if last_step is None:
            return ""
        action_decision = last_step.get_action_decision()
        if action_decision is None:
            return ""

        payload = {
            "next_action": action_decision.next_action,
            "retrieval_task": action_decision.retrieval_task,
            "document_search_mode": action_decision.document_search_mode,
            "component_search_mode": action_decision.component_search_mode,
        }
        try:
            return json.dumps(payload)
        except Exception:
            return str(payload)

    def _is_last_retrieval_success(self, memory: Optional[RetrievalMemory]) -> bool:
        """
        Check evaluator status from the most recent retrieval attempt.
        """
        if memory is None:
            return False
        last_step = memory.get_last_step()
        if last_step is None:
            return False
        retrieval_result: Optional[RetrievalResult] = last_step.get_retrieval_result()
        if retrieval_result is None:
            return False
        status = retrieval_result.evaluation_status
        return isinstance(status, str) and status.strip().lower() == "answerable"

    @staticmethod
    def _retrieval_is_answerable(retrieval_result: Optional[RetrievalResult]) -> bool:
        if retrieval_result is None:
            return False
        status = retrieval_result.evaluation_status
        return isinstance(status, str) and status.strip().lower() == "answerable"

    @staticmethod
    def _action_uses_llm_reasoning(action_decision: Optional[ActionDecision]) -> bool:
        if action_decision is None:
            return False
        doc_mode = (action_decision.document_search_mode or "").strip().lower().replace("_", " ")
        comp_mode = (action_decision.component_search_mode or "").strip().lower().replace("_", " ")
        return doc_mode == "llm reasoning" and comp_mode == "llm reasoning"



    def _sample_qids(self, qids: List[str]) -> List[str]:
        if self._sample_seed is None or self._sample_num is None:
            return qids
        random.seed(self._sample_seed)
        shuffled = qids.copy()
        random.shuffle(shuffled)
        s = self._sample_num.strip()
        if s.endswith('p'):
            try:
                p = int(s[ : -1]); p = max(0, min(100, p))
                n = int(len(shuffled) * p / 100.0)
                return shuffled[ : n]
            except ValueError:
                return qids
        if s.endswith('n'):
            try:
                n = int(s[ : -1]); n = max(0, n)
                return shuffled[ : min(n, len(shuffled))]
            except ValueError:
                return qids
        return qids



    def _generate_run_name(self, config: Dict[str, Any]) -> str:
        emb = config.get("embedding_model", "UnknownModel")
        p   = config.get("parameters", {})
        ck  = p.get("candidates_top_k", 100)
        sk  = p.get("select_top_k", 1)
        return f"{emb}_lilacTop{ck}_llmPick{sk}"


    def _log_run_info(self) -> None:
        tz = pytz.timezone('Asia/Seoul')
        now = datetime.now(tz).strftime('%Y-%m-%d %H:%M:%S %Z')
        lines = [
            "="*100,
            "AgenticRetriever Run",
            f"Time (KST): {now}",
            f"Run Name: {self._run_name}",
            f"Dataset: {self._target_dataset_name}",
            f"Embedder: {self._parameters.embedder_model}",
            f"Parameters: {json.dumps(self._parameters.__dict__, indent=4)}",
            f"Output Dir: {self._output_directory}",
            "="*100
        ]
        with open(self._log_path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")



    def _log_json_section(self, title: str, payload: Any) -> None:
        """
        Append a structured JSON section to the _log_path with a timestamped header.
        """
        tz = pytz.timezone('Asia/Seoul')
        now = datetime.now(tz).strftime('%Y-%m-%d %H:%M:%S %Z')
        sep = "-" * 100
        try:
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write("\n" + sep + "\n")
                f.write(f"{title} @ {now}\n")
                f.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
                f.write(sep + "\n")
        except Exception:
            pass



    def _serialize_edges_for_log(self, edges: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Convert edge tuples to JSON-serializable lists.
        """
        serialized = []
        for item in edges:
            edge_nodes = []
            for gcid in item.get("edge", []):
                if isinstance(gcid, (list, tuple)) and len(gcid) == 2:
                    edge_nodes.append([gcid[0], gcid[1]])
                else:
                    edge_nodes.append(list(gcid) if isinstance(gcid, (list, tuple)) else [str(gcid)])
            serialized.append({
                "edge": edge_nodes,
                "score": float(item.get("score", 0.0))
            })
        return serialized


    def _log_lilac_final_edges(self, qid: str, final_scored_edges: List[Dict[str, Any]]) -> None:
        payload = {
            "qid": qid,
            "final_scored_edges": self._serialize_edges_for_log(final_scored_edges),
            "count": len(final_scored_edges)
        }
        self._log_json_section("[LILaC Final Scored Edges]", payload)


    def _log_selector_reordering(
        self,
        qid: str,
        selected_part: List[Type_NID],
        final_order_gcids: List[Type_NID]
    ) -> None:
        payload = {
            "qid": qid,
            "selected_part": self._serialize_nid_list(selected_part),
            "final_order_gcids": self._serialize_nid_list(final_order_gcids),
            "selected_count": len(selected_part),
            "final_count": len(final_order_gcids)
        }
        self._log_json_section("[Selector Reordering]", payload)


    def _serialize_nid_list(self, nids: List[Type_NID]) -> List[List[str]]:
        return [[fn, cid] for (fn, cid) in nids]

    def _resolve_overwrite_mode(self) -> str:
        """
        Determine overwrite handling mode with backward compatibility for legacy force_overwrite.
        """
        mode = self._cfg.get("overwrite", None)
        if isinstance(mode, str) and mode in ("overwrite", "append", "abort"):
            return mode

        legacy_force = self._cfg.get("force_overwrite", None)
        if isinstance(legacy_force, bool):
            return "overwrite" if legacy_force else "abort"

        return "abort"

    def _parameters_match(self, existing_cfg: Dict[str, Any], new_cfg: Dict[str, Any]) -> bool:
        existing_params = (existing_cfg or {}).get("parameters")
        new_params = (new_cfg or {}).get("parameters")
        return existing_params == new_params

    def _prepare_output_directory(self, config_dict: Dict[str, Any]) -> None:
        mode = self._overwrite_mode or "abort"
        output_exists = os.path.exists(self._output_directory)
        details_exists = os.path.exists(self._details_dir)

        # Worker processes should not perform destructive actions; only sanity-check configs.
        if self._is_worker:
            if mode == "append" and output_exists:
                existing_cfg_path = os.path.join(self._output_directory, "config.yaml")
                if os.path.exists(existing_cfg_path):
                    existing_cfg = IOUtils.read_yaml(existing_cfg_path)
                    if not self._parameters_match(existing_cfg, config_dict):
                        raise ValueError("[Worker] Existing parameters differ from current config in append mode.")
            IOUtils.generate_directory(self._output_directory)
            IOUtils.generate_directory(self._details_dir)
            return

        if mode == "overwrite":
            IOUtils.ensure_output_dir(self._output_directory, force_overwrite = True)
            IOUtils.ensure_output_dir(self._details_dir,      force_overwrite = True)
            return

        if mode == "abort":
            if output_exists or details_exists:
                raise FileExistsError(f"[FiF] Output directory already exists: {self._output_directory}. Use --overwrite append/overwrite to continue.")
            IOUtils.generate_directory(self._output_directory)
            IOUtils.generate_directory(self._details_dir)
            return

        # append mode (default when directories absent)
        if output_exists:
            existing_cfg_path = os.path.join(self._output_directory, "config.yaml")
            if os.path.exists(existing_cfg_path):
                existing_cfg = IOUtils.read_yaml(existing_cfg_path)

                print(existing_cfg)
                print(config_dict)
                if not self._parameters_match(existing_cfg, config_dict):
                    raise ValueError("[FiF] Existing parameters differ; cannot append to this run directory.")
        IOUtils.generate_directory(self._output_directory)
        IOUtils.generate_directory(self._details_dir)

    def _load_completed_qids(self) -> Set[str]:
        """
        Read the existing results JSONL and collect QIDs that were already produced.
        """
        completed: Set[str] = set()
        results_path = os.path.join(self._output_directory, self._run_name + ".jsonl")
        if not os.path.exists(results_path):
            return completed
        try:
            with open(results_path, "r", encoding="utf-8") as f:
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
        except Exception as e:
            print(f"[FiF] Warning: failed to read existing results for append mode: {e}")
        return completed

    def _load_target_qids(self) -> Optional[Set[str]]:
        """
        Load target QIDs from a JSON file containing a list of QIDs.
        """
        if not self._target_qids_path:
            return None
        try:
            with open(self._target_qids_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return set(str(qid) for qid in data)
            print(f"[FiF] Warning: target_qids file is not a list: {self._target_qids_path}")
        except Exception as e:
            print(f"[FiF] Warning: failed to read target_qids file {self._target_qids_path}: {e}")
        return None

    def _filter_qids(
        self,
        sampled_qids: List[str]
    ) -> Tuple[List[str], int]:
        """
        Apply target_qids filtering and append-mode filtering. Returns filtered qids and starting idx offset.
        """
        qids = list(sampled_qids)
        start_idx_offset = 0

        target_set = self._load_target_qids()
        if target_set is not None:
            before = len(qids)
            qids = [qid for qid in qids if qid in target_set]
            removed = before - len(qids)
            if removed:
                print(f"[FiF] Target filter: removed {removed} QIDs not in target list.")

        if self._overwrite_mode == "append":
            completed_qids = self._load_completed_qids()
            start_idx_offset = len(completed_qids)
            if completed_qids:
                before = len(qids)
                qids = [qid for qid in qids if qid not in completed_qids]
                skipped = before - len(qids)
                if skipped:
                    print(f"[FiF] Append mode: skipping {skipped} already completed QIDs.")

        return qids, start_idx_offset




def _init_worker_retriever(cfg_dict: Dict[str, Any]) -> None:
    """Initializer to create a single AgenticRetriever (and its graph) per worker."""
    global _WORKER_RETRIEVER
    if _WORKER_RETRIEVER is None:
        _WORKER_RETRIEVER = ProStraRetriever(args = None, cfg_dict = cfg_dict, is_worker = True)
        proc = mp.current_process()
        print(f"[AgenticRetriever worker init] Process {proc.name} (pid={proc.pid}) initiated.")


def _worker_agentic_retrieval(payload: Dict[str, Any]) -> str:
    """Worker entrypoint that runs agentic_retrieval for a given qidx/qid."""
    global _WORKER_RETRIEVER
    if _WORKER_RETRIEVER is None:
        raise RuntimeError("Worker retriever not initialized")

    qidx = payload["qidx"]
    qid = payload["qid"]
    question = _WORKER_RETRIEVER._questions_manager.get_question_instance_by_qid(qid)
    _WORKER_RETRIEVER.retrieve(qidx, question)
    return qid




if __name__ == "__main__":
    main()
