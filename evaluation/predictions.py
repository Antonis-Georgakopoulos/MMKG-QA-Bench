"""Gold QA pairs and per-system predictions, read from the raw results folder.

Layout: results/<dataset>/<question type>/<approach>/...
  - fif_rag, query_driven_rag, text-to-SQL_duckdb: one .jsonl per model, one line per question,
    keyed by "question_id" (= the gold "subgraph_id").
  - agentic_system/<model>/<NNN>/: one folder per question; question.txt holds the question
    (matched to the gold file by text, not by folder number) and answer.json the answer.
    summary.jsonl is not used.

Every prediction is returned as a list of raw answer values (normalisation happens later), or
None when the system produced no answer at all (errors, context overflows, missing lines).
How each approach's raw output becomes that list:
  - fif_rag: the parsed `answer` list. When the inference parser failed the stored `answer` is a
    string cut at the first ")" (e.g. '["Giant (1956 film'); the list is then re-read from the
    last f_answers([...]) call in `raw_generation`. Free text without such a call is one answer.
  - text-to-SQL: the `answer` list as returned; a row with an `error` (SQL timeout, execution
    error) counts as no prediction, since such rows store an empty list.
  - agentic: the "answers" list in answer.json. {"raw": null} (the run stopped at its limit or
    was interrupted), or a missing or unreadable answer.json, counts as no prediction.
    {"raw": "<text>"} (the model replied, but not with an answers list, e.g. a refusal) counts as
    answered with no answer.

"No prediction" (None) = execution failure, timeout, context overflow or missing response. A
returned answer that is empty is a prediction (answered) and scores 0 like any wrong answer.
  - query_driven_rag: a single free-text string. For point questions it is the one answer; for
    filtering questions it is split into elements.

Filtering questions, split mode "kg" (default, see answer_splitting.py): Query-Driven RAG free
text is segmented with the KG entity dictionary, and in every other system's list an element is
split only if it is not a recognised entity name and all its segments are. Point questions are
never split. Modes "plain" (cut at every ";" / "," / "and") and "none" exist for comparison.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from answer_splitting import split_free_text, split_list_elements

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
GOLD_DIR = ROOT / "qa_generation_outputs"  # gold: <gold folder>/generated_questions/<GOLD_MODEL>/<type>.jsonl
GOLD_MODEL = "gpt-6.1-sol"  # the model that generated the benchmark questions

DATASETS = {"DB15K": "DB15K", "FB15K_237": "FB15K-237"}  # results folder -> gold folder
DATASET_LABELS = {"DB15K": "DB15K", "FB15K_237": "FB15K-237"}
APPROACHES = {  # results folder -> table label, in table order
    "fif_rag": "FiF-RAG",
    "query_driven_rag": "Query-Driven RAG",
    "text-to-SQL_duckdb": "Text-to-SQL (DuckDB)",
    "agentic_system": "Agentic",
}
MODELS = {"gpt": "GPT-6 Luna", "mistral": "Mistral Small 3.2"}  # matched in file / folder name

sys.path.insert(0, str(ROOT / "qa_generation_pipeline" / "sampling"))
from fb15k237_subgraph_sampling import FB, fb_attribute_kind  # noqa: E402


@dataclass
class Run:
    dataset: str  # results folder name
    question_type: str
    approach: str
    model: str
    path: Path

    @property
    def label(self) -> str:
        return f"{self.dataset}__{self.approach}__{self.model.replace(' ', '_')}"


def load_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_gold(dataset: str, question_type: str) -> List[dict]:
    return load_jsonl(GOLD_DIR / DATASETS[dataset] / "generated_questions" / GOLD_MODEL / f"{question_type}.jsonl")


def gold_is_fb_fractional_year(dataset: str, record: dict) -> bool:
    """True for FB15K-237 attribute answers taken from a Freebase date attribute (stored as a
    fractional year and converted to its year by the QA generator)."""
    if dataset != "FB15K_237" or record.get("answer_type") != "attribute":
        return False
    attribute = record["chain"].rsplit("->", 1)[-1].strip()
    return fb_attribute_kind(FB + attribute) == "year"


def model_label(name: str) -> str:
    for key, label in MODELS.items():
        if key in name.lower():
            return label
    raise ValueError(f"cannot tell the model from {name!r}")


def find_runs(question_type: str) -> Iterator[Run]:
    for dataset in DATASETS:
        for approach in APPROACHES:
            folder = RESULTS_DIR / dataset / question_type / approach
            if not folder.is_dir():
                continue
            if approach == "agentic_system":
                paths = sorted(p for p in folder.iterdir() if p.is_dir())
                names = [p.name for p in paths]
            else:
                paths = sorted(folder.glob("*.jsonl"))
                names = [p.name for p in paths]
            for path, name in zip(paths, names):
                yield Run(dataset, question_type, approach, model_label(name), path)


# ---------------------------------------------------------------------------
# Extraction of the answer list from each approach's raw output
# ---------------------------------------------------------------------------

def parse_list_literal(text: str) -> Optional[list]:
    for parse in (json.loads, ast.literal_eval):
        try:
            value = parse(text)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
        if isinstance(value, list):
            return value
    return None


def last_f_answers(raw_generation: str) -> Optional[list]:
    start = raw_generation.rfind("f_answers(")
    if start < 0:
        return None
    body = raw_generation[start + len("f_answers("):]
    end = body.rfind(")")
    return parse_list_literal(body[:end].strip()) if end >= 0 else None


# Free-text list separators, tried in order: ";" first (the model's own list separator when it
# uses one), then the English list forms ", and" / " and " / ",".
_SEMICOLON = re.compile(r"\s*;\s*")
_ENGLISH_LIST = re.compile(r"\s*,\s*and\s+|\s+and\s+|\s*,\s*")


def split_free_text_list(text: str, mode: str) -> List[str]:
    """Split a free-text answer into list elements without the KG dictionary.

    mode "none": the whole string is one element.
    mode "plain": split on ";" if present, else on ", and", " and " and ",".
    """
    text = text.strip()
    if mode == "none" or not text:
        return [text] if text else []
    parts = _SEMICOLON.split(text) if ";" in text else _ENGLISH_LIST.split(text)
    return [p.strip() for p in parts if p.strip()]


def extract_answers(approach: str, row: dict, question_type: str, split_mode: str,
                    dataset: str) -> Optional[List[Any]]:
    answers = _extract_raw(approach, row, question_type, split_mode, dataset)
    if (answers is not None and question_type == "filtering_questions" and split_mode == "kg"
            and approach != "query_driven_rag"):
        answers = split_list_elements(answers, dataset)
    return answers


def _extract_raw(approach: str, row: dict, question_type: str, split_mode: str,
                 dataset: str) -> Optional[List[Any]]:
    answer = row.get("answer")
    if approach == "agentic_system":
        if not isinstance(answer, dict):
            return None
        answers = answer.get("answers")
        if isinstance(answers, list):
            return list(answers)
        if isinstance(answer.get("raw"), str):
            return []  # a response was returned but holds no answers list: answered, no answer
        return None  # {"raw": null}: the run failed (stopped at its limit or interrupted)
    if approach == "fif_rag":
        if isinstance(answer, list):
            return answer
        if isinstance(answer, str):
            recovered = last_f_answers(row.get("raw_generation") or "")
            if recovered is not None:
                return recovered
            return [answer] if answer.strip() else []
        return None
    if approach == "query_driven_rag":
        if not isinstance(answer, str):
            return None
        if question_type == "point_questions":
            return [answer] if answer.strip() else []
        if split_mode == "kg":
            return split_free_text(answer, dataset)
        return split_free_text_list(answer, split_mode)
    # text-to-SQL: failed runs (SQL timeout, execution error) are stored as [] with an error
    if row.get("error") not in (None, "", "None"):
        return None
    return answer if isinstance(answer, list) else None


def agentic_rows(model_dir: Path) -> Iterator[dict]:
    """One row per numbered question folder: the question from question.txt and the parsed
    answer.json (None when the file is missing or not valid JSON)."""
    for folder in sorted(p for p in model_dir.iterdir() if p.is_dir() and p.name.isdigit()):
        question_file = folder / "question.txt"
        if not question_file.exists():
            raise ValueError(f"{folder}: no question.txt")
        answer = None
        answer_file = folder / "answer.json"
        if answer_file.exists():
            try:
                answer = json.loads(answer_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                answer = None
        yield {"question": question_file.read_text(encoding="utf-8"), "answer": answer}


def load_predictions(run: Run, gold: List[dict], split_mode: str) -> Dict[str, Optional[List[Any]]]:
    """gold subgraph_id -> extracted answers (None if not answered / not in the results file)."""
    by_question = {g["question"].strip(): g["subgraph_id"] for g in gold}
    gold_ids = {g["subgraph_id"] for g in gold}
    predictions: Dict[str, Optional[List[Any]]] = {}
    rows = agentic_rows(run.path) if run.approach == "agentic_system" else load_jsonl(run.path)
    for row in rows:
        qid = row.get("question_id") or by_question.get(row.get("question", "").strip())
        if qid not in gold_ids:
            raise ValueError(f"{run.path}: question not in the gold file: {str(row.get('question'))[:80]!r}")
        if qid in predictions:
            raise ValueError(f"{run.path}: duplicate entry for {qid}")
        predictions[qid] = extract_answers(run.approach, row, run.question_type, split_mode, run.dataset)
    return predictions
