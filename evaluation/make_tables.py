"""Result tables from the evaluations' scores.csv files.

Writes evaluation/output/results_tables.md (Markdown) and evaluation/output/results_tables.tex
(LaTeX, booktabs) for answer correctness with efficiency, and visual_recall_tables.md / .tex for
image retrieval. Run point_questions_em.py, filtering_questions_set_em.py, visual_recall.py and
efficiency.py first.

  python evaluation/make_tables.py
"""

from __future__ import annotations

import csv
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Dict, List, Tuple

from predictions import APPROACHES, DATASET_LABELS, DATASETS, MODELS

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
QUESTION_TYPES = {"point_questions": "Point (EM)", "filtering_questions": "Filtering (Set EM)"}

Key = Tuple[str, str, str, str]  # dataset, question type, approach, model


def load_scores() -> Dict[Key, dict]:
    scores = {}
    for question_type in QUESTION_TYPES:
        with open(OUTPUT_DIR / question_type / "scores.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                scores[(row["dataset"], question_type, row["approach"], row["model"])] = row
    return scores


def load_efficiency() -> Dict[Tuple[str, str], dict]:
    with open(OUTPUT_DIR / "efficiency" / "scores.csv", encoding="utf-8") as f:
        return {(r["approach"], r["model"]): r for r in csv.DictReader(f)}


def one_decimal(value: str) -> str:
    return str(Decimal(value).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def efficiency_cells(row: dict, mark: str) -> List[str]:
    """Median time and failure rate, marked when the run does not cover all datasets."""
    suffix = mark if len(row["datasets"].split("; ")) < len(DATASETS) else ""
    return [one_decimal(row["median_time_s"]) + suffix, one_decimal(row["failure_rate"]) + suffix]


def rows_in_order() -> List[Tuple[str, str]]:
    return [(a, m) for a in APPROACHES for m in MODELS.values()]


def cell(scores: Dict[Key, dict], key: Key, counts: bool = False) -> str:
    row = scores.get(key)
    if row is None:
        return "—"
    text = f"{float(row['score']):.1f}"
    return f"{text} ({row['correct']}/{row['n_gold']})" if counts else text


def markdown(scores: Dict[Key, dict], efficiency: Dict[Tuple[str, str], dict]) -> str:
    out = ["# Evaluation results", ""]
    out += ["Scores are percentages of all 200 gold questions per dataset and question type; "
            "unanswered or failed questions count as wrong. — = no run.", ""]

    out += ["## Table 1. Overall accuracy (%) and efficiency", ""]
    # HTML, because Markdown tables cannot have grouped headings
    out += ["<table>", "<thead>",
            '<tr><th rowspan="2">Approach</th><th rowspan="2">Model</th>'
            + "".join(f'<th colspan="{len(QUESTION_TYPES)}">{DATASET_LABELS[d]}</th>' for d in DATASETS)
            + '<th colspan="2">Efficiency</th></tr>',
            "<tr>" + "".join(f"<th>{q}</th>" for _ in DATASETS for q in QUESTION_TYPES.values())
            + "<th>Median time (s)</th><th>Failure rate (%)</th></tr>", "</thead>", "<tbody>"]
    for approach, model in rows_in_order():
        cells = [cell(scores, (d, q, approach, model)) for d in DATASETS for q in QUESTION_TYPES]
        if all(c == "—" for c in cells):
            continue
        cells += efficiency_cells(efficiency[(approach, model)], "†")
        out.append(f"<tr><td>{APPROACHES[approach]}</td><td>{model}</td>"
                   + "".join(f'<td align="right">{c}</td>' for c in cells) + "</tr>")
    out += ["</tbody>", "</table>", "",
            "Efficiency covers all attempted questions, including failed ones, pooled over both datasets and both "
            "question types (800 per row). Median time = end-to-end seconds per question. Failure rate = questions "
            "not answered (defined below Table 3).", "",
            "† DB15K only (400 questions): the agentic system was not run with Mistral on FB15K-237, so these values "
            "are not directly comparable with the other rows."]

    for number, (question_type, label) in enumerate(QUESTION_TYPES.items(), start=2):
        out += ["", f"## Table {number}. {label}: accuracy (correct / total) and questions answered", ""]
        header = ["Approach", "Model"]
        for d in DATASETS:
            header += [f"{DATASET_LABELS[d]} accuracy", f"{DATASET_LABELS[d]} answered"]
        out += ["| " + " | ".join(header) + " |", "|" + "---|" * 2 + "---:|" * (len(header) - 2)]
        for approach, model in rows_in_order():
            cells = []
            for d in DATASETS:
                row = scores.get((d, question_type, approach, model))
                cells += [cell(scores, (d, question_type, approach, model), counts=True),
                          f"{row['n_predicted']}/{row['n_gold']}" if row else "—"]
            if all(c == "—" for c in cells):
                continue
            out.append(f"| {APPROACHES[approach]} | {model} | " + " | ".join(cells) + " |")
    out += ["", "\"Answered\" = the system returned a response, even an empty or incorrect one (e.g. "
            "\"unknown\", an empty SQL result, a refusal). Not answered = execution failure, timeout, "
            "context overflow or missing response. Both count in the 200-question denominator."]
    return "\n".join(out) + "\n"


def latex(scores: Dict[Key, dict], efficiency: Dict[Tuple[str, str], dict]) -> str:
    best = {}
    for d in DATASETS:
        for q in QUESTION_TYPES:
            values = [float(r["score"]) for (dd, qq, _, _), r in scores.items() if dd == d and qq == q]
            best[(d, q)] = max(values) if values else None
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\begin{tabular}{ll" + "r" * (len(DATASETS) * len(QUESTION_TYPES) + 2) + "}", r"\toprule",
        r" & & " + " & ".join(rf"\multicolumn{{{len(QUESTION_TYPES)}}}{{c}}{{{DATASET_LABELS[d]}}}" for d in DATASETS)
        + r" & \multicolumn{2}{c}{Efficiency} \\",
        "".join(rf"\cmidrule(lr){{{3 + i * len(QUESTION_TYPES)}-{2 + (i + 1) * len(QUESTION_TYPES)}}}" for i in range(len(DATASETS)))
        + rf"\cmidrule(lr){{{3 + len(DATASETS) * len(QUESTION_TYPES)}-{4 + len(DATASETS) * len(QUESTION_TYPES)}}}",
        r"Approach & Model & " + " & ".join(["Point", "Filtering"] * len(DATASETS)) + r" & Time (s) & Fail. (\%) \\", r"\midrule",
    ]
    previous = None
    for approach, model in rows_in_order():
        cells = []
        for d in DATASETS:
            for q in QUESTION_TYPES:
                row = scores.get((d, q, approach, model))
                if row is None:
                    cells.append("--")
                    continue
                text = f"{float(row['score']):.1f}"
                cells.append(rf"\textbf{{{text}}}" if float(row["score"]) == best[(d, q)] else text)
        if all(c == "--" for c in cells):
            continue
        cells += efficiency_cells(efficiency[(approach, model)], r"$^\dagger$")
        if previous is not None and previous != approach:
            lines.append(r"\midrule")
        name = APPROACHES[approach] if previous != approach else ""
        previous = approach
        lines.append(f"{name} & {model} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Accuracy (\%) on 200 questions per dataset and question type: normalised exact match "
        r"for point questions, normalised set exact match for filtering questions. Best accuracy per column in bold. "
        r"Efficiency: median end-to-end inference time per question and failure rate (questions without a response: "
        r"execution failure, timeout, context overflow or missing response), over all attempted questions pooled "
        r"across datasets and question types. $^\dagger$DB15K only; not run on FB15K-237.}",
        r"\label{tab:results}", r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


VISUAL_QUESTION_TYPES = {"point_questions": "Point", "filtering_questions": "Filtering"}


def load_visual() -> Dict[Key, dict]:
    with open(OUTPUT_DIR / "visual_recall" / "scores.csv", encoding="utf-8") as f:
        return {(r["dataset"], r["question_type"], r["approach"], r["model"]): r for r in csv.DictReader(f)}


def visual_rows(visual: Dict[Key, dict]) -> List[Tuple[str, str, List[dict]]]:
    return [(a, m, [visual[(d, q, a, m)] for d in DATASETS for q in VISUAL_QUESTION_TYPES])
            for a, m in rows_in_order() if any(k[2:] == (a, m) for k in visual)]


def unrecorded_note(visual: Dict[Key, dict]) -> str:
    row = visual[("DB15K", "point_questions", "text-to-SQL_duckdb", "GPT-6 Luna")]
    upper = 100 * (int(row["hits"]) + 4) / int(row["n_gold"])
    return ("DB15K Point, Text-to-SQL, GPT-6 Luna is a conservative estimate: in four questions (00116, 00159, "
            "00180, 00192) an image was selected but not recorded, and all four count as misses. If all four were "
            f"hits, Recall would be {upper:.1f}% instead of {float(row['recall']):.1f}%.")


def visual_markdown(visual: Dict[Key, dict]) -> str:
    columns = [f"{DATASET_LABELS[d]} {q}" for d in DATASETS for q in VISUAL_QUESTION_TYPES.values()]
    header = ["| " + " | ".join(["Approach", "Model"] + columns) + " |", "|---|---|" + "---:|" * len(columns)]
    out = ["# Visual evidence retrieval", "",
           "Recall = percentage of all 200 questions whose ground-truth image is among the retrieved images, "
           "with no fixed K. Independent of answer correctness. The agentic system is not evaluated.", ""]
    tables = [
        ("Recall, % (hits / total)", lambda r: f"{float(r['recall']):.1f} ({r['hits']}/{r['n_gold']})"),
        ("Average number of distinct retrieved images per question", lambda r: f"{float(r['avg_images']):.2f}"),
        ("Questions with no retrieved image (count as misses)", lambda r: f"{r['n_without_images']}/{r['n_gold']}"),
    ]
    for number, (title, show) in enumerate(tables, start=1):
        out += [f"## Table {number}. {title}", ""] + header
        out += [f"| {APPROACHES[a]} | {m} | " + " | ".join(show(r) for r in rows) + " |"
                for a, m, rows in visual_rows(visual)] + [""]
    out += ["Retrieved images: Text-to-SQL = the one image selected by `llm_first`; Query-Driven RAG = all image "
            "nodes in the initial graph; FiF-RAG = all images given to the answering model. The sets differ in "
            "size and pipeline stage, so read Recall together with Table 2.", "",
            "Images are matched by exact identity (image folder and file name); a duplicate picture stored under "
            "another name does not count.", "", unrecorded_note(visual)]
    return "\n".join(out) + "\n"


def visual_latex(visual: Dict[Key, dict]) -> str:
    n = len(VISUAL_QUESTION_TYPES)
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{ll" + "rr" * (len(DATASETS) * n) + "}", r"\toprule",
        " & & " + " & ".join(rf"\multicolumn{{{2 * n}}}{{c}}{{{DATASET_LABELS[d]}}}" for d in DATASETS) + r" \\",
        " & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{q}}}" for _ in DATASETS for q in VISUAL_QUESTION_TYPES.values()) + r" \\",
        "".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(DATASETS) * n)),
        "Approach & Model & " + " & ".join(["Recall", r"\#Img"] * (len(DATASETS) * n)) + r" \\", r"\midrule",
    ]
    previous = None
    for a, m, rows in visual_rows(visual):
        if previous not in (None, a):
            lines.append(r"\midrule")
        cells = [f"{float(r['recall']):.1f} & {float(r['avg_images']):.2f}" for r in rows]
        lines.append(f"{APPROACHES[a] if previous != a else ''} & {m} & " + " & ".join(cells) + r" \\")
        previous = a
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Visual evidence retrieval on 200 questions per dataset and question type. Recall (\%): questions "
        r"whose ground-truth image is among the retrieved images, without a fixed $K$. \#Img: average number of "
        r"distinct retrieved images per question. Retrieved images are the single selected image (Text-to-SQL), all "
        r"images in the initial graph (Query-Driven RAG), and all images given to the answering model (FiF-RAG).}",
        r"\label{tab:visual-recall}", r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    scores, efficiency, visual = load_scores(), load_efficiency(), load_visual()
    (OUTPUT_DIR / "results_tables.md").write_text(markdown(scores, efficiency), encoding="utf-8")
    (OUTPUT_DIR / "results_tables.tex").write_text(latex(scores, efficiency), encoding="utf-8")
    (OUTPUT_DIR / "visual_recall_tables.md").write_text(visual_markdown(visual), encoding="utf-8")
    (OUTPUT_DIR / "visual_recall_tables.tex").write_text(visual_latex(visual), encoding="utf-8")
    for name in ("results_tables.md", "visual_recall_tables.md"):
        print((OUTPUT_DIR / name).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
