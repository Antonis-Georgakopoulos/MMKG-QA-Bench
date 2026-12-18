# MMKG-QA-Bench: A Benchmark for Question Answering over Multimodal Knowledge Graphs

![MMKG-QA-Bench](assets/MMKG-QA-Bench.png)

## Evaluation

### Step 1: Download the knowledge graphs and images

To reproduce the experiments, first download the knowledge graphs from Zenodo and place them in the [`source_knowledge_graphs`](source_knowledge_graphs) folder, following this structure:

```
source_knowledge_graphs
├── download_images.py
├── DB15K
│   ├── images
│   ├── DB15K_EntityTriples.txt
│   ├── DB15K_ImageIndex.txt
│   ├── DB15K_NumericalTriples.txt
│   └── DB15K_SameAsLink.txt
└── FB15K-237
    ├── images
    ├── FB15K_EntityNames.txt
    ├── FB15K_EntityTriples.txt
    ├── FB15K_ImageIndex.txt
    └── FB15K_NumericalTriples.txt
```

Then download the images by running [`download_images.py`](source_knowledge_graphs/download_images.py). It fetches the images listed in each graph's manifest file and saves them in that graph's `images` folder:

```bash
cd source_knowledge_graphs
python3 download_images.py DB15K
python3 download_images.py FB15K-237
```

### Step 2: Subgraph sampling

Each question is generated from a small subgraph of the knowledge graph: an entity with an image, plus the facts around it. This step selects those subgraphs. It needs no LLM, API key or extra packages, and it is deterministic (random seed 42), so re-running it produces the same files. Only entities whose images exist on disk are used, so complete Step 1 first.

The sampling scripts are in [`qa_generation_pipeline/sampling`](qa_generation_pipeline/sampling):

| Script | What it does |
|---|---|
| `subgraph_sampling.py` | Shared base for the other scripts (graph loading and output format). Not run directly. |
| `db15k_point_subgraph_sampling.py` | Samples DB15K subgraphs for **point questions**: starts from a random entity with an image and explores a few random hops, keeping the subgraph if it is large enough for a multi-hop question. |
| `db15k_filtering_subgraph_sampling.py` | Samples DB15K subgraphs for **filtering questions**: collects all entities linked to an entity with an image through one relation, and keeps the group if the candidates share an attribute (e.g. a birth date) that can split them by a condition. |
| `fb15k237_subgraph_sampling.py` | Runs both algorithms on FB15K-237 (selected with `--modes`), adding FB15K-237-specific loading: entity names, Freebase dates converted to years, and at most 20 candidates per filtering group. |

Run them from the repository root:

```bash
# DB15K
python3 qa_generation_pipeline/sampling/db15k_point_subgraph_sampling.py --target-count 10000
python3 qa_generation_pipeline/sampling/db15k_filtering_subgraph_sampling.py --target-count 1725

# FB15K-237
python3 qa_generation_pipeline/sampling/fb15k237_subgraph_sampling.py --modes point_questions --target-count 10000
python3 qa_generation_pipeline/sampling/fb15k237_subgraph_sampling.py --modes filtering_questions --target-count 1725
```

The output is written to `qa_generation_outputs/<graph>/subgraphs/`. We also provide the subgraphs we used to generate our questions in [`qa_generation_outputs/DB15K/subgraphs`](qa_generation_outputs/DB15K/subgraphs) and [`qa_generation_outputs/FB15K-237/subgraphs`](qa_generation_outputs/FB15K-237/subgraphs).

### Step 3: Question-answer pair generation

This step turns each sampled subgraph into one question-answer pair. The subgraph's facts and image are sent to an LLM, which writes the question, and the code then checks the result against the graph. Unlike sampling, this step calls an API, so it costs money and its output is not deterministic.

Before running it, install the dependencies and add your API key to a `.env` file in the repository root (`OPENAI_API_KEY` for OpenAI models, `ANTHROPIC_API_KEY` for Claude models):

```bash
pip install python-dotenv openai anthropic requests pillow
echo "OPENAI_API_KEY=<your key>" > .env
```

Then run the generation scripts from the repository root:

```bash
# DB15K
python3 qa_generation_pipeline/generation/qa_generation_point_questions.py --model gpt-6.1-sol
python3 qa_generation_pipeline/generation/qa_generation_filtering_questions.py --model gpt-6.1-sol

# FB15K-237
python3 qa_generation_pipeline/generation/qa_generation_point_questions.py --dataset fb15k237 --model gpt-6.1-sol
python3 qa_generation_pipeline/generation/qa_generation_filtering_questions.py --dataset fb15k237 --model gpt-6.1-sol
```

The provider is chosen from the model name: `gpt-*` models use OpenAI and `claude-*` models use Anthropic (e.g. `--model claude-opus-5-5`).

Useful options:

- `--limit N` processes only the next N subgraphs (e.g. `--limit 3` for a quick test).
- `--start N` begins at subgraph number N.
- `--subgraph-ids ID ...` processes only specific subgraphs.


The results are written to `qa_generation_outputs/<graph>/generated_questions/<model>/`:

| File | Contents |
|---|---|
| `point_questions.jsonl` / `filtering_questions.jsonl` | The generated QA pairs. |
| `*.invalid.jsonl` | Subgraphs the LLM rejected as unsuitable, with its reason. |
| `*.errors.jsonl` | Requests that failed (API or parsing errors). |

The benchmark questions (200 per graph and question type) are included in this repository and on Zenodo. If you download them from Zenodo, place them so the baselines and the evaluation can find them:

```
qa_generation_outputs
├── DB15K/generated_questions/gpt-6.1-sol/
│   ├── point_questions.jsonl
│   └── filtering_questions.jsonl
└── FB15K-237/generated_questions/gpt-6.1-sol/
    ├── point_questions.jsonl
    └── filtering_questions.jsonl
```

Note that running Step 3 with `--model gpt-6.1-sol` adds new pairs to these same files, so use a different `--output-dir` if you want to keep them unchanged.

### Step 4: QA baselines

Each baseline answers the questions in `qa_generation_outputs/<graph>/generated_questions/gpt-6.1-sol/` and writes its answers to `results/<graph>/<question type>/<approach>/`.

#### Agentic system

An LLM agent answers each question in a fresh session, exploring the graph files and images with its own tools. The scripts are in [`QA_baselines/agentic`](QA_baselines/agentic):

| Script | Agent and model |
|---|---|
| `run_questions_codex.py` | Codex CLI with `gpt-6-luna` |
| `run_questions_vibe.py` | Mistral Vibe (version 3.2.1) with Mistral Small 3.2 |
| `run_questions.py` | Shared code: prompt, options, result files and resuming |

Both runners isolate each question in the same way:

- **Question only:** the agent receives just the question text, in the same prompt for both agents. The answers and all other fields of the question files are never passed on.
- **Fresh session per question:** nothing carries over between questions, and no memory, plugins or user settings are loaded.
- **Graph files only:** the agent works on a read-only copy of the graph in a temporary folder. It cannot read the rest of the repository (scripts, question files with gold answers, other results, `.env`) or the rest of the machine.
- **No internet:** network access is blocked, and network and install commands (`curl`, `wget`, `git`, `pip`, ...) are disabled.
- **Limits:** at most 1200 seconds and 40 turns per question.


Requirements:

- macOS (the Vibe runner uses `sandbox-exec`) and Python 3, with no extra packages.
- **Codex:** the [Codex CLI](https://github.com/openai/codex), logged in once (`codex login`).
- **Vibe:** [uv](https://docs.astral.sh/uv/), which installs Vibe automatically, and `MISTRAL_API_KEY` in your environment or in `.env`.

Run from the repository root:

```bash
# Codex with gpt-6-luna
python3 QA_baselines/agentic/run_questions_codex.py DB15K point_questions
python3 QA_baselines/agentic/run_questions_codex.py DB15K filtering_questions
python3 QA_baselines/agentic/run_questions_codex.py FB15K-237 point_questions
python3 QA_baselines/agentic/run_questions_codex.py FB15K-237 filtering_questions

# Vibe with Mistral Small 3.2
python3 QA_baselines/agentic/run_questions_vibe.py DB15K point_questions
python3 QA_baselines/agentic/run_questions_vibe.py DB15K filtering_questions
python3 QA_baselines/agentic/run_questions_vibe.py FB15K-237 point_questions
python3 QA_baselines/agentic/run_questions_vibe.py FB15K-237 filtering_questions
```

Results go to `results/<graph>/<question type>/agentic_system/<model>/`, with one folder per question. Re-running a command skips questions that already succeeded. Keep the default time limit (1200 s) and turn limit (40) to match our runs. For a quick test, add `--limit 2 --out <scratch folder>`.

### Step 5: Evaluation scores

To get the main results, run these scripts from the repository root, in this order:

```bash
python3 evaluation/point_questions_em.py
python3 evaluation/filtering_questions_set_em.py
python3 evaluation/visual_recall.py
python3 evaluation/efficiency.py
python3 evaluation/make_tables.py
```

What the scripts compute:

- **Point questions:** exact match (EM) between the predicted and gold answer.
- **Filtering questions:** set exact match (Set EM): the predicted set of entities must equal the gold set.
- **Visual evidence retrieval:** Recall, the share of questions where the ground-truth image is among the images the system retrieved.
- **Efficiency:** median inference time per question and failure rate.

Unanswered questions count as wrong. Each score is a percentage over the 200 questions per graph and question type.

Before comparing, gold and predicted answers go through the same normalisation:

- **Dates** are converted to one format (`YYYY-MM-DD`), e.g. `January 15, 1970` and `1970-01-15` match.
- **Numbers** are compared by value, e.g. `1970.0` and `1970` match, but no rounding is applied. For FB15K-237, Freebase dates stored as fractional years (e.g. `1948.75`) are turned into the year.
- **Text** is lowercased, hyphens and underscores become spaces, and extra whitespace is removed. There is no fuzzy or partial matching.

For filtering questions, a system may return several entities in one string (e.g. `"A, B and C"`). These are split into separate answers using the graph's entity names, so names that contain a comma or "and" (e.g. `Santa Monica, California`) stay whole.

The last script collects all scores into [`evaluation/output/results_tables.md`](evaluation/output/results_tables.md) and [`evaluation/output/visual_recall_tables.md`](evaluation/output/visual_recall_tables.md).
