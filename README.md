# MMKG-QA-Bench: A Benchmark for Question Answering over Multimodal Knowledge Graphs

![MMKG-QA-Bench](assets/MMKG-QA-Bench.png)

## 📦 Data files

The large data files are stored in this repository with [Git LFS](https://git-lfs.com), in the [`large_files`](large_files) folder:

| File | Contents | Used in |
|---|---|---|
| `Source Knowledge Graphs.zip` | The DB15K and FB15K-237 knowledge graphs, with the image manifests used to download the images | Step 1 |
| `QA inference resources.zip` (stored as `.part-aa`, `.part-ab`, `.part-ac`) | Prebuilt databases, graphs, indexes and embeddings for the OpenSearch-SQL, QDR and FiF baselines | Step 4 |
| `baselines results.zip` | Our baselines' answers to the benchmark questions | Step 5 |
| `Generated QA Pairs.zip` | The benchmark questions (a copy of the ones already in `qa_generation_outputs/`) | Step 3 |

### 1. Download the files

Install Git LFS once, then clone the repository:

```bash
git lfs install
git clone https://github.com/Antonis-Georgakopoulos/MMKG-QA-Bench.git
cd MMKG-QA-Bench
```

If you cloned the repository before installing Git LFS, the files in `large_files/` are only small text pointers. Download the real files with:

```bash
git lfs pull
```

### 2. Rebuild the big zip

`QA inference resources.zip` is larger than GitHub's 2 GB limit per file, so it is stored in three parts. Join them back into one zip:

```bash
cd large_files
cat "QA inference resources.zip.part-"* > "QA inference resources.zip"
unzip -tq "QA inference resources.zip"   # optional: checks that the rebuilt zip is complete
cd ..
```

### 3. Unzip and put the files in place

Run these commands from the repository root:

```bash
cd large_files
unzip -q "Source Knowledge Graphs.zip"  -x "__MACOSX/*" "*.DS_Store"
unzip -q "QA inference resources.zip" -x "__MACOSX/*" "*.DS_Store"
unzip -q "baselines results.zip"      -x "__MACOSX/*" "*.DS_Store"
cd ..

# Knowledge graphs (Step 1)
cp -Rn "large_files/Source Knowledge Graphs/." source_knowledge_graphs/

# Baseline resources (Step 4)
cp -Rn "large_files/QA inference resources/OpenSearch-SQL/." QA_baselines/OpenSearch-SQL/
cp -Rn "large_files/QA inference resources/QDR/."            QA_baselines/QDR/
cp -Rn "large_files/QA inference resources/FiF/."            QA_baselines/FiF/

# Baseline answers (Step 5)
mkdir -p results
cp -Rn "large_files/baselines results/." results/

# Remove the unzipped copies
rm -rf "large_files/Source Knowledge Graphs" "large_files/QA inference resources" "large_files/baselines results"
```

`cp -n` does not overwrite files that are already in the repository, such as the baseline scripts. The images are not in the zips: download them with `download_images.py` (see [Step 1](#-step-1-download-the-knowledge-graphs-and-images)).

The benchmark questions are already in `qa_generation_outputs/<graph>/generated_questions/gpt-6.1-sol/`, so `Generated QA Pairs.zip` is only needed to restore them (see [Step 3](#-step-3-question-answer-pair-generation)).

## 🚀 Running the benchmark

1. Get the data files as described in [Data files](#-data-files). This puts the knowledge graphs in place as shown in
   [Step 1](#-step-1-download-the-knowledge-graphs-and-images). The QA pairs are already in `qa_generation_outputs/` (see [Step 3](#-step-3-question-answer-pair-generation)).
2. Download the images with `download_images.py` (Step 1).
3. Run your system on the questions in `qa_generation_outputs/` and compare its answers against the `answer` field.

You can then run the QA baselines (Step 4) and the evaluation (Step 5). Steps 2 and 3 are only needed to generate new questions.

## 🧪 Evaluation

### 📥 Step 1: Download the knowledge graphs and images

The knowledge graphs are in `large_files/Source Knowledge Graphs.zip`. The commands in [Data files](#-data-files) copy them to the [`source_knowledge_graphs`](source_knowledge_graphs) folder, following this structure:

```
source_knowledge_graphs
├── download_images.py
├── DB15K
│   ├── images
│   ├── manifest.tsv
│   ├── DB15K_EntityTriples.txt
│   ├── DB15K_ImageIndex.txt
│   ├── DB15K_NumericalTriples.txt
│   └── DB15K_SameAsLink.txt
└── FB15K-237
    ├── images
    ├── manifest.tsv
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

### 🔍 Step 2: Subgraph sampling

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

### 📝 Step 3: Question-answer pair generation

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

The benchmark questions (200 per graph and question type) are included in this repository at the paths below. A copy is also in `large_files/Generated QA Pairs.zip` (see [Data files](#-data-files)). If you restore them from the zip, place them so the baselines and the evaluation can find them:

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

### 🤖 Step 4: QA baselines

Each baseline answers the questions in `qa_generation_outputs/<graph>/generated_questions/gpt-6.1-sol/`. The evaluation (Step 5) reads the answers from `results/<graph>/<question type>/<approach>/`.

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

#### OpenSearch-SQL baseline (DuckDB + Flock)

An adaptation of [OpenSearch-SQL](https://github.com/OpenSearch-AI/OpenSearch-SQL) (Xie et al., 2025)
to multimodal KG question answering. The knowledge graph is stored in DuckDB. The LLM writes SQL
that uses the [Flock](https://github.com/dais-polymtl/flock) extension (`llm_filter`, `llm_first`)
for the visual parts of a question. We keep OpenSearch-SQL's steps (schema, value/column
extraction, column retrieval, candidate generation, alignment) with one candidate per question,
no voting, and no LLM correction loop. The code is in [`QA_baselines/OpenSearch-SQL`](QA_baselines/OpenSearch-SQL),
and all commands below are run from that folder.

##### 1. Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

Create a `.env` file in `QA_baselines/OpenSearch-SQL` (or put the keys in the `.env` at the repository root):

```
OPENAI_API_KEY=...           # for gpt-* models, used by the pipeline and by Flock
MISTRAL_API_KEY=...          # for mistral-* models (Mistral's OpenAI-compatible API)
LANGFUSE_PUBLIC_KEY=...      # optional: per-question tracing
LANGFUSE_SECRET_KEY=...
LANGFUSE_BASE_URL=...
```

##### 2. Data

These files are in `large_files/QA inference resources.zip`. The commands in [Data files](#-data-files) place them like this:

```
QA_baselines/OpenSearch-SQL/data
├── duckdb_db15k
│   ├── db15k_raw.duckdb
│   ├── db_schema.json
│   ├── data_preprocess
│   │   └── tables.json
│   └── emb
│       ├── db15k_raw.pkl.gz
│       └── db15k_raw_value.pkl.gz
└── duckdb_fb15k
    ├── fb15k_raw.duckdb
    ├── db_schema.json
    ├── data_preprocess
    │   └── tables.json
    └── emb
        ├── fb15k_raw.pkl.gz
        └── fb15k_raw_value.pkl.gz
```

The images are read from `source_knowledge_graphs/<graph>/images/` (Step 1).

##### 3. Preprocessing (once per dataset)

Shorthand used below:

```bash
cd QA_baselines/OpenSearch-SQL
RUN="uv run --no-project -p 3.12 --with-requirements preprocessing/requirements.txt"
DS=db15k   # or fb15k
```

```bash
# a. An LLM description for every column -> preprocessing/output/$DS/column_descriptions.json
$RUN preprocessing/column_descriptions_generation.py --dataset $DS

# b. Database schema + LLM table descriptions -> data/duckdb_$DS/db_schema.json
$RUN preprocessing/database_schema_generation.py --dataset $DS

# c. BGE value embeddings + tables.json -> data/duckdb_$DS/emb/, data/duckdb_$DS/data_preprocess/
$RUN preprocessing/column_retrieval_preprocessing.py --dataset $DS
```

Scripts a and b call an LLM and default to `--model gpt-6.1-sol`.

##### 4. Few-shot examples

OpenSearch-SQL uses Query–CoT–SQL few-shot examples. We built them from 5 example questions per
question type and dataset (`questions/<ds>/example_{point,filtering}_questions.jsonl`). These
questions are not part of the evaluation set.

**4a. Manually-written Flock SQL.** For each example question we manually constructed a working Flock query
(`examples/<ds>/flock_sql_single/<question_id>.sql`). Each query follows the same pattern:
plain SQL first narrows the candidate entities and images, then `llm_filter` keeps the images
that match the visual description, and `llm_first` picks the best one. The final SELECT
returns only the answer value. Each query was checked against the golden answer:

```bash
uv run --no-project -p 3.12 --with duckdb --with python-dotenv \
    examples/db15k/flock_sql_single/run_query.py examples/db15k/flock_sql_single/point_questions_00240.sql
```

**4b. Few-shot files.** OpenSearch-SQL's own `fewshot_parse` prompt turns each question + SQL
into a reasoning trace plus columns and values:

```bash
# point questions
$RUN preprocessing/fewshot_generation.py --dataset $DS \
    --questions questions/$DS/example_point_questions.jsonl \
    --sql-dir examples/$DS/flock_sql_single \
    --out preprocessing/output/$DS/fewshot_examples_single.json

# filtering questions
$RUN preprocessing/fewshot_generation.py --dataset $DS \
    --questions questions/$DS/example_filtering_questions.jsonl \
    --sql-dir examples/$DS/flock_sql_single \
    --out preprocessing/output/$DS/fewshot_examples_filtering_single.json
```

##### 5. Inference

Inference runs on the benchmark questions in `qa_generation_outputs/<graph>/generated_questions/gpt-6.1-sol/`
at the repository root (`DB15K` for `db15k`, `FB15K-237` for `fb15k`). The script below reads them from
there by default; the path is set in `preprocessing/dataset_paths.py` (`test_questions`) and in `preprocessing/run_all.sh`.

The whole question set (skips questions that already have a result and retries failures up to 3 times):

```bash
preprocessing/run_all.sh <db15k|fb15k> <point|filtering> [model] [flock_model]
# e.g.
preprocessing/run_all.sh fb15k point gpt-6-luna gpt-6-luna \
    >> preprocessing/output/fb15k/run_all_point_gpt_6_luna_single.log 2>&1
```

`model` drives the pipeline's LLM steps (default `gpt-6-luna`); `flock_model` is the vision model behind Flock's
image calls inside the generated SQL (default `gpt-6-luna`). The provider follows from the model name (`src/llm/providers.py`):
`gpt-*` models go to OpenAI, `mistral-*` models to Mistral (`mistral-small-3.2` is sent as `mistral-small-2506`).

Results: `results/<graph>/<kind>_questions/text-to-SQL_duckdb/<kind>_questions_results_<model>_single.jsonl`
at the repository root (graph folder `DB15K` or `FB15K_237`), where the evaluation scripts read them. One row per
question, with the SQL, the answer and any error. Per-question logs are in `preprocessing/output/<ds>/run_logs/` (in a subfolder per model for models other than `gpt-6-luna`).
SQL time limits are 900 s for DB15K and 3600 s for FB15K, set in `preprocessing/dataset_paths.py`.

#### Query-Driven RAG (QDR)

The code is in [`QA_baselines/QDR`](QA_baselines/QDR).

##### Data

These files are in `large_files/QA inference resources.zip`. The commands in [Data files](#-data-files) place them like this:

```
QA_baselines/QDR
├── images_db15k.jsonl
├── images_fb15k.jsonl
├── db15k_inference
│   ├── db15k_graph.graphml
│   └── chroma_db
│       ├── chroma.sqlite3
│       └── ...
└── fb15k_inference
    ├── fb15k_graph.graphml
    └── chroma_db
        ├── chroma.sqlite3
        └── ...
```

The `images_db15k.jsonl` and `images_fb15k.jsonl` files go directly inside the `QA_baselines/QDR` folder.
The vision model also opens the image files, so copy the image folders from Step 1 to `QA_baselines/QDR/DB15K/images/` and `QA_baselines/QDR/FB15K-237/images/`.

##### Setup

```bash
pip install networkx chromadb==1.5.9 openai requests torch transformers pillow tqdm python-dotenv langfuse
ollama pull bge-m3   # Ollama must be running on localhost:11434
```

Create `QA_baselines/QDR/.env`:

```
OPENAI_API_KEY=...    # for gpt-6-luna
MISTRAL_API_KEY=...   # for mistral-small-3.2
LANGFUSE_SECRET_KEY=...
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_BASE_URL=...
```

##### Inference

Use `db15k_inference/` for DB15K and `fb15k_inference/` for FB15K-237. For example, for FB15K-237:

```bash
cd QA_baselines/QDR
Q=../../qa_generation_outputs/FB15K-237/generated_questions/gpt-6.1-sol

# gpt-6-luna (default model)
python fb15k_inference/run_eval.py --questions $Q/point_questions.jsonl     --out-dir fb15k_inference/outputs_captions
python fb15k_inference/run_eval.py --questions $Q/filtering_questions.jsonl --out-dir fb15k_inference/outputs_captions

# mistral-small-3.2
python fb15k_inference/run_eval.py --questions $Q/point_questions.jsonl     --out-dir fb15k_inference/outputs_captions_mistral --model mistral-small-3.2
python fb15k_inference/run_eval.py --questions $Q/filtering_questions.jsonl --out-dir fb15k_inference/outputs_captions_mistral --model mistral-small-3.2
```

Without `--questions`, the scripts use the point questions of their graph.
Each run writes `<questions name>_answers.jsonl` (one line per question) and `<questions name>_logs/` to `--out-dir`.
Re-running a command skips questions that are already answered. For a quick test, add `--limit 2`.

Copy each `<questions name>_answers.jsonl` to `results/<DB15K|FB15K_237>/<questions name>/query_driven_rag/results_{gpt_6|mistral}.jsonl`.


#### FiF RAG

FiF ("Failure is Feedback") is an LLM-driven retriever. It decomposes a question into subtasks, then searches step by step,
escalating from cheap vector search to LLM reasoning when a step fails. On a knowledge graph:

- an entity plays the role of a document;
- its profile, relation tables and images are components;
- its literal facts, triples and object crops are sub-components.

The code is in [`QA_baselines/FiF`](QA_baselines/FiF), and all commands below are run from that folder.

##### Data

These files are in `large_files/QA inference resources.zip`. The commands in [Data files](#-data-files) place them like this:

```
QA_baselines/FiF/data
├── DB15K_fif
├── FB15K-237_fif
└── fif_mount
```

The graphs and images are read from `source_knowledge_graphs/` (Step 1).

The object crops (`data/<GRAPH>_fif/crops/`) are **not** part of `QA inference resources.zip`. You rebuild them from the
saved detections in step 1 below, before starting the indexer server.

##### 0. Setup

```bash
pip install -r requirements.txt
export PYTHONPATH=. OMDR_MOUNT=$PWD/data/fif_mount OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE
```

Create `QA_baselines/FiF/.env` (or put the keys in the `.env` at the repository root):

```
OPENAI_API_KEY=...        # for gpt-6-luna
MISTRAL_API_KEY=...       # for mistral-small-3.2
LANGFUSE_PUBLIC_KEY=...   # optional: tracing
LANGFUSE_SECRET_KEY=...
LANGFUSE_BASE_URL=...
```

FiF writes its derived files to `data/<GRAPH>_fif/` (set by `fif_dir` in `config/dataset/<DS>/_base.yaml`).
The graph cache and run outputs go to `data/fif_mount/`.

##### 1. Rebuild the object crops (required, once per graph)

FiF uses an object crop of each detected region of every entity image. `QA inference resources.zip` contains the detections
(`data/<GRAPH>_fif/detections/detections.jsonl`) and the crop summaries, but not the crop images themselves
(about 88,000 for DB15K and 309,000 for FB15K-237). Rebuild them with:

```bash
python scripts/kg/make_crops.py --dataset db15k
python scripts/kg/make_crops.py --dataset fb15k237
```

- No model calls and no API key: it cuts each detected box out of the source image and saves it as
  `data/<GRAPH>_fif/crops/<image folder>/<image stem>/<n>_<class>.png` (DB15K takes about 1.5 minutes).
- It reads the images from `source_knowledge_graphs/<graph>/images/` (Step 1), so download those first. The boxes are
  pixel coordinates in the original images, so the crops are only correct for the same image files.
- It skips crops that already exist, so it can be re-run. The last line reports how many crops were written and how
  many failed (an image that could not be opened).
- Run it before the first start of the indexer server: building the graph stops with
  `crop missing, run scripts/kg/make_crops.py` if any crop is absent.

##### 2. Offline: rebuild all artifacts from scratch (optional, once per graph, `DS=db15k` or `fb15k237`)

Apart from the crops (step 1 above), these files are included in `QA inference resources.zip`, so this step can be skipped.
It is only needed to rebuild everything from the source graphs, and steps 3, 5 and 6 call an LLM API.

| # | Command | What it does / output |
|---|---|---|
| 1 | `python scripts/kg/inspect_kg.py --dataset $DS` | Builds the graph from the triples, prints stats, checks invariants |
| 2 | `python scripts/kg/embed_kg.py --dataset $DS --stage serialize` | Writes the embedder inputs to `serializations/*.json`, including `image.json`, the image list used by steps 3–5 |
| 3 | `python scripts/kg/detect_objects.py --dataset $DS --workers 16 --max-cost 15` | Object detection with gpt-6-luna, using the LILaC step-5 prompt → `detections/detections.jsonl` |
| 4 | `python scripts/kg/make_crops.py --dataset $DS` | Crops each detected box → `crops/<folder>/<image>/<n>_<class>.png` |
| 5 | `python scripts/kg/summarize_images.py --dataset $DS --target images --max-cost 5` | One summary per whole image → `summaries/images.jsonl` |
| 6 | `python scripts/kg/summarize_images.py --dataset $DS --target crops --max-cost 35` | One summary per crop → `summaries/crops.jsonl`. Re-run with `--workers 8 --max-cost 2` to retry failures |
| 7 | `python scripts/kg/embed_kg.py --dataset $DS --stage serialize --shards image subimage --overwrite` | Re-serialises the image shards now that summaries and crops exist |
| 8 | `python scripts/kg/embed_kg.py --dataset $DS --stage embed` | jina-clip-v2 embeddings (1024-d) for 7 shards: `document_title`, `text`, `table`, `image`, `sentence`, `table_segment`, `subimage` |
| 9 | `python scripts/kg/embed_kg.py --dataset $DS --stage verify` | Checks row counts, ids, dimensions and coverage |
| 10 | `mkdir -p $OMDR_MOUNT/algorithm_artifacts/fif/$DS/embeddings && ln -s $PWD/data/<GRAPH>_fif/embeddings/jinaclipv2 $_/jinaclipv2` | Puts the embeddings where the indexer server looks for them |

All these scripts can be resumed: they append to their outputs and skip what is done. `--max-cost` caps spending in USD.

For FB15K-237, the crop summaries covered 301,464 crops and cost $47.22 (about 8.5 h). Verified shard sizes:

| Shard | Rows |
|---|---|
| document_title | 14,505 |
| text | 14,505 |
| table | 102,156 |
| image | 41,048 |
| sentence | 29,229 |
| table_segment | 310,079 |
| subimage | 309,223 |

##### 3. Start the indexer server (one per graph; CPU works)

```bash
python src/algorithm/fif/data_structure/indexer/server.py \
    --target_dataset $DS --embedding_model jinaclipv2 --index_gpu_num -1
curl -sf http://127.0.0.1:9010/health    # 9010 = db15k, 9011 = fb15k237
```

- First start: the server builds the graph from the source triples plus `fif_dir`, and caches it as `$OMDR_MOUNT/algorithm_artifacts/fif/$DS/cache/kg_graph.pickle`.
- Later starts: it loads that cache. Delete the pickle if you change any artifacts.
- It then loads the 7 shards into FAISS indexes.

##### 4. Inference: retrieval, answer and scoring for each question

```bash
python -u scripts/kg/run_fif_kg.py --dataset $DS --questions-file point_questions.jsonl     --run-name ${DS}_fif_v1 --max-cost 10
python -u scripts/kg/run_fif_kg.py --dataset $DS --questions-file filtering_questions.jsonl --run-name ${DS}_fif_v1 --max-cost 10
# Mistral Small 3.2: add --llm mistral_small_3_2 and use run name ${DS}_fif_mistral_small_3_2
```

For each question, the script runs these steps:

- **FiF retriever:** at most 8 iterations, `reasoning_effort=low`, 2048-character limit per component.
- **Answer generator:** takes the top 10 components and must answer with `f_answers([...])`.
- **Scoring:** strict/lenient accuracy, whether the gold image was retrieved, and cost.

Other options: `--workers` defaults to 3; re-running continues where it stopped; `--limit N` or `--qids` runs a quick test.

Outputs under `$OMDR_MOUNT/algorithm_results/fif/$DS/`:

- `eval/<set>/<run>/{results.jsonl, summary.json, config.json}`
- `retrieval/<set>_<run>_retrieval/{config.yaml, <run>.jsonl, details/<n>.json}`, a full trace for each question

##### 5. Into the benchmark

Copy each run's `results.jsonl` to `results/<DB15K|FB15K_237>/<set>/fif_rag/results_{gpt_6|mistral}.jsonl`.

### 📊 Step 5: Evaluation scores

To score our baselines' answers without re-running Step 4, first copy them from `baselines results.zip` to `results/` (see [Data files](#-data-files)). To get the main results, run these scripts from the repository root, in this order:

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
