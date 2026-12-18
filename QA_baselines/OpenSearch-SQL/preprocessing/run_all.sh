#!/usr/bin/env bash
# Run the pipeline on every question of one questions file, one question at a time.
# Questions that already have a result without an error are skipped, so the script
# can be stopped and started again; a crashed run is retried up to 3 times.
#
# Usage (from the repo root):
#   preprocessing/run_all.sh <dataset> <point|filtering> [model] [flock_model]
#   (flock_model = model for Flock's image calls inside the SQL, default gpt-6-luna)
#   e.g. preprocessing/run_all.sh fb15k point gpt-6-luna \
#          >> preprocessing/output/fb15k/run_all_point_gpt_6_luna_single.log 2>&1
set -u
ds=$1; kind=$2; model=${3:-gpt-6-luna}; flock_model=${4:-gpt-6-luna}
cd "$(dirname "$0")/.."

case $ds in
    db15k) graph=DB15K; results_graph=DB15K ;;
    fb15k) graph=FB15K-237; results_graph=FB15K_237 ;;
    *) echo "unknown dataset $ds" >&2; exit 1 ;;
esac
questions=../../qa_generation_outputs/$graph/generated_questions/gpt-6.1-sol/${kind}_questions.jsonl  # benchmark questions
fewshot=preprocessing/output/$ds/fewshot_examples_single.json
[ "$kind" = filtering ] && fewshot=preprocessing/output/$ds/fewshot_examples_filtering_single.json
tag=$(echo "$model" | tr '-' '_' | tr '.' '-')_single   # same naming as run_pipeline_steps.py
out=../../results/$results_graph/${kind}_questions/text-to-SQL_duckdb/${kind}_questions_results_${tag}.jsonl  # read by evaluation/
n=$(grep -c . "$questions")

for ((i = 0; i < n; i++)); do
    done_already=$(python3 - "$questions" "$out" "$i" <<'EOF'
import json, sys
from pathlib import Path
qid = json.loads(Path(sys.argv[1]).read_text().splitlines()[int(sys.argv[3])])["subgraph_id"]
out = Path(sys.argv[2])
rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()] if out.exists() else []
print(int(any(r["question_id"] == qid and not r["error"] for r in rows)))
EOF
)
    [ "$done_already" = 1 ] && continue
    for try in 1 2 3; do
        echo "=== index $i try $try $(date +%T)"
        uv run --no-project -p 3.12 --with-requirements preprocessing/requirements.txt \
            preprocessing/run_pipeline_steps.py --dataset "$ds" --questions "$questions" \
            --index "$i" --model "$model" --flock-model "$flock_model" --fewshot "$fewshot" --out "$out" && break
    done
done
echo "=== finished $(date +%T)"
