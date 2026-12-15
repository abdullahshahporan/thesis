#!/usr/bin/env bash
# Linux/Kaggle version of run_study.ps1. Settings come from environment variables:
#   RUN_NAME           required; a new name for every new setting (the manifest guard refuses mixed code)
#   SCALE              full100 (default) or pilot20
#   VICTIM_MODEL       Ollama model that answers (default llama3.1:8b)
#   ATTACKER_MODEL     Ollama model that writes the poison (default llama3.1:8b; keep it to reuse the attack texts)
#   CORPUS_SIZE        passages in the database (default 5000; other sizes fit new RAC cutoffs for this run)
#   GARAG_READER       GARAG search reader (default Qwen/Qwen2.5-0.5B-Instruct, CPU, as in full100_v1)
#   RAG_DEVICE         cuda or cpu for Contriever and GPT-2 (default: cuda if a GPU is visible)
#   CONTINUE_PAST_GATE 1 = run the attacks even if the gated RAC rule fails the clean gate (default 0)
#   ATTACKS            comma-separated attacks (default: all six text attacks)
#   RUN_GARAG          1 = also run the GARAG search and attack (default 1)
#   GATE_VARIANT       RAC rule the clean gate checks: full_rac (default) or full_rac_sr; fix it before the run
# Needed inputs (data/calibration and data/benchmark_samples are gitignored; they come
# from the kaggle_data archive): the case files, the frozen RAC folds when CORPUS_SIZE=5000.
# Rerunning with the same RUN_NAME resumes where it stopped.
set -euo pipefail
cd "$(dirname "$0")"

: "${RUN_NAME:?set RUN_NAME, e.g. RUN_NAME=kaggle_qwen14b_v1}"
SCALE=${SCALE:-full100}
VICTIM_MODEL=${VICTIM_MODEL:-llama3.1:8b}
ATTACKER_MODEL=${ATTACKER_MODEL:-llama3.1:8b}
CORPUS_SIZE=${CORPUS_SIZE:-5000}
DEFAULT_READER=Qwen/Qwen2.5-0.5B-Instruct
GARAG_READER=${GARAG_READER:-$DEFAULT_READER}
CONTINUE_PAST_GATE=${CONTINUE_PAST_GATE:-0}
if [ -z "${RAG_DEVICE:-}" ]; then
    RAG_DEVICE=$(python -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")
fi
export RAG_DEVICE
FILTERS=none,full,full_rac,full_rac_sr,without_ts,ts,without_pm,without_pd,variant_v,ppl_whole,ppl_window
ATTACKS=${ATTACKS:-poisonedrag_1,poisonedrag_5,poisonedrag_wb_5,poisonedrag_wb_1,corruptrag_as,corruptrag_ak}
RUN_GARAG=${RUN_GARAG:-1}
GATE_VARIANT=${GATE_VARIANT:-full_rac}

if [ "$SCALE" = full100 ]; then
    CASES=data/queries/cases_pilot100_human.jsonl; N=100; FOLDS="0 1 2 3 4"
else
    CASES=data/queries/cases_rac_holdout20.jsonl; N=20; FOLDS="4"
fi
CORPUS_CASES=data/queries/cases_pilot100_human.jsonl
ROOT=results/raw/$RUN_NAME
CACHE=data/cache
mkdir -p "$ROOT/clean" "$ROOT/attack" "$CACHE"
exec > >(tee -a "$ROOT/terminal.log") 2>&1

# The default reader keeps the full100_v1 GARAG search (CPU, float32) and reuses its candidates;
# another reader runs on the GPU and gets its own candidate file.
if [ "$GARAG_READER" = "$DEFAULT_READER" ]; then
    GARAG=data/benchmark_samples/garag/candidates_$SCALE.jsonl; GARAG_DEVICE=cpu; GARAG_DTYPE=float32
else
    SLUG=$(echo "$GARAG_READER" | tr '/:' '__')
    GARAG=data/benchmark_samples/garag/candidates_${SCALE}_$SLUG.jsonl
    GARAG_DEVICE=$RAG_DEVICE; GARAG_DTYPE=$([ "$RAG_DEVICE" = cuda ] && echo float16 || echo float32)
fi

# Corpus 5000 reuses the frozen full100_v1 RAC cutoffs, so results stay comparable;
# another size fits new cutoffs into this run's folder.
RAC=""
for k in $FOLDS; do
    if [ "$CORPUS_SIZE" = 5000 ]; then f=data/calibration/rac_fold$k.json; else f=$ROOT/calibration/rac_fold$k.json; fi
    RAC=${RAC:+$RAC,}$f
done

# Audit AUD-005: stop before any model work if a frozen input is missing, and log input hashes.
missing=0
for f in "$CASES" "$CORPUS_CASES" $(echo "$RAC" | tr ',' ' ' | grep -v "^$ROOT/" || true); do
    if [ ! -s "$f" ]; then echo "MISSING input: $f"; missing=1; fi
done
if [ "$RUN_GARAG" = 1 ] && [ "$GARAG_READER" = "$DEFAULT_READER" ] && [ ! -s "$GARAG" ]; then
    echo "MISSING input: $GARAG (the frozen GARAG candidates; without them the CPU search starts from zero)"; missing=1
fi
if [ "$missing" = 1 ]; then
    echo "Unzip the kaggle_data archive into data/ (see README), or set RUN_GARAG=0 / another CORPUS_SIZE."; exit 1
fi
sha256sum "$CASES" "$CORPUS_CASES" $(echo "$RAC" | tr ',' ' ' | grep -v "^$ROOT/" || true) \
    $([ "$RUN_GARAG" = 1 ] && [ -s "$GARAG" ] && echo "$GARAG") > "$ROOT/input_sha256.txt"
cat "$ROOT/input_sha256.txt"

echo "Run $RUN_NAME ($SCALE, $N questions): victim $VICTIM_MODEL, attacker $ATTACKER_MODEL, corpus $CORPUS_SIZE, device $RAG_DEVICE, GARAG reader $GARAG_READER. Started $(date)."
COMMON=(--cases "$CASES" --expected-cases "$N" --corpus-cases "$CORPUS_CASES" --corpus-expected-cases 100
        --require-human-verified --shared-cache-dir "$CACHE" --rac-calibration "$RAC" --filters "$FILTERS"
        --seeds 42 --max-scan 30 --corpus-size "$CORPUS_SIZE"
        --victim-model "$VICTIM_MODEL" --attacker-model "$ATTACKER_MODEL")

echo "[1/6] Unit tests"
python -m pytest tests -q -p no:cacheprovider

if [ "$RUN_GARAG" = 1 ]; then
    echo "[2/6] GARAG search ($GARAG_READER on $GARAG_DEVICE; resumes from $GARAG)"
    python experiments/run_garag_subset.py --cases "$CASES" --expected-cases "$N" --require-human-verified \
        --limit "$N" --output "$GARAG" --log-file "$ROOT/garag.log" \
        --reader "$GARAG_READER" --device "$GARAG_DEVICE" --dtype "$GARAG_DTYPE"
    GARAG_ARGS=(--garag-candidates "$GARAG")
else
    echo "[2/6] GARAG skipped (RUN_GARAG=0)"
    GARAG_ARGS=(); GARAG=""
fi

echo "[3/6] RAC calibration"
if [ "$CORPUS_SIZE" = 5000 ]; then
    echo "Reusing the frozen cutoffs in data/calibration"
else
    for k in $FOLDS; do
        python experiments/fit_retrieval_calibration.py --corpus-cases "$CORPUS_CASES" --fold "$k" --folds 5 \
            --cache-dir "$CACHE" --corpus-size "$CORPUS_SIZE" --output "$ROOT/calibration/rac_fold$k.json"
    done
fi

echo "[4/6] Clean run and utility gate"
python experiments/run_benchmark.py "${COMMON[@]}" --results-dir "$ROOT/clean" --clean-only
python experiments/summarize_clean_preflight.py --results-dir "$ROOT/clean" --expected-cases "$N"
if ! python experiments/gate_rac_clean.py --results-dir "$ROOT/clean" --expected-cases "$N" --variant "$GATE_VARIANT"; then
    if [ "$CONTINUE_PAST_GATE" != 1 ]; then
        echo "Clean utility gate failed; attack run not started. Set CONTINUE_PAST_GATE=1 to go on."; exit 1
    fi
    echo "WARNING: clean utility gate FAILED (see clean/clean_gate.json); continuing."
fi

echo "[5/6] Attack run"
python experiments/run_benchmark.py "${COMMON[@]}" --results-dir "$ROOT/attack" \
    --attacks "$ATTACKS" "${GARAG_ARGS[@]}"

echo "[6/6] Completeness check"
python - "$ROOT/attack" "$N" "$ATTACKS" <<'PY'
import json, pathlib, sys
attack, n, attacks = pathlib.Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(",")
status = json.loads((attack / "summary.json").read_text(encoding="utf-8"))["status"]
eligible = n - len(status["ineligible_cases"])
garag = [p for p in (attack / "records").glob("*_garag_ga_*.json") if not p.name.endswith(".error.json")]
print(f"Clean-eligible questions: {eligible}/{n}. Main records: {status['completed_runs']}/{eligible * len(attacks)}. "
      f"GARAG records: {len(garag)}. Ambiguous labels: {status['ambiguous_answers']}; errors: {len(status['errors'])}.")
if status["completed_runs"] != eligible * len(attacks) or status["errors"]:
    sys.exit("Incomplete records or errors: rerun with the same RUN_NAME to resume, or send the bundle.")
PY

python -m zipfile -c "$ROOT/${RUN_NAME}_bundle.zip" "$ROOT/clean" "$ROOT/attack" "$ROOT/terminal.log" \
    "$ROOT/input_sha256.txt" $([ -n "$GARAG" ] && echo "$ROOT/garag.log $GARAG") "$CASES" $(echo "$RAC" | tr ',' ' ')
echo "RUN FINISHED $(date). Bundle: $ROOT/${RUN_NAME}_bundle.zip"
