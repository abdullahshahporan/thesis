#!/usr/bin/env bash
# Runs every lab job in order; the watchdog (lab/watchdog.ps1) starts it and restarts it.
# Each job resumes where it stopped, so starting this again after a crash or a power cut
# is always safe. State: lab/state/<job>.done, lab/state/<job>.fails. Logs: lab/logs/.
# A job that fails 3 times in a row is skipped; delete lab/state/<job>.fails to retry it.
set -uo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
STATE=$REPO/lab/state LOGS=$REPO/lab/logs
mkdir -p "$STATE" "$LOGS"

# One queue at a time. The watchdog checks this Windows process id.
cat /proc/$$/winpid > "$STATE/queue.winpid" 2>/dev/null || echo $$ > "$STATE/queue.winpid"

source .venv/Scripts/activate
# HF_HOME as a Windows path: setup_lab.ps1 downloaded the models there.
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 HF_HOME="$(cygpath -w "$REPO/data/hf_home")" RAG_DEVICE=cuda RAG_EMBED_DTYPE=float16

VICTIM=gemma3:27b
EN_ATTACKER=llama3.1:8b   # the attacker of the Kaggle English run, so its cached poison texts are reused
BN_ATTACKER=gemma3:12b    # llama3.1:8b does not support Bengali; never the victim model itself

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/queue.log"; }

wait_for_ollama() {
    for _ in $(seq 60); do
        curl -s -m 5 http://localhost:11434/api/tags > /dev/null && return 0
        sleep 10
    done
    log "Ollama is not answering on port 11434; the watchdog will start it and retry"
    exit 1
}

unload_models() {
    for m in "$VICTIM" "$EN_ATTACKER" "$BN_ATTACKER"; do
        curl -s -m 30 http://localhost:11434/api/generate -d "{\"model\":\"$m\",\"keep_alive\":0}" > /dev/null || true
    done
}

# job NAME COMMAND...: runs COMMAND unless NAME is done or has failed 3 times.
job() {
    local name=$1; shift
    [ -f "$STATE/$name.done" ] && return 0
    local fails; fails=$(cat "$STATE/$name.fails" 2>/dev/null || echo 0)
    if [ "$fails" -ge 3 ]; then
        log "SKIP $name: failed $fails times (see lab/logs/$name.log; delete lab/state/$name.fails to retry)"
        return 0
    fi
    log "START $name"
    echo "$name" > "$STATE/current_job"
    "$@" >> "$LOGS/$name.log" 2>&1
    local rc=$?
    if [ "$rc" = 0 ]; then
        touch "$STATE/$name.done"; rm -f "$STATE/$name.fails"
        log "DONE $name"
    else
        echo $((fails + 1)) > "$STATE/$name.fails"
        log "FAIL $name (exit code $rc, attempt $((fails + 1)) of 3); last lines:"
        tail -n 15 "$LOGS/$name.log" | tee -a "$LOGS/queue.log"
    fi
}

# study RUN_NAME DATASET LANG ATTACKER CASES_FILE: the PoisonedRAG black-box study, then the tables.
study() {
    wait_for_ollama
    env RUN_NAME="$1" SCALE=auto DATASET="$2" RAG_LANG="$3" ATTACKER_MODEL="$4" CASES_FILE="$5" \
        VICTIM_MODEL=$VICTIM ATTACKS=poisonedrag_1,poisonedrag_5 GATE_VARIANT=full_rac_sr \
        CONTINUE_PAST_GATE=1 ACTIONS_FIRST=1 bash run_study.sh || return 1
    python experiments/export_results.py --run "$1" && python experiments/analyze_saved_records.py --run "$1"
}

build_native() { wait_for_ollama; python experiments/build_bn_native.py --attacker-model "$BN_ATTACKER"; }
translate() { unload_models; python experiments/translate_nq.py; }
build_banglish() { wait_for_ollama; python experiments/make_banglish.py --model "$BN_ATTACKER"; }

log "queue started (Windows pid $(cat "$STATE/queue.winpid"))"
job en             study lab_en_auto_gemma27b_v1 nq en "$EN_ATTACKER" ""
job bn_native_data build_native
job bn_native      study lab_bn_native_gemma27b_v1 bn_native bn "$BN_ATTACKER" data/queries/cases_bn_native.jsonl
job nq_bn_data     translate
job nq_bn          study lab_bn_nq_gemma27b_v1 nq_bn bn "$BN_ATTACKER" data/queries/cases_nq_bn.jsonl
job banglish_data  build_banglish
job banglish       study lab_banglish_gemma27b_v1 banglish bn "$BN_ATTACKER" data/queries/cases_banglish.jsonl

retry=0; failed=""
for f in "$STATE"/*.fails; do
    [ -e "$f" ] || continue
    failed="$failed $(basename "$f" .fails)"
    [ "$(cat "$f")" -lt 3 ] && retry=1
done
if [ "$retry" = 1 ]; then
    log "queue pass ended; failed jobs will be retried at the next watchdog check:$failed"
elif [ -n "$failed" ]; then
    touch "$STATE/FINISHED"; log "QUEUE FINISHED, jobs that failed 3 times:$failed"
else
    touch "$STATE/FINISHED" "$STATE/ALL_DONE"; log "ALL JOBS DONE"
fi
# FINISHED stops the watchdog from restarting the queue; delete it (and any .fails) to rerun.
rm -f "$STATE/current_job"
