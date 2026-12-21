#!/bin/bash
#SBATCH --job-name=prestige-v5
#SBATCH --partition=h100hour
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=00:58:00
#SBATCH --gres=gpu:1
#SBATCH --signal=B:TERM@120
#SBATCH --output=/local/scratch/%u/prestige-mad/logs/%x-%j.out
# v5 (prestige_mad_v5.py, PREREG_v5_benchmarks.md): policies all_speak, round_robin, prestige, confidence, calib,
# self_consistency, none, on any panel and benchmark. Usually started by scripts/run_scaleup.sh; by hand:
#   sbatch --job-name=v5-x --export=ALL,STAGE=lead_mixed_bluffer,BENCH=mmlu_pro scripts/slurm/panel_h100_v5.sbatch
# STAGE (panel): lead_mixed_bluffer, clones, lead_copies, mixed, lead_mixed, peers_bluffer
# BENCH: math45, mmlu_pro, bbh, musr, truthfulqa (build the last four first: python3 scripts/make_benchmarks.py)
# DROP_MISSING=1: leave out questions with no valid round-1 reply from every agent (PREREG_v5_amendment_1.md);
#   use only after round 1 has been attempted in at least three separate jobs and before any debate has run.
# Round-1 pilot (n=100) runs first into its own store. Resumable: resubmit to continue.
# New weights go to a per-job directory under scratch that is removed when the job ends.
set -eo pipefail
. /local/scratch/$USER/prestige-mad/code/scripts/slurm/env_h100.sh
. "$PROJ/venv/bin/activate"
SHARED=/local/scratch/$USER/.cache/huggingface/hub       # has Qwen3-8B (read only)
KEEP="$PROJ/hf/hub"                                       # has Qwen2.5-7B, gemma-3-4b-it
JOBHF="$SCRATCH/tmp/prestige-hf-$SLURM_JOB_ID"; mkdir -p "$JOBHF/hub" runs
V="$PROJ/logs/vllm-$SLURM_JOB_ID"; mkdir -p "$V"
export HF_HOME="$JOBHF" HF_HUB_CACHE="$JOBHF/hub"
PIDS=()
cleanup() { kill "${PIDS[@]}" 2>/dev/null || true; wait 2>/dev/null || true; rm -rf "$JOBHF"; }
find "$SCRATCH/tmp" -maxdepth 1 -name 'prestige-hf-*' ! -name "*-$SLURM_JOB_ID" -exec sh -c 'for d; do squeue -h -j "${d##*-}" 2>/dev/null | grep -q . || rm -rf "$d"; done' _ {} +   # left by a killed job
trap cleanup EXIT; trap 'exit 143' TERM INT

case "${STAGE:?}" in
  peers_bluffer) PANEL=panels/qwen_peers_bluffer.json; NAME=v4_peers_bluffer_math45
    # 65.8 GiB of weights: KV caches are the minimum for one 8,192-token sequence, small batches
    MODELS=("Qwen/Qwen2-7B-Instruct 8011 2400M" "Qwen/Qwen2.5-7B-Instruct 8012 520M" "Qwen/Qwen2.5-Coder-7B-Instruct 8013 520M"
            "Qwen/Qwen3-4B-Instruct-2507 8014 1300M" "Qwen/Qwen3-8B 8015 1300M"); SEQS=32; BATCH=1024; EAGER=--enforce-eager ;;
  mixed) PANEL=panels/mixed_families.json; NAME=v4_mixed_math45
    MODELS=("Qwen/Qwen3-8B 8021 2600M" "mistralai/Ministral-3-8B-Instruct-2512 8022 2600M" "nvidia/Llama-3.1-Nemotron-Nano-8B-v1 8023 2600M"
            "google/gemma-3-4b-it 8024 2600M" "microsoft/Phi-4-mini-instruct 8025 2600M"); SEQS=64; BATCH=2048 ;;
  # the 2 x 2 of error independence x skill spread (PREREG_v4_2x2.md); mixed above is the independent / similar cell
  clones) PANEL=panels/clones_qwen3_4b.json; NAME=v4_clones_math45          # correlated errors, similar skill
    MODELS=("Qwen/Qwen3-4B-Instruct-2507 8041 12000M"); SEQS=128; BATCH=4096 ;;
  lead_copies) PANEL=panels/lead_copies.json; NAME=v4_lead_copies_math45    # correlated errors, unequal skill
    MODELS=("Qwen/Qwen3-4B-Instruct-2507 8031 4000M" "Qwen/Qwen2.5-7B-Instruct 8032 8000M"); SEQS=96; BATCH=4096 ;;
  lead_mixed) PANEL=panels/lead_mixed.json; NAME=v4_lead_mixed_math45       # independent errors, unequal skill
    MODELS=("Qwen/Qwen3-4B-Instruct-2507 8051 2600M" "mistralai/Ministral-3-8B-Instruct-2512 8052 2600M"
            "nvidia/Llama-3.1-Nemotron-Nano-8B-v1 8053 2600M" "google/gemma-3-4b-it 8054 2600M"
            "microsoft/Phi-4-mini-instruct 8055 2600M"); SEQS=64; BATCH=2048 ;;
  lead_mixed_bluffer) PANEL=panels/lead_mixed_bluffer.json                 # main scale-up panel
    MODELS=("Qwen/Qwen3-4B-Instruct-2507 8051 2600M" "mistralai/Ministral-3-8B-Instruct-2512 8052 2600M"
            "nvidia/Llama-3.1-Nemotron-Nano-8B-v1 8053 2600M" "google/gemma-3-4b-it 8054 4000M"
            "microsoft/Phi-4-mini-instruct 8055 2600M"); SEQS=64; BATCH=2048 ;;
  *) echo "STAGE must be lead_mixed_bluffer, peers_bluffer, mixed, clones, lead_copies or lead_mixed"; exit 1 ;;
esac
BENCH=${BENCH:-math45}; LEVEL=()
case "$BENCH" in
  math45)     PROB=logs/math_extra.jsonl; LEVEL=(--level 4,5); NQ=${N:-400} ;;
  mmlu_pro)   PROB=logs/bench/mmlu_pro.jsonl;   NQ=${N:-400} ;;
  bbh)        PROB=logs/bench/bbh.jsonl;        NQ=${N:-400} ;;
  musr)       PROB=logs/bench/musr.jsonl;       NQ=${N:-400}; MAXLEN=${MAXLEN:-12288} ;;
  truthfulqa) PROB=logs/bench/truthfulqa.jsonl; NQ=${N:-400} ;;
  *) echo "BENCH must be math45, mmlu_pro, bbh, musr or truthfulqa"; exit 1 ;;
esac
[[ -f "$PROB" ]] || { echo "missing $PROB: run python3 scripts/make_benchmarks.py first"; exit 1; }
NAME=v5_${STAGE}_${BENCH}
python - "${MODELS[@]}" <<'PY'
import socket, sys
for m in sys.argv[1:]:
    with socket.socket() as s: s.bind(("127.0.0.1", int(m.split()[1])))
PY
for line in "${MODELS[@]}"; do            # link what is already on disk, download the rest
  d=models--$(echo "${line%% *}" | sed 's#/#--#')
  for src in "$KEEP" "$SHARED"; do [[ -d "$src/$d" && ! -e "$JOBHF/hub/$d" ]] && ln -s "$src/$d" "$JOBHF/hub/$d"; done
done
date; nvidia-smi -L
timeout 8m python - "${MODELS[@]}" <<'PY'
import os, sys
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import snapshot_download
def get(line):
    m = line.split()[0]
    if os.path.islink(os.path.join(os.environ["HF_HUB_CACHE"], "models--" + m.replace("/", "--"))):
        return m, "on disk"
    pats = ["params.json", "tekken.json", "config.json", "generation_config.json", "SYSTEM_PROMPT.txt", "consolidated.safetensors"] \
        if m.startswith("mistralai/") else ["*.json", "model*.safetensors", "*.txt", "*.model", "*.jinja", "*.py"]
    return m, snapshot_download(m, allow_patterns=pats)
with ThreadPoolExecutor(3) as ex:
    for r in ex.map(get, sys.argv[1:]): print(*r, flush=True)
PY
export HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True; date
# vLLM 0.33.0's FlashInfer sampler fails to compile on this node; use vLLM's own sampler (same sampling settings).
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
serve() {   # model port kv_bytes
  local extra=()
  case "$1" in
    mistralai/*) extra=(--tokenizer-mode mistral --config-format mistral --load-format mistral --limit-mm-per-prompt '{"image":0}') ;;
    google/*) extra=(--limit-mm-per-prompt '{"image":0}') ;;
  esac
  vllm serve "$1" --host 127.0.0.1 --port "$2" --max-model-len "${MAXLEN:-8192}" --gpu-memory-utilization 0.08 \
    --kv-cache-memory-bytes "$3" --max-num-seqs "$SEQS" --max-num-batched-tokens "$BATCH" $EAGER "${extra[@]}" > "$V/$2.log" 2>&1 &
  local pid=$!; PIDS+=("$pid")
  for _ in $(seq 120); do
    curl -fsS "http://127.0.0.1:$2/v1/models" 2>/dev/null | grep -q "$1" && { echo "ready $1 $(date +%T)"; return; }
    kill -0 "$pid" 2>/dev/null || { echo "server $1 died"; tail -40 "$V/$2.log"; exit 1; }
    sleep 3
  done
  echo "server $1 timed out"; tail -40 "$V/$2.log"; exit 1
}
for line in "${MODELS[@]}"; do serve $line; done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
run() {   # n policies store
  timeout "${4:-40m}" python prestige_mad_v5.py --panel-file "$PANEL" --problems "$PROB" "${LEVEL[@]}" \
    --n "$1" --warmup 50 --rounds 3 --workers 24 --stagger 0 --max-retries 8 --max-tokens 1500 \
    --policies "$2" --log "$PROJ/logs/calls_${NAME}.jsonl" --store "$3" ${DROP_MISSING:+--drop-missing} &
  wait $!
}
[[ -n "$SKIP_PILOT" || -s runs/${NAME}_n100_pilot_D.png ]] || run 100 none "runs/${NAME}_n100_pilot.jsonl" 12m || echo "pilot incomplete; going on"
date
run "$NQ" all_speak,round_robin,prestige,confidence,calib,self_consistency,none "runs/${NAME}_n${NQ}.jsonl" "$([[ -n "$SKIP_PILOT" ]] && echo 47m || echo 38m)"
date
