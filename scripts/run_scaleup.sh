#!/usr/bin/env bash
# run_scaleup.sh -- the whole multi-benchmark scale-up (PREREG_v5_benchmarks.md) from this one script.
#
#   bash scripts/run_scaleup.sh            # set up (datasets library, benchmark files) and queue tier 1
#   TIER=all bash scripts/run_scaleup.sh   # same, queuing every tier (or TIER=tier2, TIER="tier1 tier2", ...)
#   bash scripts/run_scaleup.sh status     # progress of every run
#   bash scripts/run_scaleup.sh report     # cross-benchmark summary and the 2x2 per benchmark
#
# Run from the repo folder on the Slurm cluster ($PROJ/code). Starting twice is safe: missing benchmark files are
# built, finished runs are skipped, unfinished ones resume.
# tier1  main question: does prestige x confidence beat round-robin debate, simultaneous debate, majority vote and
#        a single agent?  Panel lead_mixed_bluffer on all five benchmarks, 400 questions each.
# tier2  the 2x2 (error independence x skill spread) on MATH and MMLU-Pro.
# tier3  the 2x2 on BBH, TruthfulQA and MuSR, and the five-Qwen + bluffer panel on MATH.
# Every run is queued as a chain of RESUBMITS one-hour jobs that resume the same store.
set -euo pipefail
cd "$(dirname "$0")/.."
CMD=${1:-start}; shift || true
read -r -a TIERS <<< "${TIER:-${*:-tier1}}"
VENV_PY=/local/scratch/${USER:-$(id -un)}/prestige-mad/venv/bin/python
PY=${PY:-$( [[ -x "$VENV_PY" ]] && echo "$VENV_PY" || command -v python3 )}
RESUBMITS=${RESUBMITS:-10}
BENCHES=(math45 mmlu_pro bbh musr truthfulqa)
CELLS=(clones lead_copies mixed lead_mixed)

nq() { echo "${N:-400}"; }   # same fixed subset size for every benchmark (PREREG_v5_benchmarks.md)
store() { echo "runs/v5_${1}_${2}_n$(nq "$2").jsonl"; }
jobs_for() {   # tier -> "panel:bench" lines
  case "$1" in
    tier1) for b in "${BENCHES[@]}"; do echo "lead_mixed_bluffer:$b"; done ;;
    tier2) for b in math45 mmlu_pro; do for c in "${CELLS[@]}"; do echo "$c:$b"; done; done ;;
    tier3) for b in bbh truthfulqa musr; do for c in "${CELLS[@]}"; do echo "$c:$b"; done; done; echo "peers_bluffer:math45" ;;
    all) jobs_for tier1; jobs_for tier2; jobs_for tier3 ;;
    *) echo "unknown tier $1" >&2; exit 1 ;;
  esac
}

setup() {   # datasets library + the four benchmark files (MATH is already in logs/)
  if ! "$PY" -c "import datasets" 2>/dev/null; then
    echo "installing the datasets library into $PY"
    if [[ -x "$HOME/.local/bin/uv" ]]; then "$HOME/.local/bin/uv" pip install --python "$PY" datasets
    else "$PY" -m pip install datasets; fi
  fi
  missing=()
  for b in mmlu_pro bbh musr truthfulqa; do [[ -s logs/bench/$b.jsonl ]] || missing+=("$b"); done
  if (( ${#missing[@]} )); then
    "$PY" scripts/make_benchmarks.py --only "$(IFS=,; echo "${missing[*]}")"
  else
    echo "benchmark files present in logs/bench/"
  fi
  [[ -s logs/math_extra.jsonl ]] || { echo "logs/math_extra.jsonl is missing (needed for MATH)"; exit 1; }
}

case "$CMD" in
  start)
    setup
    "$0" run "${TIERS[@]}" ;;
  run)
    command -v sbatch >/dev/null || { echo "sbatch not found: run this on the Slurm cluster"; exit 1; }
    for t in "${TIERS[@]}"; do
      for job in $(jobs_for "$t"); do
        p=${job%%:*}; b=${job##*:}
        prev=$(sbatch --parsable --job-name="v5-$p-$b" --export=ALL,STAGE=$p,BENCH=$b scripts/slurm/panel_h100_v5.sbatch)
        for j in $(seq 2 "$RESUBMITS"); do
          # PREREG_v5_amendment_1.md: questions still missing a round-1 reply are left out only after round 1 has
          # been tried in at least three jobs, so --drop-missing is switched on from the fourth job of the chain
          drop=""; (( j >= 4 )) && drop=",DROP_MISSING=1"
          prev=$(sbatch --parsable --dependency=afterany:$prev --job-name="v5-$p-$b" \
                 --export=ALL,STAGE=$p,BENCH=$b,SKIP_PILOT=1$drop scripts/slurm/panel_h100_v5.sbatch)
        done
        echo "queued $p on $b ($RESUBMITS chained jobs)"
      done
    done ;;
  status)
    [[ -z "${TIER:-}" && $# -eq 0 ]] && TIERS=(all)
    for t in "${TIERS[@]}"; do
      for job in $(jobs_for "$t"); do
        p=${job%%:*}; b=${job##*:}; s=$(store "$p" "$b")
        if [[ -f "$s" ]]; then
          "$PY" - "$s" "$p" "$b" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
cfg = next(r["cfg"] for r in rows if r["kind"] == "config")
r0 = [r for r in rows if r["kind"] == "r0"]
pols = [p for p in cfg["policies"].split(",") if p != "none"]
cont = sum(len({t["answer"] for t in r["turns"].values()}) > 1 for r in r0)
deb = sum(r["kind"] == "debate" for r in rows)
print(f"{sys.argv[2]:20s} {sys.argv[3]:11s} round 1 {len(r0):4d}/{cfg['n']}   debates {deb:5d}/~{cont * len(pols)}")
PY
        else
          printf "%-20s %-11s not started\n" "$p" "$b"
        fi
      done
    done ;;
  report)
    args=()
    for b in "${BENCHES[@]}"; do args+=("$b=$(store lead_mixed_bluffer "$b")"); done
    "$PY" analysis/benchmark_summary.py "${args[@]}"
    for b in "${BENCHES[@]}"; do
      if [[ -f "$(store clones "$b")" && -f "$(store lead_copies "$b")" && -f "$(store mixed "$b")" && -f "$(store lead_mixed "$b")" ]]; then
        echo; echo "===== 2x2 on $b ====="
        "$PY" analysis/twobytwo_report.py --clones "$(store clones "$b")" --lead-copies "$(store lead_copies "$b")" \
          --mixed "$(store mixed "$b")" --lead-mixed "$(store lead_mixed "$b")"
      fi
    done ;;
  *) echo "usage: bash scripts/run_scaleup.sh [start|status|report]   (TIER=tier1|tier2|tier3|all)"; exit 1 ;;
esac
