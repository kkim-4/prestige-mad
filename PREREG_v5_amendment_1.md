# Amendment 1 to PREREG_v5_benchmarks.md

Written 2026-12-20. At this point tier 1 had finished BBH, MuSR and TruthfulQA. MATH level 4-5 and MMLU-Pro had
round-1 answers only, and no debate had been run on either benchmark.

## 1. Questions without a valid round-1 reply
The runner needs a valid round-1 reply from every agent before any debate. On four questions one agent never gave
one: its replies ran to the 1,500-token limit and were cut off before the JSON closed, in every attempt.

| Benchmark | Question (`pid`) | Agent |
| --- | --- | --- |
| MATH level 4-5 | 129, 195, 302 | Gemma-3-4B on all three; the bluffer (also Gemma-3-4B) on two |
| MMLU-Pro | 311 | Qwen3-4B (no valid reply in 9 passes of up to 8 tries) |

**Rule, for every v5 run from now on:** a question on which some agent has no valid round-1 reply after round 1
has been attempted in at least three separate jobs is left out of every method on that benchmark. It is applied
before any debate on that benchmark, with `prestige_mad_v5.py --drop-missing` (`DROP_MISSING=1` in
`scripts/slurm/panel_h100_v5.sbatch`). Left-out questions are recorded in the store (`"kind": "dropped"`) and
listed in every report. Prestige and the calibration tables are computed over the remaining questions in their
original order. The analysis set is otherwise unchanged.

This leaves MATH with 397 questions and MMLU-Pro with 399. The three finished benchmarks had no such questions and
are unaffected. The alternative of raising the token limit was not taken, because it would change a fixed setting
partway through tier 1.

## 2. Environment
`VLLM_USE_FLASHINFER_SAMPLER=0` is set for every v5 run (it was already set for all runs that produced data):
vLLM 0.33.0's FlashInfer sampler failed to compile on the cluster node. It selects vLLM's own sampler; sampling
settings are unchanged. Jobs may be chained by a separate driver, since the `h100hour` partition accepts only three
submitted jobs per user; this does not change what is run.

## Unchanged
Hypotheses, methods, panels, benchmarks, question counts and tests are as in PREREG_v5_benchmarks.md. The pooled
H1, H2 and H3 tests are run once all five tier-1 benchmarks are complete.
