# v5 tier 1, partial: BBH, MuSR and TruthfulQA done; MATH and MMLU-Pro blocked in round 1 · December 16-19, 2026

Interim results for 3 of the 5 benchmarks in `PREREG_v5_benchmarks.md`: panel `lead_mixed_bluffer`, 400 questions
each, warm-up 50, code at 19821d4 unchanged, one H100 (about 15 GPU-hours, including failed and restarted jobs).
**The pre-registered H1, H2 and H3 tests pool all five benchmarks and have not been run.** The means over three
benchmarks below are descriptive.

| Benchmark | Round 1 | Debates | Status |
| --- | ---: | ---: | --- |
| BBH | 400/400 | 1,932 (322 contested x 6) | complete |
| MuSR | 400/400 | 2,046 (341 x 6) | complete |
| TruthfulQA | 400/400 | 1,944 (324 x 6) | complete |
| MATH level 4-5 | 397/400 | 0 | not finished |
| MMLU-Pro | 399/400 | 0 | not finished |

## Accuracy on post-warm-up contested questions (%)

| | BBH (281) | MuSR (302) | TruthfulQA (283) |
| --- | ---: | ---: | ---: |
| `top_agent` | 76.9 | 49.0 | 69.6 |
| `self_consistency` | 81.7 | 50.3 | 69.8 |
| `majority` | 80.1 | 50.0 | 63.3 |
| `all_speak` | 82.9 | 49.5 | 62.4 |
| `round_robin` | 80.4 | 48.3 | 59.7 |
| `prestige` | 82.7 | 52.0 | **70.0** |
| `confidence` | 79.4 | 48.2 | 62.4 |
| `calib` | **83.8** | **53.3** | 68.9 |

## `calib` minus each method (points, 95% paired bootstrap CI)

| | BBH | MuSR | TruthfulQA | Mean of the 3 |
| --- | ---: | ---: | ---: | ---: |
| `top_agent` | +6.9 [+2.0, +12.1] * | +4.3 [-1.5, +10.1] | -0.7 [-4.8, +3.4] | +3.5 [+0.6, +6.4] |
| `self_consistency` | +2.1 [-2.5, +6.9] | +3.0 [-2.2, +8.4] | -0.9 [-5.1, +3.4] | +1.4 [-1.5, +4.1] |
| `majority` | +3.7 [-0.7, +8.2] | +3.3 [-1.7, +8.3] | +5.7 [+1.1, +10.2] | +4.2 [+1.5, +6.8] |
| `all_speak` | +0.9 [-2.3, +4.3] | +3.8 [-0.8, +8.3] | +6.5 [+2.7, +10.4] * | +3.7 [+1.3, +6.1] |
| `round_robin` | +3.4 [-0.5, +7.3] | +5.0 [-0.2, +9.9] | +9.2 [+4.8, +13.6] * | +5.8 [+3.3, +8.4] |
| `confidence` | +4.4 [+1.1, +8.0] | +5.1 [+0.5, +9.8] | +6.5 [+2.1, +10.6] | +5.4 [+3.0, +7.7] |

\* Holm-adjusted p < 0.05 across the five baselines within that benchmark. The `confidence` row and the means are not
adjusted.

- Within a benchmark, 3 of the 15 comparisons with a baseline survive Holm correction.
- Averaged over the three, `calib` is above four of the five baselines. The exception is `self_consistency`, a single
  agent with more compute, where the interval includes 0.
- On TruthfulQA `calib` does not beat the top agent alone, and `prestige` alone is about level with `calib`
  (`calib` minus `prestige` -1.1 [-3.7, +1.6]).
- `summary.txt` prints "CONFIRMED" for H3. That line uses two "yes" benchmarks and one "no" benchmark, so it is not the
  pre-registered test either.

## Why MATH and MMLU-Pro stopped

The runner needs a valid round-1 answer from all six agents on all 400 questions before any debate. Four questions
never got one (indices as in the store's `pid`):

| Benchmark | Question | Agent with no valid reply |
| --- | --- | --- |
| MATH | 129, 195, 302 | Gemma-3-4B on all three; the bluffer (also Gemma-3-4B) on two |
| MMLU-Pro | 311 | Qwen3-4B (0 valid in 9 passes of up to 8 tries; the other agents had 7 to 9) |

The replies run to the 1,500-token limit and are cut off before the JSON closes. Retrying did not help. No debate has
been run on either benchmark, so how to handle these four questions can be decided without having seen any debate
result for them. It needs an amendment to the pre-registration; excluding the four (0.2% of 2,000) for every method
is one option.

To resume, copy `v5_*_n400.jsonl` and the pilot files to `runs/` and rerun `scripts/slurm/panel_h100_v5.sbatch`.

## Deviation in the environment

`VLLM_USE_FLASHINFER_SAMPLER=0` was exported for every run that produced data. vLLM 0.33.0's FlashInfer sampler failed
to compile on this node and the servers did not start without it. It selects vLLM's own sampler; sampling settings
are unchanged. Jobs were chained by a separate driver because `h100hour` accepts only three submitted jobs per user.

## Files

- `v5_*_n400.jsonl`, `v5_*_n100_pilot.jsonl`: stores. The MATH and MMLU-Pro ones hold round 1 only.
- `v5_*_D.png`: plots written by the runner.
- `report_<benchmark>.txt`: the runner's report; `summary.txt`: `analysis/benchmark_summary.py` on the three complete
  stores; `check.txt`: completeness check and the `calib` minus `confidence` mean.
- `calls_<benchmark>.jsonl.gz`: every valid model reply, including those from killed jobs. `packages.txt`: environment.
