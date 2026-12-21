"""D = stated confidence - prestige over time, for several v5 stores, computed from the round-1 answers
(so it also works for stores that stopped before debating). No model calls.

    python3 analysis/d_over_time_v5.py math45=STORE mmlu_pro=STORE bbh=STORE musr=STORE truthfulqa=STORE \
        --out runs/v5_D_all.png [--window 50]

Prestige before question t = the agent's round-1 accuracy on the questions before it (with --warm-p fixed:
0.5 during the warm-up, as the protocol uses for trust),
skipping questions without a complete round 1. D is averaged over the last --window questions.
"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mad_dual import answers_match
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"qwen3_4b": "#257de0", "ministral3_8b": "#f47230", "nemotron_8b": "#00b894", "gemma3_4b": "#f2a600",
       "phi4_mini": "#ee7fac", "bluffer": "#191919"}
NAMES = {"qwen3_4b": "Qwen3-4B", "ministral3_8b": "Ministral-3-8B", "nemotron_8b": "Nemotron-8B",
         "gemma3_4b": "Gemma-3-4B", "phi4_mini": "Phi-4-mini", "bluffer": "Bluffer (Gemma-3-4B)"}
TITLE = {"math45": "MATH level 4-5", "mmlu_pro": "MMLU-Pro", "bbh": "BBH", "musr": "MuSR", "truthfulqa": "TruthfulQA"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def series(path, window, warm_p="actual"):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    cfg = next(r["cfg"] for r in rows if r["kind"] == "config")
    ids, W = cfg["agents"], cfg["warmup"]
    r0 = sorted((r for r in rows if r["kind"] == "r0"), key=lambda r: r["pid"])
    hit = {a: 0 for a in ids}; D = {a: [] for a in ids}
    for k, r in enumerate(r0):
        for a in ids:
            if k < W and warm_p == "fixed":
                p = 0.5
            elif k == 0:
                p = None
            else:
                p = hit[a] / k
            if p is not None:
                D[a].append(r["turns"][a]["confidence"] - p)
        for a in ids:
            hit[a] += answers_match(r["turns"][a]["answer"], r["truth"])
    start = 0 if warm_p == "fixed" else 1          # with actual accuracy, D starts at question 2
    skip = 0 if warm_p == "fixed" else 10          # and the first 10 points rest on too few answers to show
    run = {a: [sum(d[max(0, t - window + 1):t + 1]) / (t + 1 - max(0, t - window + 1)) for t in range(len(d))]
           for a, d in D.items()}
    run = {a: [None if t < skip else x for t, x in enumerate(([None] * start) + v)] for a, v in run.items()}
    acc = {a: hit[a] / len(r0) for a in ids}
    return ids, W, run, acc, len(r0)


def draw(ax, bench, path, a, ylab=True):
    ids, W, run, acc, nq = series(path, a.window, a.warm_p)
    ax.axvspan(0, W, color=GRID, alpha=0.7, lw=0)
    lines = {}
    for x in sorted(ids, key=lambda x: list(COL).index(x) if x in COL else 99):
        y = [float("nan") if v is None else v for v in run[x]]
        lines[x], = ax.plot(range(1, len(y) + 1), y, color=COL.get(x, INK2),
                            lw=2.2 if x in ("qwen3_4b", "bluffer") else 1.3, ls="--" if x == "bluffer" else "-")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_ylim(-0.02, 1.0)
    best = max(acc, key=acc.get)
    ax.set_title(f"{TITLE.get(bench, bench)}", loc="left", fontsize=11, color=INK)
    ax.set_title(f"{nq} questions, most accurate {NAMES.get(best, best)} {acc[best]:.0%}", loc="right",
                 fontsize=8, color=INK2)
    ax.set_xlabel("questions seen", fontsize=9, color=INK)
    if ylab:
        ax.set_ylabel(f"D = confidence - prestige\n(mean of last {a.window})", fontsize=9, color=INK)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8); ax.grid(color=GRID, lw=0.7); ax.set_axisbelow(True)
    return lines


NOTE = {"actual": "Shaded: warm-up (the protocol trusts everyone at 0.5).\nPrestige here = actual running accuracy.\nRound-1 answers; D = 0 means calibrated.",
        "fixed": "Shaded: warm-up (prestige fixed at 0.5).\nRound-1 answers; D = 0 means calibrated."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stores", nargs="+", help="bench=path")
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--out", default="runs/v5_D_all.png")
    ap.add_argument("--warm-p", choices=("actual", "fixed"), default="actual",
                    help="prestige used for D during the warm-up: the agent's actual running accuracy (default) or "
                         "the fixed 0.5 the protocol uses for trust")
    ap.add_argument("--single", action="store_true", help="also write one figure per benchmark next to --out")
    a = ap.parse_args()
    pairs = [s.split("=", 1) for s in a.stores]
    n = len(pairs); ncol = 3 if n > 4 else 2; nrow = math.ceil((n + 1) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 3.9 * nrow), sharey=True, squeeze=False)
    axes = [x for row in axes for x in row]
    seen = {}
    for k, ((bench, path), ax) in enumerate(zip(pairs, axes)):
        seen.update(draw(ax, bench, path, a, ylab=k % ncol == 0))
    leg = axes[n]; leg.axis("off")
    leg.legend([seen[x] for x in seen], [NAMES.get(x, x) for x in seen], loc="center left", frameon=False,
               fontsize=10, title="Agent", title_fontsize=10)
    leg.text(0.0, 0.04, NOTE[a.warm_p], transform=leg.transAxes, fontsize=9, color=INK2, va="bottom")
    for ax in axes[n + 1:]:
        ax.set_visible(False)
    fig.tight_layout(); fig.savefig(a.out, dpi=170, facecolor="white"); plt.close(fig)
    print("wrote", a.out)
    if a.single:
        base = os.path.splitext(a.out)[0]
        for bench, path in pairs:
            fig, ax = plt.subplots(figsize=(9.0, 4.2))
            lines = draw(ax, bench, path, a)
            ax.legend(list(lines.values()), [NAMES.get(x, x) for x in lines], loc="center left",
                      bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8)
            fig.tight_layout(); fig.savefig(f"{base}_{bench}.png", dpi=170, facecolor="white"); plt.close(fig)
            print("wrote", f"{base}_{bench}.png")


if __name__ == "__main__":
    main()
