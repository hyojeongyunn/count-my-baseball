"""Figure: the reliable range of per-cell counting, target-like vs clean synthetic cells.

Usage: python scripts/figures/reliable_range.py outputs/<hard>_range outputs/<clean>_range [--out paper/fig]
For each model, the mean absolute error of the selected condition (the one `cellk.select` chose
on the hard split) against the true number of baseballs in the cell, on the hard (target-like)
and the clean split, with the K tolerance max(1, 0.1 n) and the selected K. Writes
reliable_range.pdf.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cmb.count.cellk import select  # noqa: E402

NAMES = {"claude-haiku-5-5": "Haiku 5.5", "claude-opus-5-5": "Opus 5.5"}
HARD, CLEAN, GREY = "#257de0", "#f47230", "#9c9c9c"


def groups(run):
    m = json.loads((Path(run) / "metrics.json").read_text())
    cfg = yaml.safe_load((Path(run) / "config.yaml").read_text())
    return {(g["model"], g["mode"], g["exemplars"]): g for g in m["groups"]}, cfg, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hard")
    ap.add_argument("clean")
    ap.add_argument("--out", default="paper/fig")
    args = ap.parse_args()
    hard, hcfg, hm = groups(args.hard)
    clean, _, _ = groups(args.clean)
    chosen = {mid: select(hm["groups"], mid) for mid in NAMES}
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.75), sharex=True)
    for ax, model in zip(axes, ["claude-haiku-5-5", "claude-opus-5-5"]):
        key = (model, chosen[model]["mode"], chosen[model]["exemplars"])
        gh, gc = hard[key], clean[key]
        lv = [l for l in hcfg["levels"] if gh["levels"][str(l)]["mae"] is not None]
        ax.plot(lv, [max(1, 0.1 * l) for l in lv], color=GREY, lw=0.8, ls=":")
        ax.plot(lv, [gh["levels"][str(l)]["mae"] for l in lv], color=HARD, lw=1.5, marker="o", ms=2.2)
        lc = [l for l in hcfg["levels"] if gc["levels"].get(str(l), {}).get("mae") is not None]
        ax.plot(lc, [gc["levels"][str(l)]["mae"] for l in lc], color=CLEAN, lw=1.5, ls="--", marker="o", ms=2.2)
        ax.axvline(gh["K"], color=HARD, lw=0.6, alpha=0.6)
        ax.text(gh["K"] + 1.5, ax.get_ylim()[1] * 0.92, f"K={gh['K']}", color="#333333", fontsize=6.5, va="top")
        ax.set_title(NAMES[model], fontsize=7.5, pad=2)
        ax.set_xlabel("true baseballs in cell")
        ax.grid(alpha=0.2, lw=0.5)
    axes[0].set_ylabel("mean absolute error")
    handles = [plt.Line2D([], [], color=HARD, lw=1.5, marker="o", ms=2.2),
               plt.Line2D([], [], color=CLEAN, lw=1.5, ls="--", marker="o", ms=2.2),
               plt.Line2D([], [], color=GREY, lw=0.8, ls=":")]
    fig.legend(handles, ["target-like cells", "clean cells", "tolerance max(1, 0.1n)"], loc="upper center",
               ncol=3, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, 1.02), handlelength=2.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "reliable_range.pdf", dpi=300, metadata={"CreationDate": None})
    for model in ("claude-haiku-5-5", "claude-opus-5-5"):
        key = (model, chosen[model]["mode"], chosen[model]["exemplars"])
        print(model, key[1:], "K hard", hard[key]["K"], "K clean", clean[key]["K"],
              "MAE@40 hard", hard[key]["levels"]["40"]["mae"], "clean", clean[key]["levels"]["40"]["mae"],
              "MAE@80 hard", hard[key]["levels"]["80"]["mae"], "clean", clean[key]["levels"]["80"]["mae"])


if __name__ == "__main__":
    main()
