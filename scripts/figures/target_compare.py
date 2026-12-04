"""Figure: the answer rule beside two alternative rules on two regions of the target (description only).

Usage: python scripts/figures/target_compare.py outputs/<stamp>_answer [--out paper/fig]
Columns: the selected rule, the first protocol's rule (opus2 1/2, no verifier) and the same rule
verified in the tight view (opus2 1/2 | opus_tight), all applied to the same candidates and labels.
Rows: the top-left shelves (small, distant balls) and the bin of pastel balls in the middle.
Each panel title gives the rule's count on the whole image. Writes target_compare.jpg.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cmb.count.ensemble import accept, rule_name  # noqa: E402

REGIONS = [("top-left shelves", (0, 0, 300, 200)), ("pastel-ball bin", (560, 100, 830, 280))]
TITLES = {"opus2 1/2": "two Opus passes, no verifier", "opus2 1/2 | opus_tight": "two Opus passes, tight-crop verifier"}
MARK = (0, 230, 255)
S = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="paper/fig")
    args = ap.parse_args()
    run = Path(args.run)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    det = json.loads((run / "detections.json").read_text())
    fam = json.loads((run / "metrics.json").read_text())["family"]
    groups = {g["name"]: g["passes"] for g in cfg["ensemble"]["groups"]}
    sel = json.loads((Path(cfg["ensemble"]["selection_run"]) / "selection.json").read_text())["selected"]
    cands = det["candidates"]
    labels = {v: {int(k): lab for k, lab in d.items()} for v, d in det["labels"].items()}
    rules = [sel, {"group": "opus2", "passes": groups["opus2"], "min_votes": 1, "verifier": None},
             {"group": "opus2", "passes": groups["opus2"], "min_votes": 1, "verifier": "opus_tight"}]
    image = Image.open(cfg["image"]).convert("RGB")
    plt.rcParams.update({"font.size": 6.5})
    w = [r[1][2] - r[1][0] for r in REGIONS]
    h = [r[1][3] - r[1][1] for r in REGIONS]
    fig, axes = plt.subplots(len(REGIONS), len(rules), figsize=(7.0, 7.0 / 3 * sum(hh / ww for hh, ww in zip(h, w)) + 0.3))
    for j, rule in enumerate(rules):
        name = rule_name(rule)
        keep = [cands[k] for k in accept(cands, rule, labels)]
        assert len(keep) == fam[name], (name, len(keep), fam[name])
        for i, (rname, (x0, y0, x1, y1)) in enumerate(REGIONS):
            crop = image.crop((x0, y0, x1, y1)).resize(((x1 - x0) * S, (y1 - y0) * S), Image.LANCZOS)
            d = ImageDraw.Draw(crop)
            n = 0
            for c in keep:
                if x0 <= c["x"] < x1 and y0 <= c["y"] < y1:
                    x, y, r = (c["x"] - x0) * S, (c["y"] - y0) * S, 4.5 * S
                    d.ellipse([x - r - 2, y - r - 2, x + r + 2, y + r + 2], outline=(0, 0, 0), width=7)
                    d.ellipse([x - r, y - r, x + r, y + r], outline=MARK, width=3)
                    n += 1
            ax = axes[i, j]
            ax.imshow(np.asarray(crop), interpolation="none")
            ax.set_axis_off()
            label = "selected rule (answer)" if j == 0 else TITLES[name]
            ax.set_title(f"{label}\n{len(keep)} in the image, {n} here" if i == 0 else f"{n} here", fontsize=6.5, pad=2)
            if j == 0:
                ax.text(-0.02, 0.5, rname, transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=6.5)
    fig.subplots_adjust(left=0.025, right=0.998, top=0.93, bottom=0.005, wspace=0.02, hspace=0.1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "target_compare.jpg", dpi=300, pil_kwargs={"quality": 92})
    print({rule_name(r): fam[rule_name(r)] for r in rules})


if __name__ == "__main__":
    main()
