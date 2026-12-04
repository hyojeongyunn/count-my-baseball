"""Figure: one procedural scene, scored against its ground truth, for two rules.

Usage: python scripts/figures/scene_example.py outputs/<stamp>_select [--seed 0] [--out paper/fig]
Top: the first protocol's rule (opus2 1/2, no verifier); bottom: the selected rule. Rings are marks on
a true baseball, crosses are marks on anything else, squares are visible baseballs left unmarked;
marks on baseballs under 25 % visible count neither way and are drawn grey. Marks and labels come
from the selection run (per_scene.json), scored with `cmb.count.ensemble.gt_pairs` as in the
selection. Writes scene_example.jpg.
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
from cmb.count.ensemble import accept, gt_pairs, rule_name  # noqa: E402

REGION = (0, 0, 512, 216)   # the top of the scene: the smallest balls
S = 3
TITLES = {"opus2 1/2": "two Opus passes, no verifier", "opus_ex | opus_context": "selected rule"}
HIT, WRONG, MISS, NEUTRAL = (0, 230, 255), (255, 60, 60), (255, 214, 0), (170, 170, 170)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--seed", default="0")
    ap.add_argument("--out", default="paper/fig")
    args = ap.parse_args()
    run = Path(args.run)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    groups = {g["name"]: g["passes"] for g in cfg["ensemble"]["groups"]}
    sc = json.loads((Path(cfg["ensemble"]["scenes_run"]) / "scenes.json").read_text())[args.seed]
    per = json.loads((run / "per_scene.json").read_text())[args.seed]
    sel = json.loads((run / "selection.json").read_text())
    g = json.loads(Path(sc["gt"]).read_text())
    gt = g["gt"]
    ignore = [it for it in g["items"] if it["kind"] == "baseball" and 0 < it["visible"] < 0.25]
    cands = per["candidates"]
    labels = {v: {int(k): lab for k, lab in d.items()} for v, d in per["labels"].items()}
    rules = [{"group": "opus2", "passes": groups["opus2"], "min_votes": 1, "verifier": None}, sel["selected"]]
    image = Image.open(sc["image"]).convert("RGB")
    x0, y0, x1, y1 = REGION
    inside = lambda p: x0 <= p["x"] < x1 and y0 <= p["y"] < y1  # noqa: E731
    panels, titles = [], []
    for rule in rules:
        pred = [cands[k] for k in accept(cands, rule, labels)]
        hit = dict(gt_pairs(pred, gt))
        rest = [k for k in range(len(pred)) if k not in hit]
        neutral = {rest[a] for a, _ in gt_pairs([pred[k] for k in rest], ignore)}
        found = set(hit.values())
        crop = image.crop(REGION).resize(((x1 - x0) * S, (y1 - y0) * S), Image.LANCZOS)
        d = ImageDraw.Draw(crop)
        to = lambda p: ((p["x"] - x0) * S, (p["y"] - y0) * S)  # noqa: E731
        for j, b in enumerate(gt):
            if j not in found and inside(b):
                x, y = to(b)
                r = 0.45 * b["diameter"] * S
                d.rectangle([x - r, y - r, x + r, y + r], outline=(0, 0, 0), width=5)
                d.rectangle([x - r, y - r, x + r, y + r], outline=MISS, width=3)
        n = {"hit": 0, "wrong": 0}
        for k, p in enumerate(pred):
            if not inside(p):
                continue
            x, y = to(p)
            r = 4 * S
            if k in hit or k in neutral:
                for w, c in ((5, (0, 0, 0)), (3, HIT if k in hit else NEUTRAL)):
                    d.ellipse([x - r, y - r, x + r, y + r], outline=c, width=w)
                n["hit"] += k in hit
            else:
                for w, c in ((6, (0, 0, 0)), (3, WRONG)):
                    d.line([x - r, y - r, x + r, y + r], fill=c, width=w)
                    d.line([x - r, y + r, x + r, y - r], fill=c, width=w)
                n["wrong"] += 1
        n["missed"] = sum(1 for j, b in enumerate(gt) if j not in found and inside(b))
        panels.append(crop)
        titles.append(f"{TITLES.get(rule_name(rule), rule_name(rule))}: {n['hit']} hits, {n['wrong']} wrong, "
                      f"{n['missed']} missed")
        print(titles[-1], f"(whole scene: {len(pred)} marks, {len(found)} of {len(gt)} baseballs found)")
    plt.rcParams.update({"font.size": 6.5})
    h = panels[0].height / panels[0].width
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 2 * 3.35 * h + 0.42))
    for ax, p, t in zip(axes, panels, titles):
        ax.imshow(np.asarray(p), interpolation="none")
        ax.set_title(t, fontsize=7, pad=2)
        ax.set_axis_off()
    fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.005, hspace=0.12)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "scene_example.jpg", dpi=300, pil_kwargs={"quality": 92})


if __name__ == "__main__":
    main()
