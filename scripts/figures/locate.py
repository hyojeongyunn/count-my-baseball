"""Figure: the Locate step on the whole target, from the locate run's own outputs.

Usage: python scripts/figures/locate.py outputs/<stamp>_locate [--out paper/fig]
  (a) cluster and name: the k-means candidates on the DINOv3 features, marked by the name the
      MLLM gave each; the ones named baseball are the seeds.
  (b) the cosine map of every 4 px patch to the seeds' mean feature, with the Otsu contour.
  (c) the located area: the core (map above Otsu) and the mask (core dilated by half a spacing);
      outside the mask the image is darkened.
The map is the large panel on the right; the spacing from the texture's autocorrelation is drawn
in the method overview (scripts/figures/overview.py). Writes locate.jpg.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

SEED = "#00d5ff"
BALL = "#f47230"
OTHER = "#ffffff"
LINE = "#e8590c"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="paper/fig")
    args = ap.parse_args()
    run = Path(args.run)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    loc = json.loads((run / "locate.json").read_text())
    m = np.load(run / "mask.npz")
    image = np.asarray(Image.open(cfg["image"]).convert("RGB"))
    H, W = image.shape[:2]
    sim, thr, core, mask, d = m["sim"], float(m["threshold"]), m["core"], m["mask"], int(m["spacing"])
    plt.rcParams.update({"font.size": 7})
    # (a) and (c) stacked on the left, the map (b) large on the right; sizes in inches
    fw, gap, th, bot, asp = 7.0, 0.06, 0.16, 0.02, H / W
    w2 = (fw - gap - th / asp) / 3
    h2 = asp * w2
    fh = bot + 2 * (h2 + th)
    w1 = fw - gap - w2
    fig = plt.figure(figsize=(fw, fh))
    box = lambda x, y, w, h: fig.add_axes([x / fw, y / fh, w / fw, h / fh])  # noqa: E731
    ax = [box(0, bot + h2 + th, w2, h2), box(w2 + gap, bot, w1, asp * w1), box(0, bot, w2, h2)]

    # (a) candidates and their names
    ax[0].imshow((image * 0.55).astype(np.uint8))
    groups = {"baseball": [], "ball": [], "other": []}
    for c in loc["candidates"]:
        key = "baseball" if c["label"] == "baseball" else "other" if c["label"] == "not_ball" else "ball"
        groups[key].append((c["x"], c["y"]))
    for key, style in (("other", dict(s=7, c=OTHER, edgecolors="black", linewidths=0.3)),
                       ("ball", dict(s=16, c=BALL, edgecolors="black", linewidths=0.4)),
                       ("baseball", dict(s=34, c=SEED, edgecolors="black", linewidths=0.6, marker="*"))):
        if groups[key]:
            xy = np.array(groups[key])
            ax[0].scatter(xy[:, 0], xy[:, 1], **style)
    n = {k: len(v) for k, v in groups.items()}
    ax[0].set_title(f"(a) cluster and name: {n['baseball']} of {len(loc['candidates'])} named baseball",
                    fontsize=7, pad=2)

    # (b) the DINOv3 prototype map
    im = ax[1].imshow(sim, cmap="Blues", extent=[0, W, H, 0], interpolation="nearest")
    ys, xs = (np.arange(sim.shape[0]) + 0.5) * H / sim.shape[0], (np.arange(sim.shape[1]) + 0.5) * W / sim.shape[1]
    ax[1].contour(xs, ys, sim, levels=[thr], colors=LINE, linewidths=0.6)
    seeds = np.array(loc["seeds"])
    ax[1].scatter(seeds[:, 0], seeds[:, 1], s=22, marker="*", c=SEED, edgecolors="black", linewidths=0.5)
    ax[1].set_title(f"(b) DINOv3 cosine to the seed prototype; Otsu threshold {thr:.2f} (orange)", fontsize=7, pad=2)
    ax[1].add_patch(plt.Rectangle((0.948, 0.025), 0.049, 0.4, transform=ax[1].transAxes, fc="white", ec="none",
                                  alpha=0.85, zorder=3))
    cax = ax[1].inset_axes([0.982, 0.05, 0.011, 0.35])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.yaxis.set_ticks_position("left")
    cb.ax.tick_params(labelsize=5, length=1.5, pad=1)
    cb.outline.set_linewidth(0.3)

    # (c) the located area
    shown = image.astype(float)
    shown[~mask] *= 0.3
    ax[2].imshow(shown.astype(np.uint8))
    ax[2].contour(np.arange(W), np.arange(H), core.astype(float), levels=[0.5], colors=[SEED], linewidths=0.4)
    ax[2].set_title(f"(c) located area: core {100 * core.mean():.0f}%, mask {100 * mask.mean():.0f}%",
                    fontsize=7, pad=2)
    for a in ax:
        a.set_axis_off()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "locate.jpg", dpi=300, pil_kwargs={"quality": 92})
    print(f"{len(loc['candidates'])} candidates, {n}; threshold {thr:.3f}; core {core.mean():.3f}, "
          f"mask {mask.mean():.3f}; d {d}")


if __name__ == "__main__":
    main()
