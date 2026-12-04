"""Figure: can single balls be read off a score map as peaks? Window embeddings vs the DINOv3 map.

Usage: python scripts/figures/terrain.py outputs/probe_terrain outputs/<stamp>_locate [--out paper/fig]
Inputs are the localisation probe's sliding-window embeddings (Qwen3-VL-Embedding-2B, 16 px
windows every 2 px, scripts/embed_probe.py) on three regions of the target, and the
DINOv3 map of the locate run. Three score maps per region:
  text      cos(window, "a baseball") - max cos(window, other ball / object prompts)
  prototype cos(window, mean embedding at the 8 strongest text peaks over all regions)
  DINOv3    the locate run's cosine map to its seed prototype (4 px patches)
Peaks are counted with cmb.locate.terrain (0-dim persistence, plateau rule: no hand-set
threshold) and compared with the most balls that fit in the region at its own spacing (measured
like Locate's scale, on the core inside the region). The figure shows the
baseball pile; `stats` returns the numbers for every region. Writes terrain.jpg.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cmb.locate.mask import ball_spacing  # noqa: E402
from cmb.locate.terrain import max_balls, peaks, persistence  # noqa: E402

IMAGE = "data/target/baseball_image.jpeg"
REGIONS = {"pile": (80, 430, 272, 542), "mixed": (790, 290, 982, 402), "buckets": (0, 90, 192, 202)}
N_SEEDS = 8


def _load(probe, region):
    return np.load(Path(probe) / "emb" / f"qwen3emb_{region}.npz")


def _text(d):
    s = d["emb"].astype(np.float32) @ d["temb"].T
    return (s[:, 0] - s[:, 1:].max(1)).reshape(len(d["ys"]), len(d["xs"]))


def maps(probe, locate):
    """region -> {name: (score map, x coords, y coords)} for the three score maps."""
    data = {r: _load(probe, r) for r in REGIONS}
    cands = sorted(((b, r, int(i), int(j)) for r in REGIONS for i, j, b, _ in persistence(_text(data[r]))),
                   reverse=True)[:N_SEEDS]
    proto = np.mean([data[r]["emb"].astype(np.float32).reshape(len(data[r]["ys"]), len(data[r]["xs"]), -1)[i, j]
                     for _, r, i, j in cands], axis=0)
    proto /= np.linalg.norm(proto)
    m = np.load(Path(locate) / "mask.npz")
    sim, px = m["sim"], 4
    out = {}
    for r, (x0, y0, x1, y1) in REGIONS.items():
        d = data[r]
        t = _text(d)
        p = (d["emb"].astype(np.float32) @ proto).reshape(t.shape)
        i0, i1, j0, j1 = y0 // px, y1 // px, x0 // px, x1 // px
        out[r] = {"text": (t, d["xs"], d["ys"]), "prototype": (p, d["xs"], d["ys"]),
                  "dino": (sim[i0:i1, j0:j1], px * np.arange(j0, j1) + px / 2, px * np.arange(i0, i1) + px / 2),
                  "threshold": float(m["threshold"])}
    return out


def region_spacing(locate, region):
    """Ball spacing in one region, measured like Locate's scale: autocorrelation over its core."""
    x0, y0, x1, y1 = REGIONS[region]
    grey = np.asarray(Image.open(IMAGE).convert("L"), np.float32)[y0:y1, x0:x1]
    core = np.load(Path(locate) / "mask.npz")["core"][y0:y1, x0:x1]
    return ball_spacing(grey, core)[0]


def stats(probe, locate):
    """Peaks of each map per region, and the most balls of the region's own spacing that fit in it."""
    res = {}
    for r, mp in maps(probe, locate).items():
        x0, y0, x1, y1 = REGIONS[r]
        res[r] = {k: peaks(mp[k][0])[0] for k in ("text", "prototype", "dino")}
        res[r]["text_positive"] = float((mp["text"][0] > 0).mean())
        res[r]["spacing"] = region_spacing(locate, r)
        res[r]["bound"] = max_balls(x1 - x0, y1 - y0, res[r]["spacing"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("locate")
    ap.add_argument("--out", default="paper/fig")
    args = ap.parse_args()
    mp = maps(args.probe, args.locate)["pile"]
    x0, y0, x1, y1 = REGIONS["pile"]
    crop = np.asarray(Image.open(IMAGE).convert("RGB").crop((x0, y0, x1, y1)).resize(((x1 - x0) * 4, (y1 - y0) * 4),
                                                                                     Image.LANCZOS))
    ext = [x0, x1, y1, y0]
    plt.rcParams.update({"font.size": 7})
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.55), gridspec_kw={"wspace": 0.03})
    axes[0].imshow(crop, extent=ext)
    d = region_spacing(args.locate, "pile")
    axes[0].set_title(f"(a) a pile of baseballs\n(at most {max_balls(x1 - x0, y1 - y0, d)} fit)", fontsize=7, pad=2)
    titles = {"text": "(b) window embedding vs. text", "prototype": "(c) window embedding vs. prototype",
              "dino": "(d) DINOv3 prototype map"}
    for ax, key in zip(axes[1:], ("text", "prototype", "dino")):
        f, xs, ys = mp[key]
        if key == "text":
            v = np.abs(f).max()
            ax.imshow(f, cmap="RdBu_r", vmin=-v, vmax=v, extent=[xs[0], xs[-1], ys[-1], ys[0]], interpolation="nearest")
        else:
            ax.imshow(f, cmap="Blues", extent=[xs[0], xs[-1], ys[-1], ys[0]], interpolation="nearest")
        if key == "dino":
            ax.contour(xs, ys, f, levels=[mp["threshold"]], colors="#e8590c", linewidths=0.8)
        n, kept = peaks(f)
        ax.scatter(xs[kept[:, 1].astype(int)], ys[kept[:, 0].astype(int)], s=7, facecolors="none",
                   edgecolors="black" if key != "text" else "#222222", linewidths=0.5)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_title(f"{titles[key]}\n{n} peaks", fontsize=7, pad=2)
    for ax in axes:
        ax.set_axis_off()
    fig.subplots_adjust(left=0.003, right=0.997, top=0.8, bottom=0.01)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "terrain.jpg", dpi=300, pil_kwargs={"quality": 92})
    print(stats(args.probe, args.locate))


if __name__ == "__main__":
    main()
