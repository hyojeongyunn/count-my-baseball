"""Appendix figure: the pipeline on one region of the target, drawn from the runs' own artifacts.

Usage: python scripts/figures/pipeline.py outputs/<stamp>_answer [--out paper/fig]
Panels (description only; no mark is edited):
  (a) Locate + Partition: the DINOv3 core (prototype cosine above Otsu) and the K=6 Opus cells
      of grid a; the cell shown in (b) is outlined.
  (b) Count: that cell's query image, re-rendered with `cmb.partition.render.render` exactly as
      it was sent, with the points Opus returned; below it the automatic exemplars (4 positive,
      5 negative) that were sent with it.
  (c) Verify: the context view of two candidates of the answer's pass in the region, chosen by a
      fixed rule: of those the context verifier accepts and the tight verifier rejects, and of
      those the context verifier rejects, the one marked by the most of the 8 passes (ties: the
      first from top to bottom).
  (d) Answer: the marks of the answer rule in the region.
The cell in (b) is the grid-a cell inside the region with the most points (ties: lowest id).
Writes pipeline.jpg.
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
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cmb.count import exemplars as ex  # noqa: E402
from cmb.count.ensemble import accept  # noqa: E402
from cmb.partition.render import render  # noqa: E402

REGION = (16, 200, 400, 416)   # left middle of the target: belts, buckets, a barrel of baseballs
S = 3                          # display scale of the region crops
PROPOSAL = (244, 114, 48)      # orange: a counter's points
MARK = (0, 230, 255)           # cyan: the answer's marks


def ring(draw, x, y, r, color, w=3):
    draw.ellipse([x - r - 1, y - r - 1, x + r + 1, y + r + 1], outline=(0, 0, 0), width=w + 2)
    draw.ellipse([x - r, y - r, x + r, y + r], outline=color, width=w)


def region_crop(image):
    x0, y0, x1, y1 = REGION
    return image.crop(REGION).resize(((x1 - x0) * S, (y1 - y0) * S), Image.LANCZOS)


def to_region(x, y):
    return (x - REGION[0]) * S, (y - REGION[1]) * S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="paper/fig")
    args = ap.parse_args()
    run = Path(args.run)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    e = cfg["ensemble"]
    det = json.loads((run / "detections.json").read_text())
    sel = json.loads((Path(e["selection_run"]) / "selection.json").read_text())["selected"]
    image = Image.open(cfg["image"]).convert("RGB")
    loc_dir = Path(e["locate_run"])
    m = np.load(loc_dir / "mask.npz")
    spacing = int(m["spacing"])
    ans_pass = e["target_passes"][sel["passes"][0]]
    lpc_dir = Path(ans_pass["run"])
    lcfg = yaml.safe_load((lpc_dir / "config.yaml").read_text())
    trials = json.loads((lpc_dir / "metrics.json").read_text())["trials"]
    rows = [r for r in trials if r["condition"] == ans_pass["condition"] and r["offset"] == ans_pass["offset"]
            and r["trial"] == 0 and r["status"] == "ok"]
    x0, y0, x1, y1 = REGION
    inside = [r for r in rows if r["box"][0] >= x0 and r["box"][1] >= y0 and r["box"][2] <= x1 and r["box"][3] <= y1]
    cell = max(inside, key=lambda r: (r["count"], -r["cell"]))

    # (a) core and cells
    a = region_crop(image)
    grey = ImageOps.grayscale(a).convert("RGB")
    core = Image.fromarray(m["core"][y0:y1, x0:x1].astype(np.uint8) * 255).resize(a.size, Image.NEAREST)
    tint = Image.blend(grey, Image.new("RGB", a.size, (255, 196, 0)), 0.45)
    a = Image.composite(Image.blend(a, tint, 0.35), Image.blend(grey, Image.new("RGB", a.size, (0, 0, 0)), 0.35), core)
    da = ImageDraw.Draw(a)
    for r in rows:
        bx0, by0, bx1, by1 = r["box"]
        if bx1 > x0 and by1 > y0 and bx0 < x1 and by0 < y1:
            p, q = to_region(bx0, by0), to_region(bx1, by1)
            da.rectangle([p, (q[0] - 1, q[1] - 1)], outline=(255, 255, 255), width=1)
    p, q = to_region(*cell["box"][:2]), to_region(*cell["box"][2:])
    da.rectangle([p, q], outline=(255, 0, 255), width=5)

    # (b) the query as sent, its points, and the exemplars
    margin = int(round(lcfg["margin_ratio"] * spacing))
    qr = render(image, tuple(cell["box"]), margin, lcfg["ball_px"] / spacing, outline=True)
    qimg = qr.image.copy()
    dq = ImageDraw.Draw(qimg)
    cx0, cy0 = qr.context[0], qr.context[1]
    for pt in cell["points"]:
        ring(dq, (pt["x"] - cx0) * qr.scale, (pt["y"] - cy0) * qr.scale, 0.3 * lcfg["ball_px"], PROPOSAL, 4)
    thumbs = [Image.open(loc_dir / "exemplars" / f"pos_{i}.png").convert("RGB") for i in range(4)]
    thumbs += [Image.open(loc_dir / "exemplars" / f"neg_{i}.png").convert("RGB") for i in range(5)]
    tw = qimg.width // 9
    strip = Image.new("RGB", (qimg.width, tw + 8), (255, 255, 255))
    for k, t in enumerate(thumbs):
        t = ImageOps.expand(t.resize((tw - 10, tw - 10), Image.LANCZOS), border=3,
                            fill=(0, 160, 90) if k < 4 else (200, 40, 40))
        strip.paste(t, (k * tw + 2, 6))
    b = Image.new("RGB", (qimg.width, qimg.height + strip.height), (255, 255, 255))
    b.paste(qimg, (0, 0))
    b.paste(strip, (0, qimg.height))

    # (c) two verifier views, chosen by the fixed rule above
    cands = det["candidates"]
    labels = {v: {int(k): lab for k, lab in d.items()} for v, d in det["labels"].items()}
    keep = set(accept(cands, sel, labels))
    count = json.loads((run / "metrics.json").read_text())["answer"]["count"]
    assert len(keep) == count, (len(keep), count)
    passes = set(sel["passes"])
    ctx, tight = det["labels"]["opus_context"], det["labels"]["opus_tight"]
    order = sorted((i for i, c in enumerate(cands) if passes & set(c["counters"])
                    and x0 <= c["x"] < x1 and y0 <= c["y"] < y1), key=lambda i: (cands[i]["y"], cands[i]["x"]))
    votes = lambda i: -len(cands[i]["counters"])  # noqa: E731
    pick = [min((i for i in order if ctx.get(str(i)) == "baseball" and tight.get(str(i)) != "baseball"), key=votes),
            min((i for i in order if ctx.get(str(i)) != "baseball"), key=votes)]
    tiles = [ex.context_tile(image, cands[i]["x"], cands[i]["y"], spacing, e["tile_px"], e["wide_ratio"],
                             e["crop_ratio"]) for i in pick]
    tw_, th_ = tiles[0].size
    c = Image.new("RGB", (tw_, 2 * th_ + 16), (255, 255, 255))
    for k, t in enumerate(tiles):
        c.paste(t, (0, k * (th_ + 16)))

    # (d) the answer's marks
    d = region_crop(image)
    dd = ImageDraw.Draw(d)
    for i in keep:
        if x0 <= cands[i]["x"] < x1 and y0 <= cands[i]["y"] < y1:
            ring(dd, *to_region(cands[i]["x"], cands[i]["y"]), 0.35 * spacing * S, MARK, 3)
    for k, i in enumerate(pick):
        px, py = to_region(cands[i]["x"], cands[i]["y"])
        dd.text((px + 0.5 * spacing * S, py - 0.9 * spacing * S), "12"[k], fill=(255, 255, 255),
                stroke_width=3, stroke_fill=(0, 0, 0), font_size=34)

    plt.rcParams.update({"font.size": 7})
    widths = [a.width / a.height, b.width / b.height, c.width / c.height, d.width / d.height]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 7.0 / sum(widths) * 1.12),
                             gridspec_kw={"width_ratios": widths, "wspace": 0.04})
    titles = ["(a) Locate + partition", "(b) Count one cell", "(c) Verify with context", "(d) Answer"]
    for ax, img, t in zip(axes, (a, b, c, d), titles):
        ax.imshow(np.asarray(img), interpolation="none")
        ax.set_title(t, fontsize=7.5, pad=2)
        ax.set_axis_off()
    for k, i in enumerate(pick):
        tag = (f"{'12'[k]}: context " + ("yes" if ctx.get(str(i)) == "baseball" else "no")
               + ", tight " + ("yes" if tight.get(str(i)) == "baseball" else "no"))
        axes[2].text(6, k * (th_ + 16) + 6, tag, ha="left", va="top", fontsize=5.5,
                     bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
    fig.subplots_adjust(left=0.003, right=0.997, top=0.9, bottom=0.04)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "pipeline.jpg", dpi=300, pil_kwargs={"quality": 92})
    n_region = sum(x0 <= cands[i]["x"] < x1 and y0 <= cands[i]["y"] < y1 for i in keep)
    print(f"cell {cell['cell']} box {cell['box']}: {cell['count']} points; verify examples {pick}; "
          f"{n_region} answer marks in the region; spacing {spacing}px")


if __name__ == "__main__":
    main()
