"""Figure: the answer on the target, with a zoom of the top-left shelves (description only).

Usage: python scripts/figures/teaser.py outputs/<stamp>_answer [--out paper/fig]
Recomputes the answer's marks from the run's candidates and labels with the selected rule
(`cmb.count.ensemble.accept`), checks that their number equals the run's reported answer, and
draws one ring per mark: the whole image on the left, the zoom region (outlined on the left) on
the right. Writes teaser.jpg.
"""
import argparse
import json
import sys
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cmb.count.ensemble import accept  # noqa: E402

ZOOM = (0, 0, 288, 216)     # top-left shelves: the smallest, most distant balls
MARK = (0, 230, 255)
BOX = (255, 214, 0)


def ring(draw, x, y, r, w):
    draw.ellipse([x - r - w, y - r - w, x + r + w, y + r + w], outline=(0, 0, 0), width=2 * w)
    draw.ellipse([x - r, y - r, x + r, y + r], outline=MARK, width=w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="paper/fig")
    args = ap.parse_args()
    run = Path(args.run)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    det = json.loads((run / "detections.json").read_text())
    m = json.loads((run / "metrics.json").read_text())
    sel = json.loads((Path(cfg["ensemble"]["selection_run"]) / "selection.json").read_text())["selected"]
    labels = {v: {int(k): lab for k, lab in d.items()} for v, d in det["labels"].items()}
    keep = [det["candidates"][i] for i in accept(det["candidates"], sel, labels)]
    assert len(keep) == m["answer"]["count"], (len(keep), m["answer"]["count"])
    image = Image.open(cfg["image"]).convert("RGB")
    s = 2
    full = image.resize((image.width * s, image.height * s), Image.LANCZOS)
    d = ImageDraw.Draw(full)
    for c in keep:
        ring(d, c["x"] * s, c["y"] * s, 4.5 * s, 2)
    x0, y0, x1, y1 = ZOOM
    d.rectangle([x0 * s, y0 * s, x1 * s - 1, y1 * s - 1], outline=BOX, width=5)
    z = full.height / (y1 - y0)
    zoom = image.crop(ZOOM).resize((round((x1 - x0) * z), full.height), Image.LANCZOS)
    dz = ImageDraw.Draw(zoom)
    for c in keep:
        if x0 <= c["x"] < x1 and y0 <= c["y"] < y1:
            ring(dz, (c["x"] - x0) * z, (c["y"] - y0) * z, 4.5 * z, 3)
    dz.rectangle([0, 0, zoom.width - 1, zoom.height - 1], outline=BOX, width=8)
    gap = 16
    sheet = Image.new("RGB", (full.width + gap + zoom.width, full.height), (255, 255, 255))
    sheet.paste(full, (0, 0))
    sheet.paste(zoom, (full.width + gap, 0))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sheet.save(out / "teaser.jpg", quality=92)
    n_zoom = sum(x0 <= c["x"] < x1 and y0 <= c["y"] < y1 for c in keep)
    print(f"{len(keep)} marks ({m['answer']['rule']}); {n_zoom} in the zoom; sheet {sheet.size}")


if __name__ == "__main__":
    main()
