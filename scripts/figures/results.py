"""The released results: the answer's marks on the target and every rule's scores and count.

Usage: python scripts/figures/results.py outputs/<stamp>_answer outputs/<stamp>_select [--out results]
Writes answer.jpg (the target at 2x, one ring per mark), answer.json (the count, the rule and
every mark in original pixels) and rules.csv (every rule of the family: its pooled precision,
recall and F1 on the scenes, its count there against the true count, and its count on the target,
in the order of the selection criterion).
"""
import argparse
import csv
import json
from pathlib import Path

import yaml
from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answer")
    ap.add_argument("selection")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run, sel = Path(args.answer), Path(args.selection)
    metrics = json.loads((run / "metrics.json").read_text())
    det = json.loads((run / "detections.json").read_text())
    image_path = yaml.safe_load((run / "config.yaml").read_text())["image"]
    points = [[round(p["x"], 1), round(p["y"], 1)] for p in det["points"]]
    assert len(points) == metrics["answer"]["count"]
    head = {"image": image_path, "count": len(points), "rule": metrics["answer"]["rule"]}
    (out / "answer.json").write_text("{\n" + "".join(f" {json.dumps(k)}: {json.dumps(v)},\n" for k, v in head.items())
                                     + ' "points_xy_px": [\n' + ",\n".join(f"  [{x}, {y}]" for x, y in points)
                                     + "\n ]\n}\n")

    image = Image.open(image_path).convert("RGB")
    big = image.resize((image.width * 2, image.height * 2), Image.LANCZOS)
    draw = ImageDraw.Draw(big)
    for x, y in points:
        x, y = 2 * x, 2 * y
        draw.ellipse([x - 10, y - 10, x + 10, y + 10], outline=(0, 0, 0), width=4)
        draw.ellipse([x - 9, y - 9, x + 9, y + 9], outline=(0, 229, 255), width=2)
    big.save(out / "answer.jpg", quality=90, optimize=True)

    family = metrics["family"]
    rows = json.loads((sel / "selection.json").read_text())["results"]
    with (out / "rules.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "passes", "min_votes", "verifier", "scene_precision", "scene_recall", "scene_f1",
                    "scene_count", "scene_true", "target_count"])
        for r in rows:
            w.writerow([r["name"], " ".join(r["passes"]), r["min_votes"], r["verifier"] or "", f"{r['precision']:.3f}",
                        f"{r['recall']:.3f}", f"{r['f1']:.3f}", r["count"], r["n_gt"], family[r["name"]]])
    print(f"{len(points)} marks, {len(rows)} rules -> {out}")


if __name__ == "__main__":
    main()
