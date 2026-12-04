"""Propose -> verify: counting passes propose points, a verifier names the object at each one.

A pass is one counting condition on one grid offset (one trial). Points of different passes
within `radius` are matched one-to-one into candidate balls. A rule is a group of passes, a vote
threshold k (a candidate needs k of the group's passes) and a verifier or none; it keeps the
candidates the verifier names baseball. The rule is chosen on procedural scenes with exact ground
truth (`cmb.count.scenes.run_select`), never on the target; `run_target` applies it. The answer is
the number of kept candidates, and the annotated image marks exactly those candidates.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..mllm.claude import ClaudeClient
from ..runlog import Budget, log, make_run, write_cost
from . import exemplars as ex
from .prompts import CONTEXT_LABEL_PROMPT, LABEL_PROMPT


def match(a, b, radius):
    """Greedy nearest matching of point lists within `radius`; returns matched index pairs."""
    pairs, used = [], set()
    if not a or not b:
        return pairs
    bx = np.array([[p["x"], p["y"]] for p in b])
    order = sorted(range(len(a)), key=lambda i: np.min(np.hypot(*(bx - [a[i]["x"], a[i]["y"]]).T)))
    for i in order:
        d = np.hypot(*(bx - [a[i]["x"], a[i]["y"]]).T)
        for j in np.argsort(d):
            if d[j] > radius:
                break
            if j not in used:
                pairs.append((i, int(j)))
                used.add(int(j))
                break
    return pairs


def merge(points, radius, dup_radius):
    """Candidate balls from several passes' points, one point per pass per candidate.

    A pass's own points are distinct balls by its own enumeration (only points closer than
    `dup_radius`, too close to be two balls of any size, are merged). Across passes, points are
    matched one-to-one within `radius`, nearest first, so neighbouring small balls are never
    pulled together the way a plain distance clustering would.
    """
    cands = []
    for name in dict.fromkeys(p["counter"] for p in points):
        own = []
        for p in (q for q in points if q["counter"] == name):
            if all(np.hypot(p["x"] - o["x"], p["y"] - o["y"]) >= dup_radius for o in own):
                own.append(p)
        pairs = match(own, cands, radius) if cands else []
        for i, j in pairs:
            c = cands[j]
            n = len(c["counters"])
            c["x"], c["y"] = (c["x"] * n + own[i]["x"]) / (n + 1), (c["y"] * n + own[i]["y"]) / (n + 1)
            c["counters"].append(name)
        done = {i for i, _ in pairs}
        cands += [{"x": float(p["x"]), "y": float(p["y"]), "counters": [name]}
                  for i, p in enumerate(own) if i not in done]
    return cands


def rules(groups, verifier_names):
    """Every pass group with every vote threshold, without verification or with each verifier."""
    out = []
    for g in groups:
        for k in range(1, len(g["passes"]) + 1):
            for v in [None] + list(verifier_names):
                out.append({"group": g["name"], "passes": list(g["passes"]), "min_votes": k, "verifier": v})
    return out


def rule_name(r):
    n = len(r["passes"])
    base = r["group"] if n == 1 else f"{r['group']} {r['min_votes']}/{n}"
    return base + ("" if r["verifier"] is None else f" | {r['verifier']}")


def accept(clusters, rule, labels=None):
    """Indices of candidates the rule keeps (votes within its group, then its verifier's label)."""
    lab = labels[rule["verifier"]] if rule["verifier"] else None
    return [k for k, c in enumerate(clusters) if len(set(c["counters"]) & set(rule["passes"])) >= rule["min_votes"]
            and (lab is None or lab.get(k) == "baseball")]


def view_tiles(image, clusters, spacing, e, views):
    """Tiles of every candidate for each verifier view: tight crop, or wide view + close-up."""
    out = {}
    if "tight" in views:
        side = e["crop_ratio"] * spacing
        out["tight"] = [ex.crop(image, c["x"], c["y"], side, e["tile_px"] / side) for c in clusters]
    if "context" in views:
        out["context"] = [ex.context_tile(image, c["x"], c["y"], spacing, e["tile_px"], e["wide_ratio"],
                                          e["crop_ratio"]) for c in clusters]
    return out


def label_views(tiles, cfg, e, out, client, budget, tag=""):
    """Labels of every candidate by every verifier, each on the sheets of its own view."""
    labels = {}
    for v in e["verifiers"]:
        view = v["view"]
        kw = (dict(per=e["sheet_size"], cols=e["sheet_cols"], prompt=LABEL_PROMPT) if view == "tight" else
              dict(per=e["context_sheet_size"], cols=e["context_sheet_cols"], prompt=CONTEXT_LABEL_PROMPT,
                   make_sheet=ex.plain_sheet))
        labels[v["name"]] = ex.label_tiles(tiles[view], v, cfg, client, budget, out / "sheets" / f"{tag}{view}",
                                           out / "raw" / tag.rstrip("_") if tag else out / "raw",
                                           workers=e["workers"], log=lambda m: log(out, m), **kw)
        write_cost(out)
    return labels


def gt_pairs(pred, gt, ratio=0.6):
    """One-to-one (prediction, ball) pairs: within `ratio` of the ball's diameter, nearest first."""
    cand = []
    for i, p in enumerate(pred):
        for j, b in enumerate(gt):
            dist = float(np.hypot(p["x"] - b["x"], p["y"] - b["y"]))
            if dist <= ratio * b["diameter"]:
                cand.append((dist, i, j))
    used_p, used_b, out = set(), set(), []
    for dist, i, j in sorted(cand):
        if i not in used_p and j not in used_b:
            used_p.add(i)
            used_b.add(j)
            out.append((i, j))
    return out


def score_gt(pred, gt, ignore=(), ratio=0.6):
    """Point-level TP/FP/FN against exact ball centres (`gt_pairs`). Unmatched predictions on
    baseballs hidden below the visibility threshold (`ignore`) count neither way."""
    hit = gt_pairs(pred, gt, ratio)
    matched = {i for i, _ in hit}
    rest = [p for i, p in enumerate(pred) if i not in matched]
    hidden = len(gt_pairs(rest, list(ignore), ratio)) if ignore else 0
    tp = len(hit)
    return tp, len(rest) - hidden, len(gt) - tp


def target_points(ctr):
    """One pass's points: one trial of one grid offset of a counting run, as counted."""
    m = json.loads((Path(ctr["run"]) / "metrics.json").read_text())
    pts = []
    for t in m["trials"]:
        if (t["condition"], t["offset"], t["trial"], t["status"]) == (ctr["condition"], ctr["offset"], ctr["trial"], "ok"):
            pts += [dict(p, counter=ctr["name"]) for p in t["points"] if p["in_core"] or t["mode"] == "core"]
    missing = sum(1 for t in m["trials"] if (t["condition"], t["offset"], t["trial"]) ==
                  (ctr["condition"], ctr["offset"], ctr["trial"]) and t["status"] != "ok")
    return pts, missing


def pass_points(run, passes):
    """Points of every pass ({name: {condition, offset, trial}}) of one counting run, tagged by pass."""
    pts, missing = [], {}
    for name, p in passes.items():
        got, miss = target_points(dict(p, name=name, run=run, trial=p.get("trial", 0)))
        pts += got
        missing[name] = miss
    return pts, missing


def run_target(cfg, client=None):
    """Propose -> verify on the target: every rule is counted; the answer is the rule chosen on
    the scenes (`selection_run`), drawn as exactly its kept candidates."""
    e = cfg["ensemble"]
    out = make_run(cfg, "answer", inputs=[cfg["image"]])
    image = Image.open(cfg["image"]).convert("RGB")
    d = int(np.load(Path(e["locate_run"]) / "mask.npz")["spacing"])
    pts = []
    for name, p in e["target_passes"].items():
        got, missing = target_points(dict(p, name=name, trial=p.get("trial", 0)))
        pts += got
        log(out, f"{name}: {len(got)} points ({p['condition']} grid {p['offset']} trial {p.get('trial', 0)} of "
                 f"{p['run']}, {missing} cells without a valid answer)")
    clusters = merge(pts, e["radius_ratio"] * d, e["dup_ratio"] * d)
    log(out, f"{len(clusters)} candidate balls from {len(pts)} points")
    tiles = view_tiles(image, clusters, d, e, {v["view"] for v in e["verifiers"]})
    budget = Budget(out, e["budget_usd"])
    labels = label_views(tiles, cfg, e, out, client or ClaudeClient(out / "calls.jsonl"), budget)
    selected = json.loads((Path(e["selection_run"]) / "selection.json").read_text())["selected"]
    family = {}
    for r in rules(e["groups"], [v["name"] for v in e["verifiers"]]):
        keep = accept(clusters, r, labels)
        family[rule_name(r)] = {"rule": r, "count": len(keep),
                                "points": [{"x": clusters[k]["x"], "y": clusters[k]["y"],
                                            "counters": clusters[k]["counters"]} for k in keep]}
    answer = rule_name(selected)
    draw_answer(image, family[answer]["points"], f"{answer}: {family[answer]['count']} baseballs",
                out / "annotated.png")
    (out / "metrics.json").write_text(json.dumps(
        {"answer": {"rule": answer, "count": family[answer]["count"], "selected_on": e["selection_run"]},
         "family": {k: v["count"] for k, v in family.items()},
         "n_points": len(pts), "n_candidates": len(clusters), "spacing": d, "ground_truth": None}, indent=1))
    (out / "detections.json").write_text(json.dumps(
        {"kind": "verified_points", "answer": answer, "points": family[answer]["points"], "candidates": clusters,
         "labels": {k: {str(i): l for i, l in v.items()} for k, v in labels.items()}}, indent=1))
    write_cost(out)
    log(out, f"ANSWER {answer}: {family[answer]['count']} baseballs (marked in annotated.png)")
    return out


def draw_answer(image, points, title, path):
    big = image.resize((image.width * 2, image.height * 2), Image.LANCZOS)
    draw = ImageDraw.Draw(big)
    for p in points:
        x, y = 2 * p["x"], 2 * p["y"]
        draw.ellipse([x - 9, y - 9, x + 9, y + 9], outline=(0, 0, 0), width=4)
        draw.ellipse([x - 9, y - 9, x + 9, y + 9], outline=(0, 229, 255), width=2)
    draw.rectangle([8, 8, 16 + 13 * len(title), 46], fill=(0, 0, 0))
    draw.text((16, 12), title, fill=(255, 255, 255), font_size=24)
    big.save(path)
