import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from cmb.count import exemplars as ex
from cmb.count.calls import run_jobs
from cmb.count.cellk import reliable_range, select
from cmb.count.ensemble import accept, match, merge, rule_name, rules, run_target, score_gt
from cmb.count.lpc import aggregate, run_count
from cmb.count.prompts import POINTS_SCHEMA
from cmb.count.query import interpret, prefix
from cmb.count.scenes import run_select
from cmb.data.scene import make_scene
from cmb.data.synthetic import cell_scene, exemplar_sheet, sprite
from cmb.locate.dino import dense_features
from cmb.locate.mask import ball_spacing, locate, otsu
from cmb.locate.terrain import max_balls, peaks
from cmb.partition.cells import cell_side, grid_cells
from cmb.partition.render import OUTLINE, render
from cmb.runlog import Budget

MODEL = {"id": "claude-haiku-5-5"}


# --- synthetic data -------------------------------------------------------------------------

def test_synthetic_cells_hold_exactly_the_requested_baseballs():
    rng = np.random.default_rng(0)
    assert sprite("baseball", 16, rng).size == (16, 16)
    for layout in ("scattered", "piled"):
        image, core, balls, gt = cell_scene(4, layout, 0.3, 16, 12, rng)
        counted = [b for b in balls if b["kind"] == "baseball" and b["visible"] >= 0.25
                   and core[0] <= b["x"] < core[2] and core[1] <= b["y"] < core[3]]
        assert gt == len(counted) == 4 and image.size[0] == core[2] + 12
    pos, neg = exemplar_sheet(16, 2, rng)
    assert len(pos) == 4 and len(neg) == 5 and pos[0].size == (64, 64)


def test_scene_ground_truth_is_consistent_and_seeded():
    jpeg, items, gt = make_scene(3, 320, 180)
    assert jpeg[:2] == b"\xff\xd8" and gt and make_scene(3, 320, 180)[0] == jpeg
    assert len(gt) == sum(it["kind"] == "baseball" and it["visible"] >= 0.25 and 0 <= it["x"] < 320
                          and 0 <= it["y"] < 180 for it in items)
    tops = [it["diameter"] for it in items if it["y"] < 60 and it["kind"] == "baseball"]
    bottoms = [it["diameter"] for it in items if it["y"] > 120 and it["kind"] == "baseball"]
    if tops and bottoms:
        assert np.mean(tops) < np.mean(bottoms)  # perspective: far balls are smaller


# --- Locate ---------------------------------------------------------------------------------

def test_otsu_and_spacing_on_square_and_hexagonal_packing():
    low, high = np.random.default_rng(0).normal(0, 0.05, 500), np.random.default_rng(1).normal(1, 0.05, 500)
    assert low.max() < otsu(np.r_[low, high]) <= high.min()
    yy, xx = np.mgrid[0:160, 0:160]
    square = (((xx % 16) - 8) ** 2 + ((yy % 16) - 8) ** 2 < 36).astype(float)
    yy, xx = np.mgrid[0:200, 0:200]
    hexgrid = np.zeros((200, 200))
    for i, y in enumerate(np.arange(0, 200, 16 * np.sqrt(3) / 2)):
        for x in np.arange(0, 200, 16):
            hexgrid[(xx - x - (i % 2) * 8) ** 2 + (yy - y) ** 2 < 36] = 1
    for grey in (square, hexgrid):
        assert abs(ball_spacing(grey, np.ones_like(grey, bool))[0] - 16) <= 1


def test_locate_on_fake_features():
    feat = np.zeros((10, 12, 4), np.float32)
    feat[..., 0] = 1
    feat[2:5, 3:7] = [0, 1, 0, 0]
    yy, xx = np.mgrid[0:40, 0:48]
    loc = locate(feat, [(18, 14)], (48, 40), 4.0, np.sin(xx / 2.0) + np.sin(yy / 2.0))
    assert loc["core"][14, 18] and not loc["core"][35, 5] and loc["mask"].sum() >= loc["core"].sum()


def test_dense_features_are_tiled_and_normalised():
    class Stub(torch.nn.Module):
        num_prefix_tokens = 1
        patch_embed = SimpleNamespace(patch_size=(4, 4))

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def forward_features(self, x):
            gh, gw = x.shape[2] // 4, x.shape[3] // 4
            ys, xs = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
            tok = torch.stack([ys.float() + 1, xs.float() + 1, torch.ones_like(ys, dtype=torch.float)], -1)
            return torch.cat([torch.zeros(1, 1, 3), tok.reshape(1, -1, 3)], 1)

    feat = dense_features(Stub(), (0, 0, 0), (1, 1, 1), "cpu", Image.new("RGB", (12, 8)), scale=2, core=2, margin=1,
                          log=lambda m: None)
    assert feat.shape == (4, 6, 3) and np.allclose(np.linalg.norm(feat, axis=-1), 1)


def test_terrain_peaks_count_separated_bumps_and_one_per_plateau():
    yy, xx = np.mgrid[0:60, 0:90]
    bumps = sum(np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 18.0) for cx in (15, 45, 75) for cy in (15, 45))
    n, kept = peaks(bumps)
    assert n == 6 and len(kept) == 6
    plateau = np.where((xx > 20) & (xx < 70) & (yy > 10) & (yy < 50), 1.0, 0.0)
    plateau += np.random.default_rng(0).normal(0, 1e-4, plateau.shape)  # tiny ripple on a flat top
    assert peaks(np.round(plateau, 2))[0] <= 2 and max_balls(192, 112, 16) == 96


# --- naming: sheets, labels, exemplars -------------------------------------------------------

class LabelClient:
    """Labels every tile of a sheet ('<name>_<sheet>' call ids, per[name] tiles per sheet)."""

    def __init__(self, n, per, not_ball):
        self.n, self.per, self.not_ball = n, per, not_ball

    def request(self, content, schema, model, cfg, raw_path, call_id):
        name, idx = call_id.rsplit("_", 1)
        s = int(idx) * self.per[name]
        labels = [{"index": i, "label": "not_ball" if i in self.not_ball.get(name, ()) else "baseball"}
                  for i in range(s, min(s + self.per[name], self.n))]
        return json.dumps({"labels": labels}), "end_turn"


def test_label_tiles_sheets_and_exemplars(tmp_path):
    (tmp_path / "calls.jsonl").touch()
    got = ex.label_tiles([Image.new("RGB", (16, 16))] * 7, MODEL, {"max_tokens": 10},
                         LabelClient(7, {"claude-haiku-5-5": 3}, {"claude-haiku-5-5": {4}}), Budget(tmp_path, 1.0),
                         tmp_path, tmp_path, per=3, cols=3, workers=2)
    assert len(got) == 7 and got[4] == "not_ball" and got[0] == "baseball"
    assert len(list(tmp_path.glob("sheet_*.png"))) == 3
    assert ex.parse_labels('{"labels": [{"index": 0, "label": "baseball"}, {"index": 1, "label": "not_ball"}]}',
                           {0, 1}) == {0: "baseball", 1: "not_ball"}
    for bad in ('{"labels": [{"index": 0, "label": "baseball"}]}',
                '{"labels": [{"index": 0, "label": "baseball"}, {"index": 0, "label": "baseball"}]}',
                '{"labels": [{"index": 0, "label": "cat"}, {"index": 1, "label": "not_ball"}]}'):
        with pytest.raises(ValueError):
            ex.parse_labels(bad, {0, 1})
    t = ex.context_tile(Image.new("RGB", (64, 48)), 30, 20, 8, px=40)
    assert t.size == (88, 40) and ex.plain_sheet([t] * 3, 5, cols=2).size == (2 * 112 + 24, 2 * 90 + 24)
    cands = [(10, 10, 0), (60, 10, 1), (12, 12, 0), (100, 50, 2), (140, 50, 3)]
    labels = {0: "baseball", 1: "baseball", 2: "baseball", 3: "tennis_ball", 4: "not_ball"}
    sim = np.zeros((20, 40))
    sim[2, 15] = 1  # candidate 1 scores highest
    pos, neg = ex.choose(cands, labels, sim, 4.0, n_pos=2, n_neg=3)
    assert pos[0] == 1 and neg == [3]


# --- partition and cell queries ---------------------------------------------------------------

def test_grid_cells_tile_the_mask_exactly_once():
    mask = np.random.default_rng(1).random((37, 53)) > 0.7
    assert cell_side(10, 16) == 47
    for offset in ((0, 0), (4, 4), (5, 11)):
        cover = np.zeros(mask.shape, int)
        for x0, y0, x1, y1 in grid_cells(mask, 9, offset):
            cover[y0:y1, x0:x1] += 1
        assert (cover[mask] == 1).all() and cover.max() == 1


def test_query_render_prefix_and_ownership():
    image = Image.new("RGB", (40, 30), (10, 20, 30))
    q = render(image, (10, 5, 20, 15), 3, 6.0)
    assert q.image.size == (96, 96) and q.to_image(0.5, 0.5) == pytest.approx((15, 10))
    arr = np.asarray(q.image)
    assert not (arr[18:78, 18:78] == OUTLINE).all(-1).any() and (arr == OUTLINE).all(-1).any()
    assert tuple(np.asarray(render(image, (0, 0, 10, 10), 4, 2.0, outline=False).image)[0, 0]) == (128, 128, 128)
    im = Image.new("RGB", (8, 8))
    blocks = prefix("core", [im, im], [im])
    assert [b.get("cache_control") is not None for b in blocks].count(True) == 1 and "cache_control" in blocks[-1]
    q = render(Image.new("RGB", (40, 30)), (10, 5, 20, 15), 5, 4.0)
    text = json.dumps({"points": [{"x": 0.5, "y": 0.5}, {"x": 0.05, "y": 0.05}]})
    core, allm = interpret(text, "end_turn", q, "core"), interpret(text, "end_turn", q, "all")
    assert core["count"] == 2 and allm["count"] == 1 and core["n_in_core"] == 1
    for args in ((text, "max_tokens", q, "core"), ('{"points": [{"x": 1.5, "y": 0}]}', "end_turn", q, "core")):
        with pytest.raises(ValueError):
            interpret(*args)


def test_reliable_range_and_condition_choice():
    assert reliable_range([1, 2, 5, 10, 20], {1: 0, 2: 0.5, 5: 1, 10: 0.9, 20: 3}, 1, 0.1) == 10
    assert reliable_range([1, 2], {1: 2, 2: 0}, 1, 0.1) is None
    lv = {"1": {"mae": 0.5}, "2": {"mae": 0.5}, "5": {"mae": 2.0}}
    groups = [{"model": "m", "mode": "core", "exemplars": "none", "K": 2, "levels": lv},
              {"model": "m", "mode": "all", "exemplars": "none", "K": 2, "levels": {**lv, "1": {"mae": 0.0}}},
              {"model": "m", "mode": "all", "exemplars": "pos_neg", "K": None, "levels": lv}]
    assert select(groups, "m")["mode"] == "all" and select(groups, "x") is None


# --- counting calls ------------------------------------------------------------------------------

class PointClient:
    """Answers with n centre points (or a count); call ids in `invalid` get prose; failures raise."""

    def __init__(self, n=2, invalid=(), failures=()):
        self.n, self.invalid, self.failures, self.seen = n, set(invalid), list(failures), []

    def request(self, content, schema, model, cfg, raw_path, call_id):
        self.seen.append(call_id)
        if self.failures:
            raise self.failures.pop(0)
        if call_id in self.invalid:
            return "about three", "end_turn"
        if "count" in schema["properties"]:
            return json.dumps({"count": 7}), "end_turn"
        return json.dumps({"points": [{"x": 0.5, "y": 0.5}] * self.n}), "end_turn"


def _error(status=None, kind=None):
    err = RuntimeError("secret details")
    err.status_code = status
    err.body = {"error": {"type": kind, "message": "secret details"}}
    return err


def test_run_jobs_invalid_budget_retries_and_errors(tmp_path):
    (tmp_path / "calls.jsonl").touch()
    q = render(Image.new("RGB", (20, 20)), (5, 5, 10, 10), 2, 2.0)
    jobs = [{"call_id": f"c{i}", "shared": [], "query": q, "mode": "core", "schema": POINTS_SCHEMA} for i in range(3)]

    def go(client, cap=1.0, workers=1):
        rows, naps = [], []
        return run_jobs(client, Budget(tmp_path, cap), MODEL, {"max_tokens": 10}, jobs, tmp_path, workers,
                        rows.append, sleep=naps.append), rows, naps

    reason, rows, _ = go(PointClient(invalid={"c1"}), workers=2)
    assert reason is None and sorted(r["status"] for r in rows) == ["invalid", "ok", "ok"]
    reason, rows, _ = go(PointClient(), cap=1e-9)
    assert reason and all(r["status"] == "skipped" for r in rows)
    reason, rows, naps = go(PointClient(failures=[_error(429), _error(529)]))
    assert reason is None and rows[0]["attempts"] == 3 and len(naps) == 2 and "error_type" not in rows[0]
    reason, rows, _ = go(PointClient(failures=[_error(400, "invalid_request_error")]))
    assert rows[0]["status"] == "error" and rows[0]["api_error_type"] == "invalid_request_error"
    assert "secret" not in json.dumps(rows) and "invalid_request_error" in reason
    assert all(r["status"] == "skipped" for r in rows[1:])


def _git_repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "t"],
                   check=True)
    (tmp_path / "src" / "cmb").mkdir(parents=True)


def test_aggregate_uses_median_and_reports_missing():
    def row(cell, trial, count, status="ok"):
        return {"condition": "c", "offset": "a", "cell": cell, "trial": trial, "count": count, "status": status,
                "mode": "core", "points": [{"x": 1, "y": 1, "in_core": True}] * count}
    rows = [row(0, 0, 3), row(0, 1, 5), row(0, 2, 4), row(1, 0, 0, "invalid")]
    agg = aggregate(rows, {("c", "a"): [(0, 0, 1, 1), (1, 0, 2, 1)]})["c|a"]
    assert agg["total_median_cells"] == 4 and agg["n_cells_missing"] == 1 and agg["complete_trial_totals"] == []
    assert len(agg["points"]) == 4


def test_run_count_end_to_end(tmp_path, monkeypatch):
    _git_repo(tmp_path, monkeypatch)
    Image.new("RGB", (64, 48), (90, 90, 90)).save(tmp_path / "img.png")
    loc = tmp_path / "loc"
    (loc / "exemplars").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(loc / "exemplars" / "pos_0.png")
    mask = np.zeros((48, 64), bool)
    mask[10:30, 10:40] = True
    np.savez(loc / "mask.npz", mask=mask, spacing=8)
    (loc / "locate.json").write_text("{}")
    m = MODEL["id"]
    cfg = {"image": "img.png", "output_root": str(tmp_path / "out"), "budget_usd": 1, "workers": 2,
           "max_tokens": 10, "effort": "high", "margin_ratio": 0.75, "ball_px": 32, "models": [MODEL],
           "conditions": [{"name": "main", "model": m, "K": 4, "exemplars": "pos", "mode": "core",
                           "offsets": ["a", "b"], "trials": 2},
                          {"name": "whole", "model": m, "K": None, "exemplars": "none", "mode": "count", "dim": True,
                           "offsets": ["a"], "trials": 1},
                          {"name": "nomask", "model": m, "K": 4, "exemplars": "none", "mode": "all", "mask": "none",
                           "offsets": ["a"], "trials": 1}]}
    out = run_count(cfg, loc, client=PointClient(n=1))
    agg = json.loads((out / "metrics.json").read_text())["aggregate"]
    assert agg["main|a"]["n_cells_missing"] == 0 and agg["main|a"]["total_median_cells"] == agg["main|a"]["n_cells"]
    assert agg["whole|a"]["n_cells"] == 1 and agg["whole|a"]["total_median_cells"] == 7
    assert agg["nomask|a"]["n_cells"] > agg["main|a"]["n_cells"] and (out / "annotated.png").exists()


# --- propose -> verify ---------------------------------------------------------------------------

def test_matching_merging_rules_and_scoring():
    a = [{"x": 0, "y": 0}, {"x": 10, "y": 0}, {"x": 50, "y": 50}]
    assert match(a, [{"x": 1, "y": 0}, {"x": 2, "y": 0}, {"x": 100, "y": 100}], 5) == [(0, 0)] and match(a, [], 5) == []
    pts = [{"x": 0, "y": 0, "counter": "a"}, {"x": 6, "y": 0, "counter": "a"}, {"x": 0.5, "y": 0, "counter": "a"},
           {"x": 1, "y": 0, "counter": "b"}, {"x": 5, "y": 0, "counter": "b"}]
    assert all(sorted(c["counters"]) == ["a", "b"] for c in merge(pts, 8, 2)) and len(merge(pts, 8, 2)) == 2
    fam = rules([{"name": "x", "passes": ["x"]}, {"name": "xy", "passes": ["x", "y"]}], ["v"])
    assert len(fam) == (1 + 2) * 2 and {rule_name(r) for r in fam} >= {"x", "xy 1/2", "xy 2/2 | v"}
    by = {rule_name(r): r for r in fam}
    cl = [{"x": 0, "y": 0, "counters": ["x", "y"]}, {"x": 9, "y": 0, "counters": ["y"]}]
    assert accept(cl, by["xy 2/2"]) == [0] and accept(cl, by["xy 1/2 | v"], {"v": {0: "not_ball", 1: "baseball"}}) == [1]
    gt = [{"x": 0, "y": 0, "diameter": 10}, {"x": 40, "y": 0, "diameter": 10}]
    assert score_gt(cl, gt) == (1, 1, 1)
    assert score_gt(cl, gt, [{"x": 9, "y": 0, "diameter": 10}]) == (1, 0, 1)  # a mark on a hidden ball is no error


def _rules_cfg(tmp_path, **extra):
    Image.new("RGB", (64, 48)).save(tmp_path / "img.png")
    (tmp_path / "loc").mkdir()
    np.savez(tmp_path / "loc" / "mask.npz", spacing=8)
    (tmp_path / "lpc").mkdir()
    trials = [{"condition": "c", "offset": "a", "trial": 0, "status": "ok", "mode": "core",
               "points": [{"x": 10, "y": 10, "in_core": True}, {"x": 40, "y": 30, "in_core": True}]},
              {"condition": "d", "offset": "a", "trial": 0, "status": "ok", "mode": "all",
               "points": [{"x": 11, "y": 10, "in_core": True}, {"x": 60, "y": 5, "in_core": False}]}]
    (tmp_path / "lpc" / "metrics.json").write_text(json.dumps({"trials": trials}))
    e = {"budget_usd": 1, "workers": 1, "radius_ratio": 0.5, "dup_ratio": 0.2, "crop_ratio": 2.5, "wide_ratio": 6,
         "tile_px": 20, "sheet_size": 4, "sheet_cols": 2, "context_sheet_size": 2, "context_sheet_cols": 2,
         "groups": [{"name": "x", "passes": ["x"]}, {"name": "xy", "passes": ["x", "y"]}],
         "verifiers": [{"name": "vt", "id": MODEL["id"], "view": "tight"},
                       {"name": "vc", "id": MODEL["id"], "view": "context"}], **extra}
    return {"image": "img.png", "output_root": str(tmp_path / "out"), "max_tokens": 10, "effort": "high", "ensemble": e}


def test_answer_count_equals_its_marks(tmp_path, monkeypatch):
    _git_repo(tmp_path, monkeypatch)
    run = str(tmp_path / "lpc")
    cfg = _rules_cfg(tmp_path, locate_run=str(tmp_path / "loc"), selection_run=str(tmp_path / "sel"),
                     target_passes={"x": {"run": run, "condition": "c", "offset": "a"},
                                    "y": {"run": run, "condition": "d", "offset": "a"}})
    (tmp_path / "sel").mkdir()
    (tmp_path / "sel" / "selection.json").write_text(json.dumps(
        {"selected": {"group": "xy", "passes": ["x", "y"], "min_votes": 1, "verifier": "vt"}}))
    out = run_target(cfg, client=LabelClient(2, {"vt": 4, "vc": 2}, {"vt": {1}}))
    m = json.loads((out / "metrics.json").read_text())
    det = json.loads((out / "detections.json").read_text())
    assert m["n_candidates"] == 2 and m["family"]["xy 1/2"] == 2 and m["family"]["xy 2/2"] == 1
    assert m["answer"]["rule"] == "xy 1/2 | vt" and m["answer"]["count"] == len(det["points"]) == 1
    assert (out / "annotated.png").exists()


def test_scene_selection_scores_rules_against_ground_truth(tmp_path, monkeypatch):
    _git_repo(tmp_path, monkeypatch)
    cfg = _rules_cfg(tmp_path, scenes_run=str(tmp_path / "scenes"),
                     scene_passes={"x": {"condition": "c", "offset": "a"}, "y": {"condition": "d", "offset": "a"}})
    balls = [{"kind": "baseball", "x": 10, "y": 10, "diameter": 8, "visible": 1.0},
             {"kind": "baseball", "x": 40, "y": 30, "diameter": 8, "visible": 0.9}]
    (tmp_path / "gt.json").write_text(json.dumps({"items": balls, "gt": balls}))
    (tmp_path / "scenes").mkdir()
    (tmp_path / "scenes" / "scenes.json").write_text(json.dumps({"0": {
        "image": str(tmp_path / "img.png"), "gt": str(tmp_path / "gt.json"), "locate": str(tmp_path / "loc"),
        "lpc": str(tmp_path / "lpc"), "n_gt": 2}}))
    out = run_select(cfg, client=LabelClient(2, {"vt": 4, "vc": 2}, {"vt": {1}}))
    sel = json.loads((out / "selection.json").read_text())
    res = {r["name"]: r for r in sel["results"]}
    assert (res["xy 1/2"]["tp"], res["xy 1/2"]["fp"], res["xy 1/2"]["fn"]) == (2, 0, 0)
    assert (res["xy 1/2 | vt"]["tp"], res["xy 1/2 | vt"]["fn"]) == (1, 1)
    # F1 ties at 1.0 go to fewer passes, then to no verification
    assert sel["selected"] == {"group": "x", "passes": ["x"], "min_votes": 1, "verifier": None}
