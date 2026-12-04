import json
import subprocess
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from cmb.mllm.claude import ClaudeClient
from cmb.mllm.parse import parse
from cmb.mllm.prompts import PROMPTS, schema
from cmb.mllm.runner import run, summarize


def test_parse_is_strict():
    assert all(schema(style)["required"] for style in PROMPTS)
    for text in ('{"count": true}', '{"count": -1}', "about 400", '{"count": 1.5}'):
        with pytest.raises(ValueError):
            parse(text, "plain")
    result = parse('{"points": [{"x": 0.2, "y": 0.3}, {"x": 0.2, "y": 0.3}]}', "point_listing")
    assert result["count"] == 2 and result["duplicate_points"] == 1
    assert not parse('{"regions": [{"name": "left", "count": 3}], "count": 8}', "structured_reasoning")["region_sum_matches"]
    with pytest.raises(ValueError):
        parse('{"points": [{"x": 2, "y": 0}]}', "point_listing")


def test_summary_statistics():
    rows = [dict(model="m", style="plain", status="ok", count=n) for n in [10, 12]]
    group = summarize(rows + [dict(model="m", style="plain", status="invalid")])[0]
    assert group["mean"] == 11 and group["n_valid"] == 2 and group["multiple_of_10_rate"] == 0.5
    assert group["std_sample"] == pytest.approx(2 ** 0.5)


def test_client_ledger_prices_answers_and_hides_errors(tmp_path):
    raw = {"content": [{"type": "text", "text": '{"count": 2}'}], "stop_reason": "end_turn",
           "usage": {"input_tokens": 100, "output_tokens": 20}}
    final = SimpleNamespace(model_dump=lambda **kw: raw)
    ok = SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: nullcontext(SimpleNamespace(get_final_message=lambda: final))))
    model, cfg = {"id": "claude-opus-5-5"}, {"max_tokens": 100, "effort": "high"}
    ClaudeClient(tmp_path / "ok.jsonl", ok).count(b"png", model, "plain", cfg, tmp_path / "raw.json", "one")
    assert json.loads((tmp_path / "ok.jsonl").read_text())["usd"] == pytest.approx(0.0008)
    assert json.loads((tmp_path / "raw.json").read_text()) == raw

    def broken(**kw):
        raise ConnectionError("sensitive request detail")
    with pytest.raises(ConnectionError):
        ClaudeClient(tmp_path / "err.jsonl", SimpleNamespace(messages=SimpleNamespace(stream=broken))).count(
            b"png", model, "plain", cfg, tmp_path / "raw2.json", "two")
    record = json.loads((tmp_path / "err.jsonl").read_text())
    assert record["usd"] is None and record["error_type"] == "ConnectionError"
    assert "sensitive" not in (tmp_path / "err.jsonl").read_text()


class Fake:
    """Answers 3; the trial with repeat 1 is truncated and must not count."""

    def count(self, image, model, style, config, raw_path, call_id):
        return '{"count": 3}', "max_tokens" if call_id.endswith("_1") else "end_turn"


def test_direct_run_writes_every_artifact_and_rejects_truncated_answers(tmp_path):
    image = tmp_path / "tiny.png"
    Image.new("RGB", (8, 8)).save(image)
    config = dict(image=str(image), seed=0, n_runs=3, prompts=["plain"], max_tokens=10, budget_usd=1,
                  output_root=str(tmp_path), models=[dict(id="claude-haiku-5-5")])
    out = run(config, client_factory=lambda ledger: Fake())
    for name in ["config.yaml", "detections.json", "metrics.json", "cost.json", "annotated.png", "log.txt"]:
        assert (out / name).exists()
    group = json.loads((out / "metrics.json").read_text())["groups"][0]
    assert group["counts"] == [3, 3] and group["n_attempted"] == 3


def test_direct_questions_on_scenes_carry_the_exact_count(tmp_path):
    from cmb.count.scenes import run_direct
    index = {}
    for seed, n in (("0", 5), ("1", 9)):
        Image.new("RGB", (16, 9)).save(tmp_path / f"scene_{seed}.jpg")
        index[seed] = {"image": str(tmp_path / f"scene_{seed}.jpg"), "n_gt": n}
    (tmp_path / "scenes").mkdir()
    (tmp_path / "scenes" / "scenes.json").write_text(json.dumps(index))
    direct = dict(seed=0, n_runs=1, prompts=["plain"], max_tokens=10, budget_usd=1, models=[dict(id="claude-haiku-5-5")])
    out = run_direct(dict(seed=0, output_root=str(tmp_path / "out"), scenes_run=str(tmp_path / "scenes"),
                          direct=direct), client_factory=lambda ledger: Fake())
    runs = json.loads((out / "runs.json").read_text())
    for seed, n in (("0", 5), ("1", 9)):
        m = json.loads((Path(runs[seed]["e0"]) / "metrics.json").read_text())
        assert m["ground_truth"] == n == runs[seed]["n_gt"] and m["groups"][0]["counts"] == [3]


def test_cli_lists_the_commands():
    result = subprocess.run(["python", "-m", "cmb", "--help"], capture_output=True, text=True)
    assert result.returncode == 0 and all(c in result.stdout for c in ("direct", "locate", "count", "select", "answer"))
