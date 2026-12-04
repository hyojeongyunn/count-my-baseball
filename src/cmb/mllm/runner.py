"""Direct questions: each model is asked how many baseballs the whole image holds."""
import io
import json
import statistics
import time

from PIL import Image, ImageDraw

from ..runlog import Budget, log, make_run, write_cost
from .claude import ClaudeClient
from .parse import parse
from .prompts import PROMPTS


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["model"], row["style"]), []).append(row)
    result = []
    for (model, style), trials in groups.items():
        counts = [r["count"] for r in trials if r["status"] == "ok"]
        result.append({"model": model, "style": style, "n_attempted": len(trials),
            "n_valid": len(counts), "counts": counts,
            "mean": statistics.mean(counts) if counts else None,
            "std_sample": statistics.stdev(counts) if len(counts) > 1 else None,
            "multiple_of_5_rate": sum(n % 5 == 0 for n in counts) / len(counts) if counts else None,
            "multiple_of_10_rate": sum(n % 10 == 0 for n in counts) / len(counts) if counts else None})
    return result


def run(config, client_factory=None):
    """Ask every model every prompt style `n_runs` times; invalid answers stay invalid."""
    for style in config["prompts"]:
        if style not in PROMPTS:
            raise ValueError(f"Unknown prompt: {style}")
    picture = Image.open(config["image"]).convert("RGB")
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    image = buffer.getvalue()
    out = make_run(dict(config, prompt_text={s: PROMPTS[s] for s in config["prompts"]}), "direct",
                   inputs=[config["image"]])
    picture.save(out / "annotated.png")  # no detector boxes; point lists are drawn per trial in raw/
    budget = Budget(out, config["budget_usd"])
    rows, detections = [], []

    def save():
        (out / "metrics.json").write_text(json.dumps(
            {"groups": summarize(rows), "trials": rows, "ground_truth": config.get("ground_truth")}, indent=2))
        (out / "detections.json").write_text(json.dumps(
            {"kind": "model_reported_points_not_detector_boxes", "trials": detections}, indent=2))
        write_cost(out)

    save()
    for model in config["models"]:
        client = client_factory(out / "calls.jsonl") if client_factory else ClaudeClient(out / "calls.jsonl")
        for style in config["prompts"]:
            for repeat in range(config["n_runs"]):
                call_id = f"{model['id']}_{style}_{repeat}"
                row = {"model": model["id"], "style": style, "repeat": repeat, "call_id": call_id}
                reserved = budget.reserve(model, config["max_tokens"])
                start = time.perf_counter()
                fatal = False
                try:
                    text, stop = client.count(image, model, style, config, out / "raw" / f"{call_id}.json", call_id)
                    row["stop_reason"] = stop
                    if stop != "end_turn":
                        raise ValueError("Incomplete or refused response")
                    parsed = parse(text, style)
                    row.update(parsed, status="ok")
                    if "points" in parsed:
                        detections.append({"call_id": call_id, "points": parsed["points"]})
                        overlay = picture.copy()
                        draw = ImageDraw.Draw(overlay)
                        for p in parsed["points"]:
                            x, y = p["x"] * picture.width, p["y"] * picture.height
                            draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline="red", width=1)
                        overlay.save(out / "raw" / f"{call_id}.png")
                except (ValueError, KeyError, TypeError) as exc:
                    row.update(status="invalid", error_type=type(exc).__name__)
                except Exception as exc:
                    row.update(status="error", error_type=type(exc).__name__,
                               http_status=getattr(exc, "status_code", None))
                    fatal = True
                finally:
                    budget.release(reserved)
                row["seconds"] = time.perf_counter() - start
                rows.append(row)
                save()
                log(out, f"{call_id}: {row['status']} count={row.get('count')}")
                if fatal:
                    raise RuntimeError(f"Backend failed ({row['error_type']}); artifacts: {out}") from None
    return out
