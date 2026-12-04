"""Shared hosted client: raw responses and accounting persisted before parsing."""
import base64
import json
import threading
import time

from .prompts import PROMPTS, schema

_LEDGER_LOCK = threading.Lock()

# Standard API rates in USD per million tokens, checked 2026-12-01
# (https://platform.claude.com/docs/en/about-claude/pricing).
PRICES = {
    "claude-opus-5-5": {"input_tokens": 4, "output_tokens": 20,
                        "cache_creation_input_tokens": 5, "cache_read_input_tokens": 0.2},
    "claude-haiku-5-5": {"input_tokens": 0.1, "output_tokens": 0.5,
                         "cache_creation_input_tokens": 0.125, "cache_read_input_tokens": 0.01},
}


def rates(model):
    return PRICES[model["id"]]


def image_block(png, cache=False):
    block = {"type": "image", "source": {"type": "base64", "media_type": "image/png",
             "data": base64.b64encode(png).decode("ascii")}}
    if cache:
        block["cache_control"] = {"type": "ephemeral"}
    return block


def text_block(text, cache=False):
    block = {"type": "text", "text": text}
    if cache:
        block["cache_control"] = {"type": "ephemeral"}
    return block


def api_error_type(exc):
    """The API's error category (e.g. rate_limit_error), never the message or request details."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        return body["error"].get("type")
    return None


class ClaudeClient:
    def __init__(self, ledger, client=None):
        if client is None:
            from anthropic import Anthropic
            # Disable hidden retries: each attempted request must be auditable. Ask for gzip only:
            # brotli/zstd error bodies fail to decode in this image (TypeError in httpx), which
            # hides the API's error type.
            client = Anthropic(max_retries=0, timeout=600, default_headers={"Accept-Encoding": "gzip, deflate"})
        self.client = client
        self.ledger = ledger

    def count(self, image, model, style, config, raw_path, call_id):
        content = [image_block(image), text_block(PROMPTS[style])]
        return self.request(content, schema(style), model, config, raw_path, call_id)

    def request(self, content, json_schema, model, config, raw_path, call_id):
        """One structured-output request; returns (text, stop_reason). Thread-safe ledger."""
        start = time.perf_counter()
        record = {"call_id": call_id, "model": model["id"], "usage": None, "usd": None}
        try:
            with self.client.messages.stream(
                model=model["id"], max_tokens=config["max_tokens"],
                thinking={"type": "adaptive"},
                output_config={"effort": config["effort"],
                               "format": {"type": "json_schema", "schema": json_schema}},
                messages=[{"role": "user", "content": content}],
            ) as stream:
                response = stream.get_final_message()
            raw = response.model_dump(mode="json")
            raw_path.write_text(json.dumps(raw, indent=2))
            usage = raw["usage"]
            price = rates(model)
            record["usage"] = usage
            record["usd"] = sum((usage.get(k) or 0) * price[k] / 1e6 for k in price)
            record["status"] = "received"
            return "".join(b["text"] for b in raw["content"] if b["type"] == "text"), raw["stop_reason"]
        except Exception as exc:
            # Exception bodies may contain request details; persist only safe metadata.
            record.update(status="error", error_type=type(exc).__name__,
                          http_status=getattr(exc, "status_code", None), api_error_type=api_error_type(exc))
            raise
        finally:
            record["seconds"] = time.perf_counter() - start
            with _LEDGER_LOCK, self.ledger.open("a") as f:
                f.write(json.dumps(record) + "\n")
