"""Run many hosted cell requests concurrently under the budget guard, with per-call records."""
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..mllm.claude import api_error_type
from .query import content, interpret

TRANSIENT_STATUS = {429, 500, 502, 503, 504, 529}
TRANSIENT_TYPES = {"rate_limit_error", "overloaded_error", "api_error"}


def transient(exc):
    """Rate limits and server-side failures: worth waiting for. Anything else stops the run."""
    return getattr(exc, "status_code", None) in TRANSIENT_STATUS or api_error_type(exc) in TRANSIENT_TYPES


def run_jobs(client, budget, model, cfg, jobs, raw_dir, workers, on_result, max_retries=4, sleep=time.sleep):
    """jobs: dicts with call_id, shared (prefix blocks), query, mode (+ any metadata).

    Transient API errors (rate limit, overload, 5xx) are retried with backoff up to `max_retries`
    times; every attempt is in the cost ledger. Invalid answers are recorded as invalid, never
    repaired or re-asked. Any other error, or a budget refusal, stops new work.
    """
    stop = {"reason": None}

    def one(job):
        row = job_meta(job)
        start = time.perf_counter()
        for attempt in range(max_retries + 1):
            if stop["reason"]:
                return dict(row, status="skipped")
            try:
                reserved = budget.reserve(model, cfg["max_tokens"])
            except RuntimeError as exc:
                stop["reason"] = str(exc)
                return dict(row, status="skipped")
            try:
                text, stop_reason = client.request(content(job["shared"], job["query"]), job["schema"], model, cfg,
                                                   raw_dir / f"{job['call_id']}.json", job["call_id"])
                break
            except Exception as exc:
                row.update(status="error", error_type=type(exc).__name__, attempts=attempt + 1,
                           http_status=getattr(exc, "status_code", None), api_error_type=api_error_type(exc))
                if not transient(exc) or attempt == max_retries:
                    stop["reason"] = f"{type(exc).__name__} {row['http_status']} {row['api_error_type']}"
                    row["seconds"] = time.perf_counter() - start
                    return row
            finally:
                budget.release(reserved)
            sleep(min(120, 15 * 2 ** attempt) * random.uniform(0.8, 1.2))
        for key in ("error_type", "http_status", "api_error_type"):
            row.pop(key, None)
        row.update(attempts=attempt + 1, stop_reason=stop_reason)
        try:
            row.update(interpret(text, stop_reason, job["query"], job["mode"]), status="ok")
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:  # the answer, not the call
            row.update(status="invalid", error_type=type(exc).__name__)
        row["seconds"] = time.perf_counter() - start
        return row

    if not jobs:
        return None
    # The first request runs alone so it writes the shared-prefix cache that the rest read.
    on_result(one(jobs[0]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, job) for job in jobs[1:]]
        for fut in as_completed(futures):
            on_result(fut.result())
    return stop["reason"]


def job_meta(job):
    return {k: v for k, v in job.items() if k not in ("shared", "query", "schema")}
