"""One cell request: instruction + optional exemplars (cached prefix) + query image."""
import io

from ..mllm.claude import image_block, text_block
from ..mllm.parse import parse
from ..partition.cells import inside
from .prompts import CELL, COORDS, DEFINITION, NEGATIVE_INTRO, POSITIVE_INTRO, QUERY_INTRO


def png(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def prefix(mode, positives=(), negatives=()):
    """Content shared by every cell of a run; the last block carries the cache breakpoint."""
    blocks = [text_block(" ".join([CELL[mode], DEFINITION] + ([] if mode == "count" else [COORDS])))]
    if positives:
        blocks.append(text_block(POSITIVE_INTRO))
        blocks += [image_block(png(im)) for im in positives]
    if negatives:
        blocks.append(text_block(NEGATIVE_INTRO))
        blocks += [image_block(png(im)) for im in negatives]
    if len(blocks) > 1:
        blocks[-1] = dict(blocks[-1], cache_control={"type": "ephemeral"})
    return blocks


def content(shared, query):
    return list(shared) + [text_block(QUERY_INTRO), image_block(query.png())]


def interpret(text, stop_reason, query, mode):
    """Strictly parse the answer; map points to original pixels and apply core ownership."""
    if stop_reason != "end_turn":
        raise ValueError(f"Incomplete or refused response ({stop_reason})")
    if mode == "count":
        n = parse(text, "plain")["count"]
        return {"count": n, "n_listed": None, "n_in_core": None, "duplicate_points": None, "points": []}
    parsed = parse(text, "point_listing")
    points = []
    for p in parsed["points"]:
        x, y = query.to_image(p["x"], p["y"])
        points.append({"x": x, "y": y, "in_core": inside(query.core, x, y)})
    n_core = sum(p["in_core"] for p in points)
    # "core" mode trusts the model's own ownership judgement; "all" mode keeps core points only
    count = len(points) if mode == "core" else n_core
    return {"count": count, "n_listed": len(points), "n_in_core": n_core,
            "duplicate_points": parsed["duplicate_points"], "points": points}
