"""Reject ambiguous/truncated answers instead of guessing a count."""
import json
import math


def _count(value):
    if type(value) is not int or value < 0:
        raise ValueError("count must be a nonnegative integer")
    return value


def parse(text, style):
    text = text.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    if style == "point_listing":
        points = data["points"]
        if not isinstance(points, list):
            raise ValueError("points must be a list")
        for point in points:
            for axis in ("x", "y"):
                v = point[axis]
                if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1:
                    raise ValueError("coordinates must be finite and normalized")
        # Preserve repeated coordinates: do not silently edit model enumerations.
        return {"count": len(points), "points": points,
                "duplicate_points": len(points) - len({(p['x'], p['y']) for p in points})}
    if style not in ("plain", "structured_reasoning"):
        raise ValueError("Unknown prompt style")
    result = {"count": _count(data["count"])}
    if style == "structured_reasoning":
        regions = data["regions"]
        if not isinstance(regions, list):
            raise ValueError("regions must be a list")
        total = sum(_count(r["count"]) for r in regions)
        result.update(regions=regions, region_sum=total, region_sum_matches=total == result["count"])
    return result
