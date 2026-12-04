"""Direct-question prompts and their response schemas."""

PROMPTS = {
    "plain": 'How many baseballs are in this image? Return JSON with one integer field "count".',
    "structured_reasoning": (
        'Count the baseballs region by region without double-counting. Return JSON with '
        '"regions": [{"name": "region description", "count": integer}], and "count": integer total.'
    ),
    "point_listing": (
        'Locate each visible baseball once. Return JSON with "points": [{"x": number, '
        '"y": number}]. Use normalized coordinates from 0 to 1, origin at the top left. '
        'Do not return a separate count; the number of listed points is the count.'
    ),
}


def schema(style):
    integer = {"type": "integer"}
    if style == "plain":
        props = {"count": integer}
    elif style == "structured_reasoning":
        props = {"regions": {"type": "array", "items": {
            "type": "object", "properties": {"name": {"type": "string"}, "count": integer},
            "required": ["name", "count"], "additionalProperties": False}}, "count": integer}
    elif style == "point_listing":
        props = {"points": {"type": "array", "items": {
            "type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
            "required": ["x", "y"], "additionalProperties": False}}}
    else:
        raise ValueError(f"Unknown prompt style: {style}")
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
