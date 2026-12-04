"""Fixed prompts and response schemas for cell counting and exemplar labelling."""

DEFINITION = (
    "A baseball is a white or cream leather ball with red stitching. Count a baseball if any part "
    "of it is visible, also when other balls or objects cover part of it. Tennis balls, golf balls, "
    "softballs, basketballs and other balls are not baseballs."
)

CELL = {
    # instructed ownership: the model marks only balls whose centre lies in the outlined core
    "core": (
        "The query image is an enlarged crop of a larger illustration. A magenta rectangle marks the "
        "counting cell. Mark every baseball whose centre lies inside the magenta rectangle with one "
        "point at the centre of the ball. Mark each baseball exactly once. Do not mark baseballs whose "
        "centre lies outside the rectangle. If there is no such baseball, return an empty list."
    ),
    # geometric ownership: the model marks every baseball, the core filter is applied afterwards
    "all": (
        "The query image is an enlarged crop of a larger illustration. Mark every baseball visible in "
        "the query image with one point at the centre of the ball, including baseballs cut by the "
        "image border. Mark each baseball exactly once. If there is no baseball, return an empty list."
    ),
    # direct question on the (masked) query image: a number, no points
    "count": (
        "How many baseballs are visible in the query image? Darkened areas, if any, may be ignored. "
        'Return JSON with one integer field "count".'
    ),
}

COORDS = ('Return JSON with "points": [{"x": number, "y": number}] in coordinates normalized to the '
          "query image, from 0 to 1, origin at the top left.")

POSITIVE_INTRO = "Examples of baseballs, cropped from the same kind of image:"
NEGATIVE_INTRO = "Examples of objects that are NOT baseballs, cropped from the same kind of image:"
QUERY_INTRO = "Query image:"

LABELS = ("baseball", "tennis_ball", "golf_ball", "softball", "basketball", "other_ball", "not_ball")

LABEL_PROMPT = (
    "Each numbered tile in this sheet is an enlarged crop of an illustration. Four short magenta "
    "ticks on the tile border point at the tile centre. For every tile, name the object at the "
    "exact tile centre: " + ", ".join(LABELS) + ". " + DEFINITION + ' Return JSON with "labels": '
    '[{"index": integer, "label": string}] with exactly one entry per tile.'
)

# verification with context: each tile shows a wide view and a close-up of the same location, so
# that small, distant balls whose stitching is not drawn can be judged against their neighbours
CONTEXT_LABEL_PROMPT = (
    "Each numbered tile in this sheet shows one location of an illustration twice: on the left a "
    "wide view, on the right an enlarged close-up of the same location. Magenta marks point at the "
    "location, which is the centre of both views. For every tile, name the object at that location: "
    + ", ".join(LABELS) + ". " + DEFINITION + " Distant objects are drawn small, and their markings "
    "can be too small to see; then decide from the wide view, by comparing the object with the "
    "objects grouped with it and with clearly drawn balls nearby. Return JSON with \"labels\": "
    '[{"index": integer, "label": string}] with exactly one entry per tile.'
)

POINTS_SCHEMA = {
    "type": "object",
    "properties": {"points": {"type": "array", "items": {
        "type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
        "required": ["x", "y"], "additionalProperties": False}}},
    "required": ["points"], "additionalProperties": False,
}

COUNT_SCHEMA = {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"],
                "additionalProperties": False}

LABELS_SCHEMA = {
    "type": "object",
    "properties": {"labels": {"type": "array", "items": {
        "type": "object",
        "properties": {"index": {"type": "integer"}, "label": {"type": "string", "enum": list(LABELS)}},
        "required": ["index", "label"], "additionalProperties": False}}},
    "required": ["labels"], "additionalProperties": False,
}
