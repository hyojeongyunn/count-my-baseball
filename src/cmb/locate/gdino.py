"""LVLM-Count-style target area: GroundingDINO boxes for the class name at a very low threshold.

LVLM-Count (arXiv 2412.00686) finds the area to count with GroundingDINO at a low threshold so
that no relevant region is missed, then counts per sub-image and sums. Here the area is the union
of the boxes; the sub-images are the same uniform grid LPC uses (no A* object-aware cuts), and
each sub-image is asked for a number (mode "count", no context margin, no ownership).
"""
import json

import numpy as np
import torch
from PIL import Image

from ..runlog import log, make_run


def boxes(image, prompt, model_id, threshold, text_threshold, device="cpu"):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    res = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, threshold=threshold, text_threshold=text_threshold,
        target_sizes=[image.size[::-1]])[0]
    return res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()


def area_mask(size, bxs):
    w, h = size
    mask = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in bxs:
        mask[max(int(y0), 0):min(int(np.ceil(y1)), h), max(int(x0), 0):min(int(np.ceil(x1)), w)] = True
    return mask


def run(cfg):
    g = cfg["gdino"]
    out = make_run(cfg, "gdino", inputs=[cfg["image"]])
    image = Image.open(cfg["image"]).convert("RGB")
    bxs, scores = boxes(image, g["prompt"], g["model"], g["box_threshold"], g["text_threshold"])
    mask = area_mask(image.size, bxs)
    np.savez_compressed(out / "mask.npz", mask=mask, boxes=bxs, scores=scores)
    (out / "boxes.json").write_text(json.dumps({"boxes": bxs.tolist(), "scores": scores.tolist()}))
    shown = np.where(mask[..., None], np.asarray(image, np.float32), np.asarray(image, np.float32) * 0.3 + 20)
    Image.fromarray(shown.astype(np.uint8)).save(out / "annotated.png")
    log(out, f"GroundingDINO {g['model']} '{g['prompt']}' thr {g['box_threshold']}: {len(bxs)} boxes, "
             f"area {mask.mean():.1%}")
    return out
