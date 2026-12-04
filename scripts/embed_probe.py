"""Localisation probe: sliding-window embeddings on three regions of the target.

Usage: python scripts/embed_probe.py OUT_DIR
Embeds a 16-px window every 2 px with Qwen3-VL-Embedding-2B (fp16, model snapshot
9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda) and writes OUT_DIR/qwen3emb_<region>.npz with the
window grid, the window embeddings and the text embeddings of PROMPTS. No thresholds or labels
live here; scripts/figures/terrain.py and cmb.locate.terrain analyse the files. The model needs
the helper module `qwen3_vl_embedding.py` distributed with it by its authors; set QWEN_HELPER to
its local path.
"""
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMAGE = "data/target/baseball_image.jpeg"
REGIONS = {  # x0, y0, x1, y1 in original pixels
    "pile": (80, 430, 272, 542),
    "mixed": (790, 290, 982, 402),
    "buckets": (0, 90, 192, 202),
}
WIN, STRIDE = 16, 2
PROMPTS = ["a baseball", "a tennis ball", "a golf ball", "a softball", "a volleyball",
           "a basketball", "a soccer ball", "a metal bucket", "wooden planks", "a rope"]
QWEN_HELPER = os.environ.get("QWEN_HELPER", "outputs/probe_terrain/dl_qwen_embed/qwen3_vl_embedding.py")


def window_grid(box):
    x0, y0, x1, y1 = box
    xs = np.arange(x0, x1, STRIDE)
    ys = np.arange(y0, y1, STRIDE)
    return xs, ys


def crops(img, box, size):
    xs, ys = window_grid(box)
    out = []
    for cy in ys:
        for cx in xs:
            c = img.crop((cx - WIN // 2, cy - WIN // 2, cx + WIN // 2, cy + WIN // 2))
            out.append(c.resize((size, size), Image.BICUBIC))
    return xs, ys, out


def batched(items, n):
    for i in range(0, len(items), n):
        yield items[i:i + n]


def run_qwen3emb(img, out):
    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding", QWEN_HELPER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    emb = mod.Qwen3VLEmbedder("Qwen/Qwen3-VL-Embedding-2B", torch_dtype=torch.float16, attn_implementation="sdpa")
    temb = emb.process([{"text": p, "instruction": "Find an image crop that shows this object."} for p in PROMPTS])
    temb = temb.float().cpu().numpy()
    assert np.isfinite(temb).all()
    for region, box in REGIONS.items():
        xs, ys, ims = crops(img, box, 224)
        embs = []
        t0 = time.time()
        for b in batched(ims, 48):
            e = emb.process([{"image": im} for im in b])
            embs.append(e.float().cpu().numpy())
        e = np.concatenate(embs)
        assert np.isfinite(e).all()
        np.savez(out / f"qwen3emb_{region}.npz", xs=xs, ys=ys, emb=e.astype(np.float16), temb=temb,
                 prompts=np.array(PROMPTS))
        print(region, e.shape, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    run_qwen3emb(Image.open(IMAGE).convert("RGB"), out)
