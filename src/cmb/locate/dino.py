"""Dense DINOv3 patch features over a whole image, computed in tiles with context."""
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DEFAULT_MODEL = "vit_huge_plus_patch16_dinov3.lvd1689m"


def load(name=DEFAULT_MODEL, device=None):
    import timm
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(name, pretrained=True, dynamic_img_size=True).to(device).eval()
    if device == "cuda":
        model = model.half()  # Pascal: fp16 only
    cfg = timm.data.resolve_data_config({}, model=model)
    return model, cfg["mean"], cfg["std"], device


def dense_features(model, mean, std, device, image, scale=4, core=48, margin=8, log=print):
    """L2-normalised patch features, shape (H*scale/P, W*scale/P, C), float32.

    Each tile keeps a `core` x `core` block of patches and sees `margin` extra patches on every
    side, so every kept patch has at least `margin` patches of context.
    """
    p = model.patch_embed.patch_size
    p = p[0] if isinstance(p, (tuple, list)) else p
    big = image.convert("RGB").resize((image.width * scale, image.height * scale), Image.BICUBIC)
    dtype = next(model.parameters()).dtype
    x = torch.from_numpy(np.asarray(big).copy()).permute(2, 0, 1)[None].float() / 255
    x = ((x - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)).to(device, dtype)
    gh, gw = big.height // p, big.width // p
    feat = None
    with torch.no_grad():
        for r0 in range(0, gh, core):
            for c0 in range(0, gw, core):
                t0 = time.time()
                ra, rb = max(r0 - margin, 0), min(r0 + core + margin, gh)
                ca, cb = max(c0 - margin, 0), min(c0 + core + margin, gw)
                tok = model.forward_features(x[:, :, ra * p:rb * p, ca * p:cb * p])[:, model.num_prefix_tokens:]
                f = F.normalize(tok.float(), dim=-1).reshape(rb - ra, cb - ca, -1).cpu().numpy()
                if feat is None:
                    feat = np.zeros((gh, gw, f.shape[-1]), np.float32)
                r1, c1 = min(r0 + core, gh), min(c0 + core, gw)
                feat[r0:r1, c0:c1] = f[r0 - ra:r1 - ra, c0 - ca:c1 - ca]
                log(f"dino tile r{r0} c{c0}: {rb - ra}x{cb - ca} patches, {time.time() - t0:.1f}s")
    if not np.isfinite(feat).all():
        raise ValueError("non-finite DINOv3 features")
    return feat
