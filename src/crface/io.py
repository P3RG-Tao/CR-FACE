import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_image(path, size=None):
    with Image.open(path) as img:
        img = img.convert("RGB")
        if size and img.size != (size, size):
            width, height = img.size
            side = min(width, height)
            left, top = (width - side) // 2, (height - side) // 2
            img = img.crop((left, top, left + side, top + side))
            img = img.resize((size, size), Image.Resampling.LANCZOS)
        return torch.from_numpy(np.array(img, dtype=np.float32).copy()).permute(2, 0, 1) / 127.5 - 1


def save_image(tensor, path):
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError("Protected images must be stored as PNG for the default protocol")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite image: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    array = tensor.detach().float().clamp(-1, 1).add(1).mul(127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(array).save(path)


def png_channel(images, straight_through=False):
    rounded = images.clamp(-1, 1).add(1).mul(127.5).round().div(127.5).sub(1)
    return images + (rounded - images).detach() if straight_through else rounded


def write_json(path, value, *, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if overwrite else "x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)


def load_weights(path):
    if not path or not Path(path).is_file():
        raise FileNotFoundError(f"Required weights not found: {path!r}")
    # Never silently fall back to arbitrary pickle execution.
    return torch.load(path, map_location="cpu", weights_only=True)


def unwrap_weights(state, keys=("model", "state_dict")):
    for key in keys:
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            return state[key]
    return state


def resize(x, size):
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
