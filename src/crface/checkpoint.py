from __future__ import annotations

import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .config import from_dict
from .io import load_weights


def rng_state():
    n = np.random.get_state()
    return {
        "python": random.getstate(), "torch": torch.get_rng_state(),
        "numpy": [n[0], torch.from_numpy(n[1].astype(np.int64)), n[2], n[3], n[4]],
        "cuda": {"device": torch.cuda.current_device(), "state": torch.cuda.get_rng_state()}
        if torch.cuda.is_initialized() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    n = state["numpy"]
    np.random.set_state((n[0], n[1].numpy().astype(np.uint32), n[2], n[3], n[4]))
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"]["state"], device=state["cuda"]["device"])


def save_checkpoint(path, model, config, *, step=0, **training):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint {path}")
    payload = {
        "format": "crface-v1", "implementation": "unpaired-method-reconstruction",
        "config": asdict(config), "model": model.state_dict(), "step": step,
        "test_only": config.test_only, "rng": rng_state(), **training,
    }
    temporary = path.with_suffix(path.suffix + ".partial")
    if temporary.exists():
        raise FileExistsError(f"Incomplete earlier checkpoint exists: {temporary}")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_model(path, device="cpu", *, allow_test=False, use_ema=False):
    from .model import CRFace
    saved = load_weights(path)
    if saved.get("format") != "crface-v1":
        raise ValueError("Not a CR-Face checkpoint")
    if saved.get("test_only") and not allow_test:
        raise ValueError("This is a TEST-ONLY checkpoint; explicit --allow-test is required")
    cfg = from_dict(saved["config"])
    cfg.device = device
    model = CRFace(cfg, initialize=False)
    model.load_state_dict(saved["model"], strict=True)
    if use_ema:
        if "ema" not in saved:
            raise ValueError("Checkpoint does not contain EMA weights")
        with torch.no_grad():
            parameters = dict(model.named_parameters())
            for name, value in saved["ema"].items():
                parameters[name].copy_(value)
    return model.to(device).eval(), saved
