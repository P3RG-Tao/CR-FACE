from dataclasses import asdict
import random

import numpy as np
import pytest
import torch

from crface.checkpoint import load_model, restore_rng, rng_state, save_checkpoint
from crface.config import from_dict
from crface.io import load_weights
from crface.model import CRFace
from crface.training import train


def test_checkpoint_roundtrip_and_test_guard(config, tmp_path):
    model = CRFace(config).eval()
    path = tmp_path / "test.pt"
    save_checkpoint(path, model, config)
    with pytest.raises(ValueError, match="TEST-ONLY"):
        load_model(path)
    loaded, state = load_model(path, allow_test=True)
    for key, value in model.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[key])
    with pytest.raises(FileExistsError):
        save_checkpoint(path, model, config)


def test_rng_roundtrip():
    state = rng_state()
    expected = (random.random(), np.random.rand(), torch.rand(2))
    restore_rng(state)
    actual = (random.random(), np.random.rand(), torch.rand(2))
    assert expected[:2] == actual[:2] and torch.equal(expected[2], actual[2])


def test_exact_cpu_resume(config, manifest, tmp_path):
    raw = asdict(config)
    raw["paths"].update(train_manifest=str(manifest), output=str(tmp_path / "continuous"))
    raw["train"].update(steps=6, save_every=3)
    continuous = from_dict(raw)
    train(continuous)
    raw["paths"]["output"] = str(tmp_path / "resumed")
    raw["train"]["steps"] = 3
    train(from_dict(raw))
    raw["train"]["steps"] = 6
    train(from_dict(raw), resume=tmp_path / "resumed/step_0000003.pt")
    a = load_weights(tmp_path / "continuous/step_0000006.pt")
    b = load_weights(tmp_path / "resumed/step_0000006.pt")
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
    assert a["data_state"] == b["data_state"]
    assert len(a["source_digest"]) == 64
    assert a["asset_hashes"] == {}  # explicitly no fake pretrained assets


def test_training_rejects_test_split(config, manifest, tmp_path):
    import json
    content = json.loads(manifest.read_text())
    content["split"] = "test"
    manifest.write_text(json.dumps(content))
    config.paths.train_manifest = str(manifest)
    config.paths.output = str(tmp_path / "invalid_train")
    with pytest.raises(ValueError, match="train split"):
        train(config)
