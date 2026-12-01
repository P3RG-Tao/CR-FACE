from dataclasses import asdict

import numpy as np
import pytest
import torch
from PIL import Image

from crface.attributes import ATTRIBUTES
from crface.config import from_dict
from crface.io import write_json


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.set_num_threads(2)
    torch.manual_seed(2024)


@pytest.fixture
def config():
    return from_dict({
        "test_only": True, "device": "cpu",
        "model": {"backbone": "tiny", "image_size": 32, "timesteps": 8, "sample_steps": 2,
                  "train_sample_steps": 2, "gradient_checkpointing": False},
        "train": {"steps": 3, "batch_size": 2, "expected_global_batch": 2, "num_workers": 0,
                  "save_every": 3, "amp": False},
    })


@pytest.fixture
def manifest(tmp_path):
    records = []
    rng = np.random.default_rng(2024)
    for i in range(8):
        path = tmp_path / f"{i:05d}.png"
        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(path)
        records.append({"id": str(i), "image": str(path),
                        "attributes": rng.integers(0, 2, 40).tolist()})
    path = tmp_path / "train.json"
    write_json(path, {"schema": 1, "source": "synthetic-test", "attribute_order": list(ATTRIBUTES),
                      "split": "train", "records": records})
    return path
