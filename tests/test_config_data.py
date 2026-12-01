import json
from pathlib import Path

import pytest

from crface.attributes import ATTRIBUTES
from crface.config import from_dict, load_config
from crface.data import FaceDataset, prepare, read_annotations, sample_id
from crface.io import write_json


def test_unknown_fields_rejected():
    with pytest.raises(ValueError):
        from_dict({"model": {"sampl_steps": 50}})


def test_random_backbone_cannot_be_formal():
    with pytest.raises(ValueError, match="test_only"):
        from_dict({"model": {"backbone": "tiny"}})


def test_bad_timestep_configuration():
    with pytest.raises(ValueError):
        from_dict({"model": {"sample_steps": 1001}})


def test_override_and_inheritance(tmp_path):
    (tmp_path / "base.yaml").write_text("seed: 5\n", encoding="utf-8")
    (tmp_path / "child.yaml").write_text("_base_: base.yaml\ntrain:\n  steps: 20\n", encoding="utf-8")
    cfg = load_config(tmp_path / "child.yaml", ["train.steps=21"])
    assert cfg.seed == 5 and cfg.train.steps == 21
    (tmp_path / "base.yaml").write_text("_base_: child.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Cyclic"):
        load_config(tmp_path / "child.yaml")


def test_sample_ids_are_not_lexicographic():
    assert sample_id("00007.jpg") == sample_id("7.jpg") == "7"


def test_annotation_mapping(tmp_path):
    names = list(reversed(ATTRIBUTES))
    path = tmp_path / "anno.txt"
    path.write_text("1\n" + " ".join(names) + "\n7.jpg " + " ".join(["1"] + ["-1"] * 39))
    result = read_annotations(path)["7"]
    assert result[-1] == 1 and sum(result) == 1


def test_dataset_manifest(manifest):
    dataset = FaceDataset(manifest, 32)
    assert len(dataset) == 8
    assert dataset[0]["image"].shape == (3, 32, 32)
    assert dataset[0]["attributes"].shape == (40,)


def test_prepare_reproducible_split(manifest, tmp_path):
    counts = prepare(manifest.parent, tmp_path / "split_a", seed=7, source="ffhq")
    prepare(manifest.parent, tmp_path / "split_b", seed=7, source="ffhq")
    a = json.loads((tmp_path / "split_a/test.json").read_text())
    b = json.loads((tmp_path / "split_b/test.json").read_text())
    assert counts == {"train": 6, "test": 2}
    assert a["records"] == b["records"]
    train = json.loads((tmp_path / "split_a/train.json").read_text())
    assert not {r["id"] for r in a["records"]} & {r["id"] for r in train["records"]}
    with pytest.raises(FileExistsError):
        prepare(manifest.parent, tmp_path / "split_a", seed=7, source="ffhq")


def test_all_repository_configs_load():
    root = Path(__file__).resolve().parents[1]
    for config in (root / "configs").glob("*.yaml"):
        load_config(config)
