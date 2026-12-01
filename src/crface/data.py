from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .attributes import ATTRIBUTES
from .io import read_image, sha256, write_json

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sample_id(name):
    stem = Path(name).stem
    return str(int(stem)) if stem.isdigit() else stem


def read_annotations(path):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    count = int(lines[0].strip())
    headers = lines[1].split()
    if len(headers) != 40 or set(headers) != set(ATTRIBUTES):
        raise ValueError("Expected the 40 CelebA attribute names")
    indices = [headers.index(name) for name in ATTRIBUTES]
    result = {}
    for line in lines[2:]:
        if not line.strip():
            continue
        cells = line.split()
        if len(cells) != 41 or any(v not in ("-1", "1") for v in cells[1:]):
            raise ValueError(f"Malformed attribute record {cells[:1]}")
        key = sample_id(cells[0])
        if key in result:
            raise ValueError(f"Duplicate annotation ID {key}")
        values = [int(v) for v in cells[1:]]
        result[key] = [int(values[i] > 0) for i in indices]
    if len(result) != count:
        raise ValueError("Annotation row count does not match header")
    return result


def collect_records(root, annotations=None):
    root = Path(root).resolve()
    labels = read_annotations(annotations) if annotations else {}
    records, seen = [], set()
    for path in sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file()):
        key = sample_id(path.name)
        if key in seen:
            raise ValueError(f"Duplicate normalized image ID {key}; use one unambiguous dataset root")
        seen.add(key)
        if annotations and key not in labels:
            raise ValueError(f"No attribute annotation for {path.name}")
        records.append({"id": key, "image": str(path), "attributes": labels.get(key)})
    if not records:
        raise ValueError(f"No images found in {root}")
    return records


def prepare(images, output, annotations=None, seed=2024, test_fraction=0.2,
            source="celebahq", partition=None, exclude_hq_test=None, hq_mapping=None):
    if source in ("celebahq", "celeba") and not annotations:
        raise ValueError("CelebA/CelebA-HQ preparation requires the real 40-attribute annotation file")
    records = collect_records(images, annotations)
    if source not in ("ffhq", "celebahq", "celeba"):
        raise ValueError("Unknown dataset source")
    if not 0 <= test_fraction < 1:
        raise ValueError("test_fraction must be in [0,1)")
    excluded_sha = None
    if exclude_hq_test:
        if not hq_mapping or source != "celeba":
            raise ValueError("CelebA exclusion requires the HQ-to-CelebA mapping")
        test = json.loads(Path(exclude_hq_test).read_text(encoding="utf-8"))
        hq_ids = {r["id"] for r in test["records"]}
        excluded = set()
        for line in Path(hq_mapping).read_text().splitlines()[1:]:
            cells = line.split()
            if len(cells) >= 3 and sample_id(cells[0]) in hq_ids:
                excluded.add(sample_id(cells[-1]))
        if len(excluded) != len(hq_ids):
            raise ValueError("HQ test set could not be completely mapped to original CelebA")
        records = [r for r in records if r["id"] not in excluded]
        excluded_sha = sha256(exclude_hq_test)
    if partition:
        split_map = {}
        for line in Path(partition).read_text().splitlines():
            name, split = line.split()
            split_map[sample_id(name)] = int(split)
        if any(r["id"] not in split_map for r in records):
            raise ValueError("Official partition does not cover every image")
        groups = {name: [r for r in records if split_map[r["id"]] == i]
                  for i, name in enumerate(("train", "val", "test"))}
    else:
        shuffled = list(records)
        random.Random(seed).shuffle(shuffled)
        n_test = round(len(shuffled) * test_fraction)
        groups = {"test": shuffled[:n_test], "train": shuffled[n_test:]}
    output = Path(output)
    # Refuse all conflicting targets BEFORE writing any split.
    targets = [output / f"{name}.json" for name in groups]
    if any(p.exists() for p in targets):
        raise FileExistsError("Split files already exist; choose a new output directory")
    metadata = {
        "schema": 1, "source": source, "seed": seed, "attribute_order": list(ATTRIBUTES),
        "annotations_sha256": sha256(annotations) if annotations else None,
        "excluded_hq_test_sha256": excluded_sha,
    }
    for name, rows in groups.items():
        write_json(output / f"{name}.json", {**metadata, "split": name, "records": sorted(rows, key=lambda r: r["id"])})
    return {k: len(v) for k, v in groups.items()}


class FaceDataset(Dataset):
    def __init__(self, manifest, size=256):
        self.manifest = Path(manifest).resolve()
        self.metadata = json.loads(self.manifest.read_text(encoding="utf-8"))
        if self.metadata.get("schema") != 1 or self.metadata.get("attribute_order") != list(ATTRIBUTES):
            raise ValueError("Unsupported manifest schema or attribute order")
        self.records = self.metadata["records"]
        self.size = size
        if not self.records:
            raise ValueError("Dataset is empty")
        ids = [r["id"] for r in self.records]
        if len(set(ids)) != len(ids):
            raise ValueError("Dataset contains duplicate IDs")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        path = Path(row["image"])
        if not path.is_absolute():
            path = self.manifest.parent / path
        labels = row.get("attributes")
        if labels is None:
            labels = [-1.0] * 40
        if len(labels) != 40:
            raise ValueError("Expected 40 labels")
        if any(value not in (-1, 0, 1) for value in labels):
            raise ValueError("Labels must be 0/1, with -1 reserved for explicitly unknown labels")
        if self.metadata.get("source") in ("celeba", "celebahq") and any(v == -1 for v in labels):
            raise ValueError("CelebA/CelebA-HQ records must contain ground-truth attributes")
        return {"image": read_image(path, self.size), "attributes": torch.tensor(labels, dtype=torch.float32),
                "id": row["id"], "path": str(path)}
