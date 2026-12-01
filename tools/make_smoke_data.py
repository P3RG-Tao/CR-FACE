"""Synthetic fixtures only. Never use their metrics as research results."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from crface.attributes import ATTRIBUTES
from crface.io import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/smoke")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--size", type=int, default=32)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Synthetic fixture output must be empty")
    if args.count < 4:
        raise ValueError("At least four fixtures are required")
    output.mkdir(parents=True, exist_ok=True)
    rng, records = np.random.default_rng(2024), []
    for index in range(args.count):
        path = output / f"{index:05d}.png"
        Image.fromarray(rng.integers(0, 256, (args.size, args.size, 3), dtype=np.uint8)).save(path)
        records.append({"id": str(index), "image": path.name, "attributes": rng.integers(0, 2, 40).tolist()})
    metadata = {"schema": 1, "source": "synthetic-test", "attribute_order": list(ATTRIBUTES)}
    write_json(output / "train.json", {**metadata, "split": "train", "records": records})
    print(f"Created {len(records)} SYNTHETIC fixtures at {output}")


if __name__ == "__main__":
    main()
