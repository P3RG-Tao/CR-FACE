"""Combine disjoint manifests for evaluation, never as an implicit training split."""
import argparse
import json
from pathlib import Path

from crface.io import sha256, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    combined, seen, reference = [], set(), None
    for filename in args.inputs:
        path = Path(filename).resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        if reference is None:
            reference = data
        for key in ("schema", "source", "attribute_order", "annotations_sha256"):
            if data.get(key) != reference.get(key):
                raise ValueError(f"Manifest metadata mismatch: {key}")
        for row in data["records"]:
            if row["id"] in seen:
                raise ValueError("Input splits overlap")
            seen.add(row["id"])
            image = Path(row["image"])
            combined.append({**row, "image": str(image if image.is_absolute() else path.parent / image)})
    result = {k: v for k, v in reference.items() if k not in ("split", "records")}
    result.update(split="all-evaluation-only", records=sorted(combined, key=lambda r: r["id"]),
                  component_sha256=[sha256(p) for p in args.inputs])
    write_json(args.output, result)
    print(f"Combined {len(combined)} images for evaluation only")


if __name__ == "__main__":
    main()
