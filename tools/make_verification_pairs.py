"""Make disjoint-validation identity pairs; never use edited outputs to set thresholds."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from crface.data import sample_id
from crface.io import sha256, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="Original CelebA validation manifest")
    parser.add_argument("--identities", required=True, help="Official identity_CelebA.txt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--positive", type=int, default=1000)
    parser.add_argument("--negative", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()
    data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if data.get("source") != "celeba" or data.get("split") != "val":
        raise ValueError("Calibration requires the original CelebA validation split, not the paper test set")
    identities = {}
    for line in Path(args.identities).read_text().splitlines():
        name, identity = line.split()
        identities[sample_id(name)] = identity
    groups = defaultdict(list)
    for row in data["records"]:
        if row["id"] not in identities:
            raise ValueError(f"Missing true identity for {row['id']}")
        path = Path(row["image"])
        path = path if path.is_absolute() else Path(args.manifest).resolve().parent / path
        groups[identities[row["id"]]].append(str(path))
    positive_groups = [v for v in groups.values() if len(v) >= 2]
    all_groups = list(groups.values())
    if not positive_groups or len(all_groups) < 2:
        raise ValueError("Not enough identities/images")
    rng = random.Random(args.seed)
    pairs = []
    for same, requested in ((1, args.positive), (0, args.negative)):
        if requested < 1:
            raise ValueError("Positive pair counts are required")
        seen = set()
        for _ in range(requested * 100):
            if same:
                pair = tuple(sorted(rng.sample(rng.choice(positive_groups), 2)))
            else:
                a, b = rng.sample(all_groups, 2)
                pair = tuple(sorted((rng.choice(a), rng.choice(b))))
            seen.add(pair)
            if len(seen) == requested:
                break
        if len(seen) < requested:
            raise ValueError("Could not form enough unique pairs; reduce counts or use more validation data")
        pairs.extend({"image1": a, "image2": b, "same": same} for a, b in sorted(seen))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image1", "image2", "same"])
        writer.writeheader()
        writer.writerows(pairs)
    write_json(output.with_suffix(".protocol.json"), {
        "seed": args.seed, "positive_pairs": args.positive, "negative_pairs": args.negative,
        "manifest_sha256": sha256(args.manifest), "identities_sha256": sha256(args.identities),
        "pairs_sha256": sha256(output),
    })


if __name__ == "__main__":
    main()
