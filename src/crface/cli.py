from __future__ import annotations

import argparse
import csv
import json
import platform
import re
from dataclasses import asdict
from pathlib import Path

import torch

from .attributes import ATTRIBUTES, MODES
from .checkpoint import load_model
from .config import load_config
from .data import EXTENSIONS, FaceDataset, prepare
from .io import read_image, save_image, seed_all, sha256, write_json


def _config(parser):
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")


def _inference(parser):
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--steps", type=int)


def attribute_request(spec, batch=1, device="cpu"):
    targets = torch.zeros(batch, 40, device=device)
    mask = torch.zeros_like(targets)
    if not spec:
        return None, None
    for item in spec.split(","):
        name, sep, value = item.partition("=")
        if not sep or name not in ATTRIBUTES or value not in ("0", "1"):
            raise ValueError("Attributes must be comma-separated named targets, e.g. Male=0,Smiling=1")
        index = ATTRIBUTES.index(name)
        if mask[0, index]:
            raise ValueError("Duplicate target attribute")
        mask[:, index], targets[:, index] = 1, int(value)
    return targets, mask


def inputs(path):
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.suffix.lower() in EXTENSIONS)
    if not files:
        raise ValueError("No input images")
    return files


def safe_name(index, value):
    stem = re.sub(r"[^a-zA-Z0-9_-]", "_", str(value))[:80] or "sample"
    return f"{index:06d}_{stem}.png"


def doctor(cfg, deep=False):
    import torchvision
    required = [] if cfg.model.backbone == "tiny" else ["diffae", "arcface", "attributes", "vgg"]
    resources = {}
    for key in required:
        path = getattr(cfg.paths, key)
        exists = bool(path) and Path(path).is_file()
        resources[key] = {"available": exists, "path": path}
        if exists and deep:
            resources[key]["sha256"] = sha256(path)
            resources[key]["bytes"] = Path(path).stat().st_size
    report = {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__), "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(), "test_only": cfg.test_only,
        "backbone": cfg.model.backbone, "resources": resources,
        "ready_for_initialization": all(v["available"] for v in resources.values()),
        "warning": "TEST-ONLY: random encoders are not paper assets" if cfg.test_only else None,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ready_for_initialization"] else 2


@torch.no_grad()
def inference(args, recovering=False):
    model, saved = load_model(args.checkpoint, args.device, allow_test=args.allow_test, use_ema=args.ema)
    seed_all(model.config.seed)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Inference output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    metadata = []
    for i, path in enumerate(inputs(args.input)):
        x = read_image(path, model.config.model.image_size)[None].to(args.device)
        if recovering:
            result = model.recover(x, strict=not args.allow_corrupt, return_aux=True, steps=args.steps)
            info = {"nonfinite_payload_floats": int(result.decoded.nonfinite.sum()),
                    "out_of_range_payload_floats": int(result.decoded.out_of_range.sum()),
                    "numerically_valid_payload": bool(result.decoded.valid.all())}
        else:
            targets, mask = attribute_request(args.attributes, device=args.device)
            image_seed = (model.config.seed if args.seed is None else args.seed) + i
            result = model.protect(x, args.mode, targets, mask, seed=image_seed,
                                   return_aux=True, steps=args.steps)
            info = {"mode": args.mode, "seed": image_seed,
                    "target_attributes": result.target_attributes[0].cpu().tolist(),
                    "edit_mask": result.edit_mask[0].cpu().tolist()}
        dest = output / safe_name(i, path.stem)
        save_image(result.image[0], dest)
        metadata.append({"input": str(path.resolve()), "output": dest.name, **info})
    write_json(output / "inference.json", {
        "checkpoint_sha256": sha256(args.checkpoint), "test_only": saved["test_only"],
        "operation": "recover" if recovering else "protect", "records": metadata,
        "original_features_saved": False, "external_key_required": False,
    })
    print(json.dumps({"images": len(metadata), "output": str(output), "test_only": saved["test_only"]}))


@torch.no_grad()
def benchmark(args):
    model, saved = load_model(args.checkpoint, args.device, allow_test=args.allow_test, use_ema=args.ema)
    dataset = FaceDataset(args.manifest, model.config.model.image_size)
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit must be positive")
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Benchmark output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    rows, corruption = [], 0
    names = args.edit_attributes.split(",")
    if set(names) - set(ATTRIBUTES):
        raise ValueError("Unknown edited attribute")
    for i in range(min(len(dataset), args.limit or len(dataset))):
        item = dataset[i]
        x = item["image"][None].to(args.device)
        labels = item["attributes"].clone()
        for mode in args.modes.split(","):
            if mode not in MODES:
                raise ValueError(mode)
            target, mask = None, None
            if mode != "identity":
                with torch.no_grad():
                    predicted = (model.attribute_teacher(x)[1][0].cpu() > 0).float()
                base = torch.where(labels >= 0, labels, predicted)
                target = base[None].to(args.device)
                mask = torch.zeros_like(target)
                for name in names:
                    index = ATTRIBUTES.index(name)
                    mask[:, index], target[:, index] = 1, 1 - target[:, index]
            protected = model.protect(x, mode, target, mask, seed=model.config.seed + i,
                                      return_aux=True, steps=args.steps)
            filename = safe_name(i, item["id"])
            protected_path = output / mode / "protected" / filename
            recovered_path = output / mode / "recovered" / filename
            save_image(protected.image[0], protected_path)
            # Real 8-bit PNG round-trip. Recovery receives only the stored image.
            stored = read_image(protected_path)[None].to(args.device)
            recovered = model.recover(stored, strict=not args.allow_corrupt, return_aux=True, steps=args.steps)
            save_image(recovered.image[0], recovered_path)
            errors = int(((recovered.payload_logits > 0) != (protected.payload > 0.5)).sum())
            valid = bool(recovered.decoded.valid.all())
            corruption += int(not valid)
            rows.append({
                "method": "CR-Face-TEST" if saved["test_only"] else "CR-Face",
                "mode": mode, "sample_id": item["id"], "original": item["path"],
                "protected": protected_path.relative_to(output).as_posix(),
                "recovered": recovered_path.relative_to(output).as_posix(),
                "original_attributes": json.dumps(labels.tolist()),
                "target_attributes": json.dumps(protected.target_attributes[0].cpu().tolist()),
                "edit_mask": json.dumps(protected.edit_mask[0].cpu().tolist()),
                "bit_errors": errors, "bit_count": protected.payload.numel(),
                "recovery_valid": int(valid),
            })
    if not rows:
        raise ValueError("No images generated")
    with (output / "results.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "protocol.json", {
        "test_only": saved["test_only"], "checkpoint_sha256": sha256(args.checkpoint),
        "manifest_sha256": sha256(args.manifest), "sample_steps": args.steps or model.config.model.sample_steps,
        "corrupt_recoveries": corruption, "records": len(rows),
        "diagnostic_corruption_repair_enabled": args.allow_corrupt, "paper_results_reproduced": False,
        "recovery_input": "reloaded PNG only",
    })
    print(json.dumps({"results": str(output / "results.csv"), "corrupt_recoveries": corruption,
                      "test_only": saved["test_only"]}))


def make_parser():
    parser = argparse.ArgumentParser(prog="crface")
    parser.add_argument("--threads", type=int, default=2, help="CPU intra-op threads")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("doctor", help="Check environment and required asset paths")
    _config(p)
    p.add_argument("--deep", action="store_true")
    p = commands.add_parser("prepare", help="Create deterministic ID-aligned data manifests")
    p.add_argument("--images", required=True)
    p.add_argument("--annotations")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--source", choices=["ffhq", "celeba", "celebahq"], default="celebahq")
    p.add_argument("--partition")
    p.add_argument("--exclude-hq-test")
    p.add_argument("--hq-mapping")
    p = commands.add_parser("train")
    _config(p)
    p.add_argument("--resume")
    p = commands.add_parser("pretrain-attributes")
    _config(p)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--imagenet-weights")
    p = commands.add_parser("protect")
    _inference(p)
    p.add_argument("--input", required=True)
    p.add_argument("--mode", choices=MODES, default="identity")
    p.add_argument("--attributes")
    p.add_argument("--seed", type=int)
    p = commands.add_parser("recover")
    _inference(p)
    p.add_argument("--input", required=True)
    p.add_argument("--allow-corrupt", action="store_true", help="Diagnostic only: report and zero invalid decoded floats")
    p = commands.add_parser("benchmark", help="Generate paired results after a real PNG round-trip")
    _inference(p)
    p.add_argument("--manifest", required=True)
    p.add_argument("--modes", default="identity,attribute,joint")
    p.add_argument("--edit-attributes", default="Male,Smiling,Young")
    p.add_argument("--limit", type=int)
    p.add_argument("--allow-corrupt", action="store_true")
    p = commands.add_parser("evaluate")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--metrics", default="mae,psnr,ssim")
    p.add_argument("--device", default="cpu")
    for name in ("arcface-weights", "facenet-weights", "arcface-threshold", "facenet-threshold",
                 "attribute-weights", "dlib-weights"):
        p.add_argument("--" + name, default="")
    p = commands.add_parser("calibrate")
    p.add_argument("--pairs", required=True)
    p.add_argument("--backend", required=True, choices=["arcface", "facenet"])
    p.add_argument("--weights", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--far", type=float, default=0.001)
    p.add_argument("--device", default="cpu")
    p = commands.add_parser("ablate", help="Write complete / w-o-ort / w-o-hide resolved configs; does not train")
    _config(p)
    p.add_argument("--output", required=True)
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    if args.threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(args.threads)
    if args.command == "prepare":
        print(json.dumps(prepare(args.images, args.output, args.annotations, args.seed, args.test_fraction,
                                 args.source, args.partition, args.exclude_hq_test, args.hq_mapping), indent=2))
    elif args.command in ("protect", "recover"):
        inference(args, recovering=args.command == "recover")
    elif args.command == "benchmark":
        benchmark(args)
    elif args.command == "evaluate":
        from .metrics import evaluate
        result = evaluate(args.manifest, args.output, args.metrics.split(","), args.device, args.arcface_weights,
                          args.facenet_weights, args.arcface_threshold, args.facenet_threshold,
                          args.attribute_weights, args.dlib_weights)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "calibrate":
        from .metrics import calibrate
        print(json.dumps(calibrate(args.pairs, args.backend, args.weights, args.output, args.far, args.device), indent=2))
    else:
        cfg = load_config(args.config, args.set)
        if args.command == "doctor":
            raise SystemExit(doctor(cfg, args.deep))
        elif args.command == "train":
            from .training import train
            train(cfg, args.resume)
        elif args.command == "pretrain-attributes":
            from .training import pretrain_attributes
            print(pretrain_attributes(cfg, args.max_steps, args.imagenet_weights))
        elif args.command == "ablate":
            import copy
            import yaml
            output = Path(args.output)
            variants = ("complete", "wo_ort", "wo_hide")
            if any((output / (name + ".yaml")).exists() for name in variants):
                raise FileExistsError("Ablation configurations already exist")
            output.mkdir(parents=True, exist_ok=True)
            for name in variants:
                raw = copy.deepcopy(asdict(cfg))
                raw["paths"]["output"] = str(Path(cfg.paths.output) / name)
                if name == "wo_ort":
                    raw["loss"]["orthogonality"] = 0.0
                if name == "wo_hide":
                    raw["loss"]["hiding"] = 0.0
                with (output / (name + ".yaml")).open("x", encoding="utf-8") as handle:
                    yaml.safe_dump(raw, handle, sort_keys=False)
            print(f"Created {len(variants)} ablation configurations in {output}")


if __name__ == "__main__":
    main()
