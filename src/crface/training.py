from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from .attributes import ATTRIBUTES
from .checkpoint import restore_rng, rng_state, save_checkpoint
from .data import FaceDataset
from .io import load_weights, seed_all, sha256, write_json
from .losses import Objectives, discriminator_loss
from .model import CRFace
from .networks import AttributeEncoder, Discriminator


def source_digest():
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def asset_hashes(cfg):
    if cfg.model.backbone == "tiny":
        return {}
    result = {}
    for key in ("diffae", "arcface", "attributes", "vgg"):
        path = getattr(cfg.paths, key)
        # TEST-ONLY runs use a tiny perceptual network instead of VGG.
        if key == "vgg" and cfg.test_only:
            continue
        result[key] = sha256(path)
    return result


def batches(dataset, batch_size, workers, seed, rank=0, world=1, start=0):
    if len(dataset) < batch_size * world:
        raise ValueError("Dataset is smaller than one global batch")
    epoch_size = len(dataset) // world // batch_size
    epoch, offset = divmod(start, epoch_size)
    while True:
        sampler = DistributedSampler(dataset, world, rank, shuffle=True, seed=seed, drop_last=True)
        sampler.set_epoch(epoch)
        loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=True,
                            num_workers=workers, generator=torch.Generator().manual_seed(seed + epoch),
                            pin_memory=False)
        for index, batch in enumerate(loader):
            if index >= offset:
                yield batch
        offset = 0
        epoch += 1


def edit_request(model, images, names, step):
    with torch.no_grad():
        originals = (model.attribute_teacher(images)[1].sigmoid() >= 0.5).float()
    mask = torch.zeros_like(originals)
    # Cycle individual attributes and the complete combination deterministically.
    selected = names if step % (len(names) + 1) == len(names) else [names[step % (len(names) + 1)]]
    for name in selected:
        mask[:, ATTRIBUTES.index(name)] = 1
    return originals * (1 - mask) + (1 - originals) * mask, mask


def _resume_contract(saved, cfg, world, manifest_hash):
    if saved.get("source_digest") != source_digest():
        raise ValueError("Source code changed or source digest is absent; exact resume is refused")
    old = saved["config"]
    for key in ("model", "loss", "seed", "test_only"):
        if old[key] != asdict(cfg)[key]:
            raise ValueError(f"Resume configuration changed: {key}")
    for key in ("batch_size", "accumulation", "modes", "edit_attributes", "lr", "betas", "amp"):
        if old["train"][key] != asdict(cfg.train)[key]:
            raise ValueError(f"Resume training contract changed: {key}")
    if saved["data_state"]["world_size"] != world:
        raise ValueError("Exact resume requires the same distributed world size")
    if saved["data_state"]["manifest_sha256"] != manifest_hash:
        raise ValueError("Training manifest changed since checkpoint")


def train(cfg, resume=None):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    cuda = cfg.device.startswith("cuda")
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if cuda:
        torch.cuda.set_device(local_rank if world > 1 else torch.device(cfg.device).index or 0)
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    global_batch = cfg.train.batch_size * cfg.train.accumulation * world
    if global_batch != cfg.train.expected_global_batch:
        raise ValueError(f"Effective batch is {global_batch}, expected {cfg.train.expected_global_batch}")
    seed_all(cfg.seed)
    dataset = FaceDataset(cfg.paths.train_manifest, cfg.model.image_size)
    if dataset.metadata.get("split") not in ("train",):
        raise ValueError("Training requires a train split, not test/validation/combined evaluation data")
    manifest_hash = sha256(cfg.paths.train_manifest)
    saved = load_weights(resume) if resume else None
    if saved:
        if saved.get("format") != "crface-v1":
            raise ValueError("Unsupported checkpoint")
        _resume_contract(saved, cfg, world, manifest_hash)
    provenance = saved["asset_hashes"] if saved else asset_hashes(cfg)
    model = CRFace(cfg, initialize=not bool(saved)).to(device).train()
    discriminator = Discriminator().to(device)
    objectives = Objectives(cfg).to(device)
    g_optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                   lr=cfg.train.lr, betas=tuple(cfg.train.betas))
    d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=cfg.train.lr, betas=tuple(cfg.train.betas))
    amp = cuda and cfg.train.amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, data_position = 0, 0
    if saved:
        model.load_state_dict(saved["model"], strict=True)
        discriminator.load_state_dict(saved["discriminator"], strict=True)
        objectives.load_state_dict(saved["objectives"], strict=True)
        g_optimizer.load_state_dict(saved["g_optimizer"])
        d_optimizer.load_state_dict(saved["d_optimizer"])
        scaler.load_state_dict(saved["scaler"])
        start = saved["step"]
        data_position = saved["data_state"]["batches"]
    if start >= cfg.train.steps:
        raise ValueError("Requested step budget is already complete")
    ema = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    if saved:
        ema = {n: p.to(device) for n, p in saved["ema"].items()}
    if world > 1:
        wrapped = DDP(model, device_ids=[device.index] if cuda else None, find_unused_parameters=True)
        # D is called on three distributions in one combined forward below.
        wrapped_d = DDP(discriminator, device_ids=[device.index] if cuda else None)
    else:
        wrapped, wrapped_d = model, discriminator
    seed_all(cfg.seed + rank)
    if saved:
        restore_rng(saved.get("rng_per_rank", [saved["rng"]])[rank])
    iterator = batches(dataset, cfg.train.batch_size, cfg.train.num_workers, cfg.seed,
                       rank, world, data_position)
    output = Path(cfg.paths.output)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / (f"resume_{start:07d}.json" if saved else "run_config.json"), asdict(cfg))
        write_json(output / (f"resume_provenance_{start:07d}.json" if saved else "provenance.json"), {
            "source_digest": source_digest(), "asset_hashes": provenance,
            "manifest_sha256": manifest_hash, "test_only": cfg.test_only,
            "python": platform.python_version(), "torch": str(torch.__version__),
            "versions": {name: importlib.metadata.version(name)
                         for name in ("torchvision", "numpy", "Pillow", "PyYAML")},
            "effective_global_batch": global_batch,
        })
    if world > 1:
        dist.barrier()
    mode_counts = {mode: 0 for mode in cfg.train.modes}
    log_handle = (output / "training.jsonl").open("a", encoding="utf-8") if rank == 0 else None
    try:
        for step in range(start, cfg.train.steps):
            mode = cfg.train.modes[step % len(cfg.train.modes)]
            mode_counts[mode] += 1
            g_optimizer.zero_grad(set_to_none=True)
            d_optimizer.zero_grad(set_to_none=True)
            discriminator.requires_grad_(False)
            micro_logs, fake_batches = [], []
            for micro in range(cfg.train.accumulation):
                batch = next(iterator)
                data_position += 1
                images, labels = batch["image"].to(device), batch["attributes"].to(device)
                targets, mask = edit_request(model, images, cfg.train.edit_attributes, step)
                if mode == "identity":
                    targets, mask = None, None
                sync = wrapped.no_sync() if world > 1 and micro + 1 < cfg.train.accumulation else contextlib.nullcontext()
                with sync, torch.autocast(device_type=device.type, enabled=amp):
                    result = wrapped(images, mode, targets, mask, cfg.seed + step * world + rank)
                    loss, values = objectives(model, discriminator, images, labels, result)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite loss at step {step}")
                    scaler.scale(loss / cfg.train.accumulation).backward()
                protected, recovered = result[:2]
                values["payload_ber"] = ((recovered.payload_logits > 0) != (protected.payload > 0.5)).float().mean()
                values["corrupt_payload_floats"] = (recovered.decoded.nonfinite + recovered.decoded.out_of_range).float().mean()
                micro_logs.append({k: float(v.detach()) for k, v in values.items()})
                fake_batches.append((images.detach(), protected.image.detach(), recovered.image.detach()))
                del result, loss, values
            scaler.unscale_(g_optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip_grad, error_if_nonfinite=True)
            scaler.step(g_optimizer)
            discriminator.requires_grad_(True)
            d_values = []
            for micro, (real, anonymous, recovered) in enumerate(fake_batches):
                sync = wrapped_d.no_sync() if world > 1 and micro + 1 < cfg.train.accumulation else contextlib.nullcontext()
                with sync, torch.autocast(device_type=device.type, enabled=amp):
                    logits = wrapped_d(torch.cat([real, anonymous, recovered]))
                    real_logits, anonymous_logits, rec_logits = logits.chunk(3)
                    d_loss = torch.nn.functional.softplus(-real_logits).mean() + (
                        torch.nn.functional.softplus(anonymous_logits).mean()
                        + torch.nn.functional.softplus(rec_logits).mean()
                    ) / 2
                    scaler.scale(d_loss / cfg.train.accumulation).backward()
                    d_values.append(float(d_loss.detach()))
            scaler.unscale_(d_optimizer)
            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), cfg.train.clip_grad, error_if_nonfinite=True)
            scaler.step(d_optimizer)
            scaler.update()
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if name in ema:
                        ema[name].lerp_(parameter, 1 - cfg.train.ema_decay)
            row = {k: sum(v[k] for v in micro_logs) / len(micro_logs) for k in micro_logs[0]}
            row.update(step=step + 1, mode=mode, discriminator=sum(d_values) / len(d_values),
                       test_only=cfg.test_only, global_batch=global_batch)
            if world > 1:
                numeric = [k for k, v in row.items() if isinstance(v, float)]
                tensor = torch.tensor([row[k] for k in numeric], device=device)
                dist.all_reduce(tensor)
                row.update(zip(numeric, (tensor / world).cpu().tolist()))
            if rank == 0:
                log_handle.write(json.dumps(row, allow_nan=False) + "\n")
                log_handle.flush()
                print(json.dumps(row, allow_nan=False), flush=True)
            if (step + 1) % cfg.train.save_every == 0 or step + 1 == cfg.train.steps:
                states = [rng_state()]
                if world > 1:
                    states = [None] * world
                    dist.all_gather_object(states, rng_state())
                if rank == 0:
                    save_checkpoint(
                        output / f"step_{step + 1:07d}.pt", model, cfg, step=step + 1,
                        discriminator=discriminator.state_dict(), objectives=objectives.state_dict(),
                        g_optimizer=g_optimizer.state_dict(), d_optimizer=d_optimizer.state_dict(),
                        scaler=scaler.state_dict(), ema=ema, rng_per_rank=states,
                        data_state={"batches": data_position, "world_size": world,
                                    "manifest_sha256": manifest_hash},
                        source_digest=source_digest(), asset_hashes=provenance,
                    )
                if world > 1:
                    dist.barrier()
        if rank == 0:
            write_json(output / f"summary_{cfg.train.steps:07d}.json",
                       {"test_only": cfg.test_only, "steps_this_run": cfg.train.steps - start,
                        "mode_counts": mode_counts, "paper_results_reproduced": False})
    finally:
        if log_handle:
            log_handle.close()
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


def pretrain_attributes(cfg, max_steps=None, imagenet_weights=None):
    seed_all(cfg.seed)
    device = torch.device(cfg.device)
    train_data = FaceDataset(cfg.paths.train_manifest, cfg.model.image_size)
    if train_data.metadata.get("split") != "train":
        raise ValueError("Attribute pretraining requires a train split")
    validation = FaceDataset(cfg.paths.val_manifest, cfg.model.image_size) if cfg.paths.val_manifest else None
    if not cfg.test_only:
        if train_data.metadata.get("source") != "celeba" or not train_data.metadata.get("excluded_hq_test_sha256"):
            raise ValueError("Formal attribute pretraining requires original CelebA with the HQ test set excluded")
        if validation is None:
            raise ValueError("Formal pretraining requires a disjoint validation manifest")
        if validation.metadata.get("source") != "celeba" or validation.metadata.get("split") != "val":
            raise ValueError("Formal attribute validation must use the original CelebA val split")
    if validation and {r["id"] for r in validation.records} & {r["id"] for r in train_data.records}:
        raise ValueError("Attribute pretraining train/validation overlap")
    tiny = cfg.model.backbone == "tiny"
    model = AttributeEncoder(tiny).to(device)
    if imagenet_weights:
        if tiny:
            raise ValueError("ImageNet weights do not apply to the tiny test encoder")
        state = load_weights(imagenet_weights)
        state.pop("fc.weight", None)
        state.pop("fc.bias", None)
        model.body.load_state_dict(state, strict=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train.lr, betas=tuple(cfg.train.betas))
    loader = DataLoader(train_data, cfg.train.batch_size, shuffle=True, drop_last=True,
                        num_workers=cfg.train.num_workers, generator=torch.Generator().manual_seed(cfg.seed))
    if not len(loader):
        raise ValueError("No complete attribute-pretraining batch")
    step = 0
    complete = False
    for epoch in range(cfg.train.attribute_pretrain_epochs):
        model.train()
        for batch in loader:
            labels = batch["attributes"].to(device)
            if (labels < 0).any():
                raise ValueError("Attribute pretraining needs ground-truth labels")
            logits = model(batch["image"].to(device))[1]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            print(json.dumps({"step": step, "epoch": epoch, "attribute_bce": float(loss.detach())}), flush=True)
            if max_steps and step >= max_steps:
                break
        if max_steps and step >= max_steps:
            break
    else:
        complete = True
    accuracy = None
    if validation:
        correct, count = 0, 0
        model.eval()
        with torch.no_grad():
            for batch in DataLoader(validation, cfg.train.batch_size):
                labels = batch["attributes"].to(device)
                if (labels < 0).any():
                    raise ValueError("Validation needs real labels")
                logits = model(batch["image"].to(device))[1]
                correct += ((logits > 0) == (labels > 0.5)).sum().item()
                count += labels.numel()
        accuracy = correct / count
    output = Path(cfg.paths.output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "attributes.pt"
    if path.exists():
        raise FileExistsError(path)
    torch.save({"model": model.cpu().state_dict(), "attribute_pretrained": complete and not cfg.test_only,
                "test_only": cfg.test_only or not complete, "steps": step, "validation_accuracy": accuracy,
                "attribute_order": list(ATTRIBUTES), "train_manifest_sha256": sha256(cfg.paths.train_manifest),
                "backbone": "tiny" if tiny else "resnet18",
                "validation_manifest_sha256": sha256(cfg.paths.val_manifest) if validation else None}, path)
    return path
