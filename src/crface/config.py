from __future__ import annotations

import copy
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    backbone: str = "diffae256"
    image_size: int = 256
    timesteps: int = 1000
    sample_steps: int = 50
    train_sample_steps: int = 4
    gradient_checkpointing: bool = True
    train_backbone: bool = True
    hiding_noise: float = 0.01
    png_simulation: bool = True


@dataclass
class TrainConfig:
    steps: int = 12000
    batch_size: int = 4
    accumulation: int = 1
    expected_global_batch: int = 16
    lr: float = 0.0001
    betas: list = field(default_factory=lambda: [0.0, 0.99])
    num_workers: int = 4
    save_every: int = 500
    modes: list = field(default_factory=lambda: ["identity", "attribute", "joint"])
    edit_attributes: list = field(default_factory=lambda: ["Male", "Smiling", "Young"])
    amp: bool = True
    clip_grad: float = 1.0
    ema_decay: float = 0.999
    attribute_pretrain_epochs: int = 20


@dataclass
class Paths:
    diffae: str = ""
    arcface: str = ""
    attributes: str = ""
    vgg: str = ""
    train_manifest: str = ""
    val_manifest: str = ""
    output: str = "runs/crface"


@dataclass
class LossConfig:
    diffusion: float = 1.0
    adversarial: float = 1.0
    cycle: float = 1.0
    orthogonality: float = 1.0
    perceptual: float = 1.0
    identity: float = 1.0
    attribute: float = 1.0
    hiding: float = 5.0
    # Explicit additions for the unpaired reconstruction, NOT paper equations.
    target_attribute: float = 1.0
    anonymous_identity: float = 1.0
    attribute_classification: float = 1.0


@dataclass
class Config:
    seed: int = 2024
    device: str = "cpu"
    test_only: bool = False
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    paths: Paths = field(default_factory=Paths)
    loss: LossConfig = field(default_factory=LossConfig)

    def validate(self):
        from .attributes import ATTRIBUTES, MODES
        if self.model.backbone not in ("diffae256", "tiny"):
            raise ValueError("Unknown backbone")
        if self.model.backbone == "tiny" and not self.test_only:
            raise ValueError("Tiny/random networks are allowed only with test_only=true")
        if self.model.backbone == "diffae256" and self.model.image_size != 256:
            raise ValueError("Official FFHQ256 backbone requires 256x256 images")
        if self.model.image_size < 32 or self.model.image_size % 16:
            raise ValueError("image_size must be a multiple of 16 and >=32")
        for steps in (self.model.sample_steps, self.model.train_sample_steps):
            if not 1 <= steps <= self.model.timesteps:
                raise ValueError("DDIM step count must be between 1 and timesteps")
        if self.model.backbone == "diffae256" and self.model.timesteps != 1000:
            raise ValueError("Official DiffAE checkpoint uses 1000 training timesteps")
        if not self.train.modes or set(self.train.modes) - set(MODES):
            raise ValueError("Invalid training modes")
        if not self.train.edit_attributes or set(self.train.edit_attributes) - set(ATTRIBUTES):
            raise ValueError("Unknown/empty edit attribute list")
        for value in (self.train.steps, self.train.batch_size, self.train.accumulation, self.train.save_every):
            if value < 1:
                raise ValueError("Steps, batch size, accumulation, save_every must be positive")
        if any(v < 0 for v in asdict(self.loss).values()):
            raise ValueError("Loss weights cannot be negative")
        if self.train.lr <= 0 or len(self.train.betas) != 2 or not all(0 <= b < 1 for b in self.train.betas):
            raise ValueError("Invalid optimizer configuration")
        if self.train.num_workers < 0 or self.model.hiding_noise < 0:
            raise ValueError("Invalid workers/noise")
        return self


def merge(left, right):
    result = copy.deepcopy(left)
    for key, value in right.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def _read(path, seen=()):
    path = Path(path).resolve()
    if path in seen:
        raise ValueError("Cyclic configuration inheritance")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a mapping")
    parent = raw.pop("_base_", None)
    return merge(_read(path.parent / parent, (*seen, path)), raw) if parent else raw


def from_dict(raw):
    raw = copy.deepcopy(raw)
    allowed = {f.name for f in fields(Config)}
    if set(raw) - allowed:
        raise ValueError(f"Unknown configuration fields: {set(raw) - allowed}")
    nested = {"model": ModelConfig, "train": TrainConfig, "paths": Paths, "loss": LossConfig}
    for key, cls in nested.items():
        values = raw.get(key, {})
        if set(values) - {f.name for f in fields(cls)}:
            raise ValueError(f"Unknown {key} fields: {set(values) - {f.name for f in fields(cls)}}")
        if key == "paths":
            values = {k: os.path.expanduser(os.path.expandvars(str(v))) for k, v in values.items()}
            if any("$" in v for v in values.values()):
                raise ValueError("An environment variable in paths is unresolved")
        raw[key] = cls(**values)
    return Config(**raw).validate()


def load_config(path, overrides=()):
    raw = _read(path)
    for override in overrides:
        key, sep, value = override.partition("=")
        if not sep:
            raise ValueError("Overrides must be key=value")
        target = raw
        parts = key.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = yaml.safe_load(value)
    return from_dict(raw)
