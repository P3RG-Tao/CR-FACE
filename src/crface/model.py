from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .attributes import MODES
from .codec import decode_logits, pack
from .diffusion import DDIM, DiffAE256, TinyDenoiser
from .io import png_channel
from .networks import (
    AttributeEncoder, Disentangler, IdentityEncoder, PayloadExtractor,
    SpatialAdapter, StructureEncoder, freeze, load_attributes,
)


@dataclass
class Protected:
    image: torch.Tensor
    payload: torch.Tensor
    original_identity: torch.Tensor
    original_attributes: torch.Tensor
    virtual_identity: torch.Tensor
    attribute_logits: torch.Tensor
    target_attributes: torch.Tensor
    edit_mask: torch.Tensor
    original_projections: tuple
    edited_projections: tuple
    condition: torch.Tensor
    structure: list
    reconstruction_condition: torch.Tensor
    mode: str


@dataclass
class Recovered:
    image: torch.Tensor
    payload_logits: torch.Tensor
    decoded: object
    condition: torch.Tensor
    structure: list


class CRFace(nn.Module):
    def __init__(self, config, *, initialize=True):
        super().__init__()
        self.config = config
        tiny = config.model.backbone == "tiny"
        self.identity_encoder = IdentityEncoder(config.paths.arcface, tiny, initialize)
        self.attribute_encoder = AttributeEncoder(tiny)
        if initialize and not tiny:
            load_attributes(self.attribute_encoder, config.paths.attributes, require_trained=not config.test_only)
        self.attribute_teacher = freeze(copy.deepcopy(self.attribute_encoder))
        self.structure_encoder = StructureEncoder()
        self.disentangler = Disentangler()
        self.virtual_identity = nn.Sequential(nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 512))
        self.attribute_transform = nn.Sequential(nn.Linear(512 + 80, 512), nn.SiLU(), nn.Linear(512, 512))
        self.payload_projection = nn.Sequential(
            nn.Conv2d(6, 32, 3, 2, 1), nn.SiLU(), nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            nn.Linear(32 * 16, 512),
        )
        self.fusion = nn.Sequential(nn.Linear(512 * 4, 512), nn.SiLU(), nn.Linear(512, 512))
        self.extractor = PayloadExtractor()
        self.spatial_adapter = SpatialAdapter()
        self.backbone = TinyDenoiser() if tiny else DiffAE256(
            config.paths.diffae, config.model.gradient_checkpointing, initialize
        )
        if not config.model.train_backbone:
            self.backbone.requires_grad_(False)
        self.scheduler = DDIM(config.model.timesteps)

    def train(self, mode=True):
        super().train(mode)
        self.identity_encoder.eval()
        self.attribute_teacher.eval()
        if isinstance(self.backbone, DiffAE256):
            self.backbone.net.encoder.eval()
        return self

    def _validate_images(self, images):
        size = self.config.model.image_size
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, size, size):
            raise ValueError(f"Expected [B,3,{size},{size}] RGB images")
        if not torch.isfinite(images).all() or images.min() < -1.001 or images.max() > 1.001:
            raise ValueError("Images must be finite and normalized to [-1,1]")

    def _generator(self, device, seed):
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
        return generator

    def _condition(self, identity, attributes, structure, payload):
        return self.fusion(torch.cat([identity, attributes, structure, self.payload_projection(payload)], -1))

    def _predict(self, maps, payload):
        spatial = self.spatial_adapter((self.config.model.image_size,) * 2, maps, payload)
        return lambda x, t, condition: self.backbone(x + spatial, t, condition)

    def _render(self, shape, condition, maps, payload, seed, steps):
        noise = torch.randn(shape, device=condition.device, dtype=condition.dtype,
                            generator=self._generator(condition.device, seed))
        return self.scheduler.sample(self._predict(maps, payload), noise, condition, steps)

    def protect(self, images, mode="identity", target_attributes=None, edit_mask=None, seed=None,
                *, return_aux=False, steps=None):
        self._validate_images(images)
        if mode not in MODES:
            raise ValueError(f"Unknown protection mode {mode!r}")
        seed = self.config.seed if seed is None else int(seed)
        identity = self.identity_encoder(images)
        attributes, attr_logits = self.attribute_encoder(images)
        with torch.no_grad():
            original_labels = (self.attribute_teacher(images)[1].sigmoid() >= 0.5).float()
        if mode == "identity":
            if edit_mask is not None and torch.as_tensor(edit_mask).any():
                raise ValueError("Identity-only mode cannot request attribute edits")
            edit_mask = torch.zeros_like(original_labels)
            targets = original_labels
        else:
            if target_attributes is None or edit_mask is None:
                raise ValueError("Attribute/joint mode requires explicit target_attributes and edit_mask")
            targets = torch.as_tensor(target_attributes, device=images.device, dtype=images.dtype)
            edit_mask = torch.as_tensor(edit_mask, device=images.device, dtype=images.dtype)
            if targets.ndim == 1:
                targets = targets.expand(len(images), -1)
            if edit_mask.ndim == 1:
                edit_mask = edit_mask.expand(len(images), -1)
            if targets.shape != original_labels.shape or edit_mask.shape != original_labels.shape:
                raise ValueError("Attributes and mask must have shape [B,40] or [40]")
            if not (((targets == 0) | (targets == 1)).all() and ((edit_mask == 0) | (edit_mask == 1)).all()):
                raise ValueError("Targets and mask must be binary")
            if not edit_mask.any(dim=-1).all():
                raise ValueError("Every edited sample must select at least one attribute")
            targets = original_labels * (1 - edit_mask) + targets * edit_mask
        payload = pack(identity, attributes)
        structure, maps = self.structure_encoder(images)
        id_projected, attr_projected = self.disentangler(identity, attributes)
        if mode == "attribute":
            # Do not construct an unused trainable virtual-ID output: DDP must
            # be able to identify this branch's genuinely unused parameters.
            virtual = identity.detach()
            edited_id = id_projected
        else:
            random = torch.randn(identity.shape, device=images.device,
                                 generator=self._generator(images.device, seed))
            virtual = F.normalize(self.virtual_identity(random), dim=-1)
            edited_id = self.disentangler.identity(virtual)
        edited_attr = attr_projected if mode == "identity" else self.attribute_transform(
            torch.cat([attr_projected, targets, edit_mask], dim=-1)
        )
        condition = self._condition(edited_id, edited_attr, structure, payload)
        reconstruct = self._condition(id_projected, attr_projected, structure, torch.zeros_like(payload))
        image = self._render(images.shape, condition, maps, payload, seed,
                             steps or self.config.model.sample_steps)
        result = Protected(
            image, payload, identity, attributes, virtual, attr_logits, targets, edit_mask,
            (id_projected, attr_projected), (edited_id, edited_attr), condition, maps, reconstruct, mode,
        )
        return result if return_aux else result.image

    def recover(self, protected_images, *, strict=True, return_aux=False, steps=None, training_decode=False):
        self._validate_images(protected_images)
        logits = self.extractor(protected_images)
        decoded = decode_logits(logits, training=training_decode, strict=strict)
        structure, maps = self.structure_encoder(protected_images)
        identity, attributes = self.disentangler(decoded.identity, decoded.attributes)
        payload = torch.zeros_like(logits)
        condition = self._condition(identity, attributes, structure, payload)
        image = self._render(protected_images.shape, condition, maps, payload, self.config.seed,
                             steps or self.config.model.sample_steps)
        result = Recovered(image, logits, decoded, condition, maps)
        return result if return_aux else result.image

    def forward(self, images, mode="identity", target_attributes=None, edit_mask=None, seed=None):
        steps = self.config.model.train_sample_steps
        protected = self.protect(images, mode, target_attributes, edit_mask, seed, return_aux=True, steps=steps)
        channel = png_channel(protected.image, straight_through=True) if self.config.model.png_simulation else protected.image
        recovered = self.recover(channel, strict=False, training_decode=True, return_aux=True, steps=steps)
        noise = torch.randn_like(channel) * self.config.model.hiding_noise
        hide_logits = self.extractor((channel + noise).clamp(-1, 1))
        zeros = torch.zeros_like(protected.payload)
        # Unpaired implementation: BOTH denoising targets are real originals.
        # Never call the unedited original a paired target for edited conditions.
        diff_reconstruct = self.scheduler.training_loss(
            self._predict(protected.structure, zeros), images, protected.reconstruction_condition
        )
        diff_recover = self.scheduler.training_loss(
            self._predict(recovered.structure, zeros), images, recovered.condition
        )
        return protected, recovered, hide_logits, (diff_reconstruct + diff_recover) / 2
