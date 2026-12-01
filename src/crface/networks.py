from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F

from .io import load_weights, resize, unwrap_weights


def freeze(module):
    module.requires_grad_(False)
    module.eval()
    return module


def conv(cin, cout, stride=2):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(8, cout), nn.SiLU()
    )


class IdentityEncoder(nn.Module):
    def __init__(self, checkpoint="", test_only=False, initialize=True):
        super().__init__()
        self.test_only = test_only
        if test_only:
            self.net = nn.Sequential(conv(3, 16), conv(16, 32), nn.AdaptiveAvgPool2d(1),
                                     nn.Flatten(), nn.Linear(32, 512))
        else:
            from .vendor.iresnet import iresnet50
            self.net = iresnet50(fp16=False)
            if initialize:
                state = unwrap_weights(load_weights(checkpoint))
                state = {k.removeprefix("module."): v for k, v in state.items()}
                self.net.load_state_dict(state, strict=True)
        freeze(self)

    def train(self, mode=True):
        return super().train(False)

    def forward(self, x):
        # Freezing parameters is NOT no_grad: generated-image gradients must flow.
        x = x.float()
        if not self.test_only:
            x = resize(x, 112)
        return F.normalize(self.net(x), dim=-1, eps=1e-8)


class AttributeEncoder(nn.Module):
    def __init__(self, test_only=False):
        super().__init__()
        self.test_only = test_only
        if test_only:
            self.body = nn.Sequential(conv(3, 16), conv(16, 32), nn.AdaptiveAvgPool2d(1), nn.Flatten())
            dim = 32
        else:
            from torchvision.models import resnet18
            self.body = resnet18(weights=None)
            self.body.fc = nn.Identity()
            dim = 512
        self.feature = nn.Linear(dim, 256)
        self.classifier = nn.Linear(256, 40)

    def forward(self, x):
        # ImageNet normalization is used consistently in pretraining/inference.
        mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        h = self.body(((x + 1) / 2 - mean) / std)
        z = self.feature(h).tanh()
        return z, self.classifier(z)


def load_attributes(module, path, require_trained=True):
    from .attributes import ATTRIBUTES
    checkpoint = load_weights(path)
    if isinstance(checkpoint, dict) and "attribute_order" in checkpoint:
        if checkpoint["attribute_order"] != list(ATTRIBUTES):
            raise ValueError("Attribute checkpoint label order does not match the 40-attribute protocol")
    if require_trained and (
        not isinstance(checkpoint, dict)
        or not checkpoint.get("attribute_pretrained", False)
        or checkpoint.get("test_only", False)
    ):
        raise ValueError("A trained 40-attribute checkpoint is required; smoke checkpoints are not accepted")
    module.load_state_dict(unwrap_weights(checkpoint), strict=True)
    return checkpoint


class StructureEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([conv(3, 16), conv(16, 32), conv(32, 64), conv(64, 128)])
        self.projection = nn.Linear(16 + 32 + 64 + 128, 512)

    def forward(self, x):
        maps = []
        for block in self.blocks:
            x = block(x)
            maps.append(x)
        pooled = torch.cat([v.mean((2, 3)) for v in maps], dim=-1)
        return self.projection(pooled), maps


class Disentangler(nn.Module):
    def __init__(self):
        super().__init__()
        self.identity = nn.Sequential(nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 512))
        self.attributes = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 512))

    def forward(self, identity, attributes):
        return self.identity(identity), self.attributes(attributes)


class PayloadExtractor(nn.Module):
    """Exactly five convolutions; output 6x64x64 at every supported resolution."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(conv(3, 32), conv(32, 64), conv(64, 64, 1), conv(64, 32, 1),
                                    nn.Conv2d(32, 6, 3, padding=1))

    def forward(self, image):
        return F.interpolate(self.layers(image), size=(64, 64), mode="bilinear", align_corners=False)


class SpatialAdapter(nn.Module):
    """Zero-initialized, multiscale structure/payload residuals at the U-Net input."""
    def __init__(self):
        super().__init__()
        self.structure = nn.ModuleList([nn.Conv2d(c, 3, 1) for c in (16, 32, 64, 128)])
        self.payload = nn.ModuleList([nn.Conv2d(6, 3, 3, padding=1) for _ in range(4)])
        for layer in list(self.structure) + list(self.payload):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, size, maps, payload):
        result = 0
        for s, p, feature in zip(self.structure, self.payload, maps):
            message = F.interpolate(payload, size=feature.shape[-2:], mode="bilinear", align_corners=False)
            term = s(feature) + p(message * 2 - 1)
            result = result + F.interpolate(term, size=size, mode="bilinear", align_corners=False)
        return result / len(maps)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv(3, 32), conv(32, 64), conv(64, 128),
                                 nn.Conv2d(128, 1, 3, padding=1))

    def forward(self, x):
        return self.net(x).mean((1, 2, 3))


class Perceptual(nn.Module):
    def __init__(self, checkpoint="", test_only=False):
        super().__init__()
        self.test_only = test_only
        if test_only:
            self.features = nn.Sequential(conv(3, 16), conv(16, 32))
            self.endpoints = {0, 1}
        else:
            from torchvision.models import vgg16
            model = vgg16(weights=None)
            model.load_state_dict(unwrap_weights(load_weights(checkpoint)), strict=True)
            self.features = model.features[:23]
            self.endpoints = {3, 8, 15, 22}
        freeze(self)

    def train(self, mode=True):
        return super().train(False)

    def forward(self, x):
        mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        x = ((x + 1) / 2 - mean) / std
        result = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.endpoints:
                result.append(x)
        return result
