"""IEEE-754 float32 payload and an explicitly approximate training gradient.

There is no encryption. Corrupt floats are reported, never silently accepted.
The derivative through hard extraction is a bounded surrogate, not an exact
derivative of a discrete codec. See docs/METHOD_DIFFERENCES.md.
"""
from dataclasses import dataclass

import torch

ID_DIM, ATTR_DIM, BITS = 512, 256, 32
PAYLOAD_BITS = (ID_DIM + ATTR_DIM) * BITS
GRID = (6, 64, 64)


def float_to_bits(x):
    x = x.float().contiguous()
    if not torch.isfinite(x).all():
        raise ValueError("Cannot encode NaN or infinity")
    ints = x.view(torch.int32)
    shifts = torch.arange(31, -1, -1, device=x.device, dtype=torch.int64)
    return ((ints.to(torch.int64).unsqueeze(-1) >> shifts) & 1).float()


def bits_to_float(bits):
    if bits.shape[-1] != BITS:
        raise ValueError("Float32 requires exactly 32 bits")
    shifts = torch.arange(31, -1, -1, device=bits.device, dtype=torch.int64)
    ints = (((bits > 0.5).to(torch.int64)) << shifts).sum(-1).to(torch.int32).contiguous()
    return ints.view(torch.float32)


def pack(identity, attributes):
    if identity.shape[-1] != ID_DIM or attributes.shape[-1] != ATTR_DIM:
        raise ValueError("Expected 512 identity and 256 attribute components")
    return float_to_bits(torch.cat([identity, attributes], dim=-1).detach()).reshape(-1, *GRID)


@dataclass
class Decoded:
    identity: torch.Tensor
    attributes: torch.Tensor
    nonfinite: torch.Tensor
    out_of_range: torch.Tensor
    bits: torch.Tensor

    @property
    def valid(self):
        return (self.nonfinite + self.out_of_range) == 0


def decode_logits(logits, *, training=False, strict=True):
    if tuple(logits.shape[1:]) != GRID:
        raise ValueError(f"Expected payload shape [B, {GRID}]")
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite extractor logits")
    flat = logits.float().reshape(logits.shape[0], ID_DIM + ATTR_DIM, BITS)
    bits = (flat > 0).float()
    values = bits_to_float(bits)
    bad = ~torch.isfinite(values)
    outside = torch.isfinite(values) & (values.abs() > 1.000001)
    invalid = bad | outside
    if strict and invalid.any():
        raise ValueError(
            f"Corrupt payload: {bad.sum().item()} nonfinite and {outside.sum().item()} out-of-range floats. "
            "Use explicit diagnostic mode to inspect an untrained/damaged result."
        )
    safe = torch.where(invalid, torch.zeros_like(values), values)
    if training:
        # Forward uses extracted hard bits only. No original feature is supplied.
        # Bounded surrogate prevents IEEE exponent bits exploding gradients.
        surrogate = flat.mean(-1).tanh()
        safe = safe.detach() + (surrogate - surrogate.detach())
    return Decoded(
        safe[:, :ID_DIM], safe[:, ID_DIM:], bad.sum(-1), outside.sum(-1), bits.reshape_as(logits)
    )
