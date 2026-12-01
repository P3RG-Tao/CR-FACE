import pytest
import torch

from crface.codec import GRID, PAYLOAD_BITS, bits_to_float, decode_logits, float_to_bits, pack


def test_exact_ieee_roundtrip():
    x = torch.cat([torch.randn(1000), torch.tensor([0., -0., 1., -1., 1e-30])])
    restored = bits_to_float(float_to_bits(x))
    assert torch.equal(restored.view(torch.int32), x.view(torch.int32))


def test_payload_layout_and_strict_decode():
    identity, attrs = torch.randn(2, 512).tanh(), torch.randn(2, 256).tanh()
    bits = pack(identity, attrs)
    assert bits.shape == (2, *GRID)
    assert bits[0].numel() == PAYLOAD_BITS == 24576
    recovered = decode_logits(bits * 40 - 20)
    assert torch.equal(identity, recovered.identity)
    assert torch.equal(attrs, recovered.attributes)
    assert recovered.valid.all()


def test_nan_input_rejected():
    with pytest.raises(ValueError, match="NaN"):
        float_to_bits(torch.tensor([float("nan")]))


def test_corruption_is_reported_not_silent():
    bits = torch.zeros(1, 768, 32)
    bits[:, 0, 1:9] = 1  # +infinity exponent
    logits = bits.reshape(1, *GRID) * 40 - 20
    with pytest.raises(ValueError, match="Corrupt"):
        decode_logits(logits)
    diagnosed = decode_logits(logits, strict=False)
    assert diagnosed.nonfinite.item() == 1
    assert not diagnosed.valid.item()


def test_bounded_surrogate_has_finite_gradients():
    logits = torch.randn(2, *GRID, requires_grad=True)
    result = decode_logits(logits, strict=False, training=True)
    (result.identity.sum() + result.attributes.sum()).backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_wrong_dimensions_rejected():
    with pytest.raises(ValueError):
        pack(torch.zeros(1, 256), torch.zeros(1, 256))


def test_training_forward_keeps_exact_decoded_values():
    identity = torch.randn(1, 512).tanh()
    attributes = torch.randn(1, 256).tanh()
    logits = (pack(identity, attributes) * 30 - 15).requires_grad_()
    hard = decode_logits(logits)
    surrogate = decode_logits(logits, training=True)
    assert torch.equal(hard.identity, surrogate.identity)
    assert torch.equal(hard.attributes, surrogate.attributes)
