import pytest
import torch

from crface.cli import attribute_request
from crface.losses import Objectives
from crface.model import CRFace
from crface.networks import Discriminator


@pytest.mark.parametrize("mode", ["identity", "attribute", "joint"])
def test_three_modes_and_recovery(config, mode):
    model = CRFace(config).eval()
    images = torch.randn(2, 3, 32, 32).tanh()
    target, mask = attribute_request("Male=0,Smiling=1", batch=2) if mode != "identity" else (None, None)
    with torch.no_grad():
        result = model.protect(images, mode, target, mask, seed=123, return_aux=True)
        recovered = model.recover(result.image, strict=False, return_aux=True)
        repeated = model.protect(images, mode, target, mask, seed=123)
    assert result.image.shape == recovered.image.shape == images.shape
    assert torch.isfinite(recovered.image).all()
    assert torch.equal(result.image, repeated)
    if mode == "identity":
        assert torch.equal(result.original_projections[1], result.edited_projections[1])
    elif mode == "attribute":
        assert torch.equal(result.original_projections[0], result.edited_projections[0])


def test_recovery_has_no_original_feature_side_channel(config):
    model = CRFace(config).eval()
    def forbidden(*args, **kwargs):
        raise AssertionError("Recovery attempted to use an original semantic encoder")
    model.identity_encoder.forward = forbidden
    model.attribute_encoder.forward = forbidden
    result = model.recover(torch.zeros(1, 3, 32, 32), strict=False)
    assert result.shape == (1, 3, 32, 32)


def test_frozen_identity_still_backpropagates_to_input(config):
    model = CRFace(config).train()
    x = torch.randn(2, 3, 32, 32).tanh().requires_grad_()
    model.identity_encoder(x)[:, 0].sum().backward()
    assert not model.identity_encoder.training
    assert all(not p.requires_grad for p in model.identity_encoder.parameters())
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_recovery_gradient_reaches_extractor(config):
    model = CRFace(config)
    result = model.recover(torch.zeros(2, 3, 32, 32), strict=False, training_decode=True)
    result.mean().backward()
    grads = [p.grad for p in model.extractor.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0


def test_losses_are_real_finite_and_differentiable(config):
    model, discriminator, objectives = CRFace(config), Discriminator(), Objectives(config)
    images = torch.randn(2, 3, 32, 32).tanh()
    labels = torch.randint(0, 2, (2, 40)).float()
    target, mask = attribute_request("Smiling=1", batch=2)
    result = model(images, "joint", target, mask)
    loss, values = objectives(model, discriminator, images, labels, result)
    assert len(values) == 12  # eight paper + three additions + total
    assert all(torch.isfinite(v) for v in values.values())
    assert values["cycle"] > 0 and values["hiding"] > 0 and values["orthogonality"] > 0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.attribute_transform.parameters())


def test_explicit_attribute_targets_required(config):
    model = CRFace(config)
    with pytest.raises(ValueError, match="explicit"):
        model.protect(torch.zeros(1, 3, 32, 32), mode="attribute")
    with pytest.raises(ValueError):
        attribute_request("Unknown=1")
