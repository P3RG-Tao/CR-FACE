import os

import pytest
import torch


def test_real_architecture_constructs_on_meta_without_fake_pretraining():
    from crface.diffusion import DiffAE256
    with torch.device("meta"):
        model = DiffAE256("", initialize=False)
    assert model.net.conf.image_size == 256
    assert tuple(model.net.conf.channel_mult) == (1, 1, 2, 2, 4, 4)
    assert sum(p.numel() for p in model.parameters()) > 100_000_000
    assert not model.pretrained_loaded


@pytest.mark.integration
def test_real_diffae_forward():
    path = os.environ.get("CRFACE_DIFFAE_WEIGHTS")
    if not path:
        pytest.skip("Real official DiffAE checkpoint has not been supplied")
    from crface.diffusion import DiffAE256
    model = DiffAE256(path).eval()
    assert model.pretrained_loaded
    device = os.environ.get("CRFACE_INTEGRATION_DEVICE", "cpu")
    model.to(device)
    with torch.no_grad():
        output = model(torch.zeros(1, 3, 256, 256, device=device),
                       torch.zeros(1, dtype=torch.long, device=device),
                       torch.zeros(1, 512, device=device))
    assert output.shape == (1, 3, 256, 256) and torch.isfinite(output).all()
