import math

import torch
from torch import nn
from torch.nn import functional as F

from .io import load_weights


class TinyDenoiser(nn.Module):
    """Synthetic-test network; never a stand-in for pretrained DiffAE."""
    def __init__(self):
        super().__init__()
        self.condition = nn.Linear(512, 32)
        self.time = nn.Linear(2, 32)
        self.input = nn.Conv2d(3, 32, 3, padding=1)
        self.output = nn.Sequential(nn.GroupNorm(8, 32), nn.SiLU(),
                                    nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 3, 3, padding=1))

    def forward(self, x, t, condition):
        phase = t.float()[:, None] / 1000 * math.pi
        embedding = self.condition(condition) + self.time(torch.cat([phase.sin(), phase.cos()], -1))
        return self.output(self.input(x) + embedding[:, :, None, None])


class DiffAE256(nn.Module):
    def __init__(self, weights, gradient_checkpointing=True, initialize=True):
        super().__init__()
        from .vendor.diffae.unet_autoenc import BeatGANsAutoencConfig
        self.net = BeatGANsAutoencConfig(
            image_size=256, model_channels=128, embed_channels=512,
            channel_mult=(1, 1, 2, 2, 4, 4),
            enc_channel_mult=(1, 1, 2, 2, 4, 4, 4),
            attention_resolutions=(16,), enc_pool="adaptivenonzero",
            resnet_two_cond=True, use_checkpoint=gradient_checkpointing,
        ).make_model()
        self.pretrained_loaded = False
        self.checkpoint_branch = None
        if initialize:
            state = load_weights(weights)
            state = state.get("state_dict", state)
            if not isinstance(state, dict):
                raise ValueError("Expected a DiffAE state dictionary")
            for prefix in ("ema_model.", "model."):
                selected = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
                if selected:
                    self.checkpoint_branch = prefix
                    break
            else:
                selected = state
                self.checkpoint_branch = "unprefixed"
            self.net.load_state_dict(selected, strict=True)
            self.pretrained_loaded = True
        # Original semantic encoder is retained for checkpoint compatibility only.
        # It is NEVER supplied to recovery as an original-image side channel.
        self.net.encoder.requires_grad_(False)

    def forward(self, x, t, condition):
        return self.net(x=x, t=t, cond=condition).pred


class DDIM(nn.Module):
    def __init__(self, timesteps=1000):
        super().__init__()
        self.timesteps = timesteps
        beta = torch.linspace(0.0001, 0.02, timesteps, dtype=torch.float64)
        self.register_buffer("alpha_bar", (1 - beta).cumprod(0).float())

    def times(self, steps):
        if not 1 <= steps <= self.timesteps:
            raise ValueError("Invalid DDIM step count")
        # DiffAE's ddimN spacing is a fixed integer stride when possible.
        if self.timesteps % steps == 0:
            return list(range(0, self.timesteps, self.timesteps // steps))[::-1]
        return torch.linspace(0, self.timesteps - 1, steps).round().long().tolist()[::-1]

    def sample(self, predict, noise, condition, steps):
        x = noise
        times = self.times(steps)
        for i, time in enumerate(times):
            t = torch.full((len(x),), time, device=x.device, dtype=torch.long)
            eps = predict(x, t, condition)
            alpha = self.alpha_bar[time].to(x)
            x0 = ((x - (1 - alpha).sqrt() * eps) / alpha.sqrt()).clamp(-1, 1)
            next_alpha = self.alpha_bar[times[i + 1]].to(x) if i + 1 < len(times) else x.new_tensor(1)
            x = next_alpha.sqrt() * x0 + (1 - next_alpha).sqrt() * eps
        return x

    def training_loss(self, predict, target, condition):
        t = torch.randint(self.timesteps, (len(target),), device=target.device)
        alpha = self.alpha_bar[t].to(target)[:, None, None, None]
        noise = torch.randn_like(target)
        noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
        return F.mse_loss(predict(noisy, t, condition).float(), noise.float())
