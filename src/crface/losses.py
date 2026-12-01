import torch
from torch import nn
from torch.nn import functional as F

from .networks import Perceptual


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


class Objectives(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weights = config.loss
        self.perceptual = Perceptual(config.paths.vgg, config.test_only)

    def forward(self, model, discriminator, images, labels, result):
        protected, recovered, hide_logits, diffusion_loss = result
        anon, rec = protected.image, recovered.image
        original_id = protected.original_identity.detach()
        anon_id = model.identity_encoder(anon)
        with torch.no_grad():
            _, original_logits = model.attribute_teacher(images)
            original_prob = original_logits.sigmoid()
            original_features = self.perceptual(images)
        _, anon_logits = model.attribute_teacher(anon)
        anon_features, rec_features = self.perceptual(anon), self.perceptual(rec)
        p, q = protected.original_projections
        ep, eq = protected.edited_projections
        attr_mode = protected.mode == "attribute"
        anonymous_mode = protected.mode in ("identity", "joint")
        values = {
            "diffusion": diffusion_loss,
            "adversarial": (
                F.softplus(-discriminator(anon)).mean() + F.softplus(-discriminator(rec)).mean()
            ) / 2,
            "cycle": F.l1_loss(rec, images),
            "orthogonality": (p * q).abs().mean() + (ep * eq).abs().mean(),
            "perceptual": sum(
                F.l1_loss(a, x) + F.l1_loss(r, x)
                for a, r, x in zip(anon_features, rec_features, original_features)
            ) / len(original_features),
            "identity": F.l1_loss(anon_id, original_id) if attr_mode else anon.new_zeros(()),
            # Explicit implementation choice: named attribute logits, not arbitrary
            # coordinates of the 256-D semantic vector, define the unedited subset.
            "attribute": masked_mean(
                (anon_logits.sigmoid() - original_prob).abs(), 1 - protected.edit_mask
            ),
            "hiding": F.binary_cross_entropy_with_logits(hide_logits.float(), protected.payload),
            "target_attribute": masked_mean(
                F.binary_cross_entropy_with_logits(anon_logits, protected.target_attributes, reduction="none"),
                protected.edit_mask,
            ),
            "anonymous_identity": (
                (1 - F.cosine_similarity(anon_id, protected.virtual_identity)).mean()
                + F.relu(F.cosine_similarity(anon_id, original_id) - 0.2).mean()
            ) if anonymous_mode else anon.new_zeros(()),
        }
        # FFHQ has no native CelebA labels: frozen-teacher pseudo-labels are
        # explicit here and never used as ground truth in evaluation.
        targets = torch.where(labels >= 0, labels, original_prob)
        values["attribute_classification"] = F.binary_cross_entropy_with_logits(
            protected.attribute_logits, targets
        )
        total = sum(getattr(self.weights, key) * value for key, value in values.items())
        values["total"] = total
        return total, values


def discriminator_loss(discriminator, real, anon, rec):
    return F.softplus(-discriminator(real)).mean() + (
        F.softplus(discriminator(anon.detach())).mean() + F.softplus(discriminator(rec.detach())).mean()
    ) / 2
