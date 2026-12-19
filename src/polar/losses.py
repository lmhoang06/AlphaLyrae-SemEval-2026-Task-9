"""Asymmetric Loss adapted from Alibaba-MIIL/ASL (MIT; see THIRD_PARTY_NOTICES.md)."""

import torch
from torch import nn


class AsymmetricLossOptimized(nn.Module):
    """Notebook ASL with per-label exponents and explicit reduction.

    Nonpersistent buffers follow the model's device without changing legacy
    state-dict keys. Scoped grad mode also keeps inference under no_grad().
    """

    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-8,
                 disable_torch_grad_focal_loss=False, reduction="sum"):
        super().__init__()
        self.register_buffer("gamma_neg", torch.as_tensor(gamma_neg, dtype=torch.float32), persistent=False)
        self.register_buffer("gamma_pos", torch.as_tensor(gamma_pos, dtype=torch.float32), persistent=False)
        self.clip, self.eps = clip, eps
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss
        self.reduction = reduction

    def forward(self, x, y):
        anti_targets = 1 - y
        xs_pos = torch.sigmoid(x)
        xs_neg = 1.0 - xs_pos
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)
        loss = y * torch.log(xs_pos.clamp(min=self.eps))
        loss = loss + anti_targets * torch.log(xs_neg.clamp(min=self.eps))
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.disable_torch_grad_focal_loss):
            weight = torch.pow(
                1 - xs_pos * y - xs_neg * anti_targets,
                self.gamma_pos * y + self.gamma_neg * anti_targets,
            )
        loss = -loss * weight
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction != "none":
            raise ValueError(f"Unknown reduction: {self.reduction}")
        return loss
