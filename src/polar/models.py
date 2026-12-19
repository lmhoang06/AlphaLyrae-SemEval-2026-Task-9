"""ERNIE models with the original encoder/projection/classifier state-dict keys."""

from pathlib import Path
import logging

import torch
from torch import nn
from torch.nn import functional as F
from transformers import ErnieConfig, ErnieForSequenceClassification, ErnieModel
from safetensors.torch import load_file

from .constants import BACKBONE
from .losses import AsymmetricLossOptimized

logger = logging.getLogger(__name__)


def pretrained_kwargs(cfg):
    return dict(cache_dir=cfg.cache_dir, revision=cfg.model_revision, local_files_only=cfg.local_files_only)


def _encoder(model_name, pretrained, encoder_config, kwargs):
    if encoder_config is not None:
        return ErnieModel(encoder_config)
    if pretrained:
        return ErnieModel.from_pretrained(model_name, **kwargs)
    return ErnieModel(ErnieConfig.from_pretrained(model_name, **kwargs))


class ErnieSoftTripleModel(nn.Module):
    def __init__(self, model_name=BACKBONE, proj_dim=256, load_pretrained_encoder=True,
                 *, encoder_config=None, **kwargs):
        super().__init__()
        self.encoder = _encoder(model_name, load_pretrained_encoder, encoder_config, kwargs)
        self.config = self.encoder.config
        self.hidden_size = self.config.hidden_size
        self.projection = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size), nn.GELU(),
            nn.LayerNorm(self.hidden_size), nn.Linear(self.hidden_size, proj_dim),
        )

    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0, :]
        return {"loss": None, "projected": F.normalize(self.projection(cls), p=2, dim=1),
                "embeddings": F.normalize(cls, p=2, dim=1)}


class ErnieSoftTripleModel_MultiLabel(nn.Module):
    def __init__(self, model_name=BACKBONE, num_classes=5, dropout=0.1, load_pretrained_encoder=True,
                 disable_asl=False, asl_gamma_neg=4, asl_gamma_pos=1, asl_clip=0.05, asl_eps=1e-8,
                 asl_disable_torch_grad_focal_loss=False, asl_reduction="sum", *, encoder_config=None, **kwargs):
        super().__init__()
        self.encoder = _encoder(model_name, load_pretrained_encoder, encoder_config, kwargs)
        self.config = self.encoder.config
        self.hidden_size = self.config.hidden_size
        self.dropout = dropout
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size), nn.LayerNorm(self.hidden_size),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(self.hidden_size, num_classes),
        )
        self.loss_fn = nn.BCEWithLogitsLoss() if disable_asl else AsymmetricLossOptimized(
            gamma_neg=asl_gamma_neg, gamma_pos=asl_gamma_pos, clip=asl_clip, eps=asl_eps,
            disable_torch_grad_focal_loss=asl_disable_torch_grad_focal_loss, reduction=asl_reduction,
        )

    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(cls)
        loss = None if labels is None else self.loss_fn(logits, labels)
        return {"loss": loss, "logits": logits, "embeddings": F.normalize(cls, p=2, dim=1)}


def build_model(cfg, *, pretrained=True, encoder_config=None):
    kwargs = pretrained_kwargs(cfg)
    if cfg.task == 1 and cfg.loss == "cross_entropy":
        if encoder_config is not None:
            encoder_config.num_labels = 2
            return ErnieForSequenceClassification(encoder_config)
        if pretrained:
            return ErnieForSequenceClassification.from_pretrained(cfg.model_name, num_labels=2, **kwargs)
        config = ErnieConfig.from_pretrained(cfg.model_name, **kwargs)
        config.num_labels = 2
        return ErnieForSequenceClassification(config)
    if cfg.task == 1:
        return ErnieSoftTripleModel(cfg.model_name, cfg.projection_dim, pretrained, encoder_config=encoder_config, **kwargs)
    return ErnieSoftTripleModel_MultiLabel(
        cfg.model_name, len(cfg.labels), cfg.dropout, pretrained,
        disable_asl=cfg.loss == "bce", asl_gamma_neg=cfg.gamma_neg,
        asl_gamma_pos=cfg.gamma_pos, asl_clip=cfg.asl_clip, asl_eps=cfg.asl_eps,
        asl_disable_torch_grad_focal_loss=cfg.asl_detach_focal, asl_reduction=cfg.asl_reduction,
        encoder_config=encoder_config, **kwargs,
    )


def checkpoint_file(path: str | Path) -> Path:
    path = Path(path)
    if path.is_dir():
        path = path / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    return path


def load_checkpoint(model, path, *, transfer=False, assign=False):
    """Strict full load, or checked S1 encoder transfer with an explicit report."""
    path = checkpoint_file(path)
    if path.suffix == ".safetensors":
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if transfer and assign:
        raise ValueError("Assignment is only supported for full inference checkpoint loads")
    result = model.load_state_dict(state, strict=not transfer, assign=assign)
    report = {"checkpoint": str(path.resolve()), "missing_keys": list(result.missing_keys),
              "unexpected_keys": list(result.unexpected_keys)}
    if transfer:
        if any(not key.startswith("classifier.") for key in result.missing_keys):
            raise ValueError(f"Incomplete encoder transfer: {report}")
        if any(not key.startswith("projection.") for key in result.unexpected_keys):
            raise ValueError(f"Unexpected transfer keys: {report}")
        logger.warning("S1 transfer: %s", report)
    return report
