"""Small, flat experiment configs with explicit path and protocol semantics."""

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
import math
import os

import yaml

from .constants import ASL_GAMMA_NEG, BACKBONE, BACKBONE_REVISION, LABELS


@dataclass
class ExperimentConfig:
    task: int = 1
    variant: str = "final"
    model_name: str = BACKBONE
    model_revision: str | None = BACKBONE_REVISION
    local_files_only: bool = False
    cache_dir: str = ".cache/huggingface/hub"
    data_dir: str = "data/polar"
    output_dir: str = "outputs/subtask1/final"
    checkpoint_dir: str | None = None
    transfer_checkpoint_dir: str | None = None
    init_fold: int = 2
    transfer: bool = False
    language: str = "zho"
    seed: int = 42
    folds: int = 5
    active_folds: list[int] | None = None  # One-based; a subset is a partial run.
    max_length: int = 96
    max_steps: int = 3000
    eval_steps: int = 100
    patience: int = 5
    train_batch_size: int = 24
    eval_batch_size: int = 32
    num_workers: int = 4
    cache_tokenization: bool = True
    save_optimizer_state: bool = False
    fold_init_seed: int | None = None
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    use_llrd: bool = True
    layer_decay: float = 0.95
    fgm_epsilon: float = 0.2
    device: str = "auto"
    precision: str = "bf16"
    inference_precision: str = "fp32"
    loss: str = "softtriple"
    projection_dim: int = 256
    dropout: float = 0.1
    centers_per_class: int = 10
    softtriple_lambda: float = 20.0
    softtriple_gamma: float = 0.1
    softtriple_margin: float = 0.01
    optimize_centers: bool = False
    loss_learning_rate: float = 0.01
    loss_weight_decay: float = 0.01
    selection_embedding: str = "embeddings"  # Legacy predictions[1] is normalized CLS.
    gamma_neg: list[float] | None = None
    gamma_pos: float = 1.0
    asl_clip: float = 0.05
    asl_eps: float = 1e-8
    asl_detach_focal: bool = False
    asl_reduction: str = "sum"
    knn_k: int = 49
    threshold: float = 0.4
    protocol: str = "submission"  # Oracle evaluation is always an explicit call.

    @property
    def labels(self) -> tuple[str, ...]:
        return LABELS[self.task]

    @property
    def fold_numbers(self) -> list[int]:
        return list(range(1, self.folds + 1)) if self.active_folds is None else self.active_folds

    def csv_path(self, split: str) -> Path:
        if split not in {"train", "dev", "test"}:
            raise ValueError(f"Unknown split: {split}")
        return Path(self.data_dir) / split / f"{self.language}.csv"

    def checkpoint_path(self, fold: int) -> Path:
        return Path(self.checkpoint_dir or Path(self.output_dir) / "checkpoints") / f"fold_{fold}_best_model"

    def validate(self):
        if type(self.task) is not int or self.task not in LABELS:
            raise ValueError("task must be 1, 2, or 3")
        if self.loss not in ({"softtriple", "cross_entropy"} if self.task == 1 else {"asl", "bce"}):
            raise ValueError(f"Invalid loss {self.loss!r} for subtask {self.task}")
        for name in ("folds", "max_length", "max_steps", "eval_steps", "patience", "train_batch_size", "eval_batch_size", "projection_dim", "centers_per_class", "knn_k"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.folds < 2 or not self.fold_numbers or len(set(self.fold_numbers)) != len(self.fold_numbers):
            raise ValueError("Use at least two folds and a nonempty list of distinct active_folds")
        if any(not isinstance(f, int) or f < 1 or f > self.folds for f in self.fold_numbers):
            raise ValueError("active_folds must contain one-based fold numbers")
        if (type(self.num_workers) is not int or self.num_workers < 0
                or type(self.init_fold) is not int or self.init_fold < 1
                or (self.fold_init_seed is not None and (type(self.fold_init_seed) is not int or self.fold_init_seed < 0))
                or type(self.seed) is not int or self.seed < 0):
            raise ValueError("Invalid worker count, fold initialization seed, or one-based init_fold")
        if self.transfer and (self.task == 1 or not self.transfer_checkpoint_dir):
            raise ValueError("Downstream transfer requires transfer_checkpoint_dir")
        if self.gamma_neg is not None and (self.task == 1 or len(self.gamma_neg) != len(self.labels)):
            raise ValueError("gamma_neg must follow the task's exact label order")
        if self.gamma_neg is not None and any(g < 0 for g in self.gamma_neg):
            raise ValueError("gamma_neg must be nonnegative")
        numeric = ("learning_rate", "weight_decay", "warmup_ratio", "layer_decay", "fgm_epsilon",
                   "dropout", "threshold", "gamma_pos", "asl_clip", "asl_eps", "softtriple_lambda",
                   "softtriple_gamma", "softtriple_margin", "loss_learning_rate", "loss_weight_decay")
        if any(not isinstance(getattr(self, key), (int, float)) or not math.isfinite(getattr(self, key)) for key in numeric):
            raise ValueError("Numeric configuration values must be finite")
        if self.gamma_neg is not None and any(not math.isfinite(g) for g in self.gamma_neg):
            raise ValueError("gamma_neg must be finite")
        if not 0 < self.layer_decay <= 1 or not 0 <= self.warmup_ratio <= 1:
            raise ValueError("Invalid layer_decay or warmup_ratio")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.fgm_epsilon < 0:
            raise ValueError("Invalid optimizer or FGM parameter")
        if not 0 <= self.dropout < 1 or not 0 <= self.threshold <= 1:
            raise ValueError("Invalid dropout or threshold")
        if self.gamma_pos < 0 or self.asl_eps <= 0 or self.asl_clip < 0 or self.softtriple_gamma <= 0:
            raise ValueError("Invalid loss parameters")
        if self.softtriple_lambda <= 0 or self.softtriple_margin < 0 or self.loss_learning_rate <= 0 or self.loss_weight_decay < 0:
            raise ValueError("Invalid SoftTriple parameters")
        if self.asl_reduction not in {"sum", "mean", "none"}:
            raise ValueError("Invalid ASL reduction")
        if self.precision not in {"bf16", "fp32"} or self.inference_precision not in {"bf16", "fp32"}:
            raise ValueError("Supported precision: bf16 or fp32")
        if self.selection_embedding not in {"embeddings", "projected"}:
            raise ValueError("Invalid selection_embedding")
        if self.protocol not in {"submission", "oracle_dev"}:
            raise ValueError("Supported protocols: submission or oracle_dev")
        if type(self.cache_tokenization) is not bool or type(self.save_optimizer_state) is not bool:
            raise ValueError("cache_tokenization and save_optimizer_state must be boolean")
        return self

    def with_overrides(self, **overrides):
        """Override an already resolved config (use absolute paths for path overrides)."""
        return replace(self, **overrides).validate()

    def to_dict(self):
        return asdict(self)


def repository_root(start: str | Path | None = None) -> Path:
    """Find configs from repo root or notebooks/, without modifying sys.path."""
    origin = Path(start or Path.cwd()).resolve()
    for candidate in (origin, *origin.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir():
            return candidate
    raise FileNotFoundError("Run from this repository or pass base_dir to load_config")


def load_config(path: str | Path, *, base_dir: str | Path | None = None, **overrides) -> ExperimentConfig:
    path = Path(path).expanduser()
    if not path.is_absolute() and not path.is_file():
        path = repository_root(base_dir) / path
    path = path.resolve()
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("A config must be a YAML mapping")
    raw = {**raw, **overrides}
    allowed = {f.name for f in fields(ExperimentConfig)}
    if set(raw) - allowed:
        raise ValueError(f"Unknown config keys: {sorted(set(raw) - allowed)}")
    task, variant = raw.get("task", 1), raw.get("variant", "final")
    defaults = dict(
        task=task, variant=variant, train_batch_size=24 if task == 1 else 8,
        loss="softtriple" if task == 1 else "asl", transfer=task != 1,
        gamma_neg=list(ASL_GAMMA_NEG[task]) if task in ASL_GAMMA_NEG else None,
    )
    root = Path(base_dir).resolve() if base_dir else repository_root(path.parent)
    output_root = os.environ.get("POLAR_OUTPUT_ROOT", "outputs")
    defaults["output_dir"] = str(Path(output_root) / f"subtask{task}" / variant)
    defaults["transfer_checkpoint_dir"] = str(Path(output_root) / "subtask1/final/checkpoints")
    cfg = ExperimentConfig(**{**defaults, **raw})
    # Environment values are defaults; explicit YAML and function overrides win.
    for field, env in (("data_dir", "POLAR_DATA_DIR"), ("cache_dir", "POLAR_CACHE_DIR"), ("model_name", "POLAR_MODEL_NAME")):
        if field not in raw and env in os.environ:
            setattr(cfg, field, os.environ[env])
    for field in ("data_dir", "output_dir", "checkpoint_dir", "transfer_checkpoint_dir", "cache_dir"):
        value = getattr(cfg, field)
        if value is not None:
            expanded = os.path.expandvars(value)
            if "$" in expanded:
                raise ValueError(f"Unresolved environment variable in {field}: {value}")
            p = Path(expanded).expanduser()
            setattr(cfg, field, str((root / p).resolve() if not p.is_absolute() else p.resolve()))
    model_path = Path(cfg.model_name).expanduser()
    if (root / model_path).exists() or model_path.is_absolute() or cfg.model_name.startswith("."):
        cfg.model_name = str((root / model_path).resolve())
        if "model_revision" not in raw:
            cfg.model_revision = None
    return cfg.validate()
