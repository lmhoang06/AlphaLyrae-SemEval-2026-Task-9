"""Shared fold training and artifact loading for all three subtasks."""

from functools import partial
from pathlib import Path
import gc
import hashlib
import json
import shutil

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import BertTokenizer, EarlyStoppingCallback, Trainer, TrainingArguments, default_data_collator
from transformers.modeling_utils import no_init_weights

from ..artifacts import dependency_versions, file_record, save_array, sha256, write_json
from ..data import PolarizationDataset, make_folds, read_csv, training_frame
from ..inference import extract_outputs
from ..metrics import metric_selection_metrics, multilabel_selection_metrics
from ..models import build_model, checkpoint_file, load_checkpoint, pretrained_kwargs
from ..runtime import resolve_runtime
from ..seed import seed_everything
from ..training.optim import llrd_optimizer, optimizer_audit
from ..training.trainers import FGMTrainer, HierarchicalTrainer, SoftTripleLossTrainer


def tokenizer_for(cfg):
    return BertTokenizer.from_pretrained(cfg.model_name, **pretrained_kwargs(cfg))


def training_data(cfg):
    raw = read_csv(cfg.csv_path("train"), task=cfg.task, labeled=True)
    frame = training_frame(raw, cfg.task)
    folds = make_folds(frame, cfg.task, cfg.folds, cfg.seed)
    return frame, folds


def fold_manifest(cfg, frame, folds):
    return {
        "task": cfg.task, "seed": cfg.seed, "labels": list(cfg.labels),
        "training_data": file_record(cfg.csv_path("train")),
        "folds": [{"fold": number, "train_ids": frame.iloc[train]["id"].tolist(),
                   "validation_ids": frame.iloc[validation]["id"].tolist()}
                  for number, (train, validation) in enumerate(folds, 1)],
    }


def checked_training_data(cfg):
    frame, folds = training_data(cfg)
    # Check both the requested run and an external checkpoint directory's run.
    candidates = [Path(cfg.output_dir) / "folds.json"]
    if cfg.checkpoint_dir:
        candidates.append(Path(cfg.checkpoint_dir).parent / "folds.json")
    current = None
    for path in dict.fromkeys(candidates):
        if path.exists():
            recorded = json.loads(path.read_text())
            current = current or fold_manifest(cfg, frame, folds)
            if recorded["folds"] != current["folds"] or recorded["training_data"]["sha256"] != current["training_data"]["sha256"]:
                raise ValueError(f"Training data/fold membership differs from recorded artifact: {path}")
    return frame, folds


def load_fold_model(cfg, fold):
    path = cfg.checkpoint_path(fold)
    checkpoint_file(path)  # Fail before attempting any Hub access.
    local_cfg = cfg
    if (path / "config.json").is_file():
        local_cfg = cfg.with_overrides(model_name=str(path), model_revision=None, local_files_only=True)
    # Full strict loading replaces every weight; avoid initializing hundreds of
    # millions of random values and then copying over the same CPU allocations.
    with no_init_weights():
        model = build_model(local_cfg, pretrained=False)
    load_checkpoint(model, path, assign=True)
    return model


def release_model(model):
    model.to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def checkpoint_fingerprints(cfg):
    return {str(number): sha256(checkpoint_file(cfg.checkpoint_path(number))) for number in cfg.fold_numbers}


def inference_signature(cfg, tokenizer=None):
    tokenizer = tokenizer if tokenizer is not None else tokenizer_for(cfg)
    tokenization = {"vocab": tokenizer.get_vocab(), "special_tokens": tokenizer.special_tokens_map,
                    "options": {k: v for k, v in tokenizer.init_kwargs.items() if k != "name_or_path"}}
    digest = hashlib.sha256(json.dumps(tokenization, sort_keys=True, default=str).encode()).hexdigest()
    device, precision = resolve_runtime(cfg.device, cfg.inference_precision)
    return {"max_length": cfg.max_length, "precision": precision, "device": str(device),
            "tokenizer_sha256": digest, "torch": torch.__version__}


def write_oof(cfg, frame, probabilities, tokenizer=None):
    path = Path(cfg.output_dir) / "oof.npz"
    save_array(path, ids=frame["id"], probabilities=probabilities,
               labels=frame[list(cfg.labels)].to_numpy().reshape(probabilities.shape))
    write_json(path.with_suffix(".json"), {
        "task": cfg.task, "labels": list(cfg.labels), "source": "held_out_training_folds",
        "training_data": file_record(cfg.csv_path("train")), "folds": cfg.fold_numbers,
        "checkpoints": checkpoint_fingerprints(cfg), "oof_sha256": sha256(path),
        "preprocessing": inference_signature(cfg, tokenizer),
    })


def collect_oof_predictions(cfg, frame, folds, tokenizer):
    """Infer after all training, using fresh models without Trainer's autocast wrapper."""
    shape = (len(frame),) if cfg.task == 1 else (len(frame), len(cfg.labels))
    values = np.full(shape, np.nan, dtype=np.float32)
    for number in cfg.fold_numbers:
        model = load_fold_model(cfg, number)
        indices = folds[number - 1][1]
        probabilities = extract_outputs(model, frame.iloc[indices], tokenizer, cfg, key="logits")
        values[indices] = probabilities[:, 1] if cfg.task == 1 else probabilities
        release_model(model)
        del model
    write_oof(cfg, frame, values, tokenizer)
    return values


def train(cfg):
    cfg.validate()
    output = Path(cfg.output_dir)
    if (output / "run.json").exists() or any(cfg.checkpoint_path(fold).exists() for fold in cfg.fold_numbers):
        raise FileExistsError("Run/checkpoints already exist; select a new output_dir and checkpoint_dir")
    if cfg.eval_steps > cfg.max_steps:
        raise ValueError("eval_steps must not exceed max_steps so a best checkpoint can be selected")
    device, precision = resolve_runtime(cfg.device, cfg.precision)
    seed_everything(cfg.seed)
    frame, folds = training_data(cfg)
    tokenizer = tokenizer_for(cfg)
    dataset = PolarizationDataset(
        frame, tokenizer, task=cfg.task, max_length=cfg.max_length,
        pretokenize=cfg.cache_tokenization,
        cache_dir=Path(cfg.cache_dir).parent / "polar_tokens" if cfg.cache_tokenization else None,
    )
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.resolved.json", cfg.to_dict())
    write_json(output / "folds.json", fold_manifest(cfg, frame, folds))
    run = {
        "status": "running", "result_kind": "refactored_training", "config": cfg.to_dict(),
        "versions": dependency_versions(), "device": str(device), "precision": precision,
        "inference_precision": resolve_runtime(cfg.device, cfg.inference_precision)[1],
        "partial_folds": len(cfg.fold_numbers) != cfg.folds, "folds": [],
    }
    write_json(output / "run.json", run)
    try:
        for number in cfg.fold_numbers:
            train_indices, val_indices = folds[number - 1]
            train_dataset = dataset.select(train_indices)
            val_dataset = dataset.select(val_indices)
            if cfg.fold_init_seed is not None:
                seed_everything(cfg.fold_init_seed + number)
            model = build_model(cfg)
            transfer_report = None
            if cfg.transfer:
                transfer_report = load_checkpoint(
                    model, Path(cfg.transfer_checkpoint_dir) / f"fold_{cfg.init_fold}_best_model", transfer=True,
                )
            arguments = TrainingArguments(
                output_dir=str(output / "trainer" / f"fold_{number}"), max_steps=cfg.max_steps,
                learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay,
                lr_scheduler_type="cosine", warmup_ratio=cfg.warmup_ratio,
                per_device_train_batch_size=cfg.train_batch_size, per_device_eval_batch_size=cfg.eval_batch_size,
                eval_strategy="steps", eval_steps=cfg.eval_steps, logging_steps=cfg.eval_steps,
                save_strategy="best", load_best_model_at_end=True, save_total_limit=2,
                save_only_model=not cfg.save_optimizer_state,
                metric_for_best_model="loss" if cfg.loss == "cross_entropy" else "precision_at_1" if cfg.task == 1 else "f1_macro",
                greater_is_better=cfg.loss != "cross_entropy", seed=cfg.seed,
                dataloader_num_workers=cfg.num_workers, bf16=precision == "bf16", use_cpu=device.type == "cpu",
                report_to="none", remove_unused_columns=False,
            )
            if arguments.world_size != 1 or arguments.n_gpu > 1:
                raise ValueError("Notebook parity supports one device; expose a single GPU with CUDA_VISIBLE_DEVICES")
            kwargs = dict(
                model=model, args=arguments, train_dataset=train_dataset, eval_dataset=val_dataset,
                data_collator=default_data_collator, processing_class=tokenizer,
                callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.patience)],
            )
            if cfg.use_llrd:
                kwargs["optimizers"] = (llrd_optimizer(model, cfg), None)
            if cfg.task == 1 and cfg.loss == "softtriple":
                kwargs["compute_metrics"] = partial(metric_selection_metrics, embedding=cfg.selection_embedding)
                trainer = SoftTripleLossTrainer(cfg=cfg, **kwargs)
            elif cfg.task == 1:
                trainer = HierarchicalTrainer(**kwargs)
            else:
                kwargs["compute_metrics"] = partial(multilabel_selection_metrics, label_names=cfg.labels)
                trainer = FGMTrainer(fgm_epsilon=cfg.fgm_epsilon, **kwargs) if cfg.fgm_epsilon > 0 else Trainer(**kwargs)
            trainer.create_optimizer()
            loss_module = getattr(trainer, "soft_triple_loss", None)
            audit = optimizer_audit(model, trainer.optimizer, loss_module)
            write_json(output / f"optimizer.fold_{number}.json", audit)
            training_result = trainer.train()
            path = cfg.checkpoint_path(number)
            trainer.save_model(str(path))
            model.config.save_pretrained(path)
            if loss_module is not None:
                save_file({key: value.detach().contiguous().cpu() for key, value in loss_module.state_dict().items()},
                          str(path / "softtriple.training_end.safetensors"))
            record = {
                "fold": number, "checkpoint": str(path), "checkpoint_sha256": sha256(path / "model.safetensors"),
                "model_revision": getattr(model.config, "_commit_hash", None),
                "transfer": transfer_report, "optimizer": audit, "train_metrics": training_result.metrics,
                "best_metric": float(trainer.state.best_metric), "best_checkpoint": str(path),
                "history": trainer.state.log_history,
            }
            run["folds"].append(record)
            write_json(output / "run.json", run)
            if not cfg.save_optimizer_state:
                # The selected fold has been copied to its final checkpoint.
                # Trainer's intermediate best-model snapshots are duplicates
                # and can be larger than the Kaggle working disk budget.
                shutil.rmtree(arguments.output_dir, ignore_errors=True)
            del trainer, loss_module, kwargs, model, train_dataset, val_dataset
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if cfg.task != 1 or cfg.loss == "cross_entropy":
            # Match the notebook order: train every fold, then reload fresh
            # checkpoint models for inference. Reusing Trainer's model would
            # retain Accelerate's bf16 forward wrapper despite fp32 config.
            collect_oof_predictions(cfg, frame, folds, tokenizer)
        run["status"] = "completed"
        write_json(output / "run.json", run)
    except Exception as error:
        run["status"], run["error"] = "failed", f"{type(error).__name__}: {error}"
        write_json(output / "run.json", run)
        raise
    return run
