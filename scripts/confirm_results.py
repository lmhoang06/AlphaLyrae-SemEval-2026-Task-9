"""Run owner-initiated training/evaluation and save a paper comparison table.

Examples (from the repository root, after installing polar):
  python scripts/confirm_results.py plan --run-dir ../outputs/confirmation-01
  python scripts/confirm_results.py all --run-dir ../outputs/confirmation-01
  python scripts/confirm_results.py evaluate --run-dir ../outputs/confirmation-01

See docs/confirmation.md for data/cache setup, separate stages, and old checkpoints.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from polar.config import load_config, repository_root


# Transcribed from the paper; these are references, never pass/fail targets.
OFFICIAL_TEST = {1: 0.9190, 2: 0.8244, 3: 0.6670}
ORACLE_DEV = {
    "final": {1: 0.9392, 2: 0.8312, 3: 0.7422},
    "no_asl": {2: 0.7733, 3: 0.7365},
    "no_transfer": {2: 0.8316, 3: 0.7448},
    "no_fgm": {1: 0.9437, 2: 0.8274, 3: 0.6470},
    "no_fgm_no_llrd": {1: 0.9393, 2: 0.8034, 3: 0.7282},
    "baseline": {1: 0.9346, 2: 0.7839, 3: 0.7642},
}


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("plan", "train", "evaluate", "oracle", "all"))
    parser.add_argument("--run-dir", type=Path, required=True, help="Run outputs; relative to the shell working directory")
    parser.add_argument("--configs", type=Path, nargs="+", help="Default: the three final configs. At most one config per task")
    parser.add_argument("--data-dir", type=Path, help="Defaults to POLAR_DATA_DIR, or ../data-public relative to the repo")
    parser.add_argument("--cache-dir", type=Path, help="Defaults to POLAR_CACHE_DIR, or the workspace Hugging Face cache")
    parser.add_argument("--model-name", help="Hub model ID or local encoder/tokenizer directory")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--num-workers", type=int, help="Override data-loader workers; 0 is useful for troubleshooting")
    parser.add_argument("--active-folds", type=int, nargs="+", help="Train selected one-based folds")
    parser.add_argument("--fold-init-seed", type=int, help="Optional deterministic per-fold model initialization seed base")
    parser.add_argument("--init-fold", type=int, help="S1 fold checkpoint for S2/S3 transfer (default: config init_fold; Kaggle confirmation selects the highest validation P@1 fold)")
    parser.add_argument("--split", choices=("test", "dev"), default="test", help="End-to-end evaluation split; oracle always uses dev")
    parser.add_argument("--checkpoint-root", type=Path, help="Evaluate existing ROOT/subtaskN/fold_N_best_model; no training")
    parser.add_argument("--s1-predictions", type=Path, help="S1 prediction CSV when evaluating S2/S3 without selecting S1")
    parser.add_argument("--rebuild-oof", action="store_true", help="Re-extract held-out probabilities from checkpoints before calibration")
    parser.add_argument("--allow-partial", action="store_true", help="Explicitly allow partial-fold fixture checks; never a full confirmation")
    return parser


def configured_runs(arguments):
    root = repository_root()
    sources = arguments.configs or [root / f"configs/subtask{task}.yaml" for task in (1, 2, 3)]
    data = Path(arguments.data_dir or os.environ.get("POLAR_DATA_DIR", root.parent / "data-public")).expanduser().resolve()
    cache = Path(arguments.cache_dir or os.environ.get("POLAR_CACHE_DIR", root.parent / ".cache/huggingface/hub")).expanduser().resolve()
    run_dir = arguments.run_dir.expanduser().resolve()
    overrides = {"data_dir": str(data), "cache_dir": str(cache)}
    for name in ("model_name", "device", "num_workers", "active_folds", "fold_init_seed", "init_fold"):
        if getattr(arguments, name) is not None:
            overrides[name] = getattr(arguments, name)
    if arguments.model_name and Path(arguments.model_name).expanduser().exists():
        overrides["model_name"] = str(Path(arguments.model_name).expanduser().resolve())
    runs = []
    for source in sources:
        cfg = load_config(source, base_dir=root, **overrides)
        if Path(cfg.variant).name != cfg.variant or cfg.variant in {".", ".."}:
            raise ValueError("variant must be a single directory name")
        destination = run_dir / f"subtask{cfg.task}" / cfg.variant
        updates = {"output_dir": str(destination)}
        if arguments.checkpoint_root:
            updates["checkpoint_dir"] = str(arguments.checkpoint_root.expanduser().resolve() / f"subtask{cfg.task}")
        cfg = cfg.with_overrides(**updates)
        if len(cfg.fold_numbers) != cfg.folds and not arguments.allow_partial:
            raise ValueError("Partial-fold configs require --allow-partial and are not full confirmation runs")
        runs.append(cfg)
    if len({cfg.task for cfg in runs}) != len(runs):
        raise ValueError("Select at most one configuration per task in each invocation")
    runs.sort(key=lambda cfg: cfg.task)
    # Transfer uses the configured init_fold (fold 2 reproduces the legacy notebooks;
    # the Kaggle confirmation runner overrides it with the best S1 validation P@1 fold).
    selected_s1 = next((cfg for cfg in runs if cfg.task == 1 and cfg.variant == "final"), None)
    if selected_s1:
        upstream = selected_s1.checkpoint_path(1).parent
    elif arguments.checkpoint_root:
        upstream = arguments.checkpoint_root.expanduser().resolve() / "subtask1"
    else:
        upstream = run_dir / "subtask1/final/checkpoints"
    runs = [cfg.with_overrides(transfer_checkpoint_dir=str(upstream)) if cfg.transfer else cfg for cfg in runs]
    return run_dir, runs


def preflight(arguments, run_dir, runs):
    """Validate every requested dependency before the first expensive operation."""
    from polar.data import read_csv, training_frame, make_folds

    trains = arguments.stage in {"train", "all"}
    evaluates = arguments.stage in {"evaluate", "all"}
    if trains and arguments.checkpoint_root:
        raise ValueError("--checkpoint-root is for existing-checkpoint evaluation; use evaluate or oracle")
    if evaluates and any(cfg.variant != "final" or cfg.protocol != "submission" for cfg in runs):
        raise ValueError("End-to-end confirmation uses final submission configs; use train/oracle for ablations")
    for cfg in runs:
        frame = training_frame(read_csv(cfg.csv_path("train"), task=cfg.task, labeled=True), cfg.task)
        make_folds(frame, cfg.task, cfg.folds, cfg.seed)
        splits = {"dev"} if arguments.stage == "oracle" else {arguments.split} if evaluates else set()
        if arguments.stage in {"all", "plan"}:
            splits.add("dev")
            splits.add(arguments.split)
        for split in splits:
            read_csv(cfg.csv_path(split), task=cfg.task, labeled=True)
        if trains:
            if (Path(cfg.output_dir) / "run.json").exists() or any(cfg.checkpoint_path(f).exists() for f in cfg.fold_numbers):
                raise FileExistsError(f"Training output exists: {cfg.output_dir}. Select a new run or a later stage")
            if cfg.eval_steps > cfg.max_steps:
                raise ValueError("eval_steps cannot exceed max_steps")
        elif arguments.stage != "plan":
            from polar.models import checkpoint_file

            for fold in cfg.fold_numbers:
                checkpoint_file(cfg.checkpoint_path(fold))
        if trains and cfg.transfer:
            transfer = Path(cfg.transfer_checkpoint_dir) / f"fold_{cfg.init_fold}_best_model/model.safetensors"
            will_train = any(other.task == 1 and other.variant == "final" and cfg.init_fold in other.fold_numbers for other in runs)
            if not will_train and not transfer.is_file():
                raise FileNotFoundError(f"Train final S1 first; missing transfer checkpoint: {transfer}")
    if evaluates and any(cfg.task != 1 for cfg in runs) and not any(cfg.task == 1 for cfg in runs):
        upstream = arguments.s1_predictions or run_dir / f"subtask1/final/predictions/{arguments.split}/pred_zho.csv"
        if not upstream.is_file():
            raise FileNotFoundError(f"Generate S1 predictions first or supply --s1-predictions: {upstream}")


def score_record(cfg, stage, report, split):
    reference = None
    partial = len(cfg.fold_numbers) != cfg.folds
    if not partial:
        if stage == "oracle":
            reference = ORACLE_DEV.get(cfg.variant, {}).get(cfg.task)
        elif split == "test" and cfg.variant == "final":
            reference = OFFICIAL_TEST[cfg.task]
    score = report["metrics"]["f1_macro"]
    return {"stage": stage, "task": cfg.task, "variant": cfg.variant, "partial_folds": partial,
            "protocol": report["protocol"], "split": "dev" if stage == "oracle" else split,
            "macro_f1": score, "paper_reference": reference,
            "difference": None if reference is None else score - reference, "report": report}


def summary_markdown(summary):
    lines = ["# Confirmation run", "", f"Status: **{summary['status']}**", "",
             "Paper scores are references. A completed run does not establish reproduction.", "",
             "| Stage | Task | Variant | Macro-F1 | Paper reference | Difference |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for record in summary["scores"]:
        reference = "—" if record["paper_reference"] is None else f"{record['paper_reference']:.4f}"
        difference = "—" if record["difference"] is None else f"{record['difference']:+.4f}"
        lines.append(f"| {record['stage']} ({record['split']}) | {record['task']} | {record['variant']} | "
                     f"{record['macro_f1']:.4f} | {reference} | {difference} |")
    if not summary["scores"]:
        lines.extend(["", "No evaluation scores were requested or completed."])
    if "error" in summary:
        lines.extend(["", f"Error: `{summary['error']}`"])
    return "\n".join(lines) + "\n"


def run(arguments):
    from polar.artifacts import dependency_versions, write_json

    run_dir, runs = configured_runs(arguments)
    preflight(arguments, run_dir, runs)
    for cfg in runs:
        print(f"S{cfg.task} {cfg.variant}: folds={cfg.fold_numbers}, max_steps/fold={cfg.max_steps}, "
              f"output={cfg.output_dir}", flush=True)
    if arguments.stage == "plan":
        print(json.dumps([cfg.to_dict() for cfg in runs], indent=2))
        print("Plan and CSV validation passed. No models loaded, training started, or outputs written.")
        return None

    from polar.pipelines import subtask1, multilabel

    summary = {"stage": arguments.stage, "status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
               "configs": [cfg.to_dict() for cfg in runs], "versions": dependency_versions(),
               "completed_operations": [], "scores": [],
               "paper_source": "https://aclanthology.org/2026.semeval-1.72/"}
    # Per-invocation reports preserve earlier stages and variant comparisons.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_path = run_dir / "confirmation" / f"{stamp}.{arguments.stage}.json"

    def save():
        write_json(report_path, summary)
        report_path.with_suffix(".md").write_text(summary_markdown(summary))

    save()
    try:
        if arguments.stage in {"train", "all"}:
            for cfg in runs:
                pipeline = subtask1 if cfg.task == 1 else multilabel
                print(f"Training S{cfg.task} {cfg.variant}", flush=True)
                pipeline.train_folds(cfg)
                summary["completed_operations"].append({"stage": "train", "task": cfg.task, "variant": cfg.variant})
                save()
        if arguments.stage in {"evaluate", "all"}:
            upstream = arguments.s1_predictions or run_dir / f"subtask1/final/predictions/{arguments.split}/pred_zho.csv"
            for cfg in runs:
                print(f"Evaluating S{cfg.task} on all {arguments.split} rows", flush=True)
                if cfg.task == 1:
                    predictions = subtask1.predict(cfg, cfg.csv_path(arguments.split))
                    upstream = predictions
                    report = subtask1.evaluate(cfg, predictions, cfg.csv_path(arguments.split))
                else:
                    if arguments.rebuild_oof:
                        multilabel.collect_oof(cfg)
                    multilabel.calibrate(cfg, allow_partial=arguments.allow_partial)
                    predictions = multilabel.predict(cfg, cfg.csv_path(arguments.split), subtask1_predictions=upstream,
                                                     allow_partial=arguments.allow_partial)
                    report = multilabel.evaluate(cfg, predictions, cfg.csv_path(arguments.split))
                summary["scores"].append(score_record(cfg, "evaluate", report, arguments.split))
                save()
        if arguments.stage in {"oracle", "all"}:
            for cfg in runs:
                print(f"Evaluating S{cfg.task} {cfg.variant} with dev oracle thresholds", flush=True)
                pipeline = subtask1 if cfg.task == 1 else multilabel
                report = pipeline.evaluate_oracle(cfg, cfg.csv_path("dev"))
                summary["scores"].append(score_record(cfg, "oracle", report, "dev"))
                save()
        summary["status"] = "completed"
    except (Exception, KeyboardInterrupt) as error:
        summary["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        summary["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        summary["finished_at"] = datetime.now(timezone.utc).isoformat()
        save()
        print(f"Confirmation report: {report_path}", flush=True)
    print(summary_markdown(summary))
    return summary


if __name__ == "__main__":
    run(argument_parser().parse_args())
