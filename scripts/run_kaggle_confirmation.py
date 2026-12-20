"""Save-and-Run-All orchestrator for one complete Kaggle confirmation run."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

from polar.artifacts import write_json
from polar.config import load_config


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = Path(os.environ.get("POLAR_CONFIRM_RUN", "/kaggle/working/outputs/confirmation-kaggle-01")).resolve()
DATA_DIR = Path(os.environ.get("POLAR_DATA_DIR", "/kaggle/working/data-public")).resolve()
CACHE_DIR = Path(os.environ.get("POLAR_CACHE_DIR", "/kaggle/working/huggingface/hub")).resolve()
CHECKPOINT_OWNER = os.environ.get("POLAR_CHECKPOINT_DATASET_OWNER")


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def output_for(task: int) -> Path:
    return RUN_DIR / f"subtask{task}" / "final"


def completed_run(task: int) -> bool:
    output = output_for(task)
    run = read_json(output / "run.json")
    if not run or run.get("status") != "completed":
        return False
    if task == 1:
        return (output / "predictions/test/pred_zho.csv").is_file()
    reports = sorted((RUN_DIR / "confirmation").glob("*.all.json"))
    for path in reversed(reports):
        report = read_json(path)
        if report and any(cfg.get("task") == task for cfg in report.get("configs", [])):
            return report.get("status") == "completed"
    return False


def final_fold_checkpoints(output: Path) -> list[Path]:
    checkpoint_root = output / "checkpoints"
    if not checkpoint_root.is_dir():
        return []
    return sorted(checkpoint_root.glob("fold_*_best_model/model.safetensors"))


def clear_failed_first_fold(task: int) -> None:
    output = output_for(task)
    if not output.exists():
        return
    run = read_json(output / "run.json")
    if run is None:
        raise RuntimeError(f"Found output without readable run.json; inspect before changing it: {output}")
    if run.get("status") not in {"failed", "interrupted", "running"}:
        raise RuntimeError(f"S{task} output is not a failed/incomplete run; inspect before retrying: {output}")
    checkpoints = final_fold_checkpoints(output)
    if checkpoints:
        raise RuntimeError(
            f"S{task} has {len(checkpoints)} completed fold checkpoint(s). Automatic retry would overwrite work; "
            "this runner only clears a failed attempt with no completed folds."
        )
    archive = RUN_DIR / "confirmation/failed-attempts"
    archive.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    shutil.copy2(output / "run.json", archive / f"subtask{task}-{stamp}.run.json")
    shutil.rmtree(output)
    print(f"Cleared S{task} failed first-fold output after archiving run.json; confirmation reports/logs are retained.", flush=True)


def invoke(task: int, stage: str, gpu: int, extra: tuple[str, ...] = (), suffix: str | None = None) -> None:
    log_dir = RUN_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"subtask{task}.{stage}{'.' + suffix if suffix else ''}.log"
    env = os.environ.copy()
    env.update({
        "POLAR_DATA_DIR": str(DATA_DIR),
        "POLAR_CONFIRM_RUN": str(RUN_DIR),
        "POLAR_CACHE_DIR": str(CACHE_DIR),
        "POLAR_CUDA_VISIBLE_DEVICES": str(gpu),
        "POLAR_DEVICE": "cuda",
        "HF_HOME": os.environ.get("HF_HOME", str(CACHE_DIR.parent)),
        "HF_HUB_CACHE": str(CACHE_DIR),
        "USE_TF": "0",
        "USE_FLAX": "0",
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2"),
    })
    command = ["bash", str(ROOT / "scripts/run_confirmation.sh"), f"subtask{task}", stage, *extra]
    print(f"Running S{task} {stage} on visible GPU {gpu}; log: {log_path}", flush=True)
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        status = process.wait()
    if status:
        raise subprocess.CalledProcessError(status, command)


def checkpoint_dataset(task: int) -> str:
    if not CHECKPOINT_OWNER:
        raise RuntimeError("Set POLAR_CHECKPOINT_DATASET_OWNER to your Kaggle username before running.")
    return f"{CHECKPOINT_OWNER}/alphalyrae-polar-subtask{task}-checkpoints"


def dataset_files_when_ready(dataset: str, archive_name: str, *, timeout_seconds: int = 1800) -> tuple[bool, str]:
    """Wait for Kaggle dataset processing and return whether the archive exists."""
    deadline = time.monotonic() + timeout_seconds
    last_output = ""
    while True:
        result = subprocess.run(
            ["kaggle", "datasets", "files", dataset, "--page-size", "200"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        last_output = result.stdout
        if result.returncode == 0:
            return archive_name in result.stdout, result.stdout
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"Timed out waiting for Kaggle Dataset {dataset} to become listable. "
                f"Last API output:\n{last_output[-4000:]}"
            )
        print(f"Kaggle Dataset is still processing; checking again in 30 seconds ({remaining / 60:.1f} min remain).",
              flush=True)
        time.sleep(min(30, remaining))


def upload_and_release(task: int) -> None:
    output = output_for(task)
    checkpoints = final_fold_checkpoints(output)
    receipt_path = RUN_DIR / "checkpoint-archives" / f"subtask{task}.uploaded.json"
    if receipt_path.is_file():
        keep_fold = 2 if task == 1 else None
        for model_file in checkpoints:
            fold_dir = model_file.parent
            if keep_fold is None or fold_dir.name != f"fold_{keep_fold}_best_model":
                shutil.rmtree(fold_dir)
        print(f"S{task} checkpoints already archived; cleaned any remaining local copies.", flush=True)
        return
    if not checkpoints:
        raise RuntimeError(f"No final checkpoints found for S{task} and no upload receipt: {output}")
    if not CHECKPOINT_OWNER:
        raise RuntimeError("Set POLAR_CHECKPOINT_DATASET_OWNER to your Kaggle username before running.")
    if not os.environ.get("KAGGLE_API_TOKEN"):
        raise RuntimeError("Add a Kaggle Secret named KAGGLE_API_TOKEN and expose it to the orchestrator.")

    dataset = checkpoint_dataset(task)
    staging = RUN_DIR / ".checkpoint-upload" / f"subtask{task}"
    staging.mkdir(parents=True, exist_ok=True)
    archive = staging / f"subtask{task}-checkpoints.tar"
    metadata = {
        "title": f"AlphaLyrae POLAR S{task} checkpoints",
        "id": dataset,
        "licenses": [{"name": "other"}],
        "description": "Private model checkpoints and run provenance for AlphaLyrae POLAR SemEval-2026 Task 9.",
    }
    write_json(staging / "dataset-metadata.json", metadata)
    with tarfile.open(archive, "w") as bundle:
        bundle.add(checkpoints[0].parent.parent, arcname=f"subtask{task}/checkpoints")
        for name in ("config.resolved.json", "folds.json", "run.json"):
            path = output / name
            if path.is_file():
                bundle.add(path, arcname=f"subtask{task}/{name}")

    status = subprocess.run(["kaggle", "datasets", "status", dataset],
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if status.returncode == 0:
        dataset_exists = True
        already_uploaded, _ = dataset_files_when_ready(dataset, archive.name)
    else:
        listing = subprocess.run(["kaggle", "datasets", "files", dataset, "--page-size", "200"],
                                 text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        dataset_exists = listing.returncode == 0
        already_uploaded = listing.returncode == 0 and archive.name in listing.stdout

    if already_uploaded:
        print(f"Kaggle Dataset already contains {archive.name}; skipping duplicate upload.", flush=True)
    elif dataset_exists:
        command = ["kaggle", "datasets", "version", "-p", str(staging), "-m",
                   f"Upload completed POLAR S{task} fold checkpoints", "-q", "-t"]
    else:
        command = ["kaggle", "datasets", "create", "-p", str(staging), "-q", "-t"]
    if not already_uploaded:
        print(f"Uploading S{task} checkpoints to private Kaggle Dataset {dataset}.", flush=True)
        subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        uploaded, output_text = dataset_files_when_ready(dataset, archive.name)
        if not uploaded:
            raise RuntimeError(
                f"Kaggle Dataset became ready but does not list {archive.name}; local weights kept. "
                f"API output:\n{output_text[-4000:]}"
            )

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(receipt_path, {"dataset": dataset, "archive": archive.name, "uploaded_at": datetime.now(timezone.utc).isoformat()})
    archive.unlink()
    shutil.rmtree(staging)
    keep_fold = 2 if task == 1 else None
    for model_file in checkpoints:
        fold_dir = model_file.parent
        if keep_fold is None or fold_dir.name != f"fold_{keep_fold}_best_model":
            shutil.rmtree(fold_dir)
    print(f"S{task} checkpoint archive verified; local final weights released." +
          (" S1 fold 2 remains local for transfer." if task == 1 else ""), flush=True)


def parallel_s1() -> None:
    output = output_for(1)
    if output.exists():
        existing = read_json(output / "run.json")
        if existing is None or final_fold_checkpoints(output):
            raise RuntimeError(f"S1 has a partial/unknown local output. Preserve and inspect it before parallel training: {output}")
        shutil.rmtree(output)
    full = load_config(ROOT / "configs/subtask1.yaml", data_dir=str(DATA_DIR), cache_dir=str(CACHE_DIR),
                       output_dir=str(output), device="cuda")
    worker_root = RUN_DIR / ".fold-workers"
    pending: list[tuple[int, Path]] = []
    for fold in range(1, full.folds + 1):
        worker_dir = worker_root / f"subtask1-fold{fold}"
        worker_output = worker_dir / "subtask1/final"
        run = read_json(worker_output / "run.json")
        model = worker_output / f"checkpoints/fold_{fold}_best_model/model.safetensors"
        if run and run.get("status") == "completed" and model.is_file():
            continue
        if worker_dir.exists():
            if run and run.get("status") in {"failed", "interrupted", "running"} and not final_fold_checkpoints(worker_output):
                shutil.rmtree(worker_dir)
            else:
                raise RuntimeError(f"Unexpected S1 fold worker output; inspect before retrying: {worker_dir}")
        pending.append((fold, worker_dir))

    for offset in range(0, len(pending), 2):
        wave = pending[offset:offset + 2]
        processes: list[tuple[int, Path, Path, subprocess.Popen]] = []
        for fold, worker_dir in wave:
            worker_output = worker_dir / "subtask1/final"
            log_path = RUN_DIR / "logs" / f"subtask1.train.fold{fold}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env.update({
                "POLAR_DATA_DIR": str(DATA_DIR), "POLAR_CONFIRM_RUN": str(worker_dir),
                "POLAR_CACHE_DIR": str(CACHE_DIR), "POLAR_CUDA_VISIBLE_DEVICES": str(fold % 2),
                "POLAR_DEVICE": "cuda", "HF_HOME": os.environ.get("HF_HOME", str(CACHE_DIR.parent)),
                "HF_HUB_CACHE": str(CACHE_DIR), "USE_TF": "0", "USE_FLAX": "0",
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2"),
            })
            command = ["bash", str(ROOT / "scripts/run_confirmation.sh"), "subtask1", "train",
                       "--active-folds", str(fold), "--fold-init-seed", str(full.seed), "--allow-partial"]
            log = log_path.open("w")
            print(f"Launching S1 fold {fold} on T4 {fold % 2}; log: {log_path}", flush=True)
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            processes.append((fold, worker_dir, log_path, process))
            log.close()
        failures = []
        for fold, worker_dir, log_path, process in processes:
            status = process.wait()
            if status:
                tail = log_path.read_text(errors="replace")[-6000:]
                print(tail, file=sys.stderr, flush=True)
                failures.append((status, process.args))
        if failures:
            status, command = failures[0]
            raise subprocess.CalledProcessError(status, command)

    output.mkdir(parents=True, exist_ok=True)
    main_run = None
    fold_records = []
    for fold in range(1, full.folds + 1):
        worker_output = worker_root / f"subtask1-fold{fold}/subtask1/final"
        worker_run = read_json(worker_output / "run.json")
        source_model = worker_output / f"checkpoints/fold_{fold}_best_model"
        if not worker_run or worker_run.get("status") != "completed" or not (source_model / "model.safetensors").is_file():
            raise RuntimeError(f"S1 fold {fold} worker did not produce a completed checkpoint: {worker_output}")
        if main_run is None:
            main_run = worker_run
            shutil.copy2(worker_output / "folds.json", output / "folds.json")
        destination = output / f"checkpoints/fold_{fold}_best_model"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.move(str(source_model), str(destination))
        record = worker_run["folds"][0]
        record["checkpoint"] = str(destination)
        record["best_checkpoint"] = str(destination)
        fold_records.append(record)
        audit = worker_output / f"optimizer.fold_{fold}.json"
        if audit.is_file():
            shutil.copy2(audit, output / audit.name)

    full.active_folds = None
    full.fold_init_seed = full.seed
    main_run.update({"status": "completed", "config": full.to_dict(), "partial_folds": False,
                     "folds": fold_records})
    write_json(output / "config.resolved.json", full.to_dict())
    write_json(output / "run.json", main_run)
    invoke(1, "evaluate", 0)
    invoke(1, "oracle", 0)


def main() -> int:
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Dataset checkout not found: {DATA_DIR}")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Confirmation output: {RUN_DIR}", flush=True)
    usage = shutil.disk_usage(RUN_DIR)
    print(f"Available Kaggle working disk before run: {usage.free / (1024 ** 3):.2f} GiB", flush=True)

    if completed_run(1):
        print("S1 already completed; reusing its checkpoint and predictions.", flush=True)
    else:
        parallel_s1()
        if not completed_run(1):
            raise RuntimeError("Parallel S1 training/evaluation finished without its completion artifacts.")

    s1_output = output_for(1)
    if not final_fold_checkpoints(s1_output):
        raise RuntimeError(f"S1 is marked complete but final fold checkpoints are missing: {s1_output}")
    shutil.rmtree(s1_output / "trainer", ignore_errors=True)
    upload_and_release(1)

    for task, gpu in ((2, 0), (3, 1)):
        if completed_run(task):
            print(f"S{task} already completed; skipping.", flush=True)
            continue
        output = output_for(task)
        if output.exists():
            clear_failed_first_fold(task)
        invoke(task, "run", gpu)
        if not completed_run(task):
            raise RuntimeError(f"S{task} command returned successfully but its completion report is missing.")
        upload_and_release(task)

    print("All three subtasks completed. S2 and S3 ran sequentially to limit shared-disk checkpoint peaks.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Kaggle confirmation stopped: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise
