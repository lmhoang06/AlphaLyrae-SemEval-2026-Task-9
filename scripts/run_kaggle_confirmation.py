"""Save-and-Run-All orchestrator for one complete Kaggle confirmation run."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = Path(os.environ.get("POLAR_CONFIRM_RUN", "/kaggle/working/outputs/confirmation-kaggle-01")).resolve()
DATA_DIR = Path(os.environ.get("POLAR_DATA_DIR", "/kaggle/working/data-public")).resolve()
CACHE_DIR = Path(os.environ.get("POLAR_CACHE_DIR", "/kaggle/working/huggingface/hub")).resolve()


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


def invoke(task: int, stage: str, gpu: int) -> None:
    log_dir = RUN_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"subtask{task}.{stage}.log"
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
    command = ["bash", str(ROOT / "scripts/run_confirmation.sh"), f"subtask{task}", stage]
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
        invoke(1, "run", 0)
        if not completed_run(1):
            raise RuntimeError("S1 command returned successfully but its completion artifacts are missing.")

    s1_output = output_for(1)
    if not final_fold_checkpoints(s1_output):
        raise RuntimeError(f"S1 is marked complete but final fold checkpoints are missing: {s1_output}")
    shutil.rmtree(s1_output / "trainer", ignore_errors=True)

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

    print("All three subtasks completed. S2 and S3 ran sequentially to limit shared-disk checkpoint peaks.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Kaggle confirmation stopped: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise
