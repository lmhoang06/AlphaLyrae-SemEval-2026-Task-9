"""Save-and-Run-All orchestrator for one complete Kaggle confirmation run."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile

from polar.artifacts import write_json
from polar.config import load_config


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = Path(os.environ.get("POLAR_CONFIRM_RUN", "/kaggle/working/outputs/confirmation-kaggle-01")).resolve()
DATA_DIR = Path(os.environ.get("POLAR_DATA_DIR", "/kaggle/working/data-public")).resolve()
CACHE_DIR = Path(os.environ.get("POLAR_CACHE_DIR", "/kaggle/working/huggingface/hub")).resolve()
CHECKPOINT_OWNER = os.environ.get("POLAR_CHECKPOINT_DATASET_OWNER")
ARCHIVE_UPGRADE_REQUIRED: set[int] = set()
KAGGLE_DATASET_TIMEOUT_SECONDS = int(os.environ.get("POLAR_KAGGLE_DATASET_TIMEOUT_SECONDS", "7200"))
KAGGLE_POLL_SECONDS = 30
EXPANDED_LAYOUT_NAME = "<expanded-dataset-layout>"
EXPECTED_FOLDS = 5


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
    test = output / "predictions/test"
    required = (test / "pred_zho.csv", test / "metrics.json", output / "oracle_dev/metrics.json")
    if task > 1:
        required += (output / "thresholds.json", output / "oof.npz")
    return all(path.is_file() for path in required)


def final_fold_checkpoints(output: Path) -> list[Path]:
    checkpoint_root = output / "checkpoints"
    if not checkpoint_root.is_dir():
        return []
    return sorted(checkpoint_root.glob("fold_*_best_model/model.safetensors"))


def expected_fold_count(output: Path) -> int:
    run = read_json(output / "run.json")
    config = run.get("config") if isinstance(run, dict) else None
    try:
        return max(1, int((config or {}).get("folds", 5)))
    except (TypeError, ValueError):
        return 5


def _finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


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


def _run_kaggle_process(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["kaggle", *args], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )


def run_kaggle(
    args: list[str], action: str, *, print_output: bool = False,
    error_markers: tuple[str, ...] = (),
) -> subprocess.CompletedProcess:
    """Run a Kaggle CLI command without hiding its diagnostic output."""
    result = _run_kaggle_process(args)
    output = (result.stdout or "").strip()
    if print_output and output:
        print(output, flush=True)
    marker = next((item for item in error_markers if item.lower() in output.lower()), None)
    if result.returncode or marker:
        detail = output[-4000:] if output else "(Kaggle CLI produced no output)"
        reason = f"exit status {result.returncode}" if result.returncode else f"reported error marker {marker!r}"
        raise RuntimeError(f"{action} failed ({reason}):\n{detail}")
    return result


def parse_dataset_files(output: str) -> dict[str, dict[str, object]]:
    lines = output.splitlines()
    header = next((i for i, line in enumerate(lines) if line.strip().lower().startswith("name,")), None)
    if header is None:
        return {}
    files: dict[str, dict[str, object]] = {}
    for row in csv.DictReader(lines[header:]):
        name = (row.get("name") or "").strip()
        if not name:
            continue
        size_text = (row.get("size") or "").strip().replace(",", "")
        try:
            size = int(float(size_text)) if size_text else 0
        except ValueError:
            size = 0
        files[name] = {"size": size, "created": (row.get("creationDate") or "").strip()}
    return files


def list_dataset_files(dataset: str) -> tuple[dict[str, dict[str, object]] | None, str]:
    result = _run_kaggle_process(["datasets", "files", dataset, "-v", "--page-size", "200"])
    output = result.stdout or ""
    return (parse_dataset_files(output) if result.returncode == 0 else None), output


def probe_dataset(dataset: str) -> dict[str, object]:
    status = _run_kaggle_process(["datasets", "status", dataset])
    status_output = (status.stdout or "").strip()
    files, files_output = list_dataset_files(dataset)
    combined = f"{status_output}\n{files_output}".lower()
    explicitly_missing = any(term in combined for term in ("not found", "notfound", "does not exist", "no such dataset"))
    exists = files is not None or (status.returncode == 0 and not explicitly_missing)
    return {
        "exists": exists,
        "files": files,
        "status_output": status_output,
        "files_output": files_output,
        "status_code": status.returncode,
    }


def wait_for_dataset_files(dataset: str) -> dict[str, dict[str, object]]:
    deadline = time.monotonic() + KAGGLE_DATASET_TIMEOUT_SECONDS
    last_status = ""
    last_files_output = ""
    while True:
        probe = probe_dataset(dataset)
        last_status = str(probe["status_output"])
        last_files_output = str(probe["files_output"])
        if probe["files"] is not None:
            return probe["files"]  # type: ignore[return-value]
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"Timed out waiting for Kaggle Dataset {dataset} to become listable.\n"
                f"Last status output:\n{last_status[-2000:]}\nLast files output:\n{last_files_output[-2000:]}"
            )
        print(
            f"Kaggle Dataset {dataset} is not listable yet (status={last_status[-200:]!r}); "
            f"retrying in {KAGGLE_POLL_SECONDS}s ({remaining / 60:.1f} min remain).", flush=True,
        )
        time.sleep(min(KAGGLE_POLL_SECONDS, remaining))


def remote_layout_is_complete(task: int, files: dict[str, dict[str, object]]) -> bool:
    """Check the file layout Kaggle exposes after expanding an uploaded tar."""
    prefix = f"subtask{task}/final/"
    names = {name.lstrip("./") for name in files}
    required = {
        f"{prefix}run.json",
        f"{prefix}predictions/test/pred_zho.csv",
        f"{prefix}predictions/test/metrics.json",
        f"{prefix}oracle_dev/metrics.json",
    }
    if task > 1:
        required.update({f"{prefix}thresholds.json", f"{prefix}oof.npz"})
    required.update(
        f"{prefix}checkpoints/fold_{fold}_best_model/model.safetensors"
        for fold in range(1, EXPECTED_FOLDS + 1)
    )
    return required.issubset(names)


def remote_backup_size(backup: tuple[str, dict[str, object]]) -> int:
    name, info = backup
    if name == EXPANDED_LAYOUT_NAME:
        return int(info.get("total_size") or 0)
    return int(info.get("size") or 0)


def wait_for_dataset_backup(
    task: int, dataset: str, archive_name: str,
) -> tuple[str, dict[str, object]]:
    deadline = time.monotonic() + KAGGLE_DATASET_TIMEOUT_SECONDS
    last_status = ""
    last_files_output = ""
    while True:
        probe = probe_dataset(dataset)
        files = probe["files"]
        last_status = str(probe["status_output"])
        last_files_output = str(probe["files_output"])
        if isinstance(files, dict):
            if archive_name in files:
                return archive_name, files[archive_name]
            if remote_layout_is_complete(task, files):
                return EXPANDED_LAYOUT_NAME, {"total_size": sum(int(item.get("size") or 0) for item in files.values())}
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"Timed out waiting for the S{task} backup in Kaggle Dataset {dataset}.\n"
                f"Last status output:\n{last_status[-2000:]}\nLast files output:\n{last_files_output[-2000:]}"
            )
        print(
            f"Waiting for S{task} backup in {dataset} (status={last_status[-200:]!r}, "
            f"files_listable={files is not None}); retrying in {KAGGLE_POLL_SECONDS}s "
            f"({remaining / 60:.1f} min remain).", flush=True,
        )
        time.sleep(min(KAGGLE_POLL_SECONDS, remaining))


def find_remote_archive(task: int) -> tuple[bool, tuple[str, dict[str, object]] | None]:
    """Return whether the task Dataset exists and its newest verified backup."""
    dataset = checkpoint_dataset(task)
    probe = probe_dataset(dataset)
    if not probe["exists"]:
        print(f"No checkpoint Dataset found for S{task}; it will be created after training.", flush=True)
        return False, None
    files = probe["files"] if isinstance(probe["files"], dict) else wait_for_dataset_files(dataset)
    pattern = re.compile(rf"^subtask{task}-checkpoints(?:-\d{{8}}T\d{{6}}Z)?\.tar$")
    matches = [(name, info) for name, info in files.items() if pattern.fullmatch(name)]
    if not matches:
        if remote_layout_is_complete(task, files):
            total_size = sum(int(info.get("size") or 0) for info in files.values())
            print(
                f"Kaggle Dataset {dataset} contains a complete expanded S{task} backup; "
                "the uploaded tar was expanded by Kaggle.", flush=True,
            )
            return True, (EXPANDED_LAYOUT_NAME, {"total_size": total_size, "layout": "expanded"})
        print(f"Kaggle Dataset {dataset} exists but has no complete S{task} backup yet.", flush=True)
        return True, None
    return True, max(matches, key=lambda item: (str(item[1].get("created", "")), item[0]))


def require_free_space(required_bytes: int, action: str) -> None:
    free = shutil.disk_usage(RUN_DIR).free
    if free < required_bytes:
        raise RuntimeError(
            f"Not enough Kaggle working-disk space to {action}: "
            f"{free / 2**30:.2f} GiB free, {required_bytes / 2**30:.2f} GiB required. "
            "No local checkpoint was deleted."
        )


def directory_size(path: Path) -> int:
    total = 0
    for child in path.rglob("*"):
        if child.is_file() and "trainer" not in child.relative_to(path).parts:
            total += child.stat().st_size
    return total


def validate_kaggle_owner() -> None:
    if not CHECKPOINT_OWNER:
        return
    result = _run_kaggle_process(["config", "view"])
    output = result.stdout or ""
    match = re.search(r"(?im)^.*\busername\b\s*(?::|=|\s+is(?: now)? set to:|\s+)\s*([A-Za-z0-9_-]+)", output)
    if match and match.group(1).lower() != CHECKPOINT_OWNER.lower():
        raise RuntimeError(
            f"KAGGLE_API_TOKEN belongs to {match.group(1)!r}, but POLAR_CHECKPOINT_DATASET_OWNER is "
            f"{CHECKPOINT_OWNER!r}. Correct the notebook username before training."
        )
    if not match:
        print("Could not parse the authenticated Kaggle username from `kaggle config view`; continuing.", flush=True)


def release_local_checkpoints(task: int, checkpoints: list[Path]) -> None:
    keep_fold = select_s1_fold()[0] if task == 1 else None
    if task == 1 and checkpoints:
        expected = f"fold_{keep_fold}_best_model"
        if not any(model_file.parent.name == expected for model_file in checkpoints):
            raise RuntimeError(
                f"S1 transfer fold {keep_fold} has no local checkpoint, but other fold checkpoints exist. "
                "Refusing to release checkpoints; restore the complete S1 archive or retrain."
            )
    for model_file in checkpoints:
        fold_dir = model_file.parent
        if keep_fold is None or fold_dir.name != f"fold_{keep_fold}_best_model":
            shutil.rmtree(fold_dir, ignore_errors=True)
    print(f"S{task} checkpoint archive verified; local final weights released." +
          (f" S1 fold {keep_fold} (highest validation P@1) remains local for transfer." if task == 1 else ""),
          flush=True)


def upload_and_release(task: int) -> None:
    output = output_for(task)
    checkpoints = final_fold_checkpoints(output)
    receipt_path = RUN_DIR / "checkpoint-archives" / f"subtask{task}.uploaded.json"
    if receipt_path.is_file() and task not in ARCHIVE_UPGRADE_REQUIRED:
        release_local_checkpoints(task, checkpoints)
        return
    if not CHECKPOINT_OWNER:
        raise RuntimeError("Set POLAR_CHECKPOINT_DATASET_OWNER to your Kaggle username before running.")
    if not os.environ.get("KAGGLE_API_TOKEN"):
        raise RuntimeError("Add a Kaggle Secret named KAGGLE_API_TOKEN and expose it to the orchestrator.")

    dataset = checkpoint_dataset(task)
    staging = RUN_DIR / ".checkpoint-upload" / f"subtask{task}"
    legacy_archive_name = f"subtask{task}-checkpoints.tar"
    force_upgrade = task in ARCHIVE_UPGRADE_REQUIRED
    dataset_exists, remote_archive = find_remote_archive(task)
    if remote_archive:
        remote_name, _ = remote_archive
        if remote_name == legacy_archive_name:
            print(f"Kaggle Dataset only has the legacy incomplete {remote_name}; uploading a complete replacement.", flush=True)
            force_upgrade = True
        elif not force_upgrade:
            description = "a complete expanded backup" if remote_name == EXPANDED_LAYOUT_NAME else remote_name
            print(f"Kaggle Dataset already contains {description}; skipping duplicate upload.", flush=True)
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            write_json(receipt_path, {"dataset": dataset, "backup": remote_name,
                                      "verified_existing_at": datetime.now(timezone.utc).isoformat()})
            shutil.rmtree(staging, ignore_errors=True)
            release_local_checkpoints(task, checkpoints)
            return
    if not checkpoints:
        raise RuntimeError(
            f"No final checkpoints found for S{task} and no verified remote archive: {output}. "
            "Local weights were not assumed to be backed up."
        )
    expected_folds = expected_fold_count(output)
    if len(checkpoints) != expected_folds:
        raise RuntimeError(
            f"S{task} has {len(checkpoints)} final fold checkpoint(s), expected {expected_folds}. "
            "Refusing to create an incomplete checkpoint archive; restore the complete archive or retrain."
        )

    staging.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    existing_archives = sorted(
        (path for path in staging.glob(f"subtask{task}-checkpoints*.tar")),
        key=lambda path: path.stat().st_mtime,
    )
    for stale in existing_archives[:-1]:
        stale.unlink(missing_ok=True)
    if existing_archives:
        archive = existing_archives[-1]
        if archive.name == legacy_archive_name:
            archive.unlink(missing_ok=True)
            archive = staging / f"subtask{task}-checkpoints-{stamp}.tar"
    else:
        archive = staging / f"subtask{task}-checkpoints-{stamp}.tar"
    (staging / f".{archive.name}.partial").unlink(missing_ok=True)
    metadata = {
        "title": f"AlphaLyrae POLAR S{task} checkpoints",
        "id": dataset,
        "licenses": [{"name": "other"}],
        "description": "Private model checkpoints and run provenance for AlphaLyrae POLAR SemEval-2026 Task 9.",
    }
    write_json(staging / "dataset-metadata.json", metadata)

    def include_file(info: tarfile.TarInfo):
        if "trainer" in Path(info.name).parts:
            return None
        return info

    if not archive.is_file():
        require_free_space(directory_size(output) + 2**30, f"create the S{task} upload archive")
        partial = staging / f".{archive.name}.partial"
        partial.unlink(missing_ok=True)
        with tarfile.open(partial, "w") as bundle:
            bundle.add(output, arcname=f"subtask{task}/final", filter=include_file)
        partial.replace(archive)

    if dataset_exists:
        command = ["datasets", "version", "-p", str(staging), "-m",
                   f"Upload complete POLAR S{task} outputs and checkpoints", "-q", "-t"]
        action = f"Kaggle Dataset version upload for S{task}"
    else:
        command = ["datasets", "create", "-p", str(staging), "-q", "-t"]
        action = f"Kaggle Dataset creation for S{task}"
    print(f"Uploading S{task} checkpoints to private Kaggle Dataset {dataset}.", flush=True)
    run_kaggle(
        command, action, print_output=True,
        error_markers=("Dataset creation error", "Dataset version creation error", "creation error:", "version creation error:"),
    )
    verified_name, _ = wait_for_dataset_backup(task, dataset, archive.name)
    ARCHIVE_UPGRADE_REQUIRED.discard(task)

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(receipt_path, {"dataset": dataset, "backup": verified_name,
                              "uploaded_at": datetime.now(timezone.utc).isoformat()})
    shutil.rmtree(staging, ignore_errors=True)
    release_local_checkpoints(task, checkpoints)


def _s1_fold_metric(record: dict[str, object]) -> float:
    value = record.get("best_metric")
    if _finite_number(value):
        return float(value)
    history = record.get("history")
    if isinstance(history, list):
        values = [entry["eval_precision_at_1"] for entry in history
                  if isinstance(entry, dict) and _finite_number(entry.get("eval_precision_at_1"))]
        if values:
            return float(max(values))
    raise RuntimeError(f"S1 fold record has no usable validation P@1 metric: fold={record.get('fold')}")


def select_s1_fold(output: Path | None = None) -> tuple[int, list[dict[str, object]]]:
    """Choose the final S1 fold with the highest validation P@1 (paper protocol)."""
    output = output or output_for(1)
    run = read_json(output / "run.json")
    if not run or run.get("status") != "completed":
        raise RuntimeError(f"S1 is not completed; cannot select its transfer fold: {output}")
    folds = run.get("folds")
    if not isinstance(folds, list) or not folds or any(not isinstance(record, dict) for record in folds):
        raise RuntimeError(f"S1 run.json has no valid fold records; cannot select transfer fold: {output}")
    expected = expected_fold_count(output)
    seen = {int(record.get("fold", 0)) for record in folds}
    if seen != set(range(1, expected + 1)):
        raise RuntimeError(f"S1 run.json must contain folds 1..{expected}; found {sorted(seen)}")
    ranking = sorted(
        (dict(record, best_metric=_s1_fold_metric(record)) for record in folds),
        key=lambda record: (-float(record["best_metric"]), int(record["fold"])),
    )
    return int(ranking[0]["fold"]), ranking


def ensure_s1_transfer_selection() -> int:
    best_fold, ranking = select_s1_fold()
    record = {
        "selection_metric": "validation precision_at_1",
        "selected_fold": best_fold,
        "folds": [{"fold": int(item["fold"]), "validation_precision_at_1": float(item["best_metric"])}
                  for item in ranking],
    }
    write_json(output_for(1) / "transfer_fold.json", record)
    print("S1 transfer fold selection (highest validation P@1):", flush=True)
    for item in record["folds"]:
        marker = " <- selected" if item["fold"] == best_fold else ""
        print(f"  fold {item['fold']}: P@1={item['validation_precision_at_1']:.6f}{marker}", flush=True)
    return best_fold


def archive_is_complete(task: int, extracted_output: Path) -> bool:
    run = read_json(extracted_output / "run.json")
    if not run or run.get("status") != "completed":
        return False
    if len(final_fold_checkpoints(extracted_output)) != expected_fold_count(extracted_output):
        return False
    test = extracted_output / "predictions/test"
    required = [test / "pred_zho.csv", test / "metrics.json", extracted_output / "oracle_dev/metrics.json"]
    if task > 1:
        required += [extracted_output / "thresholds.json", extracted_output / "oof.npz"]
    return all(path.is_file() for path in required)


def _validate_archive_member(name: str) -> None:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise RuntimeError(f"Unsafe checkpoint archive path: {name}")


def _extract_tar(archive: Path, destination: Path) -> None:
    with tarfile.open(archive, "r:*") as bundle:
        for member in bundle.getmembers():
            _validate_archive_member(member.name)
        bundle.extractall(destination, filter="data")


def _extract_zip(archive: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            _validate_archive_member(name)
        bundle.extractall(destination)


def _extract_downloaded_archive(download_dir: Path, archive_name: str, expanded: Path) -> None:
    candidates = [
        path for path in sorted(download_dir.rglob("*"))
        if path.is_file() and expanded not in path.parents
    ]
    if not candidates:
        raise RuntimeError(f"Kaggle download for {archive_name} produced no file under {download_dir}")
    extracted_any = False
    extracted_zip = False
    for path in candidates:
        if zipfile.is_zipfile(path):
            _extract_zip(path, expanded)
            extracted_any = True
            extracted_zip = True
        elif tarfile.is_tarfile(path):
            _extract_tar(path, expanded)
            extracted_any = True
    if extracted_zip:
        # Kaggle sometimes serves a zip wrapper around the requested tar.
        for path in sorted(expanded.rglob("*")):
            if path.is_file() and (path.name == archive_name or path.suffixes[-1:] == [".tar"]) and tarfile.is_tarfile(path):
                _extract_tar(path, expanded)
                break
    if not extracted_any and not any(expanded.iterdir()):
        raise RuntimeError(
            f"Downloaded Kaggle file for {archive_name} is not a readable tar/zip archive; "
            "inspect the Kaggle CLI download output above"
        )


def _locate_restored_output(task: int, expanded: Path) -> Path:
    for candidate in (expanded / f"subtask{task}/final", expanded / f"subtask{task}"):
        if candidate.is_dir() and final_fold_checkpoints(candidate):
            return candidate
    raise RuntimeError(f"Downloaded archive is missing final checkpoints for S{task}.")


def restore_task_output(task: int) -> bool:
    """Restore a previously uploaded task bundle before deciding to retrain."""
    dataset = checkpoint_dataset(task)
    _, remote_archive = find_remote_archive(task)
    if remote_archive is None:
        return False
    archive_name, archive_info = remote_archive
    archive_size = remote_backup_size(remote_archive)
    if archive_size:
        require_free_space(archive_size * 2 + 2**30, f"download and extract the S{task} archive")

    download_dir = RUN_DIR / ".checkpoint-restore" / f"subtask{task}"
    download_dir.mkdir(parents=True, exist_ok=True)
    try:
        print(f"Restoring S{task} outputs from {dataset} ({archive_name}).", flush=True)
        download_args = ["datasets", "download", dataset, "--path", str(download_dir)]
        if archive_name != EXPANDED_LAYOUT_NAME:
            download_args[3:3] = ["--file", archive_name]
        run_kaggle(
            download_args,
            f"Kaggle Dataset download for S{task}", print_output=True,
        )
        expanded = download_dir / "expanded"
        expanded.mkdir(exist_ok=True)
        _extract_downloaded_archive(download_dir, archive_name, expanded)
        source_output = _locate_restored_output(task, expanded)
        is_complete = archive_is_complete(task, source_output)
        destination = output_for(task)
        if destination.exists():
            current_run = read_json(destination / "run.json")
            if current_run and current_run.get("status") == "completed" and final_fold_checkpoints(destination):
                if not archive_is_complete(task, destination):
                    ARCHIVE_UPGRADE_REQUIRED.add(task)
                print(f"Local S{task} completed checkpoints already exist; keeping them.", flush=True)
                return True
            if current_run and current_run.get("status") in {"running", "failed", "interrupted"}:
                clear_failed_first_fold(task)
            elif any(destination.iterdir()):
                raise RuntimeError(f"Refusing to merge archived checkpoints into nonempty output: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            shutil.rmtree(destination)
        shutil.move(str(source_output), str(destination))

        receipt_path = RUN_DIR / "checkpoint-archives" / f"subtask{task}.uploaded.json"
        if is_complete:
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            write_json(receipt_path, {"dataset": dataset, "archive": archive_name, "restored_at": datetime.now(timezone.utc).isoformat()})
        else:
            receipt_path.unlink(missing_ok=True)
            ARCHIVE_UPGRADE_REQUIRED.add(task)
        print(f"Restored S{task} final checkpoints; archived evaluation outputs complete={is_complete}.", flush=True)
        return True
    finally:
        shutil.rmtree(download_dir, ignore_errors=True)


def parallel_s1() -> None:
    output = output_for(1)
    full = load_config(ROOT / "configs/subtask1.yaml", data_dir=str(DATA_DIR), cache_dir=str(CACHE_DIR),
                       output_dir=str(output), device="cuda")
    if output.exists():
        existing = read_json(output / "run.json")
        if existing and existing.get("status") == "completed" and len(final_fold_checkpoints(output)) == full.folds:
            print("S1 fold workers were already assembled; evaluating saved checkpoints.", flush=True)
            invoke(1, "evaluate", 0)
            invoke(1, "oracle", 0)
            return
        if existing is None or final_fold_checkpoints(output):
            raise RuntimeError(f"S1 has a partial/unknown local output. Preserve and inspect it before parallel training: {output}")
        shutil.rmtree(output)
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
    shutil.rmtree(worker_root, ignore_errors=True)
    invoke(1, "evaluate", 0)
    invoke(1, "oracle", 0)


def main() -> int:
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Dataset checkout not found: {DATA_DIR}")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Confirmation output: {RUN_DIR}", flush=True)
    usage = shutil.disk_usage(RUN_DIR)
    print(f"Available Kaggle working disk before run: {usage.free / (1024 ** 3):.2f} GiB", flush=True)
    validate_kaggle_owner()

    if completed_run(1):
        print("S1 already completed; reusing its checkpoint and predictions.", flush=True)
    else:
        restored = restore_task_output(1)
        if restored:
            if not completed_run(1):
                invoke(1, "evaluate", 0)
                invoke(1, "oracle", 0)
        else:
            parallel_s1()
        if not completed_run(1):
            raise RuntimeError("S1 restore/training/evaluation finished without its completion artifacts.")

    s1_output = output_for(1)
    if not final_fold_checkpoints(s1_output):
        raise RuntimeError(f"S1 is marked complete but final fold checkpoints are missing: {s1_output}")
    shutil.rmtree(s1_output / "trainer", ignore_errors=True)
    s1_transfer_fold = ensure_s1_transfer_selection()
    selected_s1_checkpoint = s1_output / f"checkpoints/fold_{s1_transfer_fold}_best_model/model.safetensors"
    if not selected_s1_checkpoint.is_file():
        raise RuntimeError(
            f"Selected S1 transfer fold {s1_transfer_fold} is missing its checkpoint: {selected_s1_checkpoint}. "
            "Restore the complete S1 archive or retrain; no local checkpoint was deleted."
        )
    upload_and_release(1)

    for task, gpu in ((2, 0), (3, 1)):
        if completed_run(task):
            print(f"S{task} already completed; verifying its checkpoint archive before continuing.", flush=True)
            upload_and_release(task)
            continue
        restored = restore_task_output(task)
        if restored:
            if not completed_run(task):
                invoke(task, "evaluate", gpu, ("--rebuild-oof",))
                invoke(task, "oracle", gpu)
        else:
            output = output_for(task)
            if output.exists():
                clear_failed_first_fold(task)
            invoke(task, "run", gpu, ("--init-fold", str(s1_transfer_fold)))
        if not completed_run(task):
            raise RuntimeError(f"S{task} restore/training/evaluation finished without completion artifacts.")
        upload_and_release(task)

    print("All three subtasks completed. S2 and S3 ran sequentially to limit shared-disk checkpoint peaks.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Kaggle confirmation stopped: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise
