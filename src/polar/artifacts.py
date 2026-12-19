"""Small, readable run records kept with outputs outside version control."""

from importlib import metadata
from pathlib import Path
import hashlib
import json
import platform
import subprocess

import numpy as np


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path):
    path = Path(path).resolve()
    record = {"path": str(path), "sha256": sha256(path)}
    try:
        record["git_revision"] = subprocess.check_output(
            ["git", "-C", str(path.parent), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        record["git_revision"] = None
    return record


def dependency_versions():
    result = {"python": platform.python_version()}
    for name in ("torch", "transformers", "accelerate", "pytorch-metric-learning", "iterative-stratification", "numpy", "pandas", "scikit-learn", "safetensors", "faiss-cpu"):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def save_array(path, *, ids, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unicode IDs permit allow_pickle=False on load.
    np.savez_compressed(path, ids=np.asarray(ids, dtype=str), **arrays)
    return path
