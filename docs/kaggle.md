# Kaggle and Colab runs

**Use the ready-to-upload [Kaggle notebook](../notebooks/06_kaggle_confirmation.ipynb)** for Save and Run All. It includes settings, setup, Kaggle Secrets checks, GPU/data preflight, training, diagnostic logs, and result display in execution order. The commands below are reference material; do not run a separate S1 training cell before the notebook's orchestrator.

The confirmation runner is portable after the repository branch has been published. It does not require the local `.venv`; the wrapper falls back to `python3` and adds `src/` to `PYTHONPATH`. The data repository remains a separate checkout.

## Prepare a Kaggle notebook

Enable GPU acceleration, preferably a Kaggle instance with two T4 GPUs. This setup cell is safe to rerun with Kaggle's Save and Run All: it updates an existing code checkout or clones it on the first run, and pins the data checkout to the validated revision. That revision (`43789fdb3464199e7480752f2ce521c697ce722f`) is the current `Polar-SemEval/data-public` `main` commit; keep it pinned unless the organizers publish a newly validated data revision.

```bash
%%bash
set -euo pipefail
cd /kaggle/working
if [[ -d AlphaLyrae-SemEval-2026-Task-9/.git ]]; then
  git -C AlphaLyrae-SemEval-2026-Task-9 fetch origin refactor/polar-research-package
  git -C AlphaLyrae-SemEval-2026-Task-9 checkout -B refactor/polar-research-package \
    origin/refactor/polar-research-package
else
  git clone --branch refactor/polar-research-package --single-branch \
    https://github.com/lmhoang06/AlphaLyrae-SemEval-2026-Task-9.git
fi
if [[ ! -d data-public/.git ]]; then
  git clone https://github.com/Polar-SemEval/data-public.git
fi
git -C data-public checkout 43789fdb3464199e7480752f2ce521c697ce722f
cd AlphaLyrae-SemEval-2026-Task-9

# Install the package dependencies into the Kaggle Python environment.
# Kaggle commonly already has torch; the resolver keeps a compatible install.
python -m pip install -U kaggle
python -m pip install -e .

export POLAR_DATA_DIR=/kaggle/working/data-public
export POLAR_CONFIRM_RUN=/kaggle/working/outputs/confirmation-kaggle-01
export POLAR_CACHE_DIR=/kaggle/working/huggingface/hub
export HF_HOME=/kaggle/working/huggingface
export HF_HUB_CACHE="$POLAR_CACHE_DIR"
export POLAR_DEVICE=cuda
export POLAR_CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
```

In Kaggle Notebook **Add-ons → Secrets**, add a secret labeled `KAGGLE_API_TOKEN` using a token from Kaggle account settings. The orchestrator uploads each completed subtask's checkpoint bundle to a private Kaggle Dataset named `alphalyrae-polar-subtaskN-checkpoints` under your username. No token is written to the notebook or repository.

Optionally run a no-training preflight. Since Kaggle shell cells have separate environments, set the data path in this cell too:

```bash
%%bash
cd /kaggle/working/AlphaLyrae-SemEval-2026-Task-9
POLAR_DATA_DIR=/kaggle/working/data-public bash scripts/run_confirmation.sh subtask1 plan
```

For training, use the Save and Run All orchestrator below; it captures per-task logs and handles a failed first-fold retry without asking you to intervene during the notebook run.

## Save and Run All

Kaggle notebooks run the saved cells from the start. After the idempotent setup cell, use this Python cell as the training cell. Replace `your-kaggle-username` once. It reads the token from Kaggle Secrets, reuses completed S1, removes only failed S2/S3 first-fold outputs with no completed fold checkpoint, and writes logs under the confirmation directory.

```python
import os
import subprocess
import sys
from kaggle_secrets import UserSecretsClient

os.environ.update({
    "POLAR_DATA_DIR": "/kaggle/working/data-public",
    "POLAR_CONFIRM_RUN": "/kaggle/working/outputs/confirmation-kaggle-01",
    "POLAR_CACHE_DIR": "/kaggle/working/huggingface/hub",
    "POLAR_CHECKPOINT_DATASET_OWNER": "your-kaggle-username",
})
os.environ["KAGGLE_API_TOKEN"] = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
subprocess.run([sys.executable, "scripts/run_kaggle_confirmation.py"], check=True)
```

For a new S1 run, five fold workers run in pairs on the two T4s. Per-fold data, batch, loss, optimizer, and Trainer seed stay the same. A deterministic fold-specific initialization seed replaces the previous sequential RNG carryover, so the fold runs are reproducible but are not bit-for-bit equivalent to the old sequential S1 run. Existing completed S1 is reused and never retrained. The S1 transfer fold for downstream transfer is not fixed: the runner ranks all five folds by their recorded validation `precision_at_1` (`best_metric`) and passes the winning fold to S2 and S3 via `--init-fold`; the ranking is written to `subtask1/final/transfer_fold.json`.

After each completed fold, the temporary Trainer checkpoint copies are removed. After each task's predictions and evaluations finish, the complete task output is archived as a timestamped tar in its private Kaggle Dataset. Kaggle Dataset creation/versioning is asynchronous: the runner prints the CLI result, treats an exit-zero creation/version error as a failure, polls until the exact archive is listed, and only then writes its receipt and releases local weights. It checks free disk before creating the archive and before downloading/extracting a restore. On Save and Run All retry, it first looks for a verified remote archive—including the earlier legacy layout from the failed S1 attempt—restores it when local outputs are absent, evaluates it if its archived evaluation artifacts are missing, and uploads a complete replacement tar. A legacy plain-name archive is always treated as incomplete and replaced by a full timestamped archive, even when local outputs are already complete. A completed downstream task is not skipped until its archive has been verified. To force clean retraining, delete any existing private checkpoint Datasets before Save and Run All; otherwise verified remote archives are restored instead of retrained. The S1 fold with the highest validation P@1 is selected as the transfer fold for S2 and S3; S1 keeps that fold locally after upload. S2 and S3 run sequentially to reduce shared-disk peaks.

## Runtime and persistence

The full encoder is downloaded into `POLAR_CACHE_DIR` on first use. Outputs and caches under `/kaggle/working` survive during the current session but are not a durable backup. Attach a Kaggle Dataset or download the confirmation directory after each task if you need it across sessions. Do not reuse a directory containing `run.json` or fold checkpoints for a new training run; choose another `POLAR_CONFIRM_RUN`.

Kaggle's working disk must hold the model cache and final checkpoints. If S1 completed with an older runner, its `subtask1/final/trainer/` directory may still contain duplicate snapshots. After verifying S1's `run.json` says `completed` and its five final fold checkpoints exist, that specific `trainer/` directory can be removed to recover disk space; keep `checkpoints/`, predictions, and reports. The current runner removes each temporary Trainer fold directory after copying its final checkpoint.

The refactor is published on `refactor/polar-research-package`, so the `git clone --branch ...` command above can be used directly from Kaggle.
