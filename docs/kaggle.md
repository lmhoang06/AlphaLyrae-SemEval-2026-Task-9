# Kaggle and Colab runs

The confirmation runner is portable after the repository branch has been published. It does not require the local `.venv`; the wrapper falls back to `python3` and adds `src/` to `PYTHONPATH`. The data repository remains a separate checkout.

## Prepare a Kaggle notebook

Enable GPU acceleration, preferably a Kaggle instance with two T4 GPUs. This setup cell is safe to rerun with Kaggle's Save and Run All: it updates an existing code checkout or clones it on the first run, and pins the data checkout to the validated revision.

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

Run a no-training preflight before committing GPU time:

```bash
bash scripts/run_confirmation.sh subtask1 plan
```

Run S1 in its own cell first, keeping the same `POLAR_CONFIRM_RUN`. Save its output to a log so a Kaggle cell failure preserves the Python traceback:

```bash
set -o pipefail
bash scripts/run_confirmation.sh subtask1 run 2>&1 | tee /kaggle/working/subtask1.log
```

Wait for exit code 0 and verify that `subtask1/final/run.json` says `"status": "completed"` and `subtask1/final/predictions/test/pred_zho.csv` exists before launching downstream work. S2 and S3 both transfer from the S1 fold 2 checkpoint and use its test prediction CSV. Save or download `/kaggle/working/outputs/confirmation-kaggle-01/` after S1 if the session may be reclaimed.

If S1 fails, do not start the dual-GPU cell. Inspect these files and the final traceback in the Kaggle output:

```bash
cat /kaggle/working/outputs/confirmation-kaggle-01/subtask1/final/run.json
ls -lt /kaggle/working/outputs/confirmation-kaggle-01/confirmation
tail -n 100 /kaggle/working/subtask1.log
```

`run.json` records the completed folds and, for a caught training exception, its error. A status left as `running` usually means the process was terminated before it could record the exception. The current runner does not resume an interrupted fold; preserve the directory and logs when diagnosing instead of rerunning training into the same output path.

## Save and Run All

Kaggle notebooks run the saved cells from the start. After the idempotent setup cell, use the orchestrator below as the training cell. It reuses completed S1, removes only failed S2/S3 first-fold outputs with no completed fold checkpoint, and writes logs under the confirmation directory. It runs S2 then S3 sequentially because the T4s share the same working disk.

```bash
%%bash
set -euo pipefail
cd /kaggle/working/AlphaLyrae-SemEval-2026-Task-9
export POLAR_DATA_DIR=/kaggle/working/data-public
export POLAR_CONFIRM_RUN=/kaggle/working/outputs/confirmation-kaggle-01
export POLAR_CACHE_DIR=/kaggle/working/huggingface/hub
export HF_HOME=/kaggle/working/huggingface
export HF_HUB_CACHE="$POLAR_CACHE_DIR"
export POLAR_DEVICE=cuda
export OMP_NUM_THREADS=2
python scripts/run_kaggle_confirmation.py
```

The script reuses S1 only when its completion record and test predictions are present. It archives failed first-fold run metadata before clearing that task's incomplete output and stops for manual review if any downstream final fold checkpoint already exists. S2 and S3 run on different T4s, one after the other; a single training process still sees exactly one GPU.

## Runtime and persistence

The full encoder is downloaded into `POLAR_CACHE_DIR` on first use. Outputs and caches under `/kaggle/working` survive during the current session but are not a durable backup. Attach a Kaggle Dataset or download the confirmation directory after each task if you need it across sessions. Do not reuse a directory containing `run.json` or fold checkpoints for a new training run; choose another `POLAR_CONFIRM_RUN`.

Kaggle's working disk must hold the model cache and final checkpoints. If S1 completed with an older runner, its `subtask1/final/trainer/` directory may still contain duplicate snapshots. After verifying S1's `run.json` says `completed` and its five final fold checkpoints exist, that specific `trainer/` directory can be removed to recover disk space; keep `checkpoints/`, predictions, and reports. The current runner removes each temporary Trainer fold directory after copying its final checkpoint.

The refactor is published on `refactor/polar-research-package`, so the `git clone --branch ...` command above can be used directly from Kaggle.
