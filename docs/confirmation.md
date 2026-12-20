# Commands for owner confirmation

Use these commands from the repository root. The runner is [`scripts/confirm_results.py`](../scripts/confirm_results.py); the short checks remain [`scripts/validate_parity.py`](../scripts/validate_parity.py) and [`scripts/smoke_gpu.py`](../scripts/smoke_gpu.py).

## Run each subtask separately

The [shell wrapper](../scripts/run_confirmation.sh) selects one experiment and sets the available Python, Chinese data directory, CUDA device, output directory, and Hugging Face caches automatically. Run these commands one at a time from the repository root. For Kaggle or Colab paths, see [kaggle.md](kaggle.md).

```bash
# S1 only: train five folds, evaluate test, and evaluate the dev oracle protocol.
bash scripts/run_confirmation.sh subtask1 run

# S2 only: reuse the selected best S1 fold and its test prediction CSV.
bash scripts/run_confirmation.sh subtask2 run

# S3 only: independently reuse the selected best S1 fold and its test prediction CSV.
bash scripts/run_confirmation.sh subtask3 run
```

Finish S1 first. Then S2 and S3 can be run in either order. Each command trains only its selected task and writes to `../outputs/confirmation-01/subtaskN/final/`. S2/S3 do not retrain S1. The transfer fold defaults to `init_fold: 2` in the configs (the legacy notebook choice); override it with `--init-fold N` to use the best S1 validation-P@1 fold selected by your run. Each task still uses five folds; splitting tasks does not change its experiment settings.

For finer control, replace `run` with `plan`, `train`, `evaluate`, or `oracle`:

```bash
bash scripts/run_confirmation.sh subtask1 plan
bash scripts/run_confirmation.sh subtask1 train
bash scripts/run_confirmation.sh subtask1 evaluate
bash scripts/run_confirmation.sh subtask1 oracle
```

The same stages work for `subtask2` and `subtask3`. `plan` only validates data/config; `evaluate` and `oracle` use saved checkpoints without training. The default stage is `plan`, and calling the wrapper with no arguments displays help. If evaluation fails after training, rerun `evaluate` or `oracle` instead of `run`.

## Run each ablation separately

Select one task and one variant. `run` trains exactly that variant and then evaluates its dev oracle protocol:

```bash
bash scripts/run_confirmation.sh ablation subtask2 no_fgm run
```

Training and evaluation can also be separate commands:

```bash
bash scripts/run_confirmation.sh ablation subtask2 no_fgm plan
bash scripts/run_confirmation.sh ablation subtask2 no_fgm train
bash scripts/run_confirmation.sh ablation subtask2 no_fgm oracle
```

All 13 historical variants have individual commands. Execute only the line you want:

```bash
# Subtask 1 ablations
bash scripts/run_confirmation.sh ablation subtask1 baseline run
bash scripts/run_confirmation.sh ablation subtask1 no_fgm run
bash scripts/run_confirmation.sh ablation subtask1 no_fgm_no_llrd run

# Subtask 2 ablations
bash scripts/run_confirmation.sh ablation subtask2 baseline run
bash scripts/run_confirmation.sh ablation subtask2 no_asl run
bash scripts/run_confirmation.sh ablation subtask2 no_transfer run
bash scripts/run_confirmation.sh ablation subtask2 no_fgm run
bash scripts/run_confirmation.sh ablation subtask2 no_fgm_no_llrd run

# Subtask 3 ablations
bash scripts/run_confirmation.sh ablation subtask3 baseline run
bash scripts/run_confirmation.sh ablation subtask3 no_asl run
bash scripts/run_confirmation.sh ablation subtask3 no_transfer run
bash scripts/run_confirmation.sh ablation subtask3 no_fgm run
bash scripts/run_confirmation.sh ablation subtask3 no_fgm_no_llrd run
```

Each variant has a separate `../outputs/confirmation-01/subtaskN/VARIANT/` directory. Variants with transfer require the existing final S1 transfer checkpoint selected by validation P@1 (the config default is fold 2, matching the legacy notebooks), while dev oracle evaluation does not use the S1 prediction gate. Ablations are not included in any `subtaskN run` command.

Extra runner options can be appended. For another complete experiment, use the same `--run-dir` for its S1, S2, S3, and dependent ablations. The local workspace entry point `../run_confirmation.sh` accepts exactly the same commands from any working directory.

Runtime improvements are enabled by default for these commands: exact-token caching, faster threshold calculations, and model-only best checkpoints. See [runtime notes](runtime.md). An existing interrupted training output remains protected; choose a new run directory, for example `--run-dir ../outputs/confirmation-optimized-01`, and use it consistently for the dependent tasks.

## Environment and quick checks

The existing `.venv` contains the checked CUDA/Transformers environment. Activate it and keep models, caches, and outputs in the workspace:

```bash
# From the parent workspace:
cd AlphaLyrae-SemEval-2026-Task-9
source .venv/bin/activate
export USE_TF=0 USE_FLAX=0
export CUDA_VISIBLE_DEVICES=0
export POLAR_DATA_DIR="$(realpath ../data-public)"
export HF_HOME="$(realpath -m ../.cache/huggingface)"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_ASSETS_CACHE="$HF_HOME/assets"
export POLAR_CACHE_DIR="$HF_HUB_CACHE"
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
export OMP_NUM_THREADS=2
set -o pipefail

python -c "import polar, torch, transformers; print('polar', polar.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
```

For a fresh environment, follow the [installation instructions](../README.md#installation) first. To use a local full-size ERNIE encoder/tokenizer, set `POLAR_MODEL_NAME` to its directory; otherwise the pinned Hugging Face model is downloaded on first model use. Hub weights, Xet download data, and other Hugging Face caches stay under the workspace's `.cache/huggingface/`. These exports apply to the current shell and its children.

Run the fixed-input parity checks:

```bash
python scripts/validate_parity.py \
  --data-dir "$POLAR_DATA_DIR" \
  --report ../outputs/owner-parity.json
```

Optional short GPU execution check, with a new output directory:

```bash
python scripts/smoke_gpu.py \
  --data-dir "$POLAR_DATA_DIR" \
  --output-dir ../outputs/owner-smoke-01
```

Expect exit code 0 and a report of passed checks. The GPU smoke uses a tiny random model, 96 training rows, 16 dev rows, and two steps per selected config. It checks execution; its scores are not paper reproduction scores.

## Optional combined final-system confirmation

Choose a new run directory. These commands use the full backbone, all five folds, and the unchanged public configs: up to 3,000 steps per fold with early stopping. No training batch size is reduced automatically. The tiny checks did not establish that full training fits an 8 GB GPU; a reduced-batch configuration would be a different run and should be recorded as such.

```bash
export POLAR_CONFIRM_RUN="$(realpath -m ../outputs/confirmation-01)"

# Validate configuration/data and print the resolved plan. No model loading or training.
python scripts/confirm_results.py plan --run-dir "$POLAR_CONFIRM_RUN"

# Full training, official-test evaluation, and separate dev oracle evaluation.
mkdir -p "$POLAR_CONFIRM_RUN"
python -u scripts/confirm_results.py all \
  --run-dir "$POLAR_CONFIRM_RUN" \
  --device cuda \
  2>&1 | tee "$POLAR_CONFIRM_RUN/console.log"
```

The `all` stage trains S1, S2, and S3; calibrates S2/S3 only on held-out training-fold predictions; predicts every test row; applies the S1 gate to both downstream branches; then runs the three separate dev oracle evaluations. S2 and S3 both transfer from the final S1 fold with the highest validation P@1 (the paper protocol; the original notebooks used fold 2). The Kaggle confirmation runner selects that fold automatically. For local `all`, pass `--init-fold N` to match the selected S1 fold if it is not the config default `2`.

For planning, reserve approximately **5–9 hours** for `all`. The saved progress bars in the original final notebooks total about **89 minutes for S1, 70 minutes for S2, and 93 minutes for S3**: roughly **4 hours 12 minutes** across all 15 folds, with early stopping after 25,700 total steps. Extrapolating each task's recorded rate to the full 45,000-step budget gives about **7.5 hours of training**, before downloads and final evaluation. The notebook metadata lists a Tesla T4; this is a historical timing reference, not a benchmark of the current RTX 4060 Laptop GPU. Device throughput and early stopping can change the actual duration.

To run the same work in separate stages:

```bash
python -u scripts/confirm_results.py train --run-dir "$POLAR_CONFIRM_RUN" --device cuda
python -u scripts/confirm_results.py evaluate --run-dir "$POLAR_CONFIRM_RUN" --device cuda
python -u scripts/confirm_results.py oracle --run-dir "$POLAR_CONFIRM_RUN" --device cuda
```

Choose either `all` or the three separate commands for a new run. Training refuses to overwrite existing run/checkpoint directories. If training completed and evaluation was interrupted, rerun `evaluate` and/or `oracle`; they do not train again. An interrupted training fold is not automatically resumed by this runner.

To run a single task, use `--configs`. For example, after S1 has completed in the same run directory:

```bash
python -u scripts/confirm_results.py train --run-dir "$POLAR_CONFIRM_RUN" \
  --configs configs/subtask2.yaml --device cuda

python -u scripts/confirm_results.py evaluate --run-dir "$POLAR_CONFIRM_RUN" \
  --configs configs/subtask2.yaml --device cuda
```

Single-task downstream evaluation reads the S1 CSV from that run's `subtask1/final/predictions/test/pred_zho.csv`. Supply `--s1-predictions /path/to/pred_zho.csv` to use a separately generated S1 prediction file for the same input IDs.

## Read and compare the results

Every invocation writes timestamped JSON and Markdown under `$POLAR_CONFIRM_RUN/confirmation/` and prints its table. A successful exit means the requested operations completed. Scores are shown alongside paper references and signed differences; there is no artificial pass/fail tolerance for paper accuracy.

| Evaluation | Task 1 reference | Task 2 reference | Task 3 reference |
| --- | ---: | ---: | ---: |
| Official test, all 1,927 rows, end-to-end gate | 0.9190 | 0.8244 | 0.6670 |
| Final model, dev oracle, gold-positive downstream subset | 0.9392 | 0.8312 | 0.7422 |

Per-task files live at:

```text
$POLAR_CONFIRM_RUN/
├── confirmation/<timestamp>.<stage>.json   # Resolved configs, versions, scores, differences
├── confirmation/<timestamp>.<stage>.md     # Readable score table
├── subtask1/final/
│   ├── run.json
│   ├── folds.json
│   ├── checkpoints/fold_N_best_model/model.safetensors
│   ├── predictions/test/pred_zho.csv
│   ├── predictions/test/metrics.json
│   └── oracle_dev/metrics.json
├── subtask2/final/                         # Also oof.npz and thresholds.json
└── subtask3/final/                         # Independent branch from S1
```

Check that test reports contain **1,927 rows**, full five-fold configs, complete OOF calibration, and the intended dataset/checkpoint revisions. A `--split dev` end-to-end evaluation is available, but its scores have no corresponding official-test reference. Partial-fold checks require explicit `--allow-partial` and receive no paper-score comparison.

Preserved notebook behavior, dataset differences, and the missing original environment can affect scores; see [method fidelity](method.md) and [reproduction status](results.md). A comparison table alone does not prove historical checkpoint or paper-score equivalence.

## Evaluate existing checkpoints without training

The checkpoint-root option expects these directories:

```text
/path/to/checkpoints/
├── subtask1/fold_1_best_model/model.safetensors  # Through fold 5
├── subtask2/fold_1_best_model/model.safetensors  # Through fold 5
└── subtask3/fold_1_best_model/model.safetensors  # Through fold 5
```

Use a separate output directory for their evaluation:

```bash
python -u scripts/confirm_results.py evaluate \
  --run-dir ../outputs/existing-checkpoints-01 \
  --checkpoint-root /path/to/checkpoints \
  --device cuda

python -u scripts/confirm_results.py oracle \
  --run-dir ../outputs/existing-checkpoints-01 \
  --checkpoint-root /path/to/checkpoints \
  --device cuda
```

S2/S3 OOF arrays are reconstructed from their fold checkpoints if absent. If preprocessing, tokenizer, device/precision, or checkpoints changed, use `evaluate --rebuild-oof` to rebuild calibration inputs. Existing checkpoints must match the configured architecture, projection size, exact label order, original training IDs, and fold membership; verify those before interpreting score differences.

## Optional historical ablations

These are additional full training runs. Run them only if you want to check the paper's complete ablation table. They use the existing final S1 transfer checkpoint (config default fold 2; pass `--init-fold N` to use the validation-P@1-selected fold) where their config specifies transfer. Their output directories are separate from the final runs.

For one variant:

```bash
python -u scripts/confirm_results.py train --run-dir "$POLAR_CONFIRM_RUN" \
  --configs configs/ablations/subtask2/no_fgm.yaml --device cuda
python -u scripts/confirm_results.py oracle --run-dir "$POLAR_CONFIRM_RUN" \
  --configs configs/ablations/subtask2/no_fgm.yaml --device cuda
```

Their paper references come from the [ablation table](results.md#paper-ablations). S2 `no_asl` also omits transfer, and S1 `no_fgm_no_llrd` changes effective optimizer settings and center optimization; the runner preserves those historical differences.
