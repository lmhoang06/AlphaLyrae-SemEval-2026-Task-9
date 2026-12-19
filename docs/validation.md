# Refactor validation

Validation was run on **2026-12-06**. No full training loop or full benchmark inference was run. Initial GPU checks used a tiny ERNIE; later runtime checks used a few actual-encoder FGM steps as described in [runtime.md](runtime.md). The repository owner will run the final confirmation experiment.

## Environment

A repository-local `.venv` was created with system site packages to reuse the existing CUDA PyTorch installation without changing it. Transformers **4.55.4**, its compatible tokenizer/Hub dependencies, iterative-stratification, and FAISS were installed inside the venv. The package was installed editable. This checks compatibility with the notebook-requested Transformers version; it is not an original paper environment lockfile or a fully isolated clean-environment reproduction.

| Component | Checked version |
| --- | --- |
| Python | 3.13.2 |
| PyTorch | 2.7.1+cu126 |
| Transformers | 4.55.4 |
| Accelerate | 1.9.0 |
| pytorch-metric-learning | 2.9.0 |
| iterative-stratification | 0.1.9 |
| NumPy | 2.5.5 |
| pandas | 3.0.3 |
| scikit-learn | 1.9.1 |
| safetensors | 0.8.0 |
| FAISS CPU | 1.16.1 |

GPU: NVIDIA GeForce RTX 4060 Laptop GPU, approximately 8 GB. CUDA and bf16 runtime checks passed. The system Python environment retained its preexisting Transformers version. Training used bf16; inference used fp32.

## Fixed-input extraction checks

[`scripts/validate_parity.py`](../scripts/validate_parity.py) reads individual classes/functions from the original notebook code cells into controlled namespaces. It never executes notebook training cells or loads a pretrained model.

| Check | Observed result |
| --- | --- |
| All 19 legacy notebook hashes | Match the pre-move SHA-256 manifest |
| All 16 YAML configs | Load and validate |
| S1 proxy labels and all three tasks' five-fold membership | Exact match on the public training dataset |
| Hierarchical sampler train/eval order, RNG, padding | Exact match; 37 input rows emit 40 indices at batch size 8 |
| ASL loss and logits gradients, sum/mean/none, detached/attached focal weights | Maximum absolute error **0.0** in fp32; asserted tolerance `atol=rtol=1e-6` |
| Metric and multilabel state-dict key sets and fixed-input forwards | Exact match with a tiny ERNIE in fp32 |
| LLRD parameter groups and omitted pooler | Exact match |
| FGM attack and weight restoration | Exact match |
| Checkpoint selection and OOF/dev oracle threshold rules | Exact match, including probability boundaries and tie behavior |
| S1 P@1 selection using normalized CLS | Same legacy calculator and self-exclusion behavior; duplicate-embedding input also checked |
| kNN probabilities and fold average | Exact match in CPU fp32 |
| Cascade with deliberately reordered IDs | Correct gate and preserved input order; missing IDs rejected |

The model checks used a random **2-layer, hidden-size-32 ERNIE**, not the full paper backbone. Matching a selected set of operations does not establish trajectory or full-score equivalence.

## Small GPU execution checks

[`scripts/smoke_gpu.py`](../scripts/smoke_gpu.py) generates a local tiny ERNIE and vocabulary, takes **96 real Chinese training examples** (48 per binary class), and uses **16 dev examples** for prediction. It does not read the public test split or download the full backbone.

Five configs each trained **one fold for exactly two optimizer steps**: final S1 (fold 2), final S2, final S3, S1 `no_fgm_no_llrd`, and S1 classifier baseline. Smoke overrides used length 32, projection dimension 16, train batch 8, eval batch 16, and zero data-loader workers. The final S2/S3 runs loaded the newly created S1 fold-2 encoder and reported exactly the expected missing classifier and unused projection keys.

Checks passed for forward/backward with FGM, center optimizer membership, best-checkpoint saving/loading, sequential inference, kNN, OOF extraction, partial OOF calibration, downstream ensemble/threshold/gate, CSV export, explicit dev oracle evaluation, PCA, and t-SNE. Simultaneously resident and serially resident tiny-model inference/averages matched exactly in fp32. The one-fold smoke ensemble is recorded as partial; partial OOF use requires an explicit override.

These random tiny-model predictions are execution checks and have no scientific accuracy interpretation. They do not establish the memory requirements of full 20-layer ERNIE training. Historical-checkpoint prediction comparison could not run because the original trained artifacts were absent.

## Re-run the bounded checks

From the repository root in an installed environment:

```bash
USE_TF=0 USE_FLAX=0 OMP_NUM_THREADS=2 python scripts/validate_parity.py \
  --data-dir ../data-public --report ../outputs/refactor-validation/parity.json

# Select a new, nonexistent directory for each GPU smoke run.
USE_TF=0 USE_FLAX=0 OMP_NUM_THREADS=2 python scripts/smoke_gpu.py \
  --data-dir ../data-public --output-dir ../outputs/refactor-validation/smoke-new
```

The recorded session artifacts are outside Git under `../outputs/refactor-validation/`. `parity.json` contains fixed-input results and versions; `smoke-01/smoke-report.json` records the original short GPU run. Each smoke config has its own resolved config, data checksums, ID folds, optimizer audit, Trainer history, checkpoint, and prediction artifacts.

New notebook JSON/schema, code-cell syntax, clean execution counts/outputs, minimal package import, and config resolution from root and `notebooks/` were also checked. The README and result tables explicitly retain reported-versus-rerun distinctions.

The wheel build succeeded and includes both the project MIT license and the third-party notice. A separate fresh venv installed that wheel plus PyYAML and successfully imported `polar`, loaded a public config, and checked author metadata without loading ML dependencies. Full ML execution used the CUDA venv described above. `CITATION.cff` passed the official CFF 1.2.0 JSON schema, internal Markdown links resolved, and Ruff reported no issues. No new nonlegacy file larger than 1 MB was exposed to Git.

Follow-up artifact checks reused the existing tiny checkpoints without additional training. They verified S1 all-ID evaluation and reference-cache reuse, rebuilt S2/S3 OOF arrays, rejected default use of partial OOF coverage, rejected a changed sequence length, and passed explicit partial calibration, reordered-ID cascade, and CSV export. The report is `../outputs/refactor-validation/artifact-checks.json`.

After aligning OOF extraction with the notebooks' post-training checkpoint reload, three targeted regressions each ran one fold for two steps on the same tiny fixtures: S2, S3, and the S1 classifier baseline. Training-generated OOF arrays matched a fresh checkpoint rebuild exactly, and forward hooks confirmed classifier logits were actually **fp32**. This guards against accidentally retaining Accelerate's bf16 wrapper during inference. Results are in `../outputs/refactor-validation/oof-precision/regression.json`; the smoke script now also asserts the OOF round trip.

The owner confirmation runner was checked with the three full default configs in `plan` mode, validating the public CSVs without loading models or creating run outputs. Its `all` stage passed on three tiny configs with one fold and two steps each, producing all three end-to-end dev reports and all three dev oracle reports. Separate existing-checkpoint evaluation and downstream-only evaluation also passed without training. Preflight checks rejected protocol mismatches and missing S1 transfer checkpoints. These runner checks are stored under `../outputs/refactor-validation/confirmation-runner-01/` and `confirmation-existing-01/`; partial fixtures receive no paper-score reference.

The shell wrapper's split commands were checked for all three final tasks and all 13 ablations. Stub invocation checks verify that a final `run` dispatches only its selected config, an ablation `run` dispatches that config's training and dev oracle stages, and failed training stops before oracle evaluation. No training was executed by these routing checks.

Runtime optimization checks are documented in [runtime.md](runtime.md): exact token/label equality on all 4,280 training rows; original-versus-optimized threshold calculations on boundary and one-class inputs; the five-config two-step GPU smoke; exact best weights across two consecutive tiny-model folds in S1/S2; and a few actual-encoder FGM steps for timing. These results support the stated overhead improvements, not an overall full-run speedup or paper-score reproduction.

## Remaining owner confirmation

Run the full desired experiments with the actual ERNIE backbone, intended dataset revision, and compatible checkpoints/hardware. To compare historical scores, first supply and verify the original training/dev/test IDs, checkpoint files, and original environment when available. Evaluate final submission calibration/cascade and dev oracle ablations separately. Only call a result reproduced after its corresponding full comparison succeeds.

The [owner confirmation guide](confirmation.md) provides copyable commands and a manual runner for those full experiments, separate stages, existing checkpoints, and score comparison reports. Full confirmation remains user-initiated.
