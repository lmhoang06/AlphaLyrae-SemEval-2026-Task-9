# Method and implementation fidelity

The scientific reference is [Le and Phung (2026), Sections 3–5](https://aclanthology.org/2026.semeval-1.72.pdf). The [legacy notebooks](../notebooks/legacy) are the executable source for this extraction. Configuration defaults describe their behavior; they are not a claim that every notebook detail matches the paper.

## Paper-to-code map

| Paper concept | Implementation | Configuration |
| --- | --- | --- |
| Section 3: ERNIE and normalized metric space | `polar.models.ErnieSoftTripleModel` | `subtask1.yaml`: projection dimension 256 |
| Section 3: SoftTriple metric learning | `polar.training.trainers.SoftTripleLossTrainer` | 10 centers/class; lambda 20, gamma 0.1, margin 0.01 |
| Section 3: priority labels and stratified folds | `polar.data.proxy_targets`, `make_folds` | seed 42; 5 folds |
| Section 3: kNN and fold voting | `polar.inference.knn_probabilities`, `polar.pipelines.subtask1` | fixed submission k=49; threshold >=0.4 |
| Section 3: downstream transfer and ASL | `polar.models.ErnieSoftTripleModel_MultiLabel`, `polar.losses`, `polar.pipelines.multilabel` | `subtask2.yaml` / `subtask3.yaml`; S1 best validation-P@1 fold (legacy notebooks used fold 2) |
| Section 4: optimizer, scheduler, regularization | `polar.training.optim`, `fgm`, `trainers` | AdamW, cosine, warmup 0.1, LLRD 0.95, FGM 0.2 |
| Sections 4–5: calibration and evaluation | `polar.metrics`, `polar.inference.apply_cascade` | separate OOF and dev oracle protocols |
| Section 5: official results and ablations | [results.md](results.md) | reported values, not regenerated measurements |

S2 and S3 are independent branches initialized from S1. Prediction probabilities are averaged across folds before thresholding. The binary S1 prediction sets each downstream negative row to a zero vector, using an ID join.

## Targets, folds, and sampling

S1 keeps the loss target binary. A separate proxy label controls sampling and stratification: nonpolarized=0; polarized examples use the first applicable class in priority order **gender/sexual=4, religious=3, racial/ethnic=2, political=1, other=5**, with polarized fallback=5. The source overwrites its `polarization` column and binarizes it in the dataset. Keeping two arrays reproduces this behavior without mutating the gold label.

S1 stratification passes the proxy target plus the five topic columns to `MultilabelStratifiedKFold`. Iterative-stratification internally converts these targets to boolean; retain the original numeric input rather than inventing a six-class one-hot split. S2/S3 first retain rows with at least one positive label for that task, then stratify on their full label vectors. The unified public data is indexed positionally after filtering; split membership is saved by ID.

`HierarchicalSampler` keeps the source's pool order, subtype round robin, global Python/NumPy RNG reset, within-batch shuffle, and random padding of the last batch. It reports the original dataset length even when emitting padding. S1 checkpoint evaluation also uses this sampler with `shuffle=False`: it reorders samples and can add duplicates. Trainer truncates gathered arrays to the original row count. Inference and OOF extraction instead use sequential loaders, as in the source inference cells.

## Preserved behavior and explicit changes

| Observation in source | Refactored behavior and implication |
| --- | --- |
| Final S1 passes a prebuilt AdamW; `create_optimizer` adds loss parameters only if no optimizer exists | Final and `no_fgm` set `optimize_centers: false`. Centers receive gradients but are outside the optimizer. They are fixed random centers, not learned centers. |
| S1 `no_fgm_no_llrd` creates its optimizer inside Trainer | `optimize_centers: true`. This experiment also changes center optimization, beyond its filename. |
| S1 `no_fgm_no_llrd` declares LR/WD constants but does not pass them into TrainingArguments | Config explicitly uses the effective Transformers defaults: LR `5e-5`, weight decay `0.0`; centers use LR `0.01`, weight decay `0.01`. |
| Final S1 metric reads `p.predictions[1]` | The model returns `projected` then `embeddings`, so checkpoint P@1 uses normalized **encoder CLS**, not the projection. `selection_embedding: embeddings` preserves this. kNN prediction still uses `projected`. |
| P@1 uses PML's `AccuracyCalculator` with `ref_includes_query=True` | Use the same FAISS-backed implementation, including self-neighbor removal, lone-class handling, and duplicate-embedding ties. |
| LLRD groups omit the encoder pooler | Retained and listed in optimizer audits; custom heads use `last_hidden_state[:, 0]`, so the pooler is unused. |
| S1 baseline is a sequence classifier, trained for 300 steps and evaluated every 10 steps | Separate `cross_entropy` config; select the best checkpoint by loss, not P@1. |
| Final S2/S3 transfer loads S1 best validation-P@1 fold | The paper selects the highest validation-P@1 S1 fold; the legacy notebooks hardcoded `fold_2_best_model` because fold 2 won their run. Config default `init_fold: 2` preserves that historical choice; `--init-fold` overrides it, and the Kaggle confirmation runner selects the winner from all five `run.json` fold records. Missing classifier and unused projection keys are reported; incomplete encoder transfers fail. |
| S2 `no_asl` omits S1 transfer; S3 `no_asl` retains it | Task-specific configs preserve that difference. S2 `no_asl` is not a controlled ASL-only comparison. |
| Downstream BCE uses `BCEWithLogitsLoss()`; ASL uses sum reduction | Keep BCE mean reduction and ASL sum reduction. These objectives differ in scale. |
| ASL exponents are CUDA tensors stored as ordinary attributes | Nonpersistent buffers follow the model device while preserving checkpoint key sets. Scoped gradient disabling preserves caller grad mode. Loss/gradient parity is checked separately. |
| FGM runs standard backward, attacks word embeddings, then adds adversarial gradients | Same epsilon and sequence; `try/finally` restores weights if the adversarial pass fails. Parity mode supports one device, no gradient accumulation. |
| Source hardcodes CUDA, bf16, and personal paths | Explicit device/path options. Unsupported bf16 falls back to fp32 with a warning and is recorded. Training defaults to bf16; inference defaults to fp32 as in the notebooks. |
| Source gates downstream predictions by row position | Join by unique ID and require equal ID sets. Input order and official label column order are preserved. |
| Source loads all five models onto GPU | Fold inference is sequential. Averaging order remains fold order; deterministic small-model output parity is checked. Full-size old-checkpoint parity is still pending. |

Changing the listed behavior creates a new experiment. For example, setting `optimize_centers=True` on final S1 or enabling transfer for S2 `no_asl` must not be called reproduction of those notebooks.

## Three threshold rules

| Use | Source predictions and labels | Grid | Comparison | Selection rule |
| --- | --- | --- | --- | --- |
| S2/S3 checkpoint selection | Current fold validation | 81 points, 0.1–0.9 | `>` | Per-label positive-class binary F1; first strict improvement; default 0.5 |
| S2/S3 final/submission calibration | Concatenated held-out training-fold predictions (OOF) | 81 points, 0.1–0.9 | `>=` | Minimize absolute macro precision–recall difference per label; tie by higher macro F1; first otherwise |
| S2/S3 paper ablation evaluation | Ensemble predictions and gold labels on the evaluated task-positive dev subset | 99 points, 0.01–0.99 | `>=` | Same macro precision–recall-gap rule; this is an oracle |

For the gap rule, initial best gap=1.0, F1=0.0, threshold=0.5, matching the source. Macro averaging for one binary label includes both observed classes under sklearn's default semantics; the final multilabel metric averages the positive-class F1 across label columns. Do not interchange these metrics.

S1 submission uses fixed `k=49` and `>=0.4`. Metric ablations search `int(k)` for `k` in `np.linspace(3, 61, 19)` and 99 thresholds in 0.01–0.99, maximizing binary-task macro F1 with strict improvement. This is the irregular integer grid **3, 6, 9, 12, 15, 19, 22, 25, 28, 32, 35, 38, 41, 44, 48, 51, 54, 57, 61**. The S1 classifier baseline searches thresholds on averaged positive-class softmax probabilities, without kNN.

## Checkpoints and run artifacts

Custom heads retain `encoder.*`, `projection.0/2/3.*`, and `classifier.0/1/4.*`. ASL introduces no persistent keys. Full checkpoint loads are strict; S1-to-downstream transfer allows only missing `classifier.*` and unexpected `projection.*`. Newly saved custom checkpoints include encoder `config.json` and tokenizer files.

Runtime improvements cache exact tokenized inputs, calculate threshold-grid scores from confusion counts, skip redundant inference initialization, and omit optimizer snapshots by default (`save_optimizer_state: false`). The optimizer remains live throughout training; only disk serialization changes. Use `save_optimizer_state: true` to retain those snapshots. See [runtime.md](runtime.md) for parity evidence, measurements, and limits.

The separate `softtriple.training_end.safetensors` file records the loss state at training end. It is not an inference dependency or a claim that loss centers were restored to the best encoder step; the original notebooks do not checkpoint the loss module. Resuming interrupted Trainer jobs, distributed training, and gradient accumulation are outside this extraction's supported parity scope.

Artifacts include resolved config, package versions, actual device/precision, training-data checksum, ID folds, checkpoints, optimizer membership, thresholds, OOF coverage, probabilities, and metrics. Reference embeddings record their checkpoint checksum and reference IDs/labels. Cached references are reused only when that metadata matches. Training refuses to overwrite an existing run.

OOF extraction runs after all requested folds have trained and reloads each best checkpoint into a fresh model, matching the notebook order. This avoids carrying Trainer/Accelerate's bf16 forward wrapper into fp32 inference and avoids consuming DataLoader RNG state between fold initializations. OOF and threshold artifacts record checkpoint checksums and a preprocessing signature (tokenizer, sequence length, actual precision, device, and Torch version); mismatches require rebuilding the OOF arrays and calibration.

No historical trained checkpoints or original environment lockfile were available in the workspace. The short checks demonstrate functional extraction and bounded numerical parity; they do not establish paper-score reproduction.
