# Results and evaluation protocols

All scores in the first two tables are reported in [Le and Phung (2026)](https://aclanthology.org/2026.semeval-1.72.pdf). Refactor smoke-test scores are not substitutes for them.

## Official test results

The official Chinese test set contains 1,927 examples. The system evaluates the **entire set end to end**: S1 binary predictions gate both downstream tasks.

| Subtask | Macro-F1 | Rank |
| --- | ---: | ---: |
| Polarization detection | 0.9190 | 6 |
| Polarization type classification | 0.8244 | 5 |
| Manifestation identification | 0.6670 | 4 |

## Paper ablations

These are **dev oracle scores**, not cross-validation scores and not downstream end-to-end scores. Thresholds are optimized directly against labels of the evaluated dev set. S2/S3 use the subset with positive gold labels for the corresponding task, without the predicted S1 gate. S1 also optimizes k where applicable.

| Configuration | Subtask 1 | Subtask 2 | Subtask 3 |
| --- | ---: | ---: | ---: |
| Final system | 0.9392 | 0.8312 | 0.7422 |
| Without ASL (BCE) | — | 0.7733 | 0.7365 |
| Without initialization from S1 | — | 0.8316 | 0.7448 |
| Without FGM | 0.9437 | 0.8274 | 0.6470 |
| Without FGM and LLRD | 0.9393 | 0.8034 | 0.7282 |
| Unregularized baseline | 0.9346 | 0.7839 | 0.7642 |

The S3 baseline exceeds the final system on this ablation protocol. The no-transfer scores also slightly exceed the final S2/S3 scores. These observations are retained without claiming that transfer consistently improves performance.

The notebook variants contain confounds beyond their names: S2 `no_asl` also removes transfer; S1 `no_fgm_no_llrd` changes the effective learning rate, weight decay, and optimization of loss centers. Read the [fidelity notes](method.md#preserved-behavior-and-explicit-changes) before interpreting causal effects.

## Running the corresponding protocol

Use `polar.pipelines.subtask1.evaluate_oracle(cfg)` or `polar.pipelines.multilabel.evaluate_oracle(cfg)` to evaluate dev with the exact notebook grids. The three `final-result-val` notebooks map to those calls on final checkpoints; they do not define extra training pipelines.

For final downstream prediction, call `collect_oof` if using existing checkpoints, then `calibrate` using training-fold held-out probabilities, then `predict` with the S1 prediction frame. `evaluate` requires every input ID and reports end-to-end metrics. It never filters by the gold polarization label. The public test labels are available now, but are not used by training, checkpoint selection, or OOF calibration.

## Reproduction status

| Result category | Status |
| --- | --- |
| Paper-reported official scores | Transcribed from the paper; not regenerated |
| Paper-reported oracle ablations | Transcribed with protocol and notebook caveats |
| Historical-checkpoint reevaluation | Pending: original trained checkpoints and ID artifacts were not found |
| Full training after refactor | Not run; reserved for the repository owner |
| Small fixed-input and GPU checks | See [validation.md](validation.md); these validate execution, not reported accuracy |

Label future artifacts as `paper_reported`, `historical_checkpoint_evaluation`, or `refactored_training`, as appropriate. Use “reproduced” only after the corresponding checkpoint/data/protocol comparison has actually been completed.
