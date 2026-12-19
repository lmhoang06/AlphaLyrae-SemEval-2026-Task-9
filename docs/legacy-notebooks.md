# Legacy notebook inventory

All 19 notebooks were moved byte for byte from the repository root at commit `5e59429` to [`notebooks/legacy/`](../notebooks/legacy). Code cells, execution counts, outputs, and metadata were not edited. [`legacy-sha256.json`](legacy-sha256.json) records their original file hashes.

Paths below are relative to `notebooks/legacy/`. Configs are relative to the repository root. “OOF” refers to final threshold calibration; “oracle” refers to calibration on the evaluated dev labels. All downstream training filters task-positive labels. Downstream oracle evaluation uses the same positive-gold subset and no S1 prediction gate.

| Legacy notebook | Configuration / entry point | Evaluation protocol | S1 checkpoint dependency |
| --- | --- | --- | --- |
| `ernie3-sub1-final.ipynb` | `configs/subtask1.yaml` / `subtask1.train_folds`, `predict` | Fixed k=49, >=0.4; all test rows | None |
| `ernie3-sub2-final.ipynb` | `configs/subtask2.yaml` / `multilabel.train_folds`, `calibrate`, `predict` | OOF 0.1–0.9; end-to-end S1 gate | Fold 2 encoder; S1 test predictions |
| `ernie3-sub3-final.ipynb` | `configs/subtask3.yaml` / same multilabel pipeline | OOF 0.1–0.9; end-to-end S1 gate | Fold 2 encoder; S1 test predictions |
| `[ablation]-ernie3-sub1-final-result-val.ipynb` | S1 final config / `subtask1.evaluate_oracle` | Dev oracle k and threshold | Existing final S1 folds |
| `[ablation]-ernie3-sub2-final-result-val.ipynb` | S2 final config / `multilabel.evaluate_oracle` | Positive-gold dev oracle, 0.01–0.99 | Existing final S2 folds |
| `[ablation]-ernie3-sub3-final-result-val.ipynb` | S3 final config / `multilabel.evaluate_oracle` | Positive-gold dev oracle, 0.01–0.99 | Existing final S3 folds |
| `[ablation]-ernie3-sub1-baseline.ipynb` | `configs/ablations/subtask1/baseline.yaml` | Dev oracle softmax threshold; 300/10 steps; select loss | None |
| `[ablation]-ernie3-sub1-no_fgm.ipynb` | `configs/ablations/subtask1/no_fgm.yaml` | Dev oracle k and threshold | None |
| `[ablation]-ernie3-sub1-no_fgm-no_llrd.ipynb` | `configs/ablations/subtask1/no_fgm_no_llrd.yaml` | Dev oracle k and threshold | None |
| `[ablation]-ernie3-sub2-baseline.ipynb` | `configs/ablations/subtask2/baseline.yaml` | Positive-gold dev oracle | None |
| `[ablation]-ernie3-sub2-no_asl.ipynb` | `configs/ablations/subtask2/no_asl.yaml` | Positive-gold dev oracle | **None in this notebook** |
| `[ablation]-ernie3-sub2-no_transfer.ipynb` | `configs/ablations/subtask2/no_transfer.yaml` | Positive-gold dev oracle | None |
| `[ablation]-ernie3-sub2-no_fgm.ipynb` | `configs/ablations/subtask2/no_fgm.yaml` | Positive-gold dev oracle | Fold 2 encoder |
| `[ablation]-ernie3-sub2-no_fgm-no_llrd.ipynb` | `configs/ablations/subtask2/no_fgm_no_llrd.yaml` | Positive-gold dev oracle | Fold 2 encoder |
| `[ablation]-ernie3-sub3-baseline.ipynb` | `configs/ablations/subtask3/baseline.yaml` | Positive-gold dev oracle | None |
| `[ablation]-ernie3-sub3-no_asl.ipynb` | `configs/ablations/subtask3/no_asl.yaml` | Positive-gold dev oracle | Fold 2 encoder |
| `[ablation]-ernie3-sub3-no_transfer.ipynb` | `configs/ablations/subtask3/no_transfer.yaml` | Positive-gold dev oracle | None |
| `[ablation]-ernie3-sub3-no_fgm.ipynb` | `configs/ablations/subtask3/no_fgm.yaml` | Positive-gold dev oracle | Fold 2 encoder |
| `[ablation]-ernie3-sub3-no_fgm-no_llrd.ipynb` | `configs/ablations/subtask3/no_fgm_no_llrd.yaml` | Positive-gold dev oracle | Fold 2 encoder |

Historical ablation training uses 3,000 maximum steps and evaluation every 100 steps except the S1 baseline. All metric S1 variants select checkpoints by P@1 on normalized CLS. All downstream variants select by validation-label-tuned multilabel macro-F1. Final-result-val files are evaluations of final checkpoints, not additional model variants.

See [method.md](method.md) for threshold tie-breaking, FGM/sampler parity, and the additional optimizer differences in S1 `no_fgm_no_llrd`. The new tutorial notebooks contain no copied model/loss/trainer definitions.
