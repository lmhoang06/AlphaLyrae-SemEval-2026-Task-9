# AlphaLyrae at SemEval-2026 Task 9

Research code for **Chinese polarization analysis** using ERNIE-3.0, SoftTriple metric learning, kNN voting, and Asymmetric Loss.

**Authors:** Minh-Hoang Le; Khoan Phung Khac.

[Paper (ACL Anthology)](https://aclanthology.org/2026.semeval-1.72/) · [PDF](https://aclanthology.org/2026.semeval-1.72.pdf) · [DOI](https://doi.org/10.18653/v1/2026.semeval-1.72) · [Method](docs/method.md) · [Results and protocols](docs/results.md)

## Method

Subtask 1 learns normalized representations with SoftTriple loss and averages kNN votes from five folds. Subtasks 2 and 3 independently initialize their encoders from the **best-performing Subtask 1 fold by validation P@1** (fold 2 in the original notebooks/run), then fine-tune with Asymmetric Loss. Subtask 1 predictions gate both downstream outputs by sample ID.

```mermaid
flowchart LR
    accTitle: AlphaLyrae training and prediction branches
    accDescr: Subtask 1 supplies encoder initialization to two independent downstream tasks. Its binary predictions gate both downstream outputs by ID.
    s1["S1: ERNIE + SoftTriple"] --> knn["Five-fold kNN vote"]
    s1 -->|"Fold 2 encoder"| s2["S2: type classifier + ASL"]
    s1 -->|"Fold 2 encoder"| s3["S3: manifestation classifier + ASL"]
    knn --> gate2["S2 gate by ID"]
    knn --> gate3["S3 gate by ID"]
    s2 --> gate2
    s3 --> gate3
```

The implementation preserves notebook behavior, including several differences from the paper's high-level description. For example, the final S1 optimizer excludes SoftTriple centers; see the [fidelity notes](docs/method.md#preserved-behavior-and-explicit-changes).

## Reported results

These are **paper-reported official test results**, with an end-to-end cascade on all 1,927 Chinese examples. They are not results from the short refactor checks.

| Subtask | Macro-F1 | Rank |
| --- | ---: | ---: |
| 1 — Polarization detection | 0.9190 | 6 |
| 2 — Polarization type classification | 0.8244 | 5 |
| 3 — Manifestation identification | 0.6670 | 4 |

The paper's ablation table uses dev oracle thresholds and gold-positive downstream subsets. It includes an S3 unregularized baseline score of **0.7642**, above the final model's **0.7422** on that protocol. Transfer is an evaluated component; the reported ablations do not establish a consistent improvement. See the [full table and limitations](docs/results.md).

## Installation

Use Python 3.10 or newer and a separate environment. Install a PyTorch build appropriate for your CUDA driver from the [PyTorch installer](https://pytorch.org/get-started/locally/), then install the package:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install your chosen CUDA/CPU torch build here, then:
python -m pip install -r requirements.txt
python -c "import polar; print(polar.__version__)"
```

`pyproject.toml` is the dependency source; `requirements.txt` installs it with notebook extras. Transformers is pinned to **4.55.4**, as specified in the original notebooks. This is a supported refactor environment, not a recovered lockfile for the paper. See [validation](docs/validation.md) for the exact environment checked here.

Select the `.venv` Python kernel in Jupyter. Once installed, `polar` works from the repository root or `notebooks/` without modifying `sys.path`. Importing `polar` never loads a model, reads data, or starts training.

## Data and local paths

The organizers' [public dataset](https://github.com/Polar-SemEval/data-public) now provides train, dev, and test labels in unified language CSVs. Chinese files are `train/zho.csv`, `dev/zho.csv`, and `test/zho.csv`; the latter has 1,927 rows. Dataset licensing is CC BY 4.0, separate from the code's MIT license.

```bash
# From the repository root; the sibling clone can be reused if already present.
git clone https://github.com/Polar-SemEval/data-public ../data-public
export POLAR_DATA_DIR="$(realpath ../data-public)"
export POLAR_OUTPUT_ROOT="$(realpath -m ../outputs)"
export HF_HOME="$(realpath -m ../.cache/huggingface)"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_ASSETS_CACHE="$HF_HOME/assets"
export POLAR_CACHE_DIR="$HF_HUB_CACHE"
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
```

The inspected data revision, checksums, and counts are recorded in [data provenance](docs/data.md). Keep data, outputs, checkpoints, and caches outside Git. CSVs are validated for IDs, label completeness, and exact label order; unrelated columns such as the public test canary are not model inputs.

Public configs use portable defaults. Environment defaults are `POLAR_DATA_DIR`, `POLAR_OUTPUT_ROOT`, `POLAR_CACHE_DIR`, and optional `POLAR_MODEL_NAME` for a local ERNIE directory. Explicit YAML values and `load_config(..., key=value)` overrides take precedence. Relative paths resolve from the repository root, including when loading from `notebooks/`.

The default backbone is [`nghuyong/ernie-3.0-xbase-zh`](https://huggingface.co/nghuyong/ernie-3.0-xbase-zh), pinned to revision `c7cad4daffccbe26199a14b97d99530ce0e82de3`. Its weights are downloaded only when a model-loading function is called. A first full run needs space for the roughly 2.4 GB model, fold checkpoints, optimizer states, and embeddings. Actual GPU requirements depend on batch size and precision; the small smoke checks do not establish that full ERNIE training fits an 8 GB GPU.

## Training and prediction

The five tutorial notebooks keep **training, calibration, and prediction in separate cells**. Skip training when you have compatible fold checkpoints.

| Notebook | Purpose |
| --- | --- |
| [06_kaggle_confirmation.ipynb](notebooks/06_kaggle_confirmation.ipynb) | Upload directly to Kaggle: dual-T4 setup, preflight, training, private checkpoint uploads, and results for Save and Run All |
| [01_subtask1.ipynb](notebooks/01_subtask1.ipynb) | Train S1 folds or run fixed kNN prediction |
| [02_subtask2.ipynb](notebooks/02_subtask2.ipynb) | Transfer, OOF calibration, and type prediction |
| [03_subtask3.ipynb](notebooks/03_subtask3.ipynb) | Independent manifestation branch |
| [04_ablations.ipynb](notebooks/04_ablations.ipynb) | Select one historical variant and evaluate its dev oracle protocol |
| [05_embedding_analysis.ipynb](notebooks/05_embedding_analysis.ipynb) | Extract or reuse embeddings, then PCA/t-SNE without retraining |

From the repository root or `notebooks/`:

```python
from polar.config import load_config
from polar.pipelines import subtask1, multilabel

s1 = load_config("configs/subtask1.yaml")
subtask1.train_folds(s1)  # Full training: run this yourself when ready.
p1 = subtask1.predict(s1, s1.csv_path("test"))

s2 = load_config("configs/subtask2.yaml")
multilabel.train_folds(s2)
multilabel.calibrate(s2)  # OOF predictions only; no dev/test labels.
p2 = multilabel.predict(s2, s2.csv_path("test"), subtask1_predictions=p1)
report = multilabel.evaluate(s2, p2, s2.csv_path("test"))
```

Repeat the downstream calls with `configs/subtask3.yaml` for S3. S3 requires the S1 checkpoint and predictions; it does not require S2.

To use existing checkpoints, override their parent directory and omit `train_folds`:

```python
s1 = load_config("configs/subtask1.yaml", checkpoint_dir="../checkpoints/subtask1")
# Expected: ../checkpoints/subtask1/fold_1_best_model/model.safetensors, etc.
p1 = subtask1.predict(s1, s1.csv_path("test"))
s2 = load_config("configs/subtask2.yaml", checkpoint_dir="../checkpoints/subtask2")
multilabel.collect_oof(s2)  # Reconstruct using the configured training data/folds.
multilabel.calibrate(s2)
p2 = multilabel.predict(s2, s2.csv_path("test"), subtask1_predictions=p1)
```

Existing checkpoints must match the backbone, head dimensions, label order, training IDs, and folds. Transfer uses `transfer_checkpoint_dir` and `init_fold`; the repository config default is `init_fold: 2` to match the legacy notebooks, while `--init-fold N` selects another S1 fold and the Kaggle confirmation runner selects the highest validation-P@1 fold automatically. Full loads are strict and encoder transfers report missing/unexpected keys. Historical checkpoints and ID artifacts were not present during this refactor, so historical prediction parity remains unverified.

Training writes `config.resolved.json`, `run.json` with device/precision/dependency versions, `folds.json` with ID membership, optimizer audits, and `checkpoints/fold_N_best_model/`. S2/S3 also write OOF arrays and `thresholds.json`. S1 writes fold-specific reference embeddings with ID/label/checkpoint metadata. Predictions preserve all input rows and official column order. Existing training outputs are protected: choose a new output directory for another run.

Runtime defaults cache exact tokenizer output across folds/runs, avoid optimizer-state checkpoint writes, and accelerate threshold searches. [Runtime notes](docs/runtime.md) document the measured improvements and parity checks; `cache_tokenization: false` and `save_optimizer_state: true` restore those individual legacy execution choices.

For a small **user-initiated** run, override `active_folds=[1]`, `max_steps=2`, `eval_steps=1`, and batch sizes. A partial ensemble or partial OOF calibration is not a full experimental result. `allow_partial=True` is required to calibrate or predict with incomplete OOF coverage. The refactor validation uses a tiny local ERNIE and real-data subsets; see [validation](docs/validation.md).

Run one experiment at a time with `bash scripts/run_confirmation.sh subtask1 run`, followed by `subtask2 run` and `subtask3 run` as separate commands. To run one ablation, use, for example, `bash scripts/run_confirmation.sh ablation subtask2 no_fgm run`. These commands configure the workspace data/cache paths automatically. The [owner confirmation guide](docs/confirmation.md) lists every variant and the separate training/evaluation stages.

The same wrapper works on Kaggle or Colab. It uses a repository `.venv` when present and otherwise uses `POLAR_PYTHON` or `python3`; `POLAR_DATA_DIR`, `POLAR_CONFIRM_RUN`, `POLAR_CACHE_DIR`, `POLAR_MODEL_NAME`, `POLAR_DEVICE`, and `POLAR_CUDA_VISIBLE_DEVICES` override local defaults. The implementation preserves single visible GPU behavior for notebook parity. See the [Kaggle run guide](docs/kaggle.md).

## Repository and reproducibility

Shared implementation lives in [`src/polar/`](src/polar), final configurations in [`configs/`](configs), and historical variants in [`configs/ablations/`](configs/ablations). All **19 original notebooks**, including their outputs, are preserved byte for byte in [`notebooks/legacy/`](notebooks/legacy). Their [inventory and SHA-256 manifest](docs/legacy-notebooks.md) map each experiment to the new API.

No full training or full benchmark evaluation was run during the refactor. Reported paper scores, checkpoint reevaluation, and new training results must be kept separate. The final confirmation run remains for the repository owner. Manual confirmation scripts call the same Python API; there is no installed CLI, CI, comprehensive test suite, PyPI release, or downloadable task checkpoints.

## Citation and license

Please cite the [paper](https://aclanthology.org/2026.semeval-1.72/). [`CITATION.cff`](CITATION.cff) records the software authors' full names; the official ACL BibTeX intentionally retains `Khoan Phung` as supplied by the source:

```bibtex
@inproceedings{le-phung-2026-alphalyrae,
    title = "{A}lpha{L}yrae at {S}em{E}val-2026 Task 9: Metric Learning and Asymmetric Loss for {C}hinese Polarization Analysis",
    author = "Le, Minh-Hoang  and
      Phung, Khoan",
    editor = "Kochmar, Ekaterina  and
      Ghosh, Debanjan  and
      North, Kai  and
      Komachi, Mamoru  and
      Zampieri, Marcos",
    booktitle = "Proceedings of the 20th {I}nternational {W}orkshop on {S}emantic {E}valuation (2026)",
    month = jul,
    year = "2026",
    address = "San Diego, California, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.semeval-1.72/",
    doi = "10.18653/v1/2026.semeval-1.72",
    pages = "503--508",
    ISBN = "979-8-89176-414-9"
}
```

Code is under the [MIT license](LICENSE). ASL attribution and its MIT notice are retained in [third-party notices](THIRD_PARTY_NOTICES.md). The dataset, pretrained model, and paper retain their respective terms.
