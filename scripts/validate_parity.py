"""Bounded, network-free extraction checks against executable legacy symbols.

Run manually from an installed environment. This is deliberately not a full
training/test suite: no training is performed and no pretrained weights load.
"""

import argparse
import ast
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Sampler
from transformers import ErnieConfig, ErnieModel
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

from polar.artifacts import dependency_versions, write_json
from polar.config import load_config, repository_root
from polar.constants import SUBTASK2_COLUMNS, SUBTASK3_COLUMNS
from polar.data import make_folds, proxy_targets, read_csv, training_frame
from polar.inference import apply_cascade, ensemble_probabilities, knn_probabilities, prediction_frame
from polar.losses import AsymmetricLossOptimized
from polar.metrics import calibrate_thresholds, metric_selection_metrics, multilabel_selection_metrics, precision_at_one
from polar.models import ErnieSoftTripleModel, ErnieSoftTripleModel_MultiLabel
from polar.seed import seed_everything
from polar.training.fgm import FGM
from polar.training.optim import get_optimizer_grouped_parameters
from polar.training.sampling import HierarchicalSampler


def legacy_cells(root, name):
    notebook = json.loads((root / "notebooks/legacy" / f"{name}.ipynb").read_text())
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def legacy_symbol(root, notebook, symbol, **extra):
    namespace = dict(torch=torch, nn=nn, F=F, np=np, pd=pd, random=random, Sampler=Sampler,
                     SEED=42, NUM_CLASSES=5, SUBTASK2_COLUMNS=list(SUBTASK2_COLUMNS),
                     SUBTASK3_COLUMNS=list(SUBTASK3_COLUMNS), MultilabelStratifiedKFold=MultilabelStratifiedKFold)
    namespace.update(extra)
    for source in legacy_cells(root, notebook):
        for node in ast.parse(source).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == symbol:
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(notebook), "exec"), namespace)
                return namespace[symbol]
    raise ValueError(f"Missing symbol {symbol}")


def run(root, data_dir):
    torch.set_num_threads(2)
    checks = {}
    manifest = json.loads((root / "docs/legacy-sha256.json").read_text())
    assert len(manifest) == 19
    for name, expected in manifest.items():
        assert hashlib.sha256((root / "notebooks/legacy" / name).read_bytes()).hexdigest() == expected
    checks["legacy_notebook_hashes"] = 19
    configs = sorted((root / "configs").glob("**/*.yaml"))
    for path in configs:
        load_config(path)
    assert len(configs) == 16
    checks["configs"] = len(configs)

    train = read_csv(data_dir / "train/zho.csv", task=1, labeled=True)
    old_prepare = legacy_symbol(root, "ernie3-sub1-final", "prepare_data_and_folds")
    with redirect_stdout(io.StringIO()):
        old_frame, old_folds = old_prepare(train.copy(), train.copy())
    assert np.array_equal(old_frame["polarization"], proxy_targets(train))
    new_folds = make_folds(train, 1)
    assert all(np.array_equal(a, c) and np.array_equal(b, d) for (a, b), (c, d) in zip(old_folds, new_folds))
    for task in (2, 3):
        positive = training_frame(train, task)
        cfg = load_config(root / f"configs/subtask{task}.yaml")
        old = list(MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(positive, positive[list(cfg.labels)].to_numpy()))
        new = make_folds(positive, task)
        assert all(np.array_equal(a, c) and np.array_equal(b, d) for (a, b), (c, d) in zip(old, new))
    checks["proxy_and_all_task_folds"] = "exact on public train"

    old_sampler = legacy_symbol(root, "ernie3-sub1-final", "HierarchicalSampler")
    sampler_data = SimpleNamespace(labels=np.tile(np.arange(6), 7)[:37])
    class SamplerData:
        labels = sampler_data.labels

        def __len__(self):
            return len(self.labels)

    for shuffle in (False, True):
        old = list(old_sampler(SamplerData(), 8, shuffle=shuffle, seed=42))
        new = list(HierarchicalSampler(SamplerData(), 8, shuffle=shuffle, seed=42))
        assert old == new and len(new) == 40
    checks["sampler_order_rng_and_padding"] = "exact, 37 rows -> 40 indices"

    old_loss = legacy_symbol(root, "ernie3-sub2-final", "AsymmetricLossOptimized")
    seed_everything(42)
    logits = torch.randn(13, 5)
    targets = torch.randint(0, 2, logits.shape).float()
    max_loss_error = max_gradient_error = 0.0
    for reduction in ("sum", "mean", "none"):
        for detach in (False, True):
            kwargs = dict(gamma_neg=torch.tensor([4., 3., 3., 4., 2.]), gamma_pos=torch.ones(5),
                          reduction=reduction, disable_torch_grad_focal_loss=detach)
            old_x, new_x = logits.clone().requires_grad_(), logits.clone().requires_grad_()
            old_value, new_value = old_loss(**kwargs)(old_x, targets), AsymmetricLossOptimized(**kwargs)(new_x, targets)
            torch.testing.assert_close(new_value, old_value, rtol=1e-6, atol=1e-6)
            old_value.sum().backward()
            new_value.sum().backward()
            torch.testing.assert_close(new_x.grad, old_x.grad, rtol=1e-6, atol=1e-6)
            max_loss_error = max(max_loss_error, (new_value - old_value).abs().max().item())
            max_gradient_error = max(max_gradient_error, (new_x.grad - old_x.grad).abs().max().item())
    with torch.no_grad():
        AsymmetricLossOptimized(disable_torch_grad_focal_loss=True)(logits, targets)
        assert not torch.is_grad_enabled()
    checks["asl_fp32_max_error"] = {"loss": max_loss_error, "gradient": max_gradient_error, "tolerance": 1e-6}

    tiny = ErnieConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                       intermediate_size=48, max_position_embeddings=128, hidden_dropout_prob=0.0,
                       attention_probs_dropout_prob=0.0)
    fake_encoder = SimpleNamespace(from_pretrained=lambda *args, **kwargs: ErnieModel(deepcopy(tiny)))
    old_metric = legacy_symbol(root, "ernie3-sub1-final", "ErnieSoftTripleModel", ErnieModel=fake_encoder)
    old_multi = legacy_symbol(root, "ernie3-sub2-final", "ErnieSoftTripleModel_MultiLabel",
                              ErnieModel=fake_encoder, AsymmetricLossOptimized=old_loss)
    pairs = [(old_metric(proj_dim=16), ErnieSoftTripleModel(proj_dim=16, encoder_config=deepcopy(tiny))),
             (old_multi(dropout=0.0), ErnieSoftTripleModel_MultiLabel(dropout=0.0, encoder_config=deepcopy(tiny)))]
    inputs = dict(input_ids=torch.randint(0, 64, (7, 12)), attention_mask=torch.ones(7, 12, dtype=torch.long))
    for old, new in pairs:
        assert list(old.state_dict()) == list(new.state_dict())
        new.load_state_dict(old.state_dict(), strict=True)
        old.eval()
        new.eval()
        with torch.no_grad():
            first, second = old(**inputs), new(**inputs)
        for key in first:
            if first[key] is not None:
                torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    checks["metric_and_multilabel_state_keys_and_forward"] = "exact, tiny ERNIE fp32"
    model = pairs[0][1]
    old_groups_fn = legacy_symbol(root, "ernie3-sub1-final", "get_optimizer_grouped_parameters")
    old_groups = old_groups_fn(model, 2e-5, .01)
    new_groups = get_optimizer_grouped_parameters(model, 2e-5, .01)
    assert len(old_groups) == len(new_groups)
    for old, new in zip(old_groups, new_groups):
        assert old["lr"] == new["lr"] and old["weight_decay"] == new["weight_decay"]
        assert [id(p) for p in old["params"]] == [id(p) for p in new["params"]]
    checks["llrd_groups_and_pooler_exclusion"] = "exact"

    old_fgm = legacy_symbol(root, "ernie3-sub1-final", "FGM")
    first, second = nn.Module(), nn.Module()
    first.word_embeddings = nn.Embedding(16, 4)
    second.word_embeddings = deepcopy(first.word_embeddings)
    gradient = torch.randn_like(first.word_embeddings.weight)
    initial = first.word_embeddings.weight.detach().clone()
    for model in (first, second):
        model.word_embeddings.weight.grad = gradient.clone()
    a, b = old_fgm(first), FGM(second)
    a.attack(.2)
    b.attack(.2)
    torch.testing.assert_close(first.word_embeddings.weight, second.word_embeddings.weight, rtol=0, atol=0)
    a.restore()
    b.restore()
    torch.testing.assert_close(second.word_embeddings.weight, initial, rtol=0, atol=0)
    checks["fgm_attack_and_restore"] = "exact"

    from sklearn.metrics import f1_score, precision_score, recall_score
    seed_everything(8)
    probability = np.vstack((np.linspace(.1, .9, 5)[None].repeat(4, 0), np.random.uniform(size=(33, 5)))).astype(np.float32)
    labels = np.random.randint(0, 2, probability.shape)
    pred = SimpleNamespace(predictions=(torch.logit(torch.tensor(probability)).numpy(), np.zeros((len(labels), 32))), label_ids=labels)
    old_compute = legacy_symbol(root, "ernie3-sub2-final", "compute_metrics", f1_score=f1_score,
                               precision_score=precision_score, recall_score=recall_score)
    old_metrics = old_compute(pred)
    new_metrics = multilabel_selection_metrics(pred, label_names=SUBTASK2_COLUMNS)
    assert old_metrics == new_metrics
    for notebook, source in (("ernie3-sub2-final", "oof"), ("[ablation]-ernie3-sub2-final-result-val", "oracle_dev")):
        code = next(code for code in legacy_cells(root, notebook) if "threshold_range =" in code and "best_diff" in code)
        namespace = dict(np=np, val_probs=probability, test_probs=probability, ground_truth=labels,
                         df=pd.DataFrame(labels, columns=SUBTASK2_COLUMNS), NUM_CLASSES=5,
                         SUBTASK2_COLUMNS=list(SUBTASK2_COLUMNS), fold_idx=[([], np.arange(len(labels)))],
                         f1_score=f1_score, precision_score=precision_score, recall_score=recall_score)
        with redirect_stdout(io.StringIO()):
            exec(code, namespace)
        np.testing.assert_array_equal(calibrate_thresholds(probability, labels, source=source), namespace["best_thresholds"])
    # All-zero columns, single observed classes, ties, and exact grid boundaries.
    zeros = np.zeros_like(labels)
    from polar.metrics import selection_thresholds
    np.testing.assert_array_equal(selection_thresholds(probability, zeros), np.full(5, .5))
    checks["selection_and_oof_oracle_calibration"] = "exact, including boundary probabilities"

    projected = F.normalize(torch.randn(37, 16), dim=1).numpy()
    cls = F.normalize(torch.randn(37, 32), dim=1).numpy()
    metric_labels = np.arange(37) % 2
    from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator
    old_metric_fn = legacy_symbol(root, "ernie3-sub1-final", "compute_metrics", AccuracyCalculator=AccuracyCalculator)
    prediction = SimpleNamespace(predictions=(projected, cls), label_ids=metric_labels)
    assert metric_selection_metrics(prediction) == old_metric_fn(prediction)
    duplicate = np.concatenate((cls, cls[:3]))
    assert np.isfinite(precision_at_one(duplicate, np.r_[metric_labels, metric_labels[:3]]))
    checks["p_at_1_cls_self_exclusion_and_duplicates"] = "exact legacy calculator"

    references = [F.normalize(torch.randn(40, 16), dim=1) for _ in range(3)]
    queries = [F.normalize(torch.randn(9, 16), dim=1) for _ in range(3)]
    reference_labels = [np.arange(40) % 2 for _ in range(3)]
    old_knn = legacy_symbol(root, "ernie3-sub1-final", "knn_inference",
                            fold_dataset=[(SimpleNamespace(labels=y), None) for y in reference_labels],
                            fold_train_embeddings=references, fold_test_embeddings=queries)
    actual = ensemble_probabilities([knn_probabilities(q, r, y, k=7) for q, r, y in zip(queries, references, reference_labels)])
    np.testing.assert_array_equal(actual, old_knn(7))
    checks["knn_and_fold_average"] = "exact CPU float32"

    downstream = prediction_frame(["b", "a", "c"], np.ones((3, 5)), 2)
    upstream = pd.DataFrame({"id": ["c", "b", "a"], "polarization": [1, 1, 0]})
    gated = apply_cascade(downstream, upstream, task=2)
    assert gated["id"].tolist() == ["b", "a", "c"]
    np.testing.assert_array_equal(gated[list(SUBTASK2_COLUMNS)].to_numpy(), np.array([[1]*5, [0]*5, [1]*5]))
    try:
        apply_cascade(downstream, upstream.iloc[:2], task=2)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing cascade IDs must fail")
    checks["id_join_cascade_and_missing_ids"] = "passed"
    return {"checks": checks, "versions": dependency_versions()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args()
    result = run(repository_root(), arguments.data_dir.resolve())
    if arguments.report:
        write_json(arguments.report, result)
    print(json.dumps(result, indent=2))
