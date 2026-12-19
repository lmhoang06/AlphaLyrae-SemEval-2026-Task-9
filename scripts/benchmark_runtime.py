"""Bounded runtime benchmarks with exact input, metric, and checkpoint checks.

The default CPU checks never train. --gpu tiny/full adds one warmup and three
timed FGM steps per path; full uses already cached ERNIE weights, never downloads.
"""

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import gc
import io
from pathlib import Path
from statistics import median
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer, ErnieConfig, default_data_collator

from polar.artifacts import dependency_versions, write_json
from polar.config import load_config, repository_root
from polar.constants import SUBTASK2_COLUMNS
from polar.data import PolarizationDataset, read_csv
from polar.metrics import calibrate_thresholds, multilabel_selection_metrics, oracle_binary_threshold
from polar.models import ErnieSoftTripleModel, build_model
from polar.pipelines._common import load_fold_model
from polar.runtime import autocast_context
from polar.seed import seed_everything
from polar.training.fgm import FGM
from polar.training.optim import llrd_optimizer
from validate_parity import legacy_cells, legacy_symbol


def timed(function, repeats=3):
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        durations.append(time.perf_counter() - start)
    return median(durations)


def compare_time(before, after):
    return {"before_seconds": before, "after_seconds": after, "speedup": before / after}


def legacy_calibration(root, probabilities, labels, source):
    from sklearn.metrics import f1_score, precision_score, recall_score

    notebook = "ernie3-sub2-final" if source == "oof" else "[ablation]-ernie3-sub2-final-result-val"
    code = next(code for code in legacy_cells(root, notebook) if "threshold_range =" in code and "best_diff" in code)
    import pandas as pd

    namespace = dict(np=np, NUM_CLASSES=5, SUBTASK2_COLUMNS=list(SUBTASK2_COLUMNS),
                     val_probs=probabilities, test_probs=probabilities, ground_truth=labels,
                     df=pd.DataFrame(labels, columns=SUBTASK2_COLUMNS),
                     fold_idx=[([], np.arange(len(labels)))], f1_score=f1_score,
                     precision_score=precision_score, recall_score=recall_score)
    with redirect_stdout(io.StringIO()):
        exec(code, namespace)
    return np.asarray(namespace["best_thresholds"])


def data_checks(root, frame, tokenizer, output):
    raw = PolarizationDataset(frame, tokenizer, pretokenize=False)
    start = time.perf_counter()
    cached = PolarizationDataset(frame, tokenizer, cache_dir=output / "tokens")
    first_build = time.perf_counter() - start
    start = time.perf_counter()
    disk = PolarizationDataset(frame, tokenizer, cache_dir=output / "tokens")
    warm_load = time.perf_counter() - start
    for index in range(len(frame)):
        for key, expected in raw[index].items():
            torch.testing.assert_close(cached[index][key], expected, rtol=0, atol=0)
            torch.testing.assert_close(disk[index][key], expected, rtol=0, atol=0)
    selected = np.array([5, 2, 5, 0])
    subset = cached.select(selected)
    for i, index in enumerate(selected):
        assert subset.ids[i] == cached.ids[index]
        for key, expected in cached[index].items():
            torch.testing.assert_close(subset[i][key], expected, rtol=0, atol=0)
    # Neither preprocessing nor repeated reads can change the training RNG.
    seed_everything(42)
    rng = torch.random.get_rng_state().clone()
    PolarizationDataset(frame, tokenizer, cache_dir=output / "tokens")
    assert torch.equal(rng, torch.random.get_rng_state())

    def read_all(dataset):
        for item in DataLoader(dataset, batch_size=24, collate_fn=default_data_collator, num_workers=0):
            assert item["input_ids"].shape[1] == 96

    read_all(raw)
    read_all(cached)
    result = compare_time(timed(lambda: read_all(raw)), timed(lambda: read_all(cached)))
    result.update({"rows": len(frame), "first_build_seconds": first_build, "warm_disk_load_seconds": warm_load,
                   "exact_tokens_labels_ids": True, "subset_order_and_repeats": True, "rng_unchanged": True,
                   "timing_scope": "CPU DataLoader, batch=24, workers=0; does not measure GPU training speed"})
    return result, raw, cached


def metric_checks(root):
    from sklearn.metrics import f1_score, precision_score, recall_score
    from polar.metrics import _threshold_scores

    rng = np.random.default_rng(42)
    # Exercise one-class labels/predictions, zero denominators, grid boundaries,
    # both NumPy probability dtypes, and threshold tie-breaking.
    for dtype in (np.float32, np.float64):
        for mode in ("random", "zeros", "ones", "boundaries"):
            values = rng.uniform(size=(31, 5)).astype(dtype)
            labels = rng.integers(0, 2, size=values.shape)
            if mode in {"zeros", "ones"}:
                labels.fill(mode == "ones")
                values[:8] = float(mode == "ones")
            if mode == "boundaries":
                values[:] = np.resize(np.linspace(.01, .99, 99), values.shape)
            for source in ("oof", "oracle_dev"):
                expected = legacy_calibration(root, values, labels, source)
                np.testing.assert_array_equal(calibrate_thresholds(values, labels, source=source), expected)
            grid = np.array([.01, .1, .5, .9, .99])
            scores = _threshold_scores(values, labels, grid)
            for column in range(5):
                for index, threshold in enumerate(grid):
                    predicted = values[:, column] >= threshold
                    truth = labels[:, column]
                    expected = (f1_score(truth, predicted, average="binary", zero_division=0),
                                f1_score(truth, predicted, average="macro", zero_division=0),
                                precision_score(truth, predicted, average="macro", zero_division=0),
                                recall_score(truth, predicted, average="macro", zero_division=0))
                    assert tuple(score[column, index] for score in scores) == expected
    values = rng.uniform(size=(420, 5)).astype(np.float32)
    labels = rng.integers(0, 2, size=values.shape)
    selection = legacy_symbol(root, "ernie3-sub2-final", "compute_metrics", f1_score=f1_score,
                              precision_score=precision_score, recall_score=recall_score)
    logits = torch.logit(torch.tensor(values)).numpy()
    prediction = SimpleNamespace(predictions=(logits, np.zeros((len(values), 32))), label_ids=labels)
    assert selection(prediction) == multilabel_selection_metrics(prediction, label_names=SUBTASK2_COLUMNS)
    selection_time = compare_time(timed(lambda: selection(prediction)),
                                  timed(lambda: multilabel_selection_metrics(prediction, label_names=SUBTASK2_COLUMNS)))
    calibration_time = compare_time(timed(lambda: legacy_calibration(root, values, labels, "oof")),
                                    timed(lambda: calibrate_thresholds(values, labels)))
    truth = labels[:, 0]

    def old_binary():
        best_f1, best_threshold = 0.0, .5
        for threshold in np.linspace(.01, .99, 99):
            score = f1_score(truth, values[:, 0] >= threshold, average="macro", zero_division=0)
            if score > best_f1:
                best_f1, best_threshold = score, threshold
        return best_threshold, best_f1

    assert oracle_binary_threshold(values[:, 0], truth) == old_binary()
    return {"selection": selection_time, "oof_calibration": calibration_time,
            "exact_skearn_scores_and_thresholds": True, "rows": len(values), "labels": 5}


def checkpoint_check(root, tokenizer, output):
    tiny = ErnieConfig(vocab_size=max(tokenizer.get_vocab().values()) + 1, hidden_size=32, num_hidden_layers=2,
                       num_attention_heads=4, intermediate_size=48, max_position_embeddings=128)
    model_dir = output / "tiny-backbone"
    model_dir.mkdir()
    from transformers import ErnieModel

    ErnieModel(tiny).save_pretrained(model_dir)
    cfg = load_config(root / "configs/subtask1.yaml", model_name=str(model_dir), model_revision=None,
                      local_files_only=True, projection_dim=16, output_dir=str(output / "load-check"))
    checkpoint = cfg.checkpoint_path(1)
    checkpoint.mkdir(parents=True)
    model = build_model(cfg)
    from safetensors.torch import save_file

    save_file(model.state_dict(), checkpoint / "model.safetensors")
    model.config.save_pretrained(checkpoint)
    reference_state = deepcopy(model.state_dict())
    del model
    model = load_fold_model(cfg, 1)
    assert list(model.state_dict()) == list(reference_state)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, reference_state[key], rtol=0, atol=0)
    return {"strict_assign_state_parity": True}, model_dir


def gpu_benchmark(root, cfg_path, output, raw, cached, *, mode, model_dir, model_name, steps):
    """Time actual FGM+SoftTriple+AdamW steps with sync; no Trainer/full folds."""
    from pytorch_metric_learning.distances import CosineSimilarity
    from pytorch_metric_learning.losses import SoftTripleLoss
    from pytorch_metric_learning.miners import TripletMarginMiner

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    kwargs = {"model_name": str(model_dir), "model_revision": None} if mode == "tiny" else {"model_name": model_name}
    cfg = load_config(cfg_path, **kwargs, local_files_only=True, device="cuda", precision="bf16")
    device = torch.device("cuda")
    results = {}
    for name, dataset in (("before", raw), ("after", cached)):
        seed_everything(42)
        model = ErnieSoftTripleModel(cfg.model_name, cfg.projection_dim, local_files_only=True,
                                     cache_dir=cfg.cache_dir, revision=cfg.model_revision).to(device).train()
        optimizer = llrd_optimizer(model, cfg)
        loss_fn = SoftTripleLoss(num_classes=2, embedding_size=cfg.projection_dim, centers_per_class=cfg.centers_per_class,
                                 la=cfg.softtriple_lambda, gamma=cfg.softtriple_gamma, margin=cfg.softtriple_margin).to(device)
        miner = TripletMarginMiner(margin=cfg.softtriple_margin, type_of_triplets="all", distance=CosineSimilarity())
        fgm = FGM(model)
        # Fixed row order isolates input-pipeline overhead; sampler parity is a
        # separate check. This bounded run preserves FGM and the actual losses.
        loader = DataLoader(dataset, batch_size=24, collate_fn=default_data_collator, num_workers=0)
        batches = iter(loader)
        losses = []
        durations = []
        optimizer_durations = []
        torch.cuda.reset_peak_memory_stats()
        for index in range(steps + 1):
            torch.cuda.synchronize()
            start = time.perf_counter()
            batch = {key: value.to(device) for key, value in next(batches).items()}
            optimizer.zero_grad()
            with autocast_context(device, "bf16"):
                projected = model(**batch)["projected"]
                loss = loss_fn(projected, batch["labels"], miner(projected, batch["labels"]))
            loss.backward()
            fgm.attack(.2)
            try:
                with autocast_context(device, "bf16"):
                    adversarial = model(**batch)["projected"]
                    loss_adv = loss_fn(adversarial, batch["labels"], miner(adversarial, batch["labels"]))
                loss_adv.backward()
            finally:
                fgm.restore()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer_start, optimizer_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            optimizer_start.record()
            optimizer.step()
            optimizer_end.record()
            torch.cuda.synchronize()
            if index:
                durations.append(time.perf_counter() - start)
                optimizer_durations.append(optimizer_start.elapsed_time(optimizer_end) / 1000)
            losses.append(float(loss.detach()))
        results[name] = {"median_step_seconds": median(durations), "losses": losses,
                         "median_optimizer_seconds": median(optimizer_durations),
                         "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3}
        del model, optimizer, loss_fn, miner, fgm, batch, projected, adversarial, loss, loss_adv
        gc.collect()
        torch.cuda.empty_cache()
    np.testing.assert_array_equal(results["before"]["losses"], results["after"]["losses"])
    results["step_speedup"] = results["before"]["median_step_seconds"] / results["after"]["median_step_seconds"]
    results["mode"], results["timed_steps_per_path"] = mode, steps
    results["scope"] = "synchronized FGM+SoftTriple+AdamW steps, batch=24, length=96, bf16, workers=0; checkpointing/evaluation excluded"
    return results


def run(arguments):
    root = repository_root()
    output = arguments.output_dir.resolve()
    if output.exists():
        raise FileExistsError("Choose a new benchmark output directory")
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    cfg = load_config(root / "configs/subtask1.yaml", local_files_only=True)
    tokenizer = BertTokenizer.from_pretrained(cfg.model_name, revision=cfg.model_revision,
                                             cache_dir=cfg.cache_dir, local_files_only=True)
    frame = read_csv(arguments.data_dir / "train/zho.csv", task=1, labeled=True).head(384)
    data, raw, cached = data_checks(root, frame, tokenizer, output)
    print("Tokenization:", data, flush=True)
    metrics = metric_checks(root)
    print("Threshold metrics:", metrics, flush=True)
    checkpoint, model_dir = checkpoint_check(root, tokenizer, output)
    report = {"data": data, "metrics": metrics, "checkpoint": checkpoint, "versions": dependency_versions()}
    write_json(output / "benchmark.json", report)
    if arguments.gpu != "none":
        report["gpu"] = gpu_benchmark(root, root / "configs/subtask1.yaml", output, raw, cached,
                                       mode=arguments.gpu, model_dir=model_dir, model_name=cfg.model_name,
                                       steps=arguments.steps)
        print("GPU:", report["gpu"], flush=True)
    write_json(output / "benchmark.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", choices=("none", "tiny", "full"), default="none")
    parser.add_argument("--steps", type=int, choices=range(1, 9), default=3)
    run(parser.parse_args())
