"""Two-step, one-fold GPU checks using a tiny local ERNIE and real Chinese rows.

This script never downloads the full backbone or runs full training. All smoke
overrides and artifacts live in a newly selected output directory.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import BertTokenizer, ErnieConfig, ErnieModel

from polar.artifacts import dependency_versions, write_json
from polar.config import load_config, repository_root
from polar.data import read_csv
from polar.embeddings import extract_embeddings, reduce_embeddings
from polar.inference import ensemble_probabilities, extract_outputs
from polar.pipelines import multilabel, subtask1
from polar.pipelines._common import load_fold_model, release_model, tokenizer_for
from polar.seed import seed_everything


def run(data_dir, output):
    if not torch.cuda.is_available():
        raise RuntimeError("This smoke test requires CUDA")
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    seed_everything(42)
    train = read_csv(data_dir / "train/zho.csv", task=1, labeled=True)
    # Bound the real-data workload. Preserve both binary classes.
    selected = train.groupby("polarization", group_keys=False).head(48).sort_index()
    smoke_data = output / "data"
    (smoke_data / "train").mkdir(parents=True)
    selected.to_csv(smoke_data / "train/zho.csv", index=False)
    dev = read_csv(data_dir / "dev/zho.csv", task=1, labeled=True).head(16)
    (smoke_data / "dev").mkdir()
    dev.to_csv(smoke_data / "dev/zho.csv", index=False)
    # No test rows are used by the smoke training or evaluation.
    model_dir = output / "tiny-ernie"
    model_dir.mkdir()
    characters = sorted(set("".join(selected["text"].tolist() + dev["text"].tolist())))
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *[c for c in characters if not c.isspace()]]
    (model_dir / "vocab.txt").write_text("\n".join(vocabulary) + "\n")
    tokenizer = BertTokenizer(vocab_file=str(model_dir / "vocab.txt"))
    tokenizer.save_pretrained(model_dir)
    tiny = ErnieConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=2,
                       num_attention_heads=4, intermediate_size=48, max_position_embeddings=128)
    ErnieModel(tiny).save_pretrained(model_dir)
    common = dict(model_name=str(model_dir), model_revision=None, local_files_only=True,
                  data_dir=str(smoke_data), cache_dir=str(output / "cache"), max_steps=2, eval_steps=1,
                  train_batch_size=8, eval_batch_size=16, max_length=32, num_workers=0,
                  device="cuda", precision="bf16", projection_dim=16, knn_k=3)
    root = repository_root()
    s1 = load_config(root / "configs/subtask1.yaml", **common, active_folds=[2], output_dir=str(output / "subtask1"))
    first_run = subtask1.train_folds(s1)
    assert first_run["status"] == "completed"
    assert all(not p["optimized"] for p in first_run["folds"][0]["optimizer"]["loss_parameters"])
    upstream = subtask1.predict(s1, s1.csv_path("dev"))
    assert subtask1.evaluate_oracle(s1, s1.csv_path("dev"))["protocol"] == "oracle_dev"
    tasks = {}
    for task in (2, 3):
        cfg = load_config(root / f"configs/subtask{task}.yaml", **common, active_folds=[1],
                          output_dir=str(output / f"subtask{task}"),
                          transfer_checkpoint_dir=str(Path(s1.output_dir) / "checkpoints"))
        run_record = multilabel.train_folds(cfg)
        calibration = multilabel.calibrate(cfg, allow_partial=True)
        assert calibration["partial"]
        result = multilabel.predict(cfg, cfg.csv_path("dev"), subtask1_predictions=upstream.iloc[::-1], allow_partial=True)
        assert result["id"].tolist() == dev["id"].tolist()
        assert (result.loc[upstream["polarization"].to_numpy() == 0, list(cfg.labels)] == 0).all().all()
        multilabel.evaluate(cfg, result, cfg.csv_path("dev"))
        oracle = multilabel.evaluate_oracle(cfg, cfg.csv_path("dev"))
        assert oracle["protocol"] == "oracle_dev" and oracle["rows"] <= len(dev)
        with np.load(Path(cfg.output_dir) / "oof.npz", allow_pickle=False) as saved:
            initial_oof = saved["probabilities"].copy()
        rebuilt = multilabel.collect_oof(cfg)
        np.testing.assert_array_equal(initial_oof, rebuilt)
        tasks[str(task)] = {"status": run_record["status"], "train_loss": run_record["folds"][0]["train_metrics"]["train_loss"],
                            "transfer_missing_keys": run_record["folds"][0]["transfer"]["missing_keys"],
                            "output_rows": len(result)}
    # Exercise the distinct optimized-center and sequence-classifier S1 paths.
    for variant in ("no_fgm_no_llrd", "baseline"):
        cfg = load_config(root / f"configs/ablations/subtask1/{variant}.yaml", **common,
                          active_folds=[1], output_dir=str(output / f"s1-{variant}"))
        record = subtask1.train_folds(cfg)
        assert record["status"] == "completed"
        if variant == "no_fgm_no_llrd":
            assert all(p["optimized"] for p in record["folds"][0]["optimizer"]["loss_parameters"])
        else:
            assert subtask1.evaluate_oracle(cfg, cfg.csv_path("dev"))["protocol"] == "oracle_dev"
    # Serial versus simultaneously resident small models: same arrays/average.
    model_a, model_b = load_fold_model(s1, 2), load_fold_model(s1, 2)
    token = tokenizer_for(s1)
    simultaneous = [extract_outputs(m, dev, token, s1) for m in (model_a, model_b)]
    release_model(model_a)
    release_model(model_b)
    sequential = [extract_outputs(m, dev, token, s1) for m in (model_a, model_b)]
    np.testing.assert_array_equal(ensemble_probabilities(simultaneous), ensemble_probabilities(sequential))
    release_model(model_a)
    release_model(model_b)
    embedding_path = extract_embeddings(s1, s1.csv_path("dev"), fold=2)
    reduced = reduce_embeddings(embedding_path, perplexity=3, max_iter=250,
                                output_path=output / "reduced.npz")
    assert reduced["pca"].shape == reduced["tsne"].shape == (len(dev), 2)
    report = {
        "status": "passed", "backbone": "random tiny ERNIE: 2 layers, hidden=32; not the paper backbone",
        "training_rows": len(selected), "dev_rows": len(dev), "task_steps": 2,
        "trained_folds_per_config": 1, "trained_configs": 5, "precision": "bf16", "device": "cuda",
        "tasks": tasks, "serial_ensemble_parity": "exact fp32 inference",
        "pca_tsne": "passed", "versions": dependency_versions(),
    }
    write_json(output / "smoke-report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    print(run(arguments.data_dir.resolve(), arguments.output_dir.resolve()))
