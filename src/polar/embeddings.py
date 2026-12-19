"""Analyze saved embeddings without starting or repeating any training."""

from pathlib import Path
import numpy as np

from .artifacts import save_array, write_json


def extract_embeddings(cfg, input_csv, *, fold=1, embedding="embeddings", output_path=None):
    """Extract normalized CLS or projected embeddings from one existing fold."""
    from .data import read_csv
    from .inference import extract_outputs
    from .pipelines._common import load_fold_model, release_model, tokenizer_for

    if embedding not in {"embeddings", "projected"}:
        raise ValueError("embedding must be embeddings or projected")
    if embedding == "projected" and (cfg.task != 1 or cfg.loss != "softtriple"):
        raise ValueError("Only the S1 metric model has projected embeddings")
    if cfg.task == 1 and cfg.loss == "cross_entropy":
        raise ValueError("Use a metric or multilabel checkpoint for embedding analysis")
    frame = read_csv(input_csv)
    model = load_fold_model(cfg, fold)
    values = extract_outputs(model, frame, tokenizer_for(cfg), cfg, key=embedding)
    release_model(model)
    path = Path(output_path or Path(cfg.output_dir) / "embeddings" / f"{Path(input_csv).parent.name}.{embedding}.fold_{fold}.npz")
    save_array(path, ids=frame["id"], embeddings=values)
    write_json(path.with_suffix(".json"), {"fold": fold, "representation": embedding,
                                         "input_csv": str(input_csv), "checkpoint": str(cfg.checkpoint_path(fold))})
    return path


def reduce_embeddings(path, *, seed=42, perplexity=30, max_iter=300, output_path=None):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    with np.load(path, allow_pickle=False) as data:
        ids, values = data["ids"], data["embeddings"]
    if values.ndim != 2 or min(values.shape) < 2 or not np.isfinite(values).all():
        raise ValueError("At least two finite embedding rows/dimensions are required")
    if not 0 < perplexity < len(values) or max_iter < 250:
        raise ValueError("Use 0 < perplexity < row count and max_iter >= 250")
    pca = PCA(n_components=2).fit_transform(values)
    tsne = TSNE(n_components=2, random_state=seed, perplexity=perplexity, max_iter=max_iter).fit_transform(values)
    if output_path:
        save_array(output_path, ids=ids, pca=pca, tsne=tsne)
        write_json(Path(output_path).with_suffix(".json"), {
            "source": str(path), "seed": seed, "perplexity": perplexity, "max_iter": max_iter,
        })
    return {"ids": ids, "pca": pca, "tsne": tsne}


def plot_embeddings(reduced, labels, *, label_name="polarization", output_path=None):
    """Return a figure; join labels by reduced['ids'] before calling."""
    import matplotlib.pyplot as plt

    labels = np.asarray(labels)
    if labels.shape != (len(reduced["ids"]),) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Supply one binary label per embedding row, in ID order")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for axis, method in zip(axes, ("pca", "tsne")):
        for value, color, marker in ((0, "#0072B2", "o"), (1, "#D55E00", "^")):
            mask = labels == value
            axis.scatter(reduced[method][mask, 0], reduced[method][mask, 1], c=color,
                         marker=marker, s=18, alpha=0.7, label=f"{label_name}={value}")
        axis.set(title=method.upper() if method == "pca" else "t-SNE",
                 xlabel="Component 1", ylabel="Component 2")
        axis.legend()
    if output_path:
        figure.savefig(output_path, dpi=200)
    return figure
