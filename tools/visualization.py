"""
tools/visualization.py
----------------------
Reusable plotting helpers used by multiple agents.
All functions save figures to disk and optionally return the figure object.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")  # non-interactive backend – safe for headless runs
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

logger = logging.getLogger(__name__)

# ── Colour palette ─────────────────────────────────────────────────────────────
PALETTE = sns.color_palette("tab10")


# ── 2-D projection helpers ─────────────────────────────────────────────────────

def reduce_to_2d(embeddings: np.ndarray, method: str = "pca") -> np.ndarray:
    """
    Reduce high-dimensional embeddings to 2-D for visualisation.

    Parameters
    ----------
    embeddings : np.ndarray  shape (N, D)
    method : str  "pca" | "tsne"

    Returns
    -------
    np.ndarray  shape (N, 2)
    """
    if method == "pca":
        reducer = PCA(n_components=2, random_state=42)
    elif method == "tsne":
        perplexity = min(30, max(5, embeddings.shape[0] // 10))
        reducer = TSNE(n_components=2, perplexity=perplexity,
                       random_state=42, n_iter=1000)
    else:
        raise ValueError(f"Unknown reduction method: {method!r}")
    return reducer.fit_transform(embeddings)


# ── Individual plot functions ──────────────────────────────────────────────────

def plot_embedding_scatter(
    embeddings_2d: np.ndarray,
    labels: List[str],
    title: str,
    save_path: Path,
    method: str = "PCA",
) -> None:
    """Scatter plot of 2-D embeddings coloured by category label."""
    unique_labels = sorted(set(labels))
    colour_map = {lbl: PALETTE[i % len(PALETTE)] for i, lbl in enumerate(unique_labels)}
    colours = [colour_map[l] for l in labels]

    fig, ax = plt.subplots(figsize=(12, 8))
    scatter = ax.scatter(
        embeddings_2d[:, 0], embeddings_2d[:, 1],
        c=colours, alpha=0.5, s=8, linewidths=0,
    )
    # Legend
    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=colour_map[lbl], markersize=8, label=lbl)
        for lbl in unique_labels
    ]
    ax.legend(handles=handles, bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    ax.set_title(f"{title} ({method})", fontsize=13)
    ax.set_xlabel(f"{method}-1")
    ax.set_ylabel(f"{method}-2")
    plt.tight_layout()
    _save(fig, save_path)


def plot_class_distribution(
    class_counts: Dict[str, int],
    save_path: Path,
    title: str = "Class Distribution",
) -> None:
    """Horizontal bar chart of per-class image counts."""
    categories = list(class_counts.keys())
    counts = [class_counts[c] for c in categories]

    fig, ax = plt.subplots(figsize=(10, max(4, len(categories) * 0.5)))
    bars = ax.barh(categories, counts, color=PALETTE[:len(categories)])
    ax.set_xlabel("Image Count")
    ax.set_title(title, fontsize=13)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height() / 2,
                str(count), va="center", fontsize=9)
    plt.tight_layout()
    _save(fig, save_path)


def plot_similarity_matrix(
    matrix: np.ndarray,
    labels: List[str],
    save_path: Path,
    title: str = "Category Cosine Similarity Matrix",
) -> None:
    """Heatmap of pairwise category similarity."""
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        matrix, annot=True, fmt=".2f", cmap="coolwarm",
        xticklabels=labels, yticklabels=labels,
        vmin=0, vmax=1, ax=ax, linewidths=0.5,
    )
    ax.set_title(title, fontsize=13)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    _save(fig, save_path)


def plot_cluster_distribution(
    cluster_labels: np.ndarray,
    category_labels: List[str],
    n_clusters: int,
    save_path: Path,
    title: str = "Cluster Composition by Category",
) -> None:
    """Stacked bar chart showing category composition per cluster."""
    unique_cats = sorted(set(category_labels))
    colour_map = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(unique_cats)}

    # Build count matrix: rows=clusters, cols=categories
    count_matrix = np.zeros((n_clusters, len(unique_cats)), dtype=int)
    for cl, cat in zip(cluster_labels, category_labels):
        if 0 <= cl < n_clusters:
            count_matrix[cl, unique_cats.index(cat)] += 1

    fig, ax = plt.subplots(figsize=(14, 6))
    bottoms = np.zeros(n_clusters)
    for j, cat in enumerate(unique_cats):
        ax.bar(range(n_clusters), count_matrix[:, j],
               bottom=bottoms, label=cat, color=colour_map[cat])
        bottoms += count_matrix[:, j]

    ax.set_xlabel("Cluster ID")
    ax.set_ylabel("Image Count")
    ax.set_title(title, fontsize=13)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    ax.set_xticks(range(n_clusters))
    plt.tight_layout()
    _save(fig, save_path)


def plot_anomaly_scores(
    scores: np.ndarray,
    threshold: float,
    save_path: Path,
    title: str = "Anomaly Score Distribution",
) -> None:
    """Histogram of anomaly scores with threshold line."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(scores, bins=60, color="steelblue", edgecolor="white", alpha=0.8)
    ax.axvline(threshold, color="crimson", linestyle="--", linewidth=1.5,
               label=f"Threshold = {threshold:.3f}")
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Count")
    ax.set_title(title, fontsize=13)
    ax.legend()
    plt.tight_layout()
    _save(fig, save_path)


def plot_dendrogram(
    linkage_matrix: np.ndarray,
    labels: List[str],
    save_path: Path,
    title: str = "Hierarchical Clustering Dendrogram",
) -> None:
    """Dendrogram from a scipy linkage matrix."""
    from scipy.cluster.hierarchy import dendrogram

    fig, ax = plt.subplots(figsize=(14, 6))
    dendrogram(linkage_matrix, labels=labels, ax=ax,
               leaf_rotation=45, leaf_font_size=9)
    ax.set_title(title, fontsize=13)
    plt.tight_layout()
    _save(fig, save_path)


# ── Internal helper ────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Plot saved → %s", path)
