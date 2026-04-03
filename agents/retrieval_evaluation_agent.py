"""
Evaluate embedding quality using Top-K retrieval accuracy.
Loads CLIP embeddings and computes cosine similarity ranking
to measure how often images of the same class appear in top-k neighbors.
Outputs retrieval_metrics.json and a bar plot.
"""

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

from config import settings

logger = logging.getLogger(__name__)


class RetrievalEvaluationAgent:
    """
    Evaluates image retrieval accuracy using cosine similarity (sklearn).

    Parameters
    ----------
    output_dir : Path
        Where to save retrieval_metrics.json.
    plots_dir : Path
        Where to save the bar-plot PNG.
    n_queries : int
        Number of query images to sample per category (stratified).
    top_k_values : List[int]
        Accuracy thresholds to evaluate (e.g. [1, 5, 10]).
    stratified : bool
        If True, sample n_queries images *per category* for balanced evaluation.
    random_seed : int
    """

    METRICS_FILE = "retrieval_metrics.json"

    def __init__(
        self,
        output_dir:   Path      = settings.OUTPUT_DIR / "retrieval",
        plots_dir:    Path      = settings.PLOTS_DIR,
        n_queries:    int       = 100,
        top_k_values: List[int] = None,
        stratified:   bool      = True,
        random_seed:  int       = settings.RANDOM_SEED,
    ) -> None:
        self.output_dir   = Path(output_dir)
        self.plots_dir    = Path(plots_dir)
        self.n_queries    = n_queries
        self.top_k_values = top_k_values or [1, 5, 10]
        self.stratified   = stratified
        self.random_seed  = random_seed

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(
        self,
        embeddings: np.ndarray,
        paths:      List[str],
        labels:     List[str],
    ) -> Dict:
        """
        Evaluate retrieval performance using cosine similarity.

        Parameters
        ----------
        embeddings : np.ndarray  shape (N, D)  — from EmbeddingAgent cache
        paths      : List[str]
        labels     : List[str]

        Returns
        -------
        dict with keys: global_metrics, per_category_metrics, n_queries,
                        top_k_values, stratified_sampling
        """
        logger.info("RetrievalEvaluationAgent starting …")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        # ── Ensure float32 ─────────────────────────────────────────────────────
        embeddings = np.array(embeddings, dtype=np.float32)
        labels     = list(labels)
        paths      = list(paths)

        # ── Sample query indices ───────────────────────────────────────────────
        query_indices = self._sample_queries(labels)
        logger.info("Evaluating %d queries using cosine similarity …", len(query_indices))

        max_k = max(self.top_k_values)

        # ── Query embeddings ───────────────────────────────────────────────────
        query_embeddings = embeddings[query_indices]   # shape (Q, D)

        # ── Compute cosine similarity: (Q, N) ─────────────────────────────────
        # sklearn handles normalisation internally
        sim_matrix = cosine_similarity(query_embeddings, embeddings)  # (Q, N)

        # ── Evaluate each query ────────────────────────────────────────────────
        query_results = []
        for i, q_idx in enumerate(query_indices):
            q_label = labels[q_idx]
            sims    = sim_matrix[i].copy()          # shape (N,)

            # Mask out self-match by setting its similarity to -inf
            sims[q_idx] = -np.inf

            # Rank all images by descending similarity
            ranked_indices = np.argsort(sims)[::-1]  # highest first

            # Take top max_k neighbours (excluding self)
            top_indices = ranked_indices[:max_k].tolist()
            top_labels  = [labels[idx] for idx in top_indices]

            hits = {
                k: int(q_label in top_labels[:k])
                for k in self.top_k_values
            }

            query_results.append({
                "query_index":      int(q_idx),
                "query_path":       paths[q_idx],
                "query_label":      q_label,
                "retrieved_labels": top_labels,
                "hits":             hits,
            })

        # ── Aggregate metrics ──────────────────────────────────────────────────
        global_metrics       = self._aggregate_global(query_results)
        per_category_metrics = self._aggregate_per_category(query_results)

        metrics = {
            "n_queries":            len(query_indices),
            "top_k_values":         self.top_k_values,
            "stratified_sampling":  self.stratified,
            "global_metrics":       global_metrics,
            "per_category_metrics": per_category_metrics,
        }

        # ── Plot ───────────────────────────────────────────────────────────────
        self._plot_accuracy_barplot(global_metrics, per_category_metrics)

        # ── Save ───────────────────────────────────────────────────────────────
        self._save(metrics)

        logger.info(
            "Retrieval evaluation completed successfully.  "
            "Top-1: %.2f%%  Top-5: %.2f%%  Top-10: %.2f%%",
            global_metrics.get("top_1_accuracy", 0) * 100,
            global_metrics.get("top_5_accuracy", 0) * 100,
            global_metrics.get("top_10_accuracy", 0) * 100,
        )
        return metrics

    def load(self) -> Dict:
        """Load previously saved retrieval metrics."""
        path = self.output_dir / self.METRICS_FILE
        if not path.exists():
            raise FileNotFoundError(f"No retrieval metrics at {path}.")
        with open(path) as f:
            return json.load(f)

    # ── Private helpers ────────────────────────────────────────────────────────

    def _sample_queries(self, labels: List[str]) -> List[int]:
        rng = np.random.RandomState(self.random_seed)
        unique_cats = sorted(set(labels))

        if self.stratified:
            indices = []
            for cat in unique_cats:
                cat_idx = [i for i, l in enumerate(labels) if l == cat]
                n = min(self.n_queries, len(cat_idx))
                sampled = rng.choice(cat_idx, n, replace=False).tolist()
                indices.extend(sampled)
            return indices
        else:
            total = len(labels)
            n = min(self.n_queries, total)
            return rng.choice(total, n, replace=False).tolist()

    def _aggregate_global(self, query_results: List[Dict]) -> Dict:
        n = len(query_results)
        if n == 0:
            return {}
        metrics = {}
        for k in self.top_k_values:
            hits = sum(r["hits"].get(k, 0) for r in query_results)
            metrics[f"top_{k}_accuracy"] = round(hits / n, 4)
        return metrics

    def _aggregate_per_category(self, query_results: List[Dict]) -> Dict:
        cat_results: Dict[str, List[Dict]] = defaultdict(list)
        for r in query_results:
            cat_results[r["query_label"]].append(r)

        per_cat = {}
        for cat, results in sorted(cat_results.items()):
            n = len(results)
            cat_metrics = {"n_queries": n}
            for k in self.top_k_values:
                hits = sum(r["hits"].get(k, 0) for r in results)
                cat_metrics[f"top_{k}_accuracy"] = round(hits / n, 4)
            per_cat[cat] = cat_metrics
        return per_cat

    def _plot_accuracy_barplot(
        self,
        global_metrics:       Dict,
        per_category_metrics: Dict,
    ) -> None:
        categories = list(per_category_metrics.keys())
        n_cats     = len(categories)
        k_values   = self.top_k_values
        palette    = sns.color_palette("Set2", len(k_values))

        x         = np.arange(n_cats)
        bar_width = 0.8 / len(k_values)

        fig, ax = plt.subplots(figsize=(max(12, n_cats * 1.4), 6))

        for i, k in enumerate(k_values):
            accs = [
                per_category_metrics[cat].get(f"top_{k}_accuracy", 0) * 100
                for cat in categories
            ]
            offset = (i - len(k_values) / 2 + 0.5) * bar_width
            ax.bar(x + offset, accs, width=bar_width,
                   label=f"Top-{k}", color=palette[i], alpha=0.85)

        # Global accuracy reference lines
        for i, k in enumerate(k_values):
            g_acc = global_metrics.get(f"top_{k}_accuracy", 0) * 100
            ax.axhline(g_acc, color=palette[i], linestyle="--",
                       linewidth=1.2, alpha=0.7)

        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.set_title(
            "Retrieval Accuracy by Category (Cosine Similarity)\n"
            "(dashed lines = global average)",
            fontsize=13,
        )
        ax.legend(title="Top-K", bbox_to_anchor=(1.01, 1), loc="upper left")

        # Summary text box
        summary_lines = [
            f"Global Top-{k}: {global_metrics.get(f'top_{k}_accuracy', 0) * 100:.1f}%"
            for k in k_values
        ]
        ax.text(
            0.01, 0.97, "\n".join(summary_lines),
            transform=ax.transAxes, fontsize=8,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7),
        )

        plt.tight_layout()
        save_path = self.plots_dir / "retrieval_accuracy_barplot.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Retrieval accuracy plot saved → %s", save_path)

    def _save(self, metrics: Dict) -> None:
        path = self.output_dir / self.METRICS_FILE
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info("Retrieval metrics saved → %s", path)
