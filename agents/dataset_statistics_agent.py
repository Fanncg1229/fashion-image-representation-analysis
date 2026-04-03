"""
Compute class balance, embedding distribution statistics, and category
similarity structure from CLIP embeddings.

Inputs:  embeddings array (N x D), image paths, category labels
Outputs: outputs/statistics/dataset_statistics.json
"""

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.decomposition import PCA

from config import settings
from tools.visualization import (
    plot_class_distribution,
    plot_embedding_scatter,
    plot_similarity_matrix,
    reduce_to_2d,
)

logger = logging.getLogger(__name__)


class DatasetStatisticsAgent:
    """
    Computes and persists dataset-level visual statistics.

    Parameters
    ----------
    output_dir : Path
        Where to save statistics JSON files.
    plots_dir : Path
        Where to save plots.
    """

    STATS_FILE = "dataset_statistics.json"

    def __init__(
        self,
        output_dir: Path = settings.STATS_DIR,
        plots_dir:  Path = settings.PLOTS_DIR,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.plots_dir  = Path(plots_dir)

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(
        self,
        embeddings: np.ndarray,
        paths:      List[str],
        labels:     List[str],
    ) -> Dict:
        """
        Compute all statistics and produce plots.

        Parameters
        ----------
        embeddings : np.ndarray  shape (N, D)
        paths      : List[str]
        labels     : List[str]

        Returns
        -------
        dict with keys: class_balance, embedding_stats,
                        similarity_matrix, intra_inter_stats
        """
        logger.info("DatasetStatisticsAgent starting (N=%d) …", len(embeddings))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        # ── 1. Class balance ───────────────────────────────────────────────────
        class_balance = self._class_balance(labels)

        # ── 2. Embedding distribution stats ───────────────────────────────────
        emb_stats = self._embedding_stats(embeddings, labels)

        # ── 3. Category similarity matrix ─────────────────────────────────────
        sim_matrix, categories = self._similarity_matrix(embeddings, labels)

        # ── 4. Intra / inter class distances ──────────────────────────────────
        intra_inter = self._intra_inter_distances(embeddings, labels)

        # ── Plots ──────────────────────────────────────────────────────────────
        self._make_plots(embeddings, labels, class_balance, sim_matrix, categories)

        # ── Assemble and save ──────────────────────────────────────────────────
        stats = {
            "total_images":    len(embeddings),
            "n_categories":    len(class_balance),
            "class_balance":   class_balance,
            "embedding_stats": emb_stats,
            "similarity_matrix": {
                "categories": categories,
                "matrix":     sim_matrix.tolist(),
            },
            "intra_inter_distances": intra_inter,
        }
        self._save(stats)

        logger.info("DatasetStatisticsAgent done.")
        return stats

    def load(self) -> Dict:
        """Load previously saved statistics."""
        path = self.output_dir / self.STATS_FILE
        if not path.exists():
            raise FileNotFoundError(f"No statistics at {path}.")
        with open(path) as f:
            return json.load(f)

    # ── Private helpers ────────────────────────────────────────────────────────

    def _class_balance(self, labels: List[str]) -> Dict[str, int]:
        counts = Counter(labels)
        return dict(sorted(counts.items()))

    def _embedding_stats(
        self,
        embeddings: np.ndarray,
        labels:     List[str],
    ) -> Dict:
        """Global and per-category embedding statistics."""
        norms = np.linalg.norm(embeddings, axis=1)

        # PCA explained variance
        pca = PCA(n_components=min(50, embeddings.shape[1]), random_state=42)
        pca.fit(embeddings)
        explained = pca.explained_variance_ratio_

        global_stats = {
            "mean_norm":          float(norms.mean()),
            "std_norm":           float(norms.std()),
            "global_mean":        embeddings.mean(axis=0).tolist(),
            "global_std":         embeddings.std(axis=0).tolist(),
            "pca_top10_variance": float(explained[:10].sum()),
            "pca_top20_variance": float(explained[:20].sum()),
            "pca_top50_variance": float(explained.sum()),
        }

        per_category: Dict[str, Dict] = {}
        unique_cats = sorted(set(labels))
        for cat in unique_cats:
            mask = np.array([l == cat for l in labels])
            cat_emb = embeddings[mask]
            cat_norms = np.linalg.norm(cat_emb, axis=1)
            per_category[cat] = {
                "count":     int(mask.sum()),
                "mean_norm": float(cat_norms.mean()),
                "std_norm":  float(cat_norms.std()),
                "mean_vec":  cat_emb.mean(axis=0).tolist(),
            }

        return {"global": global_stats, "per_category": per_category}

    def _similarity_matrix(
        self,
        embeddings: np.ndarray,
        labels:     List[str],
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Compute pairwise cosine similarity between category centroids.

        Returns
        -------
        matrix : np.ndarray  shape (C, C)
        categories : List[str]
        """
        unique_cats = sorted(set(labels))
        centroids = []
        for cat in unique_cats:
            mask = np.array([l == cat for l in labels])
            centroid = embeddings[mask].mean(axis=0)
            # L2-normalise
            centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
            centroids.append(centroid)

        centroids_arr = np.stack(centroids)
        # Cosine similarity = dot product of L2-normalised vectors
        sim_matrix = centroids_arr @ centroids_arr.T
        # Clip to [0, 1] for numerical safety
        sim_matrix = np.clip(sim_matrix, 0.0, 1.0)
        return sim_matrix, unique_cats

    def _intra_inter_distances(
        self,
        embeddings: np.ndarray,
        labels:     List[str],
    ) -> Dict[str, Dict]:
        """
        Compute mean intra-class and inter-class cosine distances.
        Uses sub-sampling for efficiency.
        """
        unique_cats = sorted(set(labels))
        rng = np.random.RandomState(settings.RANDOM_SEED)
        result: Dict[str, Dict] = {}

        for cat in unique_cats:
            mask = np.array([l == cat for l in labels])
            cat_emb = embeddings[mask]

            # Intra-class: sample pairs within the class
            n = len(cat_emb)
            sample_size = min(200, n)
            idx = rng.choice(n, sample_size, replace=False)
            sub = cat_emb[idx]
            # Pairwise cosine similarity
            norms = np.linalg.norm(sub, axis=1, keepdims=True) + 1e-8
            sub_norm = sub / norms
            sim = sub_norm @ sub_norm.T
            # Exclude diagonal
            mask_diag = ~np.eye(sample_size, dtype=bool)
            intra_sim = sim[mask_diag].mean()

            # Inter-class: compare centroid to other centroids
            centroid = cat_emb.mean(axis=0)
            centroid /= np.linalg.norm(centroid) + 1e-8
            inter_sims = []
            for other_cat in unique_cats:
                if other_cat == cat:
                    continue
                other_mask = np.array([l == other_cat for l in labels])
                other_centroid = embeddings[other_mask].mean(axis=0)
                other_centroid /= np.linalg.norm(other_centroid) + 1e-8
                inter_sims.append(float(centroid @ other_centroid))

            result[cat] = {
                "intra_class_mean_similarity":  round(float(intra_sim), 4),
                "inter_class_mean_similarity":  round(float(np.mean(inter_sims)), 4),
                "inter_class_max_similarity":   round(float(np.max(inter_sims)), 4),
                "inter_class_min_similarity":   round(float(np.min(inter_sims)), 4),
                "separability_score":           round(float(intra_sim - np.mean(inter_sims)), 4),
            }

        return result

    def _make_plots(
        self,
        embeddings:    np.ndarray,
        labels:        List[str],
        class_balance: Dict[str, int],
        sim_matrix:    np.ndarray,
        categories:    List[str],
    ) -> None:
        # Class distribution bar chart
        try:
            plot_class_distribution(
                class_balance,
                save_path=self.plots_dir / "class_distribution.png",
            )
        except Exception as exc:
            logger.warning("Class distribution plot failed: %s", exc)

        # Category similarity heatmap
        try:
            plot_similarity_matrix(
                sim_matrix,
                labels=categories,
                save_path=self.plots_dir / "category_similarity_matrix.png",
            )
        except Exception as exc:
            logger.warning("Similarity matrix plot failed: %s", exc)

        # PCA scatter coloured by category
        try:
            emb2d = reduce_to_2d(embeddings, method="pca")
            plot_embedding_scatter(
                emb2d,
                labels=labels,
                title="CLIP Embeddings by Category",
                save_path=self.plots_dir / "embeddings_pca_by_category.png",
                method="PCA",
            )
        except Exception as exc:
            logger.warning("PCA scatter plot failed: %s", exc)

    def _save(self, stats: Dict) -> None:
        # Convert numpy types for JSON serialisation
        def _convert(obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        path = self.output_dir / self.STATS_FILE
        with open(path, "w") as f:
            json.dump(stats, f, indent=2, default=_convert)
        logger.info("Dataset statistics saved → %s", path)
