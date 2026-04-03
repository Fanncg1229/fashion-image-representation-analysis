"""
Run KMeans and agglomerative clustering on CLIP embeddings to explore
the visual structure of the dataset.

Inputs:  embeddings array (N × D), category labels
Outputs: outputs/clusters/cluster_assignments.npz, cluster_summary.json
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score

from config import settings
from tools.visualization import (
    plot_cluster_distribution,
    plot_dendrogram,
    plot_embedding_scatter,
    reduce_to_2d,
)

logger = logging.getLogger(__name__)


class ClusteringAgent:
    """Run KMeans clustering on the embedding space."""

    ASSIGNMENTS_FILE = "cluster_assignments.npz"
    SUMMARY_FILE     = "cluster_summary.json"

    def __init__(
        self,
        output_dir:       Path = settings.CLUSTERS_DIR,
        plots_dir:        Path = settings.PLOTS_DIR,
        n_clusters:       int  = settings.KMEANS_N_CLUSTERS,
        random_state:     int  = settings.KMEANS_RANDOM_STATE,
        run_hierarchical: bool = True,
    ) -> None:
        self.output_dir       = Path(output_dir)
        self.plots_dir        = Path(plots_dir)
        self.n_clusters       = n_clusters
        self.random_state     = random_state
        self.run_hierarchical = run_hierarchical

    def run(
        self,
        embeddings: np.ndarray,
        labels:     List[str],
        paths:      List[str],
    ) -> Dict:
        """
        Cluster embeddings and produce summaries + plots.

        Returns dict with keys: kmeans_labels, hier_labels (optional), summary
        """
        logger.info("ClusteringAgent starting (n_clusters=%d)", self.n_clusters)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        kmeans_labels = self._run_kmeans(embeddings)
        sil_score = silhouette_score(embeddings, kmeans_labels,
                                     sample_size=min(5000, len(embeddings)))
        logger.info("KMeans silhouette score: %.4f", sil_score)

        hier_labels: Optional[np.ndarray] = None
        if self.run_hierarchical:
            hier_labels = self._run_hierarchical(embeddings)

        summary = self._build_summary(kmeans_labels, labels, sil_score)
        self._make_plots(embeddings, kmeans_labels, labels)
        self._save(kmeans_labels, hier_labels, paths, labels, summary)

        logger.info("ClusteringAgent done.")
        return {
            "kmeans_labels": kmeans_labels,
            "hier_labels":   hier_labels,
            "summary":       summary,
        }

    def load(self) -> Dict:
        """Load previously saved cluster assignments."""
        path = self.output_dir / self.ASSIGNMENTS_FILE
        if not path.exists():
            raise FileNotFoundError(f"No cluster assignments at {path}.")
        data = np.load(path, allow_pickle=True)
        with open(self.output_dir / self.SUMMARY_FILE) as f:
            summary = json.load(f)
        return {
            "kmeans_labels": data["kmeans_labels"],
            "hier_labels":   data.get("hier_labels"),
            "paths":         list(data["paths"]),
            "labels":        list(data["labels"]),
            "summary":       summary,
        }

    # ── Private helpers ────────────────────────────────────────────────────────

    def _run_kmeans(self, embeddings: np.ndarray) -> np.ndarray:
        logger.info("Running KMeans (k=%d) …", self.n_clusters)
        km = KMeans(n_clusters=self.n_clusters, random_state=self.random_state,
                    n_init=10, max_iter=300)
        labels = km.fit_predict(embeddings)
        logger.info("KMeans done. Inertia: %.2f", km.inertia_)
        return labels

    def _run_hierarchical(self, embeddings: np.ndarray) -> np.ndarray:
        logger.info("Running Agglomerative Clustering (k=%d) …", self.n_clusters)
        n = len(embeddings)
        # Sub-sample for speed on large datasets
        if n > 10_000:
            idx = np.random.RandomState(self.random_state).choice(n, 10_000, replace=False)
            sub = embeddings[idx]
        else:
            sub = embeddings

        agg = AgglomerativeClustering(n_clusters=self.n_clusters,
                                      linkage=settings.HIERARCHICAL_LINKAGE)
        hier_labels_sub = agg.fit_predict(sub)

        if n > 10_000:
            centroids = np.array([sub[hier_labels_sub == c].mean(axis=0)
                                   for c in range(self.n_clusters)])
            dists = np.linalg.norm(embeddings[:, None, :] - centroids[None, :, :], axis=-1)
            hier_labels = dists.argmin(axis=1)
        else:
            hier_labels = hier_labels_sub

        # Dendrogram over cluster centroids
        try:
            centroids = np.array([
                embeddings[hier_labels == c].mean(axis=0)
                for c in range(self.n_clusters)
                if (hier_labels == c).any()
            ])
            Z = linkage(centroids, method=settings.HIERARCHICAL_LINKAGE)
            plot_dendrogram(Z,
                            labels=[f"C{i}" for i in range(len(centroids))],
                            save_path=self.plots_dir / "dendrogram_clusters.png")
        except Exception as exc:
            logger.warning("Dendrogram generation failed: %s", exc)

        logger.info("Hierarchical clustering done.")
        return hier_labels

    def _build_summary(
        self,
        cluster_labels:  np.ndarray,
        category_labels: List[str],
        sil_score:       float,
    ) -> Dict:
        unique_cats = sorted(set(category_labels))
        clusters: Dict[str, Dict] = {}

        for cid in range(self.n_clusters):
            mask = cluster_labels == cid
            cats_in_cluster = [category_labels[i] for i in range(len(category_labels)) if mask[i]]
            cat_counts = {c: cats_in_cluster.count(c) for c in unique_cats
                          if cats_in_cluster.count(c) > 0}
            dominant = max(cat_counts, key=cat_counts.get) if cat_counts else "unknown"
            clusters[str(cid)] = {
                "size":              int(mask.sum()),
                "dominant_category": dominant,
                "category_counts":   cat_counts,
                "purity":            round(max(cat_counts.values()) / max(mask.sum(), 1), 4)
                                     if cat_counts else 0.0,
            }

        return {
            "n_clusters":       self.n_clusters,
            "silhouette_score": round(float(sil_score), 4),
            "clusters":         clusters,
        }

    def _make_plots(
        self,
        embeddings:      np.ndarray,
        cluster_labels:  np.ndarray,
        category_labels: List[str],
    ) -> None:
        try:
            emb2d = reduce_to_2d(embeddings, method="pca")
            plot_embedding_scatter(emb2d, labels=[str(l) for l in cluster_labels],
                                   title="KMeans Clusters",
                                   save_path=self.plots_dir / "clusters_pca.png",
                                   method="PCA")
        except Exception as exc:
            logger.warning("PCA scatter plot failed: %s", exc)

        try:
            plot_cluster_distribution(cluster_labels=cluster_labels,
                                      category_labels=category_labels,
                                      n_clusters=self.n_clusters,
                                      save_path=self.plots_dir / "cluster_composition.png")
        except Exception as exc:
            logger.warning("Cluster composition plot failed: %s", exc)

    def _save(
        self,
        kmeans_labels: np.ndarray,
        hier_labels:   Optional[np.ndarray],
        paths:         List[str],
        labels:        List[str],
        summary:       Dict,
    ) -> None:
        save_dict = {
            "kmeans_labels": kmeans_labels,
            "paths":         np.array(paths),
            "labels":        np.array(labels),
        }
        if hier_labels is not None:
            save_dict["hier_labels"] = hier_labels

        np.savez_compressed(self.output_dir / self.ASSIGNMENTS_FILE, **save_dict)
        logger.info("Cluster assignments saved → %s", self.output_dir / self.ASSIGNMENTS_FILE)

        with open(self.output_dir / self.SUMMARY_FILE, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info("Cluster summary saved → %s", self.output_dir / self.SUMMARY_FILE)
