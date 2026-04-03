"""
Detect possible mislabeled or unusual images using distance-based scoring,
Local Outlier Factor, and Isolation Forest.

Inputs:  embeddings array (N x D), image paths, category labels
Outputs: outputs/anomalies/anomaly_scores.npz, anomaly_report.json
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from config import settings
from tools.visualization import plot_anomaly_scores

logger = logging.getLogger(__name__)


class OutlierDetectionAgent:
    """
    Multi-method anomaly detection on CLIP embeddings.

    Parameters
    ----------
    output_dir : Path
        Where to save anomaly results.
    contamination : float
        Expected fraction of anomalies (used by LOF and IsolationForest).
    n_neighbors : int
        Number of neighbours for LOF and distance-based scoring.
    threshold_std : float
        Z-score threshold for distance-based flagging.
    """

    SCORES_FILE   = "anomaly_scores.npz"
    REPORT_FILE   = "anomaly_report.json"

    def __init__(
        self,
        output_dir:    Path  = settings.ANOMALIES_DIR,
        plots_dir:     Path  = settings.PLOTS_DIR,
        contamination: float = settings.ANOMALY_CONTAMINATION,
        n_neighbors:   int   = settings.ANOMALY_N_NEIGHBORS,
        threshold_std: float = settings.ANOMALY_THRESHOLD_STD,
    ) -> None:
        self.output_dir    = Path(output_dir)
        self.plots_dir     = Path(plots_dir)
        self.contamination = contamination
        self.n_neighbors   = n_neighbors
        self.threshold_std = threshold_std

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(
        self,
        embeddings: np.ndarray,
        paths:      List[str],
        labels:     List[str],
    ) -> Dict:
        """
        Run all anomaly detection methods and produce a consolidated report.

        Parameters
        ----------
        embeddings : np.ndarray  shape (N, D)
        paths      : List[str]
        labels     : List[str]

        Returns
        -------
        dict with keys: distance_scores, lof_scores, if_scores,
                        flagged_indices, report
        """
        logger.info("OutlierDetectionAgent starting (N=%d) …", len(embeddings))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        # ── Method 1: Distance-based (mean NN distance) ────────────────────────
        dist_scores, dist_threshold = self._distance_based_scores(embeddings)

        # ── Method 2: Local Outlier Factor ────────────────────────────────────
        lof_scores = self._lof_scores(embeddings)

        # ── Method 3: Isolation Forest ────────────────────────────────────────
        if_scores = self._isolation_forest_scores(embeddings)

        # ── Combine: flag if ANY method flags the sample ───────────────────────
        dist_flags = dist_scores > dist_threshold
        lof_flags  = lof_scores  < 0          # LOF: negative = outlier
        if_flags   = if_scores   < 0          # IF:  negative = outlier

        combined_flags = dist_flags | lof_flags | if_flags
        flagged_indices = np.where(combined_flags)[0].tolist()

        logger.info(
            "Flagged %d anomalies  (dist: %d | LOF: %d | IF: %d)",
            len(flagged_indices),
            dist_flags.sum(), lof_flags.sum(), if_flags.sum(),
        )

        # ── Per-category analysis ──────────────────────────────────────────────
        per_category = self._per_category_analysis(
            flagged_indices, paths, labels, dist_scores
        )

        # ── Possible mislabels: flagged images whose NN is a different class ───
        mislabels = self._detect_mislabels(
            embeddings, paths, labels, flagged_indices
        )

        # ── Build report ───────────────────────────────────────────────────────
        report = {
            "total_images":      len(embeddings),
            "total_flagged":     len(flagged_indices),
            "flagged_rate":      round(len(flagged_indices) / max(len(embeddings), 1), 4),
            "distance_threshold": float(dist_threshold),
            "per_category":      per_category,
            "possible_mislabels": mislabels[:50],  # cap at 50 for readability
        }

        # ── Plots ──────────────────────────────────────────────────────────────
        try:
            plot_anomaly_scores(
                dist_scores,
                dist_threshold,
                save_path=self.plots_dir / "anomaly_distance_scores.png",
                title="Distance-Based Anomaly Score Distribution",
            )
        except Exception as exc:
            logger.warning("Anomaly score plot failed: %s", exc)

        # ── Persist ───────────────────────────────────────────────────────────
        self._save(dist_scores, lof_scores, if_scores, combined_flags, paths, labels, report)

        logger.info("OutlierDetectionAgent done.")
        return {
            "distance_scores":  dist_scores,
            "lof_scores":       lof_scores,
            "if_scores":        if_scores,
            "flagged_indices":  flagged_indices,
            "report":           report,
        }

    def load(self) -> Dict:
        """Load previously saved anomaly results."""
        path = self.output_dir / self.SCORES_FILE
        if not path.exists():
            raise FileNotFoundError(f"No anomaly scores at {path}.")
        data = np.load(path, allow_pickle=True)
        with open(self.output_dir / self.REPORT_FILE) as f:
            report = json.load(f)
        return {
            "distance_scores": data["distance_scores"],
            "lof_scores":      data["lof_scores"],
            "if_scores":       data["if_scores"],
            "flags":           data["flags"],
            "paths":           list(data["paths"]),
            "labels":          list(data["labels"]),
            "report":          report,
        }

    # ── Private helpers ────────────────────────────────────────────────────────

    def _distance_based_scores(
        self, embeddings: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        Compute mean distance to k nearest neighbours as anomaly score.
        Higher score → more anomalous.
        """
        logger.info("Computing distance-based anomaly scores …")
        from sklearn.neighbors import NearestNeighbors

        k = min(self.n_neighbors, len(embeddings) - 1)
        nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", n_jobs=-1)
        nn.fit(embeddings)
        distances, _ = nn.kneighbors(embeddings)
        # Exclude self (index 0)
        mean_dist = distances[:, 1:].mean(axis=1)

        # Z-score threshold
        mu, sigma = mean_dist.mean(), mean_dist.std()
        threshold = mu + self.threshold_std * sigma
        logger.info(
            "Distance scores: mean=%.4f  std=%.4f  threshold=%.4f",
            mu, sigma, threshold,
        )
        return mean_dist, threshold

    def _lof_scores(self, embeddings: np.ndarray) -> np.ndarray:
        """Local Outlier Factor scores (negative = outlier)."""
        logger.info("Computing LOF scores …")
        k = min(self.n_neighbors, len(embeddings) - 1)
        lof = LocalOutlierFactor(
            n_neighbors=k,
            contamination=self.contamination,
            metric="cosine",
            n_jobs=-1,
        )
        # fit_predict returns +1 (inlier) or -1 (outlier)
        # score_samples returns the negative LOF score
        lof.fit_predict(embeddings)
        scores = lof.negative_outlier_factor_
        return scores

    def _isolation_forest_scores(self, embeddings: np.ndarray) -> np.ndarray:
        """Isolation Forest anomaly scores (negative = outlier)."""
        logger.info("Computing Isolation Forest scores …")
        iso = IsolationForest(
            contamination=self.contamination,
            random_state=settings.RANDOM_SEED,
            n_jobs=-1,
        )
        iso.fit(embeddings)
        scores = iso.score_samples(embeddings)
        return scores

    def _per_category_analysis(
        self,
        flagged_indices: List[int],
        paths:           List[str],
        labels:          List[str],
        dist_scores:     np.ndarray,
    ) -> Dict[str, Dict]:
        unique_cats = sorted(set(labels))
        result = {}
        flagged_set = set(flagged_indices)

        for cat in unique_cats:
            cat_indices = [i for i, l in enumerate(labels) if l == cat]
            cat_flagged = [i for i in cat_indices if i in flagged_set]
            cat_scores  = dist_scores[cat_indices]
            result[cat] = {
                "total":          len(cat_indices),
                "flagged":        len(cat_flagged),
                "flagged_rate":   round(len(cat_flagged) / max(len(cat_indices), 1), 4),
                "mean_dist_score": round(float(cat_scores.mean()), 6),
                "max_dist_score":  round(float(cat_scores.max()),  6),
                "flagged_paths":  [paths[i] for i in cat_flagged[:10]],  # top 10
            }
        return result

    def _detect_mislabels(
        self,
        embeddings:      np.ndarray,
        paths:           List[str],
        labels:          List[str],
        flagged_indices: List[int],
    ) -> List[Dict]:
        """
        Among flagged images, find those whose nearest neighbour belongs to
        a different category – strong signal for mislabelling.
        """
        if not flagged_indices:
            return []

        from sklearn.neighbors import NearestNeighbors

        k = min(5, len(embeddings) - 1)
        nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", n_jobs=-1)
        nn.fit(embeddings)

        mislabels = []
        for idx in flagged_indices:
            query = embeddings[idx : idx + 1]
            dists, nbrs = nn.kneighbors(query)
            # Exclude self
            nbr_indices = nbrs[0][1:]
            nbr_labels  = [labels[n] for n in nbr_indices]
            own_label   = labels[idx]

            # Majority label among neighbours
            majority = max(set(nbr_labels), key=nbr_labels.count)
            if majority != own_label:
                mislabels.append({
                    "index":          idx,
                    "path":           paths[idx],
                    "assigned_label": own_label,
                    "neighbour_majority_label": majority,
                    "neighbour_labels": nbr_labels,
                    "min_distance":   float(dists[0][1]),
                })
        return mislabels

    def _save(
        self,
        dist_scores: np.ndarray,
        lof_scores:  np.ndarray,
        if_scores:   np.ndarray,
        flags:       np.ndarray,
        paths:       List[str],
        labels:      List[str],
        report:      Dict,
    ) -> None:
        np.savez_compressed(
            self.output_dir / self.SCORES_FILE,
            distance_scores=dist_scores,
            lof_scores=lof_scores,
            if_scores=if_scores,
            flags=flags,
            paths=np.array(paths),
            labels=np.array(labels),
        )
        logger.info("Anomaly scores saved → %s", self.output_dir / self.SCORES_FILE)

        with open(self.output_dir / self.REPORT_FILE, "w") as f:
            json.dump(report, f, indent=2)
        logger.info("Anomaly report saved → %s", self.output_dir / self.REPORT_FILE)
