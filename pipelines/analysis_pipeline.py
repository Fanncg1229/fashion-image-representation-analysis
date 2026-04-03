"""
pipelines/analysis_pipeline.py
--------------------------------
AnalysisPipeline
================
Orchestrates the full downstream analysis after embeddings are ready:
  ClusteringAgent → OutlierDetectionAgent → DatasetStatisticsAgent → ReportAgent

Can be run independently of EmbeddingPipeline as long as embeddings exist.
"""

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from agents.clustering_agent import ClusteringAgent
from agents.dataset_statistics_agent import DatasetStatisticsAgent
from agents.embedding_agent import EmbeddingAgent
from agents.outlier_detection_agent import OutlierDetectionAgent
from agents.report_agent import ReportAgent
from agents.retrieval_evaluation_agent import RetrievalEvaluationAgent
from config import settings

logger = logging.getLogger(__name__)


class AnalysisPipeline:
    """
    Full analysis pipeline over pre-computed CLIP embeddings.

    Parameters
    ----------
    run_hierarchical : bool
        Whether ClusteringAgent should also run agglomerative clustering.
    """

    def __init__(self, run_hierarchical: bool = True) -> None:
        self.embedding_agent    = EmbeddingAgent()
        self.clustering_agent   = ClusteringAgent(run_hierarchical=run_hierarchical)
        self.outlier_agent      = OutlierDetectionAgent()
        self.stats_agent        = DatasetStatisticsAgent()
        self.retrieval_agent    = RetrievalEvaluationAgent()
        self.report_agent       = ReportAgent()

    def run(
        self,
        embeddings: Optional[np.ndarray] = None,
        paths:      Optional[list]       = None,
        labels:     Optional[list]       = None,
    ) -> Dict:
        """
        Execute the full analysis pipeline.

        If *embeddings* / *paths* / *labels* are not provided, they are loaded
        from the cached .npz file produced by EmbeddingAgent.

        Parameters
        ----------
        embeddings : np.ndarray | None
        paths      : list | None
        labels     : list | None

        Returns
        -------
        dict with keys: cluster_result, anomaly_result, stats, report_path
        """
        logger.info("=" * 60)
        logger.info("AnalysisPipeline starting …")
        logger.info("=" * 60)

        # ── Load embeddings if not provided ───────────────────────────────────
        if embeddings is None:
            logger.info("Loading embeddings from cache …")
            data       = self.embedding_agent.load()
            embeddings = data["embeddings"]
            paths      = data["paths"]
            labels     = data["labels"]

        logger.info("Working with %d embeddings.", len(embeddings))

        # ── Step 1: Clustering ─────────────────────────────────────────────────
        logger.info("[1/4] Running ClusteringAgent …")
        cluster_result = self.clustering_agent.run(
            embeddings=embeddings,
            labels=labels,
            paths=paths,
        )

        # ── Step 2: Anomaly Detection ──────────────────────────────────────────
        logger.info("[2/4] Running OutlierDetectionAgent …")
        anomaly_result = self.outlier_agent.run(
            embeddings=embeddings,
            paths=paths,
            labels=labels,
        )

        # ── Step 3: Dataset Statistics ─────────────────────────────────────────
        logger.info("[3/5] Running DatasetStatisticsAgent …")
        stats = self.stats_agent.run(
            embeddings=embeddings,
            paths=paths,
            labels=labels,
        )

        # ── Step 4: Retrieval Evaluation ───────────────────────────────────────
        logger.info("[4/5] Running RetrievalEvaluationAgent …")
        retrieval_result = self.retrieval_agent.run(
            embeddings=embeddings,
            paths=paths,
            labels=labels,
        )

        # ── Step 5: Report Generation ──────────────────────────────────────────
        logger.info("[5/5] Running ReportAgent …")
        report_path = self.report_agent.run(
            stats=stats,
            cluster_summary=cluster_result["summary"],
            anomaly_report=anomaly_result["report"],
            retrieval_metrics=retrieval_result,
            embedding_meta={"model": settings.CLIP_MODEL_NAME},
        )

        logger.info("=" * 60)
        logger.info("AnalysisPipeline complete.")
        logger.info("Report → %s", report_path)
        logger.info("=" * 60)

        return {
            "cluster_result":   cluster_result,
            "anomaly_result":   anomaly_result,
            "stats":            stats,
            "retrieval_result": retrieval_result,
            "report_path":      report_path,
        }
