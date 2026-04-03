"""
pipelines/embedding_pipeline.py
---------------------------------
EmbeddingPipeline
=================
Orchestrates the EmbeddingAgent and SimilaritySearchAgent to produce
a fully indexed embedding store ready for downstream analysis.

Steps
-----
1. Run EmbeddingAgent  → extract / update CLIP embeddings
2. Run SimilaritySearchAgent.build()  → build FAISS index
"""

import logging
from pathlib import Path
from typing import Dict, Optional

from agents.embedding_agent import EmbeddingAgent
from agents.similarity_search_agent import SimilaritySearchAgent
from config import settings

logger = logging.getLogger(__name__)


class EmbeddingPipeline:
    """
    End-to-end pipeline: image discovery → CLIP embedding → FAISS index.

    Parameters
    ----------
    data_dir : Path
        Root dataset directory.
    incremental : bool
        Skip already-embedded images.
    """

    def __init__(
        self,
        data_dir:    Path = settings.DATA_DIR,
        incremental: bool = True,
    ) -> None:
        self.data_dir    = Path(data_dir)
        self.incremental = incremental

        self.embedding_agent = EmbeddingAgent(data_dir=self.data_dir)
        self.search_agent    = SimilaritySearchAgent()

    def run(self) -> Dict:
        """
        Execute the full embedding pipeline.

        Returns
        -------
        dict with keys: embeddings, paths, labels, new_count
        """
        logger.info("=" * 60)
        logger.info("EmbeddingPipeline starting …")
        logger.info("=" * 60)

        # Step 1 – Extract embeddings
        result = self.embedding_agent.run(incremental=self.incremental)

        # Step 2 – Build FAISS index
        self.search_agent.build(
            embeddings=result["embeddings"],
            paths=result["paths"],
            labels=result["labels"],
        )

        logger.info("EmbeddingPipeline complete.")
        return result
