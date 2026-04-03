"""
agents/similarity_search_agent.py
----------------------------------
SimilaritySearchAgent
=====================
Builds a FAISS index over CLIP embeddings and supports nearest-neighbour
retrieval for any query image or embedding vector.

Responsibilities
----------------
* Build and persist a FAISS index (FlatIP or IVFFlat)
* Query the index for top-k similar images
* Return structured results with paths, categories, and similarity scores
* Support batch queries
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from config import settings
from tools.faiss_index import build_index, load_index, query_index, save_index

logger = logging.getLogger(__name__)


class SimilaritySearchAgent:
    """
    Nearest-neighbour image retrieval using FAISS.

    Parameters
    ----------
    output_dir : Path
        Where to save/load the FAISS index and metadata.
    index_type : str
        "FlatIP" or "IVFFlat".
    top_k : int
        Default number of neighbours to return.
    """

    INDEX_FILE    = "faiss.index"
    METADATA_FILE = "faiss_metadata.json"

    def __init__(
        self,
        output_dir: Path = settings.FAISS_DIR,
        index_type: str  = settings.FAISS_INDEX_TYPE,
        nlist:      int  = settings.FAISS_NLIST,
        top_k:      int  = settings.TOP_K_SIMILAR,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.index_type = index_type
        self.nlist      = nlist
        self.top_k      = top_k

        self._index    = None
        self._paths:   List[str] = []
        self._labels:  List[str] = []

    # ── Public API ─────────────────────────────────────────────────────────────

    def build(
        self,
        embeddings: np.ndarray,
        paths:      List[str],
        labels:     List[str],
    ) -> None:
        """
        Build the FAISS index from embeddings and save to disk.

        Parameters
        ----------
        embeddings : np.ndarray  shape (N, D)
        paths      : List[str]  image file paths (same order as embeddings)
        labels     : List[str]  category labels  (same order as embeddings)
        """
        logger.info("SimilaritySearchAgent: building %s index for %d vectors …",
                    self.index_type, len(embeddings))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._index  = build_index(embeddings, self.index_type, self.nlist)
        self._paths  = list(paths)
        self._labels = list(labels)

        save_index(self._index, self.output_dir / self.INDEX_FILE)
        self._save_metadata()
        logger.info("SimilaritySearchAgent: index built and saved.")

    def load(self) -> None:
        """Load a previously built FAISS index from disk."""
        self._index = load_index(self.output_dir / self.INDEX_FILE)
        meta = self._load_metadata()
        self._paths  = meta["paths"]
        self._labels = meta["labels"]
        logger.info("SimilaritySearchAgent: index loaded (%d vectors).", self._index.ntotal)

    def query(
        self,
        query_embeddings: np.ndarray,
        top_k: Optional[int] = None,
    ) -> List[List[Dict]]:
        """
        Find the top-k most similar images for each query embedding.

        Parameters
        ----------
        query_embeddings : np.ndarray  shape (Q, D)
        top_k : int | None
            Overrides the default top_k if provided.

        Returns
        -------
        List[List[Dict]]
            Outer list: one entry per query.
            Inner list: top-k results, each a dict with keys:
                rank, path, label, similarity_score, index
        """
        if self._index is None:
            raise RuntimeError("Index not loaded. Call build() or load() first.")

        k = top_k or self.top_k
        distances, indices = query_index(self._index, query_embeddings, k)

        results = []
        for q_idx in range(len(query_embeddings)):
            hits = []
            for rank, (dist, idx) in enumerate(zip(distances[q_idx], indices[q_idx])):
                if idx < 0 or idx >= len(self._paths):
                    continue
                hits.append({
                    "rank":             rank + 1,
                    "index":            int(idx),
                    "path":             self._paths[idx],
                    "label":            self._labels[idx],
                    "similarity_score": float(dist),
                })
            results.append(hits)
        return results

    def query_by_index(
        self,
        image_index: int,
        top_k: Optional[int] = None,
        exclude_self: bool = True,
    ) -> List[Dict]:
        """
        Retrieve similar images for a dataset image identified by its index.

        Parameters
        ----------
        image_index : int
            Position of the query image in the index.
        top_k : int | None
        exclude_self : bool
            Remove the query image itself from results.

        Returns
        -------
        List[Dict]  top-k similar images
        """
        if self._index is None:
            raise RuntimeError("Index not loaded. Call build() or load() first.")

        k = (top_k or self.top_k) + (1 if exclude_self else 0)
        # Reconstruct the query vector from the index
        vec = np.zeros((1, self._index.d), dtype=np.float32)
        self._index.reconstruct(image_index, vec[0])

        distances, indices = query_index(self._index, vec, k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            if exclude_self and idx == image_index:
                continue
            results.append({
                "index":            int(idx),
                "path":             self._paths[idx],
                "label":            self._labels[idx],
                "similarity_score": float(dist),
            })
        return results[: top_k or self.top_k]

    def batch_query_report(
        self,
        sample_indices: List[int],
        top_k: Optional[int] = None,
        save_path: Optional[Path] = None,
    ) -> List[Dict]:
        """
        Run queries for a list of sample indices and optionally save results.

        Parameters
        ----------
        sample_indices : List[int]
        top_k : int | None
        save_path : Path | None
            If provided, save JSON report here.

        Returns
        -------
        List[Dict]  one entry per query image
        """
        report = []
        for idx in sample_indices:
            hits = self.query_by_index(idx, top_k=top_k)
            report.append({
                "query_index": idx,
                "query_path":  self._paths[idx],
                "query_label": self._labels[idx],
                "results":     hits,
            })

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w") as f:
                json.dump(report, f, indent=2)
            logger.info("Similarity search report saved → %s", save_path)

        return report

    # ── Private helpers ────────────────────────────────────────────────────────

    def _save_metadata(self) -> None:
        meta = {"paths": self._paths, "labels": self._labels}
        path = self.output_dir / self.METADATA_FILE
        with open(path, "w") as f:
            json.dump(meta, f)
        logger.info("FAISS metadata saved → %s", path)

    def _load_metadata(self) -> Dict:
        path = self.output_dir / self.METADATA_FILE
        if not path.exists():
            raise FileNotFoundError(f"FAISS metadata not found: {path}")
        with open(path) as f:
            return json.load(f)
