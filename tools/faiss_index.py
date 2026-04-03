"""
tools/faiss_index.py
--------------------
FAISS index builder and query utilities.
Supports FlatIP (cosine similarity via L2-normalised vectors) and IVFFlat.
"""

import logging
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np

logger = logging.getLogger(__name__)


def build_index(
    embeddings: np.ndarray,
    index_type: str = "FlatIP",
    nlist: int = 100,
) -> faiss.Index:
    """
    Build a FAISS index from a matrix of embeddings.

    Parameters
    ----------
    embeddings : np.ndarray
        Shape (N, D), float32.  Vectors are L2-normalised internally for
        cosine-similarity search.
    index_type : str
        "FlatIP"  – exact inner-product search (cosine after normalisation).
        "IVFFlat" – approximate search with Voronoi partitioning.
    nlist : int
        Number of Voronoi cells for IVFFlat.

    Returns
    -------
    faiss.Index
        Trained and populated index.
    """
    embeddings = embeddings.astype(np.float32)
    # L2-normalise so inner-product == cosine similarity
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]

    if index_type == "FlatIP":
        index = faiss.IndexFlatIP(dim)
    elif index_type == "IVFFlat":
        quantiser = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantiser, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)
    else:
        raise ValueError(f"Unknown index_type: {index_type!r}")

    index.add(embeddings)
    logger.info("Built %s FAISS index with %d vectors (dim=%d)", index_type, index.ntotal, dim)
    return index


def save_index(index: faiss.Index, path: Path) -> None:
    """Persist a FAISS index to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))
    logger.info("FAISS index saved → %s", path)


def load_index(path: Path) -> faiss.Index:
    """Load a FAISS index from disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"FAISS index not found: {path}")
    index = faiss.read_index(str(path))
    logger.info("FAISS index loaded ← %s  (%d vectors)", path, index.ntotal)
    return index


def query_index(
    index: faiss.Index,
    query_vectors: np.ndarray,
    top_k: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Retrieve the top-k nearest neighbours for each query vector.

    Parameters
    ----------
    index : faiss.Index
        Populated FAISS index.
    query_vectors : np.ndarray
        Shape (Q, D), float32.
    top_k : int
        Number of neighbours to return.

    Returns
    -------
    distances : np.ndarray  shape (Q, top_k)
    indices   : np.ndarray  shape (Q, top_k)
    """
    query_vectors = query_vectors.astype(np.float32).copy()
    faiss.normalize_L2(query_vectors)
    distances, indices = index.search(query_vectors, top_k)
    return distances, indices
