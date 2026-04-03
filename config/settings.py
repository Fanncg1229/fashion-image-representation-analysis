"""
config/settings.py
------------------
Central configuration for the Agentic Fashion Vision Intelligence System.
All paths, hyperparameters, and model settings live here.
"""

import os
from pathlib import Path

# ── Root paths ────────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = ROOT_DIR / "data" / "dataset_clean"
OUTPUT_DIR = ROOT_DIR / "outputs"

# ── Sub-output directories ────────────────────────────────────────────────────
EMBEDDINGS_DIR  = OUTPUT_DIR / "embeddings"
CLUSTERS_DIR    = OUTPUT_DIR / "clusters"
FAISS_DIR       = OUTPUT_DIR / "faiss"
ANOMALIES_DIR   = OUTPUT_DIR / "anomalies"
STATS_DIR       = OUTPUT_DIR / "statistics"
REPORTS_DIR     = OUTPUT_DIR / "reports"
PLOTS_DIR       = OUTPUT_DIR / "plots"

# ── CLIP model ────────────────────────────────────────────────────────────────
CLIP_MODEL_NAME = "ViT-B/32"   # options: "ViT-B/32", "ViT-B/16", "ViT-L/14"
CLIP_BATCH_SIZE = 64
EMBEDDING_DIM   = 512          # ViT-B/32 output dimension

# ── Clustering ────────────────────────────────────────────────────────────────
KMEANS_N_CLUSTERS      = 16    # global KMeans clusters
KMEANS_RANDOM_STATE    = 42
HIERARCHICAL_LINKAGE   = "ward"
HIERARCHICAL_N_CLUSTERS = 16

# ── FAISS ─────────────────────────────────────────────────────────────────────
FAISS_INDEX_TYPE = "FlatIP"    # "FlatIP" (cosine after L2-norm) or "IVFFlat"
FAISS_NLIST      = 100         # IVFFlat: number of Voronoi cells
TOP_K_SIMILAR    = 10

# ── Anomaly detection ─────────────────────────────────────────────────────────
ANOMALY_CONTAMINATION = 0.02   # fraction of dataset expected to be anomalous
ANOMALY_N_NEIGHBORS   = 20     # for LOF / distance-based methods
ANOMALY_THRESHOLD_STD = 2.5    # z-score threshold for distance-based detection

# ── Dataset categories ────────────────────────────────────────────────────────
CATEGORIES = [
    "casual_shirts",
    "formal_shirts",
    "formal_pants",
    "jeans",
    "men_cargos",
    "printed_hoodies",
    "printed_tshirts",
    "solid_tshirts",
]

# ── Misc ──────────────────────────────────────────────────────────────────────
RANDOM_SEED  = 42
NUM_WORKERS  = 4
LOG_LEVEL    = "INFO"

# ── Ensure output directories exist ──────────────────────────────────────────
for _d in [
    OUTPUT_DIR, EMBEDDINGS_DIR, CLUSTERS_DIR, FAISS_DIR,
    ANOMALIES_DIR, STATS_DIR, REPORTS_DIR, PLOTS_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)
