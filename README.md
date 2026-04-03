# Fashion Image Dataset Analysis Pipeline

A modular computer vision pipeline for analysing an e-commerce fashion image dataset using CLIP embeddings, clustering, anomaly detection, and retrieval evaluation.

---

## Project Overview

This project explores the visual structure of a multi-class fashion dataset using self-supervised embeddings from OpenAI CLIP. Rather than training a classifier, the pipeline analyses the dataset itself — measuring class separability, detecting unusual images, evaluating retrieval quality, and summarising findings in a Markdown report.

The pipeline is split into independent agents, each responsible for one analysis step. Agents share a common interface (`run()` method) and communicate through saved artefacts (`.npz`, `.json`, `.index` files).

---

## Dataset

```
data/dataset_clean/
├── casual_shirts/      (~1000 images)
├── formal_shirts/      (~1000 images)
├── formal_pants/       (~1000 images)
├── jeans/              (~1000 images)
├── men_cargos/         (~1000 images)
├── printed_hoodies/    (~1000 images)
├── printed_tshirts/    (~1000 images)
└── solid_tshirts/      (~1000 images)
```

Each subfolder is treated as a class label. Images are RGB JPEGs.

---

## Pipeline Steps

| Step | Agent | Description |
|---|---|---|
| 1 | `EmbeddingAgent` | Extract CLIP (ViT-B/32) embeddings for all images |
| 2 | `SimilaritySearchAgent` | Build a FAISS index for nearest-neighbour lookup |
| 3 | `ClusteringAgent` | Run KMeans and agglomerative clustering on embeddings |
| 4 | `OutlierDetectionAgent` | Flag unusual images using LOF, Isolation Forest, and distance thresholds |
| 5 | `DatasetStatisticsAgent` | Compute class balance, PCA variance, and category similarity matrix |
| 6 | `RetrievalEvaluationAgent` | Evaluate Top-K retrieval accuracy using cosine similarity |
| 7 | `ReportAgent` | Generate `dataset_report.md` summarising all results |

---

## Evaluation Metrics

Retrieval accuracy is measured by querying each sampled image against the full embedding space and checking whether the top-k retrieved images share the same class label.

| Metric | Description |
|---|---|
| Top-1 Accuracy | Nearest neighbour is the same class |
| Top-5 Accuracy | At least one of top-5 is the same class |
| Top-10 Accuracy | At least one of top-10 is the same class |

Evaluation uses stratified sampling (100 queries per category by default) and `sklearn.metrics.pairwise.cosine_similarity` — no FAISS dependency for evaluation.

---

## Example Outputs

After running the full pipeline, `outputs/` contains:

```
outputs/
├── embeddings/
│   ├── embeddings.npz          # CLIP embeddings (N × 512)
│   └── image_index.json        # path + label for each embedding
├── faiss/
│   └── faiss.index             # FAISS FlatIP index
├── clusters/
│   └── cluster_summary.json    # per-cluster stats, silhouette score
├── anomalies/
│   └── anomaly_report.json     # flagged images, possible mislabels
├── statistics/
│   └── dataset_statistics.json # class balance, similarity matrix
├── retrieval/
│   └── retrieval_metrics.json  # Top-1/5/10 accuracy per category
├── reports/
│   └── dataset_report.md       # full Markdown report
└── plots/
    ├── class_distribution.png
    ├── embeddings_pca_by_category.png
    ├── category_similarity_matrix.png
    ├── cluster_composition.png
    ├── anomaly_distance_scores.png
    └── retrieval_accuracy_barplot.png
```

---

## How to Run

### 1. Install dependencies

```bash
cd agentic-fashion-vision-intelligence
pip install -r requirements.txt
```

### 2. Link the dataset

```bash
ln -s /path/to/dataset_clean data/dataset_clean
```

### 3. Run the full pipeline

```bash
python main.py run
```

### 4. Other commands

```bash
# Extract embeddings only
python main.py embed

# Run analysis on existing embeddings (skip re-embedding)
python main.py analyse

# Find similar images for a query image
python main.py search --image path/to/image.jpg --top-k 10

# Print current config
python main.py config
```

### Options

```
python main.py run --force            # re-embed all images (ignore cache)
python main.py run --no-hierarchical  # skip agglomerative clustering
```

---

## Tech Stack

- [OpenAI CLIP](https://github.com/openai/CLIP) — visual embeddings
- [FAISS](https://github.com/facebookresearch/faiss) — similarity index
- [scikit-learn](https://scikit-learn.org/) — clustering, anomaly detection, cosine similarity
- [SciPy](https://scipy.org/) — hierarchical clustering
- [PyTorch](https://pytorch.org/) — CLIP inference backend
- [Matplotlib / Seaborn](https://seaborn.pydata.org/) — visualisations

---

## Configuration

Edit `config/settings.py` to change model, batch size, cluster count, etc.

```python
CLIP_MODEL_NAME       = "ViT-B/32"   # or "ViT-B/16", "ViT-L/14"
CLIP_BATCH_SIZE       = 64
KMEANS_N_CLUSTERS     = 16
FAISS_INDEX_TYPE      = "FlatIP"
TOP_K_SIMILAR         = 10
ANOMALY_CONTAMINATION = 0.02
```
