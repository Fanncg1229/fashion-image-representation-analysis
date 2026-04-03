# Project Structure

Brief description of each folder and output artefact.

---

## Folder Layout

```
agentic-fashion-vision-intelligence/
├── agents/          # One file per analysis step
├── tools/           # Shared utilities (image loading, FAISS, plotting)
├── pipelines/       # Orchestration scripts that chain agents together
├── config/          # Central settings file
├── data/            # Dataset root (symlink or copy)
└── outputs/         # All generated files (embeddings, plots, reports)
```

---

## agents/

Each agent is a self-contained class with a `run()` method. Agents read from
`outputs/` and write back to `outputs/`. They do not call each other directly.

| File | Role |
|---|---|
| `embedding_agent.py` | Extract CLIP embeddings from images; supports incremental updates |
| `clustering_agent.py` | Run KMeans and agglomerative clustering on the embedding space |
| `similarity_search_agent.py` | Build and query a FAISS nearest-neighbour index |
| `outlier_detection_agent.py` | Detect unusual or possibly mislabelled images |
| `dataset_statistics_agent.py` | Compute class balance, PCA variance, and category similarity |
| `retrieval_evaluation_agent.py` | Measure Top-K retrieval accuracy using cosine similarity |
| `report_agent.py` | Assemble all results into a Markdown report |

---

## tools/

Utility modules shared across agents. Not meant to be run directly.

| File | Role |
|---|---|
| `image_loader.py` | Walk the dataset directory and yield batches of PIL images |
| `faiss_index.py` | Build, save, load, and query a FAISS index |
| `visualization.py` | Plotting helpers (scatter, heatmap, bar chart, dendrogram) |

---

## pipelines/

Thin orchestration scripts that call agents in the right order.

| File | Role |
|---|---|
| `embedding_pipeline.py` | Run `EmbeddingAgent` then `SimilaritySearchAgent` |
| `analysis_pipeline.py` | Run clustering → anomaly detection → statistics → retrieval → report |

---

## config/

| File | Role |
|---|---|
| `settings.py` | All paths, model names, and hyperparameters in one place |

---

## outputs/

Generated automatically when the pipeline runs. Safe to delete and regenerate.

### Artefacts

| File | Description |
|---|---|
| `embeddings/embeddings.npz` | NumPy archive with arrays `embeddings` (N×512), `paths`, `labels` |
| `embeddings/image_index.json` | Human-readable list of `{path, label}` for each embedding |
| `faiss/faiss.index` | Binary FAISS index (FlatIP by default) for nearest-neighbour search |
| `faiss/faiss_metadata.json` | Paths and labels aligned with the FAISS index |
| `clusters/cluster_assignments.npz` | KMeans and hierarchical cluster labels per image |
| `clusters/cluster_summary.json` | Per-cluster size, dominant category, purity, silhouette score |
| `anomalies/anomaly_scores.npz` | Distance, LOF, and Isolation Forest scores per image |
| `anomalies/anomaly_report.json` | Flagged images and possible mislabels |
| `statistics/dataset_statistics.json` | Class counts, embedding norms, PCA variance, similarity matrix |
| `retrieval/retrieval_metrics.json` | Top-1/5/10 accuracy globally and per category |
| `reports/dataset_report.md` | Full Markdown report linking all results and plots |
| `plots/*.png` | Visualisations: PCA scatter, similarity heatmap, cluster bars, etc. |
