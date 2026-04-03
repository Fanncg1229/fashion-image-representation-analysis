# 🧠 Agentic Fashion Vision Intelligence — Dataset Report

> **Generated:** 2026-04-02 21:46:06  
> **System:** Multi-Agent CLIP Embedding Pipeline

---

## 📊 Dataset Overview

| Property | Value |
|---|---|
| Total Images | **8,625** |
| Categories | **8** |
| Embedding Model | `ViT-B/32` |
| Embedding Dimension | `512` |
| FAISS Index Type | `FlatIP` |
| KMeans Clusters | `16` |

## ⚖️ Class Balance

| Category | Count | Share |
|---|---|---|
| `casual_shirts` | 1,182 | 13.7% |
| `men_cargos` | 1,137 | 13.2% |
| `jeans` | 1,135 | 13.2% |
| `printed_tshirts` | 1,097 | 12.7% |
| `printed_hoodies` | 1,056 | 12.2% |
| `solid_tshirts` | 1,040 | 12.1% |
| `formal_shirts` | 992 | 11.5% |
| `formal_pants` | 986 | 11.4% |

> ✅ Dataset is **well-balanced**.

![Class Distribution](../plots/class_distribution.png)

## 🔢 Embedding Distribution Statistics

### Global Statistics

| Metric | Value |
|---|---|
| Mean L2 Norm | `1.0000` |
| Std L2 Norm | `0.0002` |
| PCA Top-10 Variance | `44.90%` |
| PCA Top-20 Variance | `57.20%` |
| PCA Top-50 Variance | `72.94%` |

### Per-Category Embedding Norms

| Category | Count | Mean Norm | Std Norm |
|---|---|---|---|
| `casual_shirts` | 1,182 | `1.0000` | `0.0002` |
| `formal_pants` | 986 | `1.0000` | `0.0002` |
| `formal_shirts` | 992 | `1.0000` | `0.0002` |
| `jeans` | 1,135 | `1.0000` | `0.0002` |
| `men_cargos` | 1,137 | `1.0000` | `0.0002` |
| `printed_hoodies` | 1,056 | `1.0000` | `0.0002` |
| `printed_tshirts` | 1,097 | `1.0000` | `0.0002` |
| `solid_tshirts` | 1,040 | `1.0000` | `0.0002` |

![PCA Scatter](../plots/embeddings_pca_by_category.png)

## 🔵 Cluster Insights

| Metric | Value |
|---|---|
| Number of Clusters | `16` |
| Silhouette Score | `0.0370` |

> ❌ Weak cluster structure — embeddings may overlap significantly.

### Top Clusters by Size

| Cluster | Size | Dominant Category | Purity |
|---|---|---|---|
| C6 | 759 | `men_cargos` | `84.19%` |
| C1 | 755 | `jeans` | `91.39%` |
| C2 | 738 | `formal_shirts` | `69.92%` |
| C3 | 678 | `solid_tshirts` | `64.01%` |
| C15 | 666 | `printed_hoodies` | `96.85%` |
| C10 | 664 | `formal_pants` | `61.30%` |
| C14 | 596 | `formal_pants` | `85.40%` |
| C11 | 589 | `printed_tshirts` | `82.00%` |
| C13 | 545 | `men_cargos` | `44.59%` |
| C7 | 541 | `casual_shirts` | `79.30%` |

![Cluster Composition](../plots/cluster_composition.png)

![Clusters PCA](../plots/clusters_pca.png)

## 🔗 Category Similarity Analysis

Cosine similarity between category embedding centroids:

![Similarity Matrix](../plots/category_similarity_matrix.png)

> 🔍 Most visually similar pair: **`jeans`** ↔ **`men_cargos`** (similarity = `0.978`)

### Intra vs Inter-Class Similarity

| Category | Intra-Class Sim | Inter-Class Sim | Separability |
|---|---|---|---|
| `casual_shirts` | `0.7534` | `0.9142` | `-0.1609` |
| `formal_pants` | `0.8959` | `0.9010` | `-0.0051` |
| `formal_shirts` | `0.8107` | `0.9069` | `-0.0962` |
| `jeans` | `0.8581` | `0.9191` | `-0.0610` |
| `men_cargos` | `0.8532` | `0.9102` | `-0.0571` |
| `printed_hoodies` | `0.7102` | `0.8827` | `-0.1725` |
| `printed_tshirts` | `0.6779` | `0.9238` | `-0.2459` |
| `solid_tshirts` | `0.7405` | `0.9323` | `-0.1918` |

## 🚨 Anomaly Detection Summary

| Metric | Value |
|---|---|
| Total Images Analysed | `8,625` |
| Flagged as Anomalous | `8625` (`100.0%`) |

### Per-Category Anomaly Rates

| Category | Total | Flagged | Rate |
|---|---|---|---|
| `casual_shirts` | 1,182 | 1182 | `100.0%` |
| `formal_pants` | 986 | 986 | `100.0%` |
| `formal_shirts` | 992 | 992 | `100.0%` |
| `jeans` | 1,135 | 1135 | `100.0%` |
| `men_cargos` | 1,137 | 1137 | `100.0%` |
| `printed_hoodies` | 1,056 | 1056 | `100.0%` |
| `printed_tshirts` | 1,097 | 1097 | `100.0%` |
| `solid_tshirts` | 1,040 | 1040 | `100.0%` |

![Anomaly Scores](../plots/anomaly_distance_scores.png)

### ⚠️ Possible Mislabels (50 detected)

| Image | Assigned Label | Neighbour Majority Label |
|---|---|---|
| `img_0017.jpg` | `casual_shirts` | `formal_shirts` |
| `img_0027.jpg` | `casual_shirts` | `formal_shirts` |
| `img_0041.jpg` | `casual_shirts` | `formal_shirts` |
| `img_0046.jpg` | `casual_shirts` | `formal_shirts` |
| `img_0059.jpg` | `casual_shirts` | `solid_tshirts` |
| `img_0064.jpg` | `casual_shirts` | `formal_shirts` |
| `img_0071.jpg` | `casual_shirts` | `solid_tshirts` |
| `img_0081.jpg` | `casual_shirts` | `formal_pants` |
| `img_0090.jpg` | `casual_shirts` | `formal_shirts` |
| `img_0096.jpg` | `casual_shirts` | `formal_shirts` |
| `img_0097.jpg` | `casual_shirts` | `formal_shirts` |
| `img_0112.jpg` | `casual_shirts` | `formal_shirts` |
| `img_0113.jpg` | `casual_shirts` | `formal_shirts` |
| `img_0115.jpg` | `casual_shirts` | `solid_tshirts` |
| `img_0122.jpg` | `casual_shirts` | `formal_shirts` |

## 🔎 Retrieval Evaluation

Measures how accurately the FAISS index retrieves images of the same category as the query image.

| Metric | Value |
|---|---|
| Queries Evaluated | `800` |
| Sampling Strategy | `Stratified (per category)` |
| Global Top-1 Accuracy | `83.87%` |
| Global Top-5 Accuracy | `96.37%` |
| Global Top-10 Accuracy | `98.38%` |

> ⚠️ **Good** retrieval quality — most queries return correct results.

### Per-Category Retrieval Accuracy

| Category | Queries | Top-1 | Top-5 | Top-10 |
|---|---|---|---|---|
| `printed_hoodies` | 100 | `98.00%` | `99.00%` | `100.00%` |
| `formal_pants` | 100 | `92.00%` | `100.00%` | `100.00%` |
| `jeans` | 100 | `88.00%` | `98.00%` | `100.00%` |
| `solid_tshirts` | 100 | `85.00%` | `95.00%` | `98.00%` |
| `casual_shirts` | 100 | `84.00%` | `99.00%` | `100.00%` |
| `formal_shirts` | 100 | `84.00%` | `97.00%` | `98.00%` |
| `men_cargos` | 100 | `80.00%` | `93.00%` | `96.00%` |
| `printed_tshirts` | 100 | `60.00%` | `90.00%` | `95.00%` |

![Retrieval Accuracy](../plots/retrieval_accuracy_barplot.png)

## 💡 Recommendations

1. **Weak Cluster Separation:** Consider using a finer-grained CLIP model (e.g. ViT-L/14) or domain-specific fine-tuning to improve embedding quality.
2. **High Anomaly Rate (100.0%):** Manually review flagged images. Consider removing or re-labelling images identified as possible mislabels.
3. **High Category Similarity:** `jeans` and `men_cargos` are visually very similar (cosine sim = 0.978). Consider merging these categories or adding more discriminative samples.

## 🖼️ Plots Gallery

### Class Distribution
![Class Distribution](../plots/class_distribution.png)

### PCA Embedding Scatter (by Category)
![PCA Embedding Scatter (by Category)](../plots/embeddings_pca_by_category.png)

### Category Cosine Similarity Matrix
![Category Cosine Similarity Matrix](../plots/category_similarity_matrix.png)

### KMeans Cluster Scatter (PCA)
![KMeans Cluster Scatter (PCA)](../plots/clusters_pca.png)

### Cluster Composition by Category
![Cluster Composition by Category](../plots/cluster_composition.png)

### Anomaly Score Distribution
![Anomaly Score Distribution](../plots/anomaly_distance_scores.png)

### Hierarchical Clustering Dendrogram
![Hierarchical Clustering Dendrogram](../plots/dendrogram_clusters.png)

### Retrieval Accuracy by Category
![Retrieval Accuracy by Category](../plots/retrieval_accuracy_barplot.png)


---

_Report generated by the **Agentic Fashion Vision Intelligence System**._  
_Powered by OpenAI CLIP · FAISS · scikit-learn · PyTorch_