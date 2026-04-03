"""
Generate a Markdown dataset report summarizing results from all agents,
including clustering statistics, anomaly detection findings,
dataset balance, and retrieval performance metrics.
"""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from config import settings

logger = logging.getLogger(__name__)


class ReportAgent:
    """
    Generates a Markdown dataset intelligence report.

    Parameters
    ----------
    reports_dir : Path
        Where to write the final report.
    plots_dir : Path
        Where plots are stored (for relative links in the report).
    """

    REPORT_FILE = "dataset_report.md"

    def __init__(
        self,
        reports_dir: Path = settings.REPORTS_DIR,
        plots_dir:   Path = settings.PLOTS_DIR,
    ) -> None:
        self.reports_dir = Path(reports_dir)
        self.plots_dir   = Path(plots_dir)

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(
        self,
        stats:             Dict,
        cluster_summary:   Dict,
        anomaly_report:    Dict,
        retrieval_metrics: Optional[Dict] = None,
        embedding_meta:    Optional[Dict] = None,
    ) -> Path:
        """
        Generate and save the Markdown report.

        Parameters
        ----------
        stats : Dict
            Output of DatasetStatisticsAgent.run()
        cluster_summary : Dict
            Output of ClusteringAgent.run()["summary"]
        anomaly_report : Dict
            Output of OutlierDetectionAgent.run()["report"]
        retrieval_metrics : Dict | None
            Output of RetrievalEvaluationAgent.run()
        embedding_meta : Dict | None
            Optional metadata from EmbeddingAgent (model name, etc.)

        Returns
        -------
        Path  path to the generated report file
        """
        logger.info("ReportAgent: generating dataset report …")
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        sections = [
            self._header(),
            self._overview(stats, embedding_meta),
            self._class_balance_section(stats),
            self._embedding_stats_section(stats),
            self._cluster_section(cluster_summary),
            self._similarity_section(stats),
            self._anomaly_section(anomaly_report),
            self._retrieval_section(retrieval_metrics),
            self._recommendations(stats, cluster_summary, anomaly_report),
            self._plots_gallery(),
            self._footer(),
        ]

        report_text = "\n\n".join(sections)
        report_path = self.reports_dir / self.REPORT_FILE
        report_path.write_text(report_text, encoding="utf-8")
        logger.info("Report saved → %s", report_path)
        return report_path

    # ── Section builders ───────────────────────────────────────────────────────

    def _header(self) -> str:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return (
            "# 🧠 Agentic Fashion Vision Intelligence — Dataset Report\n\n"
            f"> **Generated:** {ts}  \n"
            "> **System:** Multi-Agent CLIP Embedding Pipeline\n\n"
            "---"
        )

    def _overview(self, stats: Dict, embedding_meta: Optional[Dict]) -> str:
        total   = stats.get("total_images", "N/A")
        n_cats  = stats.get("n_categories", "N/A")
        model   = (embedding_meta or {}).get("model", settings.CLIP_MODEL_NAME)
        lines = [
            "## 📊 Dataset Overview",
            "",
            f"| Property | Value |",
            f"|---|---|",
            f"| Total Images | **{total:,}** |" if isinstance(total, int) else f"| Total Images | {total} |",
            f"| Categories | **{n_cats}** |",
            f"| Embedding Model | `{model}` |",
            f"| Embedding Dimension | `{settings.EMBEDDING_DIM}` |",
            f"| FAISS Index Type | `{settings.FAISS_INDEX_TYPE}` |",
            f"| KMeans Clusters | `{settings.KMEANS_N_CLUSTERS}` |",
        ]
        return "\n".join(lines)

    def _class_balance_section(self, stats: Dict) -> str:
        balance = stats.get("class_balance", {})
        if not balance:
            return "## ⚖️ Class Balance\n\n_No data available._"

        total = sum(balance.values())
        lines = [
            "## ⚖️ Class Balance",
            "",
            "| Category | Count | Share |",
            "|---|---|---|",
        ]
        for cat, count in sorted(balance.items(), key=lambda x: -x[1]):
            share = count / total * 100 if total else 0
            lines.append(f"| `{cat}` | {count:,} | {share:.1f}% |")

        # Balance assessment
        counts = list(balance.values())
        if counts:
            ratio = max(counts) / max(min(counts), 1)
            if ratio < 1.2:
                assessment = "✅ Dataset is **well-balanced**."
            elif ratio < 2.0:
                assessment = "⚠️ Dataset has **mild class imbalance**."
            else:
                assessment = "❌ Dataset has **significant class imbalance** — consider resampling."
            lines += ["", f"> {assessment}"]

        lines += ["", "![Class Distribution](../plots/class_distribution.png)"]
        return "\n".join(lines)

    def _embedding_stats_section(self, stats: Dict) -> str:
        emb = stats.get("embedding_stats", {})
        g   = emb.get("global", {})
        lines = [
            "## 🔢 Embedding Distribution Statistics",
            "",
            "### Global Statistics",
            "",
            f"| Metric | Value |",
            f"|---|---|",
            f"| Mean L2 Norm | `{g.get('mean_norm', 'N/A'):.4f}` |",
            f"| Std L2 Norm | `{g.get('std_norm', 'N/A'):.4f}` |",
            f"| PCA Top-10 Variance | `{g.get('pca_top10_variance', 'N/A'):.2%}` |",
            f"| PCA Top-20 Variance | `{g.get('pca_top20_variance', 'N/A'):.2%}` |",
            f"| PCA Top-50 Variance | `{g.get('pca_top50_variance', 'N/A'):.2%}` |",
            "",
            "### Per-Category Embedding Norms",
            "",
            "| Category | Count | Mean Norm | Std Norm |",
            "|---|---|---|---|",
        ]
        per_cat = emb.get("per_category", {})
        for cat, cstats in sorted(per_cat.items()):
            lines.append(
                f"| `{cat}` | {cstats.get('count', 0):,} | "
                f"`{cstats.get('mean_norm', 0):.4f}` | "
                f"`{cstats.get('std_norm', 0):.4f}` |"
            )
        lines += ["", "![PCA Scatter](../plots/embeddings_pca_by_category.png)"]
        return "\n".join(lines)

    def _cluster_section(self, cluster_summary: Dict) -> str:
        n_clusters = cluster_summary.get("n_clusters", "N/A")
        sil        = cluster_summary.get("silhouette_score", "N/A")
        clusters   = cluster_summary.get("clusters", {})

        sil_str = f"`{sil:.4f}`" if isinstance(sil, float) else str(sil)
        if isinstance(sil, float):
            if sil > 0.5:
                sil_note = "✅ Strong cluster structure."
            elif sil > 0.25:
                sil_note = "⚠️ Moderate cluster structure."
            else:
                sil_note = "❌ Weak cluster structure — embeddings may overlap significantly."
        else:
            sil_note = ""

        lines = [
            "## 🔵 Cluster Insights",
            "",
            f"| Metric | Value |",
            f"|---|---|",
            f"| Number of Clusters | `{n_clusters}` |",
            f"| Silhouette Score | {sil_str} |",
            "",
            f"> {sil_note}" if sil_note else "",
            "",
            "### Top Clusters by Size",
            "",
            "| Cluster | Size | Dominant Category | Purity |",
            "|---|---|---|---|",
        ]

        sorted_clusters = sorted(
            clusters.items(), key=lambda x: x[1].get("size", 0), reverse=True
        )
        for cid, info in sorted_clusters[:10]:
            lines.append(
                f"| C{cid} | {info.get('size', 0):,} | "
                f"`{info.get('dominant_category', '?')}` | "
                f"`{info.get('purity', 0):.2%}` |"
            )

        lines += [
            "",
            "![Cluster Composition](../plots/cluster_composition.png)",
            "",
            "![Clusters PCA](../plots/clusters_pca.png)",
        ]
        return "\n".join(lines)

    def _similarity_section(self, stats: Dict) -> str:
        sim_data   = stats.get("similarity_matrix", {})
        categories = sim_data.get("categories", [])
        matrix     = sim_data.get("matrix", [])
        intra_inter = stats.get("intra_inter_distances", {})

        lines = [
            "## 🔗 Category Similarity Analysis",
            "",
            "Cosine similarity between category embedding centroids:",
            "",
            "![Similarity Matrix](../plots/category_similarity_matrix.png)",
            "",
        ]

        if categories and matrix:
            import numpy as np
            mat = np.array(matrix)
            # Find most similar pair (off-diagonal)
            np.fill_diagonal(mat, 0)
            idx = np.unravel_index(mat.argmax(), mat.shape)
            most_similar = (categories[idx[0]], categories[idx[1]], float(mat[idx]))
            lines += [
                f"> 🔍 Most visually similar pair: **`{most_similar[0]}`** ↔ "
                f"**`{most_similar[1]}`** (similarity = `{most_similar[2]:.3f}`)",
                "",
            ]

        if intra_inter:
            lines += [
                "### Intra vs Inter-Class Similarity",
                "",
                "| Category | Intra-Class Sim | Inter-Class Sim | Separability |",
                "|---|---|---|---|",
            ]
            for cat, d in sorted(intra_inter.items()):
                lines.append(
                    f"| `{cat}` | `{d.get('intra_class_mean_similarity', 0):.4f}` | "
                    f"`{d.get('inter_class_mean_similarity', 0):.4f}` | "
                    f"`{d.get('separability_score', 0):.4f}` |"
                )

        return "\n".join(lines)

    def _anomaly_section(self, anomaly_report: Dict) -> str:
        total    = anomaly_report.get("total_images", "N/A")
        flagged  = anomaly_report.get("total_flagged", "N/A")
        rate     = anomaly_report.get("flagged_rate", 0)
        per_cat  = anomaly_report.get("per_category", {})
        mislabels = anomaly_report.get("possible_mislabels", [])

        lines = [
            "## 🚨 Anomaly Detection Summary",
            "",
            f"| Metric | Value |",
            f"|---|---|",
            f"| Total Images Analysed | `{total:,}` |" if isinstance(total, int) else f"| Total Images | {total} |",
            f"| Flagged as Anomalous | `{flagged}` (`{rate:.1%}`) |",
            "",
            "### Per-Category Anomaly Rates",
            "",
            "| Category | Total | Flagged | Rate |",
            "|---|---|---|---|",
        ]
        for cat, d in sorted(per_cat.items(), key=lambda x: -x[1].get("flagged_rate", 0)):
            lines.append(
                f"| `{cat}` | {d.get('total', 0):,} | {d.get('flagged', 0)} | "
                f"`{d.get('flagged_rate', 0):.1%}` |"
            )

        lines += ["", "![Anomaly Scores](../plots/anomaly_distance_scores.png)", ""]

        if mislabels:
            lines += [
                f"### ⚠️ Possible Mislabels ({len(mislabels)} detected)",
                "",
                "| Image | Assigned Label | Neighbour Majority Label |",
                "|---|---|---|",
            ]
            for m in mislabels[:15]:
                fname = Path(m.get("path", "?")).name
                lines.append(
                    f"| `{fname}` | `{m.get('assigned_label', '?')}` | "
                    f"`{m.get('neighbour_majority_label', '?')}` |"
                )
        else:
            lines.append("> ✅ No likely mislabels detected.")

        return "\n".join(lines)

    def _retrieval_section(self, retrieval_metrics: Optional[Dict]) -> str:
        """Retrieval evaluation section — inserted after anomaly detection."""
        if not retrieval_metrics:
            return (
                "## 🔎 Retrieval Evaluation\n\n"
                "_Retrieval evaluation was not run or results are unavailable._"
            )

        global_m  = retrieval_metrics.get("global_metrics", {})
        per_cat   = retrieval_metrics.get("per_category_metrics", {})
        n_queries = retrieval_metrics.get("n_queries", "N/A")
        k_values  = retrieval_metrics.get("top_k_values", [1, 5, 10])
        stratified = retrieval_metrics.get("stratified_sampling", True)

        # ── Global summary table ───────────────────────────────────────────────
        lines = [
            "## 🔎 Retrieval Evaluation",
            "",
            "Measures how accurately the FAISS index retrieves images of the "
            "same category as the query image.",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Queries Evaluated | `{n_queries}` |",
            f"| Sampling Strategy | `{'Stratified (per category)' if stratified else 'Random'}` |",
        ]
        for k in k_values:
            acc = global_m.get(f"top_{k}_accuracy", None)
            if acc is not None:
                lines.append(f"| Global Top-{k} Accuracy | `{acc:.2%}` |")

        # ── Interpretation ─────────────────────────────────────────────────────
        top1 = global_m.get("top_1_accuracy", 0)
        top5 = global_m.get("top_5_accuracy", 0)
        if top1 >= 0.90:
            note = "✅ **Excellent** retrieval quality — CLIP embeddings are highly discriminative."
        elif top1 >= 0.75:
            note = "⚠️ **Good** retrieval quality — most queries return correct results."
        elif top1 >= 0.50:
            note = "⚠️ **Moderate** retrieval quality — consider fine-tuning or a stronger CLIP variant."
        else:
            note = "❌ **Poor** retrieval quality — embeddings may not be discriminative enough for this dataset."
        lines += ["", f"> {note}", ""]

        # ── Per-category table ─────────────────────────────────────────────────
        if per_cat:
            header_cols = ["Category", "Queries"] + [f"Top-{k}" for k in k_values]
            lines += [
                "### Per-Category Retrieval Accuracy",
                "",
                "| " + " | ".join(header_cols) + " |",
                "|" + "|".join(["---"] * len(header_cols)) + "|",
            ]
            for cat, cm in sorted(per_cat.items(),
                                   key=lambda x: -x[1].get("top_1_accuracy", 0)):
                row = [f"`{cat}`", str(cm.get("n_queries", 0))]
                for k in k_values:
                    acc = cm.get(f"top_{k}_accuracy", 0)
                    row.append(f"`{acc:.2%}`")
                lines.append("| " + " | ".join(row) + " |")

        lines += ["", "![Retrieval Accuracy](../plots/retrieval_accuracy_barplot.png)"]
        return "\n".join(lines)

    def _recommendations(
        self,
        stats:           Dict,
        cluster_summary: Dict,
        anomaly_report:  Dict,
    ) -> str:
        recs = []

        # Class balance
        balance = stats.get("class_balance", {})
        if balance:
            counts = list(balance.values())
            ratio  = max(counts) / max(min(counts), 1)
            if ratio >= 2.0:
                recs.append(
                    "**Class Imbalance:** Apply oversampling (e.g. SMOTE on embeddings) "
                    "or collect more images for under-represented categories."
                )

        # Silhouette
        sil = cluster_summary.get("silhouette_score", 1.0)
        if isinstance(sil, float) and sil < 0.25:
            recs.append(
                "**Weak Cluster Separation:** Consider using a finer-grained CLIP model "
                "(e.g. ViT-L/14) or domain-specific fine-tuning to improve embedding quality."
            )

        # Anomalies
        rate = anomaly_report.get("flagged_rate", 0)
        if rate > 0.05:
            recs.append(
                f"**High Anomaly Rate ({rate:.1%}):** Manually review flagged images. "
                "Consider removing or re-labelling images identified as possible mislabels."
            )

        # Similarity
        sim_data = stats.get("similarity_matrix", {})
        cats     = sim_data.get("categories", [])
        matrix   = sim_data.get("matrix", [])
        if cats and matrix:
            import numpy as np
            mat = np.array(matrix)
            np.fill_diagonal(mat, 0)
            if mat.max() > 0.95:
                idx = np.unravel_index(mat.argmax(), mat.shape)
                recs.append(
                    f"**High Category Similarity:** `{cats[idx[0]]}` and `{cats[idx[1]]}` "
                    f"are visually very similar (cosine sim = {mat[idx]:.3f}). "
                    "Consider merging these categories or adding more discriminative samples."
                )

        if not recs:
            recs.append("✅ Dataset appears healthy. No critical issues detected.")

        lines = ["## 💡 Recommendations", ""]
        for i, rec in enumerate(recs, 1):
            lines.append(f"{i}. {rec}")
        return "\n".join(lines)

    def _plots_gallery(self) -> str:
        plot_files = [
            ("class_distribution.png",           "Class Distribution"),
            ("embeddings_pca_by_category.png",    "PCA Embedding Scatter (by Category)"),
            ("category_similarity_matrix.png",    "Category Cosine Similarity Matrix"),
            ("clusters_pca.png",                  "KMeans Cluster Scatter (PCA)"),
            ("cluster_composition.png",           "Cluster Composition by Category"),
            ("anomaly_distance_scores.png",       "Anomaly Score Distribution"),
            ("dendrogram_clusters.png",           "Hierarchical Clustering Dendrogram"),
            ("retrieval_accuracy_barplot.png",    "Retrieval Accuracy by Category"),
        ]
        lines = ["## 🖼️ Plots Gallery", ""]
        for fname, title in plot_files:
            fpath = self.plots_dir / fname
            if fpath.exists():
                lines.append(f"### {title}")
                lines.append(f"![{title}](../plots/{fname})")
                lines.append("")
        return "\n".join(lines)

    def _footer(self) -> str:
        return (
            "---\n\n"
            "_Report generated by the **Agentic Fashion Vision Intelligence System**._  \n"
            "_Powered by OpenAI CLIP · FAISS · scikit-learn · PyTorch_"
        )
