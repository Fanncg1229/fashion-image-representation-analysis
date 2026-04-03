#!/usr/bin/env python3
"""
main.py
-------
CLI entrypoint for the Agentic Fashion Vision Intelligence System.

Usage
-----
# Full pipeline (embed + analyse + report)
python main.py run

# Only extract / update embeddings and build FAISS index
python main.py embed

# Only run analysis on existing embeddings
python main.py analyse

# Query similar images for a given image file
python main.py search --image path/to/image.jpg --top-k 10

# Show current configuration
python main.py config
"""

import argparse
import logging
import sys
from pathlib import Path

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("main")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _add_data_dir_arg(parser: argparse.ArgumentParser) -> None:
    from config import settings
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=settings.DATA_DIR,
        help=f"Path to dataset root (default: {settings.DATA_DIR})",
    )


def _print_banner() -> None:
    banner = """
╔══════════════════════════════════════════════════════════════╗
║   🧠  Agentic Fashion Vision Intelligence System             ║
║   Multi-Agent CLIP · FAISS · Clustering · Anomaly Detection  ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(banner)


# ── Sub-command handlers ───────────────────────────────────────────────────────

def cmd_run(args: argparse.Namespace) -> None:
    """Full pipeline: embed → analyse → report."""
    from pipelines.embedding_pipeline import EmbeddingPipeline
    from pipelines.analysis_pipeline import AnalysisPipeline

    logger.info("Running FULL pipeline …")

    # Step 1 – Embeddings + FAISS
    emb_pipeline = EmbeddingPipeline(
        data_dir=args.data_dir,
        incremental=not args.force,
    )
    emb_result = emb_pipeline.run()

    # Step 2 – Analysis + Report
    analysis_pipeline = AnalysisPipeline(
        run_hierarchical=not args.no_hierarchical,
    )
    result = analysis_pipeline.run(
        embeddings=emb_result["embeddings"],
        paths=emb_result["paths"],
        labels=emb_result["labels"],
    )

    print(f"\n✅ Pipeline complete.  Report → {result['report_path']}\n")


def cmd_embed(args: argparse.Namespace) -> None:
    """Extract embeddings and build FAISS index only."""
    from pipelines.embedding_pipeline import EmbeddingPipeline

    logger.info("Running EMBEDDING pipeline …")
    pipeline = EmbeddingPipeline(
        data_dir=args.data_dir,
        incremental=not args.force,
    )
    result = pipeline.run()
    print(f"\n✅ Embeddings ready.  Total: {len(result['embeddings'])}  "
          f"New: {result['new_count']}\n")


def cmd_analyse(args: argparse.Namespace) -> None:
    """Run analysis on existing embeddings."""
    from pipelines.analysis_pipeline import AnalysisPipeline

    logger.info("Running ANALYSIS pipeline …")
    pipeline = AnalysisPipeline(
        run_hierarchical=not args.no_hierarchical,
    )
    result = pipeline.run()
    print(f"\n✅ Analysis complete.  Report → {result['report_path']}\n")


def cmd_search(args: argparse.Namespace) -> None:
    """Query similar images for a given image file."""
    import clip
    import torch
    from PIL import Image

    from agents.similarity_search_agent import SimilaritySearchAgent
    from config import settings

    image_path = Path(args.image)
    if not image_path.exists():
        logger.error("Image not found: %s", image_path)
        sys.exit(1)

    logger.info("Loading FAISS index …")
    agent = SimilaritySearchAgent(top_k=args.top_k)
    agent.load()

    logger.info("Encoding query image with CLIP …")
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model, preprocess = clip.load(settings.CLIP_MODEL_NAME, device=device)
    model.eval()

    img = Image.open(image_path).convert("RGB")
    with torch.no_grad():
        tensor = preprocess(img).unsqueeze(0).to(device)
        feat   = model.encode_image(tensor)
        feat   = feat / feat.norm(dim=-1, keepdim=True)
        query_vec = feat.cpu().float().numpy()

    results = agent.query(query_vec, top_k=args.top_k)[0]

    print(f"\n🔍 Top-{args.top_k} similar images for: {image_path.name}\n")
    print(f"{'Rank':<6} {'Score':<8} {'Category':<20} {'Path'}")
    print("-" * 80)
    for hit in results:
        print(
            f"{hit['rank']:<6} {hit['similarity_score']:<8.4f} "
            f"{hit['label']:<20} {Path(hit['path']).name}"
        )
    print()


def cmd_config(args: argparse.Namespace) -> None:
    """Print current configuration."""
    from config import settings

    print("\n📋 Current Configuration\n")
    cfg_items = [
        ("DATA_DIR",               settings.DATA_DIR),
        ("OUTPUT_DIR",             settings.OUTPUT_DIR),
        ("CLIP_MODEL_NAME",        settings.CLIP_MODEL_NAME),
        ("CLIP_BATCH_SIZE",        settings.CLIP_BATCH_SIZE),
        ("EMBEDDING_DIM",          settings.EMBEDDING_DIM),
        ("KMEANS_N_CLUSTERS",      settings.KMEANS_N_CLUSTERS),
        ("FAISS_INDEX_TYPE",       settings.FAISS_INDEX_TYPE),
        ("TOP_K_SIMILAR",          settings.TOP_K_SIMILAR),
        ("ANOMALY_CONTAMINATION",  settings.ANOMALY_CONTAMINATION),
        ("ANOMALY_THRESHOLD_STD",  settings.ANOMALY_THRESHOLD_STD),
        ("CATEGORIES",             ", ".join(settings.CATEGORIES)),
    ]
    for key, val in cfg_items:
        print(f"  {key:<28} = {val}")
    print()


# ── Argument parser ────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fashion-vision",
        description="Agentic Fashion Vision Intelligence System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── run ───────────────────────────────────────────────────────────────────
    p_run = subparsers.add_parser("run", help="Full pipeline (embed + analyse + report)")
    _add_data_dir_arg(p_run)
    p_run.add_argument("--force", action="store_true",
                       help="Re-embed all images (ignore cache)")
    p_run.add_argument("--no-hierarchical", action="store_true",
                       help="Skip hierarchical clustering")
    p_run.set_defaults(func=cmd_run)

    # ── embed ─────────────────────────────────────────────────────────────────
    p_emb = subparsers.add_parser("embed", help="Extract embeddings and build FAISS index")
    _add_data_dir_arg(p_emb)
    p_emb.add_argument("--force", action="store_true",
                       help="Re-embed all images (ignore cache)")
    p_emb.set_defaults(func=cmd_embed)

    # ── analyse ───────────────────────────────────────────────────────────────
    p_ana = subparsers.add_parser("analyse", help="Run analysis on existing embeddings")
    p_ana.add_argument("--no-hierarchical", action="store_true",
                       help="Skip hierarchical clustering")
    p_ana.set_defaults(func=cmd_analyse)

    # ── search ────────────────────────────────────────────────────────────────
    p_srch = subparsers.add_parser("search", help="Find similar images for a query image")
    p_srch.add_argument("--image", required=True, help="Path to query image")
    p_srch.add_argument("--top-k", type=int, default=10,
                        help="Number of similar images to return (default: 10)")
    p_srch.set_defaults(func=cmd_search)

    # ── config ────────────────────────────────────────────────────────────────
    p_cfg = subparsers.add_parser("config", help="Show current configuration")
    p_cfg.set_defaults(func=cmd_config)

    return parser


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    _print_banner()
    parser = build_parser()
    args   = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
