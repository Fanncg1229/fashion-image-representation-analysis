"""
Extract CLIP embeddings for all dataset images and save them to a NumPy
archive for downstream clustering and retrieval analysis.

Inputs:  dataset directory (one subfolder per class)
Outputs: outputs/embeddings/embeddings.npz, image_index.json
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import clip
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from config import settings
from tools.image_loader import discover_images

logger = logging.getLogger(__name__)


class EmbeddingAgent:
    """Extract CLIP embeddings from images. Supports incremental updates."""

    EMBEDDINGS_FILE = "embeddings.npz"
    INDEX_FILE      = "image_index.json"

    def __init__(
        self,
        data_dir:   Path = settings.DATA_DIR,
        output_dir: Path = settings.EMBEDDINGS_DIR,
        model_name: str  = settings.CLIP_MODEL_NAME,
        batch_size: int  = settings.CLIP_BATCH_SIZE,
        device:     Optional[str] = None,
    ) -> None:
        self.data_dir    = Path(data_dir)
        self.output_dir  = Path(output_dir)
        self.model_name  = model_name
        self.batch_size  = batch_size
        self.device      = device or self._auto_device()
        self._model      = None
        self._preprocess = None

    def run(self, incremental: bool = True) -> Dict:
        """
        Extract embeddings for all images and save to disk.

        Parameters
        ----------
        incremental : bool
            Skip images already present in the saved cache.

        Returns
        -------
        dict  keys: embeddings, paths, labels, new_count
        """
        logger.info("EmbeddingAgent starting (device=%s, model=%s)", self.device, self.model_name)
        self._load_model()

        records = discover_images(self.data_dir)
        if not records:
            raise RuntimeError(f"No images found in {self.data_dir}")

        # Load existing cache
        existing_paths: set = set()
        existing_embeddings: List[np.ndarray] = []
        existing_path_strs:  List[str]        = []
        existing_labels:     List[str]        = []

        npz_path = self.output_dir / self.EMBEDDINGS_FILE
        if incremental and npz_path.exists():
            data = np.load(npz_path, allow_pickle=True)
            existing_embeddings = list(data["embeddings"])
            existing_path_strs  = list(data["paths"])
            existing_labels     = list(data["labels"])
            existing_paths      = set(existing_path_strs)
            logger.info("Loaded %d cached embeddings.", len(existing_embeddings))

        new_records = [(p, c) for p, c in records if str(p) not in existing_paths]
        logger.info("%d new images to embed (total: %d).", len(new_records), len(records))

        new_embeddings: List[np.ndarray] = []
        new_paths:      List[str]        = []
        new_labels:     List[str]        = []

        for batch_start in tqdm(range(0, len(new_records), self.batch_size),
                                desc="Embedding batches", unit="batch"):
            batch = new_records[batch_start : batch_start + self.batch_size]
            imgs, paths, labels = self._load_batch(batch)
            if not imgs:
                continue
            vecs = self._encode_images(imgs)
            new_embeddings.extend(vecs)
            new_paths.extend(paths)
            new_labels.extend(labels)

        all_embeddings = existing_embeddings + new_embeddings
        all_paths      = existing_path_strs  + new_paths
        all_labels     = existing_labels     + new_labels
        embeddings_arr = np.array(all_embeddings, dtype=np.float32)

        self._save(embeddings_arr, all_paths, all_labels)
        logger.info("EmbeddingAgent done. Total: %d  New: %d",
                    len(all_embeddings), len(new_embeddings))
        return {
            "embeddings": embeddings_arr,
            "paths":      all_paths,
            "labels":     all_labels,
            "new_count":  len(new_embeddings),
        }

    def load(self) -> Dict:
        """Load saved embeddings from disk."""
        npz_path = self.output_dir / self.EMBEDDINGS_FILE
        if not npz_path.exists():
            raise FileNotFoundError(
                f"No embeddings at {npz_path}. Run EmbeddingAgent.run() first."
            )
        data = np.load(npz_path, allow_pickle=True)
        logger.info("Loaded %d embeddings from %s", len(data["embeddings"]), npz_path)
        return {
            "embeddings": data["embeddings"],
            "paths":      list(data["paths"]),
            "labels":     list(data["labels"]),
        }

    # ── Private helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _auto_device() -> str:
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _load_model(self) -> None:
        if self._model is not None:
            return
        logger.info("Loading CLIP model %s …", self.model_name)
        self._model, self._preprocess = clip.load(self.model_name, device=self.device)
        self._model.eval()

    def _load_batch(
        self,
        records: List[Tuple[Path, str]],
    ) -> Tuple[List[Image.Image], List[str], List[str]]:
        imgs, paths, labels = [], [], []
        for path, category in records:
            try:
                imgs.append(Image.open(path).convert("RGB"))
                paths.append(str(path))
                labels.append(category)
            except Exception as exc:
                logger.warning("Skipping %s: %s", path, exc)
        return imgs, paths, labels

    @torch.no_grad()
    def _encode_images(self, images: List[Image.Image]) -> List[np.ndarray]:
        tensors  = torch.stack([self._preprocess(img) for img in images]).to(self.device)
        features = self._model.encode_image(tensors)
        features = features / features.norm(dim=-1, keepdim=True)  # L2-normalise
        return features.cpu().float().numpy().tolist()

    def _save(self, embeddings: np.ndarray, paths: List[str], labels: List[str]) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        npz_path = self.output_dir / self.EMBEDDINGS_FILE
        np.savez_compressed(npz_path,
                            embeddings=embeddings,
                            paths=np.array(paths),
                            labels=np.array(labels))
        logger.info("Embeddings saved → %s  shape=%s", npz_path, embeddings.shape)

        index_path = self.output_dir / self.INDEX_FILE
        with open(index_path, "w") as f:
            json.dump([{"path": p, "label": l} for p, l in zip(paths, labels)], f, indent=2)
        logger.info("Image index saved → %s", index_path)
