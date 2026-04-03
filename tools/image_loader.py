"""
tools/image_loader.py
---------------------
Utilities for discovering and loading images from the dataset directory.
"""

import logging
from pathlib import Path
from typing import Generator, List, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def discover_images(data_dir: Path) -> List[Tuple[Path, str]]:
    """
    Walk *data_dir* and return a list of (image_path, category_label) tuples.

    Parameters
    ----------
    data_dir : Path
        Root directory whose immediate sub-folders are category names.

    Returns
    -------
    List[Tuple[Path, str]]
        Sorted list of (absolute_path, category) pairs.
    """
    records: List[Tuple[Path, str]] = []
    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    for category_dir in sorted(data_dir.iterdir()):
        if not category_dir.is_dir():
            continue
        category = category_dir.name
        for img_path in sorted(category_dir.iterdir()):
            if img_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                records.append((img_path, category))

    logger.info("Discovered %d images across %d categories in %s",
                len(records),
                len({r[1] for r in records}),
                data_dir)
    return records


def load_image(path: Path) -> Image.Image:
    """
    Load a single image as an RGB PIL Image.

    Parameters
    ----------
    path : Path
        Path to the image file.

    Returns
    -------
    PIL.Image.Image
        RGB image.
    """
    try:
        img = Image.open(path).convert("RGB")
        return img
    except Exception as exc:
        logger.warning("Failed to load image %s: %s", path, exc)
        raise


def batch_image_generator(
    records: List[Tuple[Path, str]],
    batch_size: int = 64,
) -> Generator[List[Tuple[Path, str, Image.Image]], None, None]:
    """
    Yield batches of (path, category, PIL_image) tuples.

    Parameters
    ----------
    records : List[Tuple[Path, str]]
        Output of :func:`discover_images`.
    batch_size : int
        Number of images per batch.

    Yields
    ------
    List[Tuple[Path, str, PIL.Image.Image]]
    """
    batch: List[Tuple[Path, str, Image.Image]] = []
    for path, category in records:
        try:
            img = load_image(path)
            batch.append((path, category, img))
        except Exception:
            continue  # skip corrupt images

        if len(batch) == batch_size:
            yield batch
            batch = []

    if batch:
        yield batch
