"""Image series labels: the shared logic in hma/series_labels_utils.py with the image file types."""

import json
import os
from pathlib import Path

from hma import series_labels_utils as shared

_IMAGE_ROOT = Path(__file__).resolve().parent
BUNDLED_IMAGE_DIR = _IMAGE_ROOT / "resources" / "images"
BUNDLED_LABELS = _IMAGE_ROOT / "resources" / "labels" / "images_series_labels.json"
BUILT_LABELS_FILENAME = "series_labels.json"


def image_dir() -> Path:
    """The folder of images to evaluate: IMAGE_INPUT_DIR, or the bundled test images."""
    return Path(os.getenv("IMAGE_INPUT_DIR") or BUNDLED_IMAGE_DIR)


def get_image_files(image_dir: Path) -> list[str]:
    """Return sorted list of image file paths (auto-recursive if subdirs exist)."""
    return shared.get_media_files(image_dir, shared.IMAGE_EXTENSIONS)


def labels_path(root: Path, results_dir: Path) -> Path:
    """LABELS_PATH, else the bundled labels for the bundled images, else labels built from root's series subfolders into results_dir."""
    if os.getenv("LABELS_PATH"):
        return Path(os.environ["LABELS_PATH"])
    if root.resolve() == BUNDLED_IMAGE_DIR:
        return BUNDLED_LABELS
    try:
        labels = shared.find_series(root, shared.IMAGE_EXTENSIONS, relative=True)
    except ValueError as e:
        raise ValueError(f"{e}. Without subfolders of at least two images each, set LABELS_PATH to a labels file.") from e
    built = results_dir / BUILT_LABELS_FILENAME
    built.parent.mkdir(parents=True, exist_ok=True)
    built.write_text(json.dumps(labels, indent=2))
    return built
