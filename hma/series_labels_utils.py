"""Find media files and series labels in a directory of series folders.

Shared by the image and video evaluations, which differ only in the file types.
"""

from pathlib import Path
from typing import Sequence

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def _is_media(path: Path, extensions: Sequence[str]) -> bool:
    return path.is_file() and path.suffix.lower() in extensions


def _has_media_subdirs(media_dir: Path, extensions: Sequence[str]) -> bool:
    for child in media_dir.iterdir():
        if not child.is_dir():
            continue
        if any(_is_media(p, extensions) for p in child.rglob("*")):
            return True
    return False


def get_media_files(media_dir: Path, extensions: Sequence[str]) -> list[str]:
    """Return sorted list of file paths with one of the extensions (auto-recursive if subdirs exist)."""
    recursive = _has_media_subdirs(media_dir, extensions)
    if recursive:
        files = [p for p in media_dir.rglob("*") if _is_media(p, extensions)]
    else:
        files = [p for p in media_dir.iterdir() if _is_media(p, extensions)]
    return sorted({str(p) for p in files})


def relative_name(path, root) -> str:
    """The name of a file in labels and results: its path relative to the folder root."""
    return Path(path).relative_to(root).as_posix()


def find_series(
    series_root: Path,
    extensions: Sequence[str],
    relative: bool = False,
    min_size: int = 2,
) -> dict[str, list[str]]:
    """Series name -> file paths (relative to series_root if relative), one series per subfolder with at least min_size files."""
    labels: dict[str, list[str]] = {}
    for series_dir in sorted(p for p in series_root.iterdir() if p.is_dir()):
        files = sorted(p for p in series_dir.rglob("*") if _is_media(p, extensions))
        if len(files) < min_size:
            continue
        labels[series_dir.name] = [relative_name(p, series_root) if relative else p.as_posix() for p in files]
    if not labels:
        raise ValueError(f"No series with ≥{min_size} files found under {series_root}")
    return labels

