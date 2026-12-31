"""Discover image files and format their metadata for the CLI and TUI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
)


@dataclass(frozen=True)
class ImageFile:
    path: Path
    name: str
    size_bytes: int
    width: int | None
    height: int | None

    @property
    def dimensions(self) -> str:
        if self.width is not None and self.height is not None:
            return f"{self.width}x{self.height}"
        return "unknown size"


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.0f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def _image_info(path: Path) -> ImageFile:
    width: int | None = None
    height: int | None = None
    try:
        with Image.open(path) as image:
            width, height = image.size
    except (OSError, UnidentifiedImageError, ValueError):
        pass
    try:
        size_bytes = path.stat().st_size
    except OSError:
        size_bytes = 0
    return ImageFile(
        path=path,
        name=path.name,
        size_bytes=size_bytes,
        width=width,
        height=height,
    )


def list_image_files(
    directory: str | Path, *, recursive: bool = False
) -> list[ImageFile]:
    """Return image files in ``directory``, sorted by relative path.

    Default is the directory itself, non-recursively. Hidden files and folders
    are skipped. Files that do not decode as images still appear (the picker
    and CLI should not hide a mislabeled file); dimensions are shown as
    unknown and the rating command will report the decode error.
    """
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")
    candidates = root.rglob("*") if recursive else root.iterdir()
    files: list[ImageFile] = []
    for path in candidates:
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        if any(part.startswith(".") for part in relative.parts):
            continue
        if not path.is_file() or not is_image_file(path):
            continue
        files.append(_image_info(path))
    files.sort(key=lambda item: str(item.path.relative_to(root)).lower())
    return files
