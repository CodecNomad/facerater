from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from facerater.files import format_size, list_image_files


def test_list_image_files_reads_dimensions_and_ignores_non_images(
    tmp_path: Path,
) -> None:
    Image.new("RGB", (640, 480), (1, 2, 3)).save(tmp_path / "b.png")
    Image.new("RGB", (200, 100), (1, 2, 3)).save(tmp_path / "a.jpg")
    (tmp_path / "notes.txt").write_text("no", encoding="utf-8")
    (tmp_path / ".hidden.png").write_bytes(b"not really an image")
    nested = tmp_path / "nested"
    nested.mkdir()
    Image.new("RGB", (50, 50), (1, 2, 3)).save(nested / "deep.webp")

    files = list_image_files(tmp_path)
    assert [item.name for item in files] == ["a.jpg", "b.png"]
    assert files[0].width == 200 and files[0].height == 100
    assert files[1].width == 640 and files[1].height == 480
    assert files[0].dimensions == "200x100"
    assert files[0].size_bytes > 0

    recursive = list_image_files(tmp_path, recursive=True)
    assert [item.name for item in recursive] == ["a.jpg", "b.png", "deep.webp"]


def test_corrupt_image_still_listed_with_unknown_dimensions(tmp_path: Path) -> None:
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    files = list_image_files(tmp_path)
    assert len(files) == 1
    assert files[0].dimensions == "unknown size"


def test_list_image_files_rejects_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        list_image_files(tmp_path / "missing")


def test_format_size() -> None:
    assert format_size(512) == "512 B"
    assert format_size(2048) == "2 KB"
    assert format_size(2 * 1024 * 1024) == "2.0 MB"
