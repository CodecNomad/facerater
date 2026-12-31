from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from facerater.cli import _annotation_target, build_parser, main


def test_parser_exposes_commands_and_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(["check", "front.jpg"])
    assert args.command == "check"
    assert args.annotate is None

    args = parser.parse_args(
        [
            "rate",
            "--front",
            "f.jpg",
            "--appearance-manifest",
            "a.json",
            "--appearance-manifest",
            "b.json",
        ]
    )
    assert args.command == "rate"
    assert args.appearance_manifest == ["a.json", "b.json"]
    assert args.annotate is None

    args = parser.parse_args(["check", "front.jpg", "--draw", "out.png"])
    assert args.annotate == "out.png"
    args = parser.parse_args(["rate", "--front", "f.jpg", "--annotate", "out.png"])
    assert args.annotate == "out.png"
    args = parser.parse_args(["rate", "--front", "f.jpg", "--annotate"])
    assert args.annotate == ""

    args = parser.parse_args(["images"])
    assert args.directory == "." and args.recursive is False
    args = parser.parse_args(["images", "--recursive"])
    assert args.recursive is True


def test_annotation_target_auto_names_next_to_photo() -> None:
    assert _annotation_target(None, "photos/face.jpg", "rated") is None
    assert _annotation_target("", "photos/face.jpg", "rated") == Path(
        "photos/face_rated.png"
    )
    assert _annotation_target("", "photo.png", "checked") == Path("photo_checked.png")
    assert _annotation_target("custom.png", "photos/face.jpg", "rated") == Path(
        "custom.png"
    )


def test_images_command_lists_current_directory_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    Image.new("RGB", (320, 200), (10, 20, 30)).save(tmp_path / "front.png")
    Image.new("RGB", (100, 100), (10, 20, 30)).save(tmp_path / "side.jpg")
    (tmp_path / "notes.txt").write_text("not an image", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    Image.new("RGB", (50, 50), (10, 20, 30)).save(nested / "deep.jpg")

    assert main(["images", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["directory"] == str(tmp_path.resolve())
    assert payload["recursive"] is False
    assert [item["name"] for item in payload["images"]] == ["front.png", "side.jpg"]

    assert main(["images"]) == 0
    text = capsys.readouterr().out
    assert f"Images in {tmp_path.resolve()}" in text
    assert "front.png" in text and "side.jpg" in text
    assert "notes.txt" not in text and "deep.jpg" not in text

    assert main(["images", "--recursive"]) == 0
    recursive_text = capsys.readouterr().out
    assert "nested/deep.jpg" in recursive_text


def test_images_command_handles_empty_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["images", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert "No image files found" in text


def test_images_command_rejects_missing_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["images", str(tmp_path / "nope")])
    captured = capsys.readouterr()
    assert code == 2
    assert "Not a directory" in captured.err


def test_check_refuses_to_overwrite_input_with_annotation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["check", "front.jpg", "--annotate", "./front.jpg"])
    captured = capsys.readouterr()
    assert code == 2
    assert "must not overwrite the input photo" in captured.err


def test_model_status_json_has_expected_shape(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["model", "status", "--json"])
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert set(payload) == {"face", "attractiveness"}
    assert set(payload["face"]) >= {
        "path",
        "exists",
        "checksum_ok",
        "expected_sha256",
        "url",
    }
    assert payload["face"]["url"].endswith("/face_landmarker.task")
    assert set(payload["attractiveness"]) >= {
        "cache_dir",
        "ready",
        "files",
        "manifests",
    }
    assert len(payload["attractiveness"]["files"]) == 6


def test_check_with_bad_model_path_returns_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["check", "front.jpg", "--model", str(tmp_path / "missing.task")])
    captured = capsys.readouterr()
    assert code == 1
    assert "Face model file not found" in captured.err


def test_rate_with_bad_model_path_returns_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "rate",
            "--front",
            "front.jpg",
            "--model",
            str(tmp_path / "missing.task"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "Face model file not found" in captured.err
