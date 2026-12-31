from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from facerater import tui
from facerater.tui import (
    RATE_TEMPLATE,
    _picker_value,
    build_picker_items,
    build_rate_args,
    default_fields,
    format_result,
    model_fetch_args,
    run_tui,
    validate_form,
)


def _set(fields: list, key: str, value: object) -> None:
    for field in fields:
        if field.key == key:
            field.value = value
            return
    raise AssertionError(f"missing field {key}")


def test_default_fields_are_independent_copies() -> None:
    first = default_fields(RATE_TEMPLATE)
    second = default_fields(RATE_TEMPLATE)
    _set(first, "front", "changed.jpg")
    assert next(f for f in second if f.key == "front").value == ""
    assert next(f for f in RATE_TEMPLATE if f.key == "front").value == ""


def test_rate_template_is_simple() -> None:
    keys = [field.key for field in RATE_TEMPLATE]
    assert keys == ["front", "annotate"]
    annotate = next(field for field in RATE_TEMPLATE if field.key == "annotate")
    assert annotate.kind == "bool"
    assert annotate.value is True


def test_build_rate_args() -> None:
    fields = default_fields(RATE_TEMPLATE)
    _set(fields, "front", " front.jpg ")
    args = build_rate_args(fields)
    assert args == ["rate", "--front", "front.jpg", "--annotate", "--json"]


def test_build_rate_args_can_disable_annotated_image() -> None:
    fields = default_fields(RATE_TEMPLATE)
    _set(fields, "front", "front.jpg")
    _set(fields, "annotate", False)
    args = build_rate_args(fields)
    assert "--annotate" not in args
    assert args[-1] == "--json"


def test_validate_form(tmp_path: Path) -> None:
    fields = default_fields(RATE_TEMPLATE)
    assert validate_form(fields) == "Front photo is required."

    _set(fields, "front", str(tmp_path / "missing.jpg"))
    assert validate_form(fields) == f"Front photo not found: {tmp_path / 'missing.jpg'}"

    existing = tmp_path / "front.jpg"
    existing.write_bytes(b"x")
    _set(fields, "front", str(existing))
    assert validate_form(fields) is None


def test_picker_lists_current_folder_images_only(tmp_path: Path) -> None:
    Image.new("RGB", (640, 480), (100, 120, 140)).save(tmp_path / "portrait.png")
    (tmp_path / "notes.txt").write_text("not an image", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    Image.new("RGB", (200, 100), (10, 20, 30)).save(sub / "nested.jpg")

    items, error = build_picker_items(tmp_path)
    assert error is None
    labels = [item.label for item in items]
    assert labels[:2] == ["Type a path manually...", ".. (parent folder)"]
    assert "portrait.png" in labels
    assert "nested.jpg" not in labels
    assert "notes.txt" not in labels
    image = next(item for item in items if item.kind == "image")
    assert image.detail.startswith("640x480, ")


def test_picker_shows_no_images_for_empty_folder(tmp_path: Path) -> None:
    items, error = build_picker_items(tmp_path)
    assert error is None
    assert not any(item.kind == "image" for item in items)
    assert [item.kind for item in items] == [
        "manual",
        *([] if tmp_path.parent == tmp_path else ["up"]),
    ]


def test_picker_value_prefers_relative_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    nested = tmp_path / "pics" / "face.jpg"
    nested.parent.mkdir()
    nested.write_bytes(b"x")
    assert _picker_value(nested) == "pics/face.jpg"
    assert Path(_picker_value(Path("/etc/hosts"))).is_absolute()


def test_format_result_handles_errors_plainly() -> None:
    text = format_result("rate", 2, "", "facerater: error: Image not found: nope.jpg")
    assert "The command failed (exit 2)." in text
    assert "Image not found: nope.jpg" in text
    assert "facerater: error:" not in text

    assert format_result("model", 0, "Already installed", "") == "Already installed"


def test_format_result_renders_compact_rating_result() -> None:
    result = {
        "status": "ok",
        "headline": {
            "score": 5.0,
            "score_max": 10.0,
            "percentile": 50,
            "reference": "FFHQ-relative models",
        },
        "components": [],
        "warnings": [],
    }
    import json

    text = format_result("rate", 0, json.dumps({"result": result}), "")
    assert "FACE RATING" in text
    assert "Score 5 out of 10" in text
    assert "PROVISIONAL" not in text
    assert "/ 8" not in text

    result["warnings"] = [{"code": "test", "message": "Note text"}]
    with_notes = format_result(
        "rate", 0, json.dumps({"result": result}), "", show_notes=True
    )
    without_notes = format_result(
        "rate", 0, json.dumps({"result": result}), "", show_notes=False
    )
    assert "Note text" in with_notes
    assert "Note text" not in without_notes


def test_run_tui_requires_terminal(capsys: pytest.CaptureFixture[str]) -> None:
    assert run_tui() == 2
    captured = capsys.readouterr()
    assert "interactive terminal is required" in captured.err


def test_model_fetch_args_forces_only_corrupt_existing_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good_face = {"exists": True, "checksum_ok": True}
    good_app = {
        "ready": True,
        "files": [{"exists": True, "checksum_ok": True}],
    }
    missing_app = {"ready": False, "files": [{"exists": False, "checksum_ok": False}]}
    corrupt_app = {
        "ready": False,
        "files": [{"exists": True, "checksum_ok": False}],
    }

    monkeypatch.setattr(tui, "model_status", lambda: good_face)
    monkeypatch.setattr(tui, "appearance_model_status", lambda: good_app)
    assert model_fetch_args() == ["model", "fetch"]

    monkeypatch.setattr(tui, "appearance_model_status", lambda: missing_app)
    assert model_fetch_args() == ["model", "fetch"]

    monkeypatch.setattr(tui, "appearance_model_status", lambda: corrupt_app)
    assert model_fetch_args() == ["model", "fetch", "--force"]

    monkeypatch.setattr(
        tui, "model_status", lambda: {"exists": True, "checksum_ok": False}
    )
    monkeypatch.setattr(tui, "appearance_model_status", lambda: good_app)
    assert model_fetch_args() == ["model", "fetch", "--force"]
