"""Command-line entry point for facerater."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .appearance import (
    AppearanceModelError,
    OnnxAppearanceModel,
    OnnxModelConfig,
    aggregate_appearance_predictions,
    appearance_cache_dir,
    appearance_model_status,
    fetch_appearance_models,
)
from .detector import DetectorError, FaceDetector
from .files import format_size, list_image_files
from .geometry import CameraGeometry, estimate_geometry
from .imaging import (
    CORAL,
    TEAL,
    OverlayError,
    annotate_appearance_poster,
    annotate_check_photo,
)
from .model_store import (
    ModelError,
    fetch_model,
    model_status,
    resolve_model_path,
)
from .quality import InputImageError, analyze_photo, load_rgb
from .report import build_check_report, build_rate_report, render_check_text
from .result import build_rating_result
from .terminal import render_result_text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="facerater",
        description=(
            "Local AI face rating. Photos are processed on-device; run "
            "`facerater model fetch` once first."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser(
        "check",
        help="Check one photo's capture quality without producing a rating",
        description=(
            "Check a single photo for face detection, pose, sharpness, exposure, "
            "and neutral expression."
        ),
    )
    check.add_argument("image", help="Path to the photo")
    check.add_argument(
        "--model", help="Path to a local face_landmarker.task (default: managed model)"
    )
    check.add_argument(
        "--annotate",
        "--draw",
        dest="annotate",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help=(
            "Write an annotated copy. Omit PATH to create <image>_checked.png next to "
            "the photo."
        ),
    )
    check.add_argument(
        "--json", action="store_true", help="Print a machine-readable JSON report"
    )
    check.add_argument(
        "--verbose",
        action="store_true",
        help="Keep MediaPipe/LiteRT native logs on stderr",
    )
    check.set_defaults(func=cmd_check)

    rate = subparsers.add_parser(
        "rate",
        help="Rate a face photo with the local attractiveness models",
        description=(
            "Rate a front-facing photo with the local attractiveness models. "
            "Capture problems are reported as notes."
        ),
    )
    rate.add_argument(
        "--front", required=True, help="Front-facing, neutral-expression photo"
    )
    rate.add_argument(
        "--annotate",
        "--draw",
        dest="annotate",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help=(
            "Write an annotated poster. Omit PATH to create <image>_rated.png next "
            "to the photo."
        ),
    )
    rate.add_argument(
        "--model", help="Path to a local face_landmarker.task (default: managed model)"
    )
    rate.add_argument(
        "--appearance-manifest",
        action="append",
        default=[],
        metavar="JSON",
        help=(
            "Use a specific local ONNX attractiveness-model manifest; repeat for "
            "multiple models. Default: all manifests in the managed cache."
        ),
    )
    rate.add_argument(
        "--json", action="store_true", help="Print a machine-readable JSON report"
    )
    rate.add_argument(
        "--verbose",
        action="store_true",
        help="Keep MediaPipe/LiteRT native logs on stderr",
    )
    rate.set_defaults(func=cmd_rate)

    model = subparsers.add_parser(
        "model", help="Fetch or inspect the local face and attractiveness models"
    )
    model_sub = model.add_subparsers(dest="model_command", required=True)

    fetch = model_sub.add_parser(
        "fetch", help="Download the pinned models once and verify their checksums"
    )
    fetch.add_argument("--force", action="store_true", help="Replace existing models")
    fetch.add_argument(
        "--path",
        help="Download the face model to this path instead of the default cache",
    )
    fetch.add_argument("--json", action="store_true", help="Print JSON")
    fetch.set_defaults(func=cmd_model_fetch)

    status = model_sub.add_parser(
        "status", help="Show managed model paths and checksum state"
    )
    status.add_argument("--json", action="store_true", help="Print JSON")
    status.set_defaults(func=cmd_model_status)

    images = subparsers.add_parser(
        "images",
        help="List image files in the current directory (or a given folder)",
        description=(
            "List image files in the current directory. Pass a directory to scan "
            "somewhere else, or --recursive to include subfolders."
        ),
    )
    images.add_argument(
        "directory",
        nargs="?",
        default=".",
        help="Directory to scan (default: current directory)",
    )
    images.add_argument(
        "--recursive",
        action="store_true",
        help="Also include image files in subfolders",
    )
    images.add_argument("--json", action="store_true", help="Print JSON")
    images.set_defaults(func=cmd_images)

    tui = subparsers.add_parser(
        "tui",
        help="Launch the full-screen interactive TUI (requires a terminal)",
        description=(
            "Launch a keyboard-driven full-screen interface for rating photos, "
            "checking a photo, or fetching models. Usually started via scripts/run.sh."
        ),
    )
    tui.set_defaults(func=cmd_tui)

    return parser


def _print_json(data: dict[str, Any]) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _error(message: str) -> None:
    print(f"facerater: error: {message}", file=sys.stderr)


def _overwrites_input(output: str, inputs: Sequence[str | None]) -> bool:
    target = Path(output).expanduser().resolve()
    return any(
        path is not None and Path(path).expanduser().resolve() == target
        for path in inputs
    )


def _annotation_target(
    annotate_arg: str | None, input_path: str, suffix: str
) -> Path | None:
    if annotate_arg is None:
        return None
    if annotate_arg == "":
        source = Path(input_path).expanduser()
        return source.with_name(f"{source.stem}_{suffix}.png")
    return Path(annotate_arg).expanduser()


def _default_appearance_manifests() -> list[str]:
    directory = appearance_cache_dir()
    if not directory.is_dir():
        return []
    manifests: list[str] = []
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        if not {"model_id", "model_version", "model_path"}.issubset(payload):
            continue
        manifests.append(str(path))
    return manifests


def _load_appearance_models(explicit: list[str]) -> list[OnnxAppearanceModel]:
    if explicit:
        paths = list(explicit)
    else:
        status = appearance_model_status()
        if not status["ready"]:
            raise AppearanceModelError(
                "Attractiveness models are missing or incomplete. "
                "Run `facerater model fetch` first."
            )
        paths = _default_appearance_manifests()
    if not paths:
        raise AppearanceModelError(
            "No attractiveness models found. Run `facerater model fetch` first."
        )
    models: list[OnnxAppearanceModel] = []
    for manifest in paths:
        try:
            models.append(OnnxAppearanceModel(OnnxModelConfig.from_manifest(manifest)))
        except (AppearanceModelError, KeyError, ValueError, OSError):
            if explicit:
                raise
    if not models:
        raise AppearanceModelError(
            "No usable attractiveness models found. "
            "Run `facerater model fetch --force`."
        )
    return models


def cmd_check(args: argparse.Namespace) -> int:
    annotation_target = _annotation_target(args.annotate, args.image, "checked")
    if annotation_target is not None and _overwrites_input(
        str(annotation_target), [args.image]
    ):
        _error(
            "--annotate/--draw must not overwrite the input photo; choose another path."
        )
        return 2
    try:
        model_path = resolve_model_path(args.model)
        detector = FaceDetector(model_path, verbose=args.verbose)
    except (ModelError, DetectorError) as exc:
        _error(str(exc))
        return 1

    try:
        photo = analyze_photo(detector, args.image)
    except InputImageError as exc:
        _error(str(exc))
        return 2
    except DetectorError as exc:
        _error(str(exc))
        return 1
    finally:
        detector.close()

    report = build_check_report(photo)
    if annotation_target is not None:
        if photo.face is None:
            headline = "No face found"
            detail = "Try a clearer, front-facing photo."
            accent = CORAL
        elif photo.usable:
            headline = "Photo looks usable"
            detail = "Ready to rate."
            accent = TEAL
        else:
            headline = "Photo has issues"
            detail = "A clearer photo will give a better rating."
            accent = CORAL
        try:
            target = annotate_check_photo(
                photo.path,
                annotation_target,
                headline=headline,
                detail=detail,
                notes=[issue.message for issue in photo.issues],
                accent=accent,
            )
        except OverlayError as exc:
            _error(str(exc))
            return 1
        report["annotated_image"] = str(target)
    if args.json:
        _print_json(report)
    else:
        print(render_check_text(report))
    return 0


def cmd_rate(args: argparse.Namespace) -> int:
    annotation_target = _annotation_target(args.annotate, args.front, "rated")
    if annotation_target is not None and _overwrites_input(
        str(annotation_target), [args.front]
    ):
        _error(
            "--annotate/--draw must not overwrite the input photo; choose another path."
        )
        return 2

    try:
        model_path = resolve_model_path(args.model)
        detector = FaceDetector(model_path, verbose=args.verbose)
    except (ModelError, DetectorError) as exc:
        _error(str(exc))
        return 1
    try:
        appearance_models = _load_appearance_models(list(args.appearance_manifest))
    except (AppearanceModelError, KeyError, ValueError, OSError) as exc:
        detector.close()
        _error(str(exc))
        return 1
    try:
        photo = analyze_photo(detector, args.front)
    except InputImageError as exc:
        _error(str(exc))
        return 2
    except DetectorError as exc:
        _error(str(exc))
        return 1
    finally:
        detector.close()

    headline = None
    predictions = []
    geometry: CameraGeometry | None = None
    score_refusal: str | None = None
    score_refusal_code: str | None = None
    if photo.face is None:
        score_refusal_code = "no_face"
        score_refusal = "No face was found in the front photo."
    else:
        try:
            appearance_image = load_rgb(photo.path)
            predictions = [
                model.predict(appearance_image.rgb, photo.face.landmarks)
                for model in appearance_models
            ]
        except (InputImageError, AppearanceModelError) as exc:
            score_refusal_code = "model_error"
            score_refusal = f"Attractiveness model evaluation failed: {exc}"
        if predictions:
            headline = aggregate_appearance_predictions(predictions)
            if headline is None:
                score_refusal_code = "model_error"
                score_refusal = (
                    "Attractiveness models returned outputs that could not be compared."
                )
        try:
            geometry = estimate_geometry(
                photo.face.landmarks,
                photo.width,
                photo.height,
                photo.face.transform,
                exif=photo.details.get("exif") or {},
            )
        except ValueError:
            geometry = None

    report = build_rate_report(
        photo=photo,
        geometry=geometry.to_dict() if geometry is not None else None,
        headline=headline.to_dict() if headline is not None else None,
        predictions=[prediction.to_dict() for prediction in predictions],
        score_refusal=score_refusal,
        score_refusal_code=score_refusal_code,
    )
    report["result"] = build_rating_result(report)
    if annotation_target is not None:
        if report["result"].get("headline"):
            try:
                target = annotate_appearance_poster(
                    photo.path, annotation_target, report["result"]
                )
            except OverlayError as exc:
                _error(str(exc))
                return 1
        else:
            try:
                target = annotate_check_photo(
                    photo.path,
                    annotation_target,
                    headline="No rating",
                    detail=score_refusal or "No rating available.",
                    notes=[issue.message for issue in photo.issues],
                    accent=CORAL,
                )
            except OverlayError as exc:
                _error(str(exc))
                return 1
        report["annotated_image"] = str(target)
    if args.json:
        _print_json(report)
    else:
        print(render_result_text(report["result"]))
    return 0


def cmd_model_fetch(args: argparse.Namespace) -> int:
    face_target = Path(args.path).expanduser() if args.path else None
    try:
        face = fetch_model(path=face_target, force=bool(args.force))
        appearance = fetch_appearance_models(force=bool(args.force))
    except (ModelError, OSError, RuntimeError, urllib.error.URLError) as exc:
        _error(str(exc))
        return 1

    payload = {"face": face, "attractiveness": appearance}
    if args.json:
        _print_json(payload)
    else:
        verb = "Downloaded" if face["downloaded"] else "Already installed"
        print(f"Face model: {verb}: {face['path']}")
        print(f"SHA-256 verified: {face['sha256']}")
        print(f"Attractiveness models: {appearance['cache_dir']}")
        for item in appearance["files"]:
            item_verb = "downloaded" if item["downloaded"] else "already installed"
            print(f"  {item['name']}: {item_verb}")
        print(f"  manifests written: {len(appearance['manifests'])}")
        print("Rating never downloads models; run this command explicitly.")
    return 0


def cmd_model_status(args: argparse.Namespace) -> int:
    statuses = {
        "face": model_status(),
        "attractiveness": appearance_model_status(),
    }
    if args.json:
        _print_json(statuses)
    else:
        face = statuses["face"]
        print(f"Face model: {face['path']}")
        print(f"Installed: {'yes' if face['exists'] else 'no'}")
        if face["exists"]:
            print(f"Size: {face['size_bytes']} bytes")
            print(f"SHA-256: {face['sha256']}")
            print(
                f"Checksum matches pinned model: "
                f"{'yes' if face['checksum_ok'] else 'no'}"
            )
        else:
            print("Run `facerater model fetch` once to download and verify it.")
        print(f"Source: {face['url']}")

        appearance = statuses["attractiveness"]
        print()
        print(f"Attractiveness models: {appearance['cache_dir']}")
        print(f"Installed: {'yes' if appearance['ready'] else 'no'}")
        for item in appearance["files"]:
            if item["checksum_ok"]:
                state = "ok"
            elif item["exists"]:
                state = "checksum mismatch"
            else:
                state = "missing"
            print(f"  {item['name']}: {state}")
        if appearance["ready"]:
            print(f"Manifests: {len(appearance['manifests'])}")
        else:
            print(
                "Run `facerater model fetch` to download missing attractiveness models."
            )
    return 0


def cmd_images(args: argparse.Namespace) -> int:
    directory = Path(args.directory).expanduser()
    try:
        files = list_image_files(directory, recursive=bool(args.recursive))
    except NotADirectoryError as exc:
        _error(str(exc))
        return 2
    resolved = directory.resolve()

    if args.json:
        _print_json(
            {
                "directory": str(resolved),
                "recursive": bool(args.recursive),
                "images": [
                    {
                        "name": item.name,
                        "path": str(item.path),
                        "relative_path": str(item.path.relative_to(resolved)),
                        "width": item.width,
                        "height": item.height,
                        "size_bytes": item.size_bytes,
                    }
                    for item in files
                ],
            }
        )
        return 0

    if not files:
        print(f"No image files found in {resolved}")
        if not args.recursive:
            print("(Use --recursive to include subfolders.)")
        return 0

    print(f"Images in {resolved}")
    name_width = max(len(str(item.path.relative_to(resolved))) for item in files)
    for index, item in enumerate(files, start=1):
        relative = str(item.path.relative_to(resolved))
        print(
            f"  {index:>3}. {relative:<{name_width}}  "
            f"{item.dimensions:>10}  {format_size(item.size_bytes):>8}"
        )
    return 0


def cmd_tui(args: argparse.Namespace) -> int:
    try:
        from .tui import run_tui
    except ImportError as exc:
        _error(f"TUI is unavailable on this system: {exc}")
        return 1
    return run_tui()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        _error("interrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
