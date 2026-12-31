"""Poster-style annotated images for ratings and photo checks."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

BG = (15, 19, 24)
TRACK = (39, 49, 61)
TEXT = (243, 240, 232)
MUTED = (140, 152, 168)
TEAL = (79, 209, 197)
AMBER = (246, 173, 85)
CORAL = (245, 101, 101)


class OverlayError(RuntimeError):
    """Raised when an annotated image cannot be read or written."""


@lru_cache(maxsize=128)
def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        from matplotlib import get_data_path

        font_path = Path(get_data_path()) / "fonts" / "ttf" / filename
        return ImageFont.truetype(str(font_path), size=size)
    except (ImportError, OSError):
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: Any) -> int:
    return round(draw.textlength(text, font=font))


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and _text_width(draw, candidate, font) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines or [""]


def _format_number(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _load_photo(photo_path: str | Path) -> Image.Image:
    try:
        with Image.open(photo_path) as source:
            return ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise OverlayError(
            f"Could not read {photo_path} for annotation: {exc}"
        ) from exc


def _save_canvas(canvas: Image.Image, output_path: str | Path) -> Path:
    target = Path(output_path).expanduser()
    suffix = target.suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".png", ".webp"):
        raise OverlayError(
            f"Unsupported output extension for {target}. Use .png, .jpg, .jpeg, or .webp."
        )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if suffix in (".jpg", ".jpeg"):
            canvas.save(target, format="JPEG", quality=95, subsampling=0)
        elif suffix == ".webp":
            canvas.save(target, format="WEBP", quality=95)
        else:
            canvas.save(target, format="PNG")
    except OSError as exc:
        raise OverlayError(f"Could not write annotated image {target}: {exc}") from exc
    return target


def _draw_footer(
    draw: ImageDraw.ImageDraw,
    width: int,
    margin: int,
    total_h: int,
    *,
    text: str,
) -> None:
    tiny_font = _load_font(14)
    draw.line((margin, total_h - 46, width - margin, total_h - 46), fill=TRACK, width=1)
    draw.text((margin, total_h - 30), text, font=tiny_font, fill=MUTED)


def annotate_appearance_poster(
    photo_path: str | Path,
    output_path: str | Path,
    result: dict[str, Any],
) -> Path:
    """Write a minimal face rating poster: score, photo, merged comparison."""
    headline = result.get("headline")
    if not headline:
        raise OverlayError("Cannot annotate without a headline result.")
    source_image = _load_photo(photo_path)

    width = 1080
    margin = 48
    content_w = width - 2 * margin
    header_h = 220
    photo_h = 1080
    footer_h = 148

    draw = ImageDraw.Draw(Image.new("RGB", (width, 10), BG))
    title_font = _load_font(30, bold=True)
    label_font = _load_font(15, bold=True)
    score_font = _load_font(128, bold=True)
    score_suffix_font = _load_font(36, bold=True)
    compare_font = _load_font(22, bold=True)

    total_h = header_h + photo_h + footer_h
    canvas = Image.new("RGB", (width, total_h), BG)
    draw = ImageDraw.Draw(canvas)

    draw.rectangle((0, 0, width, header_h), fill=BG)
    draw.text((margin, 32), "FACERATER", font=title_font, fill=TEAL)
    draw.text(
        (width - margin, 42),
        "FACE RATING",
        font=label_font,
        fill=MUTED,
        anchor="ra",
    )
    score = float(headline.get("score") or 0.0)
    score_max = float(headline.get("score_max") or 10.0)
    score_text = _format_number(score)
    max_label = _format_number(score_max)
    baseline_y = 188
    draw.text((margin, baseline_y), score_text, font=score_font, fill=TEXT, anchor="ls")
    score_w = _text_width(draw, score_text, score_font)
    draw.text(
        (margin + score_w + 14, baseline_y),
        f"/ {max_label}",
        font=score_suffix_font,
        fill=MUTED,
        anchor="ls",
    )
    draw.line((0, header_h - 1, width, header_h - 1), fill=TRACK, width=1)

    photo = ImageOps.fit(
        source_image,
        (width, photo_h),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )
    canvas.paste(photo, (0, header_h))
    draw.line((0, header_h + photo_h, width, header_h + photo_h), fill=TRACK, width=1)

    percentile = int(headline.get("percentile") or 0)
    look_worse_value = headline.get("people_who_look_worse_percent")
    look_worse = int(look_worse_value) if look_worse_value is not None else percentile
    look_better_value = headline.get("people_who_look_better_percent")
    look_better = (
        int(look_better_value) if look_better_value is not None else 100 - look_worse
    )
    look_better = max(0, min(100, look_better))
    look_worse = max(0, min(100, look_worse))

    y = header_h + photo_h + 44
    comparison_text = (
        f"You look better than {look_worse}% of people and "
        f"worse than {look_better}% of people"
    )
    draw.text(
        (width // 2, y), comparison_text, font=compare_font, fill=TEXT, anchor="ma"
    )
    y += 44
    cell_gap = 8
    cell_w = (content_w - 9 * cell_gap) / 10.0
    filled = max(0, min(10, int(look_worse / 10.0 + 0.5)))
    for index in range(10):
        left = round(margin + index * (cell_w + cell_gap))
        right = round(margin + (index + 1) * cell_w + index * cell_gap)
        draw.rounded_rectangle(
            (left, y, right, y + 18),
            radius=5,
            fill=TEAL if index < filled else TRACK,
        )
    return _save_canvas(canvas, output_path)


def annotate_check_photo(
    photo_path: str | Path,
    output_path: str | Path,
    *,
    headline: str,
    detail: str,
    notes: list[str] | tuple[str, ...] = (),
    accent: tuple[int, int, int] = TEAL,
) -> Path:
    """Write a simple photo-check card with a headline and notes."""
    source_image = _load_photo(photo_path)
    width = 1080
    margin = 48
    content_w = width - 2 * margin
    photo_h = 1080
    draw = ImageDraw.Draw(Image.new("RGB", (width, 10), BG))
    title_font = _load_font(30, bold=True)
    subtitle_font = _load_font(15, bold=True)
    headline_font = _load_font(44, bold=True)
    detail_font = _load_font(22)
    note_font = _load_font(18)
    label_font = _load_font(15, bold=True)

    detail_lines = (
        _wrap(draw, detail.strip(), detail_font, content_w - 28)
        if detail.strip()
        else []
    )
    header_h = max(220, 150 + len(detail_lines) * 30 + 24)
    wrapped_notes: list[list[str]] = []
    for note in notes:
        if note.strip():
            wrapped_notes.append(_wrap(draw, note.strip(), note_font, content_w - 24))
    notes_h = 0
    if wrapped_notes:
        notes_h = 34 + sum(len(lines) * 26 + 12 for lines in wrapped_notes)
    body_h = 36 + (26 + notes_h if wrapped_notes else 0) + 24 + 46
    total_h = header_h + photo_h + body_h
    canvas = Image.new("RGB", (width, total_h), BG)
    draw = ImageDraw.Draw(canvas)

    draw.rectangle((0, 0, width, header_h), fill=BG)
    draw.text((margin, 32), "FACERATER", font=title_font, fill=TEAL)
    draw.text(
        (width - margin, 42),
        "PHOTO CHECK",
        font=subtitle_font,
        fill=MUTED,
        anchor="ra",
    )
    accent_y1 = header_h - 34
    draw.rounded_rectangle((margin, 86, margin + 8, accent_y1), radius=4, fill=accent)
    draw.text((margin + 28, 82), headline, font=headline_font, fill=TEXT)
    detail_y = 144
    for line in detail_lines:
        draw.text((margin + 28, detail_y), line, font=detail_font, fill=MUTED)
        detail_y += 30
    draw.line((0, header_h - 1, width, header_h - 1), fill=TRACK, width=1)

    photo = ImageOps.fit(
        source_image,
        (width, photo_h),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )
    canvas.paste(photo, (0, header_h))
    draw.line((0, header_h + photo_h, width, header_h + photo_h), fill=TRACK, width=1)

    y = header_h + photo_h + 36
    if wrapped_notes:
        draw.text((margin, y), "NOTES", font=label_font, fill=MUTED)
        y += 34
        for lines in wrapped_notes:
            draw.ellipse((margin, y + 9, margin + 8, y + 17), fill=AMBER)
            for line in lines:
                draw.text((margin + 24, y), line, font=note_font, fill=TEXT)
                y += 26
            y += 12

    _draw_footer(draw, width, margin, total_h, text="FACERATER  ·  photo check")
    return _save_canvas(canvas, output_path)
