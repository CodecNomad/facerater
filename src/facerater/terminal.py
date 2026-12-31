"""Compact terminal presentation for the shared rating result."""

from __future__ import annotations

import os
import shutil
import sys
import textwrap
from typing import Any

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
TEAL = "\033[38;5;80m"
AMBER = "\033[38;5;215m"
WHITE = "\033[38;5;255m"
MUTED = "\033[38;5;245m"

BAR_CELLS = 10


def _color(text: str, code: str, enabled: bool) -> str:
    if not enabled:
        return text
    return f"{code}{text}{RESET}"


def _bar(percent: float, cells: int = BAR_CELLS) -> str:
    clamped = max(0.0, min(100.0, percent))
    filled = int(clamped / 10.0 + 0.5)
    filled = max(0, min(cells, filled))
    return "■" * filled + "□" * (cells - filled)


def _comparison_percent(headline: dict[str, Any]) -> tuple[int, int]:
    look_worse_value = headline.get("people_who_look_worse_percent")
    if look_worse_value is None:
        look_worse_value = headline.get("percentile", 0)
    try:
        look_worse = round(float(look_worse_value or 0.0))
    except (TypeError, ValueError):
        look_worse = 0
    look_worse = max(0, min(100, int(look_worse)))
    look_better_value = headline.get("people_who_look_better_percent")
    if look_better_value is None:
        look_better = 100 - look_worse
    else:
        try:
            look_better = round(float(look_better_value))
        except (TypeError, ValueError):
            look_better = 100 - look_worse
    return max(0, min(100, int(look_better))), look_worse


def _component_line(component: dict[str, Any], label_width: int) -> str:
    label = str(component.get("label") or component.get("id") or "model")
    percentile = component.get("percentile")
    percentile = float(percentile) if percentile is not None else 0.0
    raw = component.get("raw") or {}
    raw_parts = []
    if raw.get("scut") is not None:
        raw_parts.append(f"SCUT {float(raw['scut']):.2f}")
    if raw.get("meb") is not None:
        raw_parts.append(f"MEBeauty {float(raw['meb']):.2f}")
    raw_text = " · ".join(raw_parts)
    return (
        f"  {label:<{label_width}}  {round(percentile):>3}%  "
        f"{_bar(percentile)}  {raw_text}"
    )


def render_result_text(
    result: dict[str, Any],
    *,
    color: bool | None = None,
    width: int | None = None,
    show_notes: bool = True,
) -> str:
    """Render a compact, single-verdict result view."""
    if color is None:
        color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    if width is None:
        width = min(92, max(64, shutil.get_terminal_size((84, 24)).columns - 2))
    lines: list[str] = []
    status = result.get("status")
    headline = result.get("headline")

    if status != "ok" or not headline:
        lines.append(_color("FACERATER", BOLD + TEAL, color))
        lines.append("")
        lines.append("No rating available for this photo.")
        warnings = result.get("warnings") or []
        if warnings:
            lines.append("")
            for warning in warnings:
                message = str(warning.get("message") or "").strip()
                if message:
                    lines.extend(
                        textwrap.wrap(
                            message,
                            width=width - 4,
                            initial_indent="  ! ",
                            subsequent_indent="    ",
                        )
                    )
        return "\n".join(lines)

    header = _color("FACERATER", BOLD + TEAL, color) + _color(
        "  /  FACE RATING", DIM, color
    )
    lines.append(header)
    lines.append(_color("━" * width, MUTED, color))
    lines.append("")

    score = float(headline.get("score") or 0.0)
    score_max = float(headline.get("score_max") or 10.0)
    score_label = f"{score:.2f}".rstrip("0").rstrip(".")
    max_label = f"{score_max:.2f}".rstrip("0").rstrip(".")
    look_better, look_worse = _comparison_percent(headline)
    score_text = _color(score_label, BOLD + WHITE, color)
    max_text = _color(f"out of {max_label}", DIM, color)
    lines.append(f"  Score {score_text} {max_text}")
    lines.append("")

    comparison = (
        f"You look better than {look_worse}% of people and "
        f"worse than {look_better}% of people"
    )
    lines.append(f"  {comparison}")
    bar = _bar(look_worse)
    filled = bar.count("■")
    if color:
        bar = _color("■" * filled, TEAL, True) + _color(
            "□" * (BAR_CELLS - filled), DIM, True
        )
    lines.append(f"  {bar}")
    lines.append("")

    components = result.get("components") or []
    if components:
        lines.append(_color("  MODELS", DIM + BOLD, color))
        label_width = max(
            len(str(item.get("label") or item.get("id") or "model"))
            for item in components
        )
        label_width = min(max(label_width, 12), 24)
        for component in components:
            lines.append(_component_line(component, label_width))
        lines.append("")

    warnings = result.get("warnings") or []
    if warnings and show_notes:
        lines.append(_color("  NOTES", DIM + BOLD, color))
        for warning in warnings:
            message = str(warning.get("message") or "").strip()
            if not message:
                continue
            lines.extend(
                textwrap.wrap(
                    message,
                    width=max(32, width - 6),
                    initial_indent=_color("  • ", AMBER, color),
                    subsequent_indent="    ",
                )
            )
        lines.append("")

    reference = headline.get("reference")
    if reference:
        lines.append(_color(str(reference), DIM, color))
    return "\n".join(lines).rstrip()
