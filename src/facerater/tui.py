"""Full-screen curses interface for facerater.

The TUI is a thin front end: it collects a photo, runs the normal CLI with
``--json``, and shows the compact rating result.
"""

from __future__ import annotations

import copy
import curses
import json
import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .appearance import appearance_model_status
from .files import format_size, list_image_files
from .model_store import model_status
from .terminal import render_result_text


class Field:
    """One form row. Kept simple so builders can be tested without curses."""

    def __init__(
        self,
        key: str,
        label: str,
        kind: str,
        value: Any,
        *,
        required: bool = False,
        help: str = "",
    ) -> None:
        self.key = key
        self.label = label
        self.kind = kind
        self.value = value
        self.required = required
        self.help = help


RATE_TEMPLATE: tuple[Field, ...] = (
    Field(
        "front",
        "Front photo",
        "text",
        "",
        required=True,
        help="Required: choose a clear, front-facing photo from the list",
    ),
    Field(
        "annotate",
        "Annotated poster",
        "bool",
        True,
        help="Create <front-photo-name>_rated.png next to the front photo",
    ),
)

_INPUT_KEYS = {"front"}


@dataclass(frozen=True)
class PickerItem:
    kind: str  # manual | up | dir | image
    label: str
    detail: str = ""
    path: Path | None = None


def default_fields(template: tuple[Field, ...]) -> list[Field]:
    return [copy.copy(field) for field in template]


def _as_dict(fields: list[Field]) -> dict[str, Any]:
    return {field.key: field.value for field in fields}


def _models_ready() -> bool:
    face = model_status()
    appearance = appearance_model_status()
    return bool(face.get("checksum_ok")) and bool(appearance.get("ready"))


def model_fetch_args() -> list[str]:
    """Return the model fetch command, forcing replacement of corrupt files."""
    face = model_status()
    appearance = appearance_model_status()
    bad_face = bool(face.get("exists")) and not bool(face.get("checksum_ok"))
    bad_appearance = any(
        bool(item.get("exists")) and not bool(item.get("checksum_ok"))
        for item in appearance.get("files", [])
    )
    args = ["model", "fetch"]
    if bad_face or bad_appearance:
        args.append("--force")
    return args


def build_rate_args(fields: list[Field]) -> list[str]:
    values = _as_dict(fields)
    args = ["rate", "--front", str(values["front"]).strip()]
    if values.get("annotate"):
        args.append("--annotate")
    args.append("--json")
    return args


def validate_form(fields: list[Field]) -> str | None:
    for field in fields:
        if field.kind != "text":
            continue
        value = str(field.value).strip()
        if field.required and not value:
            return f"{field.label} is required."
        if (
            field.key in _INPUT_KEYS
            and value
            and not Path(value).expanduser().is_file()
        ):
            return f"{field.label} not found: {value}"
    return None


def build_picker_items(directory: Path) -> tuple[list[PickerItem], str | None]:
    """Build the file-picker rows for one folder."""
    items: list[PickerItem] = [PickerItem("manual", "Type a path manually...")]
    if directory.parent != directory:
        items.append(
            PickerItem(
                "up", ".. (parent folder)", str(directory.parent), directory.parent
            )
        )

    error: str | None = None
    try:
        entries = list(directory.iterdir())
    except OSError as exc:
        entries = []
        error = str(exc)

    directories = sorted(
        (
            entry
            for entry in entries
            if entry.is_dir() and not entry.name.startswith(".")
        ),
        key=lambda entry: entry.name.lower(),
    )
    for entry in directories:
        items.append(PickerItem("dir", f"{entry.name}/", "folder", entry))

    if error is None:
        for info in list_image_files(directory, recursive=False):
            items.append(
                PickerItem(
                    "image",
                    info.name,
                    f"{info.dimensions}, {format_size(info.size_bytes)}",
                    info.path,
                )
            )
    return items, error


def _picker_value(path: Path) -> str:
    """Prefer a path relative to the launch folder, otherwise absolute."""
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path.resolve())


def format_result(
    mode: str,
    code: int,
    stdout: str,
    stderr: str,
    *,
    show_notes: bool = True,
) -> str:
    """Turn a CLI --json run or model command output into display text."""
    if mode == "rate" and stdout.strip():
        try:
            report = json.loads(stdout)
        except (json.JSONDecodeError, ValueError):
            report = None
        if isinstance(report, dict) and isinstance(report.get("result"), dict):
            text = render_result_text(
                report["result"], color=False, show_notes=show_notes
            )
            if code != 0:
                text += f"\n\n(Exit code {code}.)"
            return text

    parts: list[str] = []
    if code != 0:
        parts.append(f"The command failed (exit {code}).")
    if stdout.strip():
        parts.append(stdout.strip())
    if stderr.strip():
        message = stderr.strip()
        if message.startswith("facerater: error:"):
            message = message.split("facerater: error:", 1)[1].strip()
        parts.append(message)
    if not parts:
        parts.append("No output.")
    return "\n\n".join(parts)


def run_cli(args: list[str]) -> tuple[int, str, str]:
    """Run the ordinary CLI in a child process so curses stays responsive."""
    command = [sys.executable, "-m", "facerater.cli", *args]
    env = os.environ.copy()
    env.setdefault("ESCDELAY", "25")
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=600,
            env=env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, "", str(exc)
    return proc.returncode, proc.stdout, proc.stderr


class _Tui:
    def __init__(self, screen: Any) -> None:
        self.screen = screen
        self.view = "form"  # form | picker | result

        self.fields: list[Field] = default_fields(RATE_TEMPLATE)
        self.form_index = 0
        self.editing = False
        self.edit_buffer = ""
        self.form_error = ""

        self.picker_field_index = 0
        self.picker_dir = Path.cwd()
        self.picker_items: list[PickerItem] = []
        self.picker_index = 0
        self.picker_scroll = 0
        self.picker_error: str | None = None

        self.result_title = ""
        self.result_text = ""
        self.result_scroll = 0
        self.result_back = "form"
        self.result_notes_visible = False
        self.result_source: tuple[str, int, str, str] | None = None

        self.has_color = curses.has_colors()
        if self.has_color:
            curses.start_color()
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_CYAN, -1)
            curses.init_pair(2, curses.COLOR_GREEN, -1)
            curses.init_pair(3, curses.COLOR_YELLOW, -1)
            curses.init_pair(4, curses.COLOR_RED, -1)
            curses.init_pair(5, curses.COLOR_MAGENTA, -1)

    def color(self, pair: int, extra: int = 0) -> int:
        return (curses.color_pair(pair) if self.has_color else 0) | extra

    def _add(self, y: int, x: int, text: str, attr: int = 0) -> None:
        height, width = self.screen.getmaxyx()
        if y < 0 or y >= height or x < 0 or x >= width:
            return
        try:
            self.screen.addnstr(y, x, text, max(0, width - x - 1), attr)
        except curses.error:
            pass

    def _page_lines(self, text: str, width: int) -> list[str]:
        lines: list[str] = []
        for raw in text.splitlines():
            if not raw:
                lines.append("")
                continue
            wrapped = textwrap.wrap(
                raw,
                width=max(20, width),
                replace_whitespace=False,
                drop_whitespace=True,
                break_long_words=True,
                break_on_hyphens=False,
            )
            lines.extend(wrapped or [""])
        return lines or [""]

    def run(self) -> int:
        curses.noecho()
        curses.cbreak()
        self.screen.keypad(True)
        curses.curs_set(0)
        os.environ.setdefault("ESCDELAY", "25")
        self._draw()
        while True:
            key = self.screen.get_wch()
            if key == curses.KEY_RESIZE:
                self._draw()
                continue
            if self.view == "form":
                if not self._handle_form(key):
                    return 0
            elif self.view == "picker":
                if not self._handle_picker(key):
                    return 0
            else:
                if not self._handle_result(key):
                    return 0
            self._draw()

    def _form_items(self) -> list[Field | str]:
        return [*self.fields, "run"]

    def _handle_form(self, key: Any) -> bool:
        if self.editing:
            return self._handle_edit(key)
        if key in ("q", "Q", 27):
            return False
        items = self._form_items()
        if key in (curses.KEY_UP, curses.KEY_BTAB):
            self.form_index = (self.form_index - 1) % len(items)
        elif key in (curses.KEY_DOWN, "\t"):
            self.form_index = (self.form_index + 1) % len(items)
        elif key in ("\n", "\r", curses.KEY_ENTER, " "):
            self._activate_form_item()
        elif key in (curses.KEY_LEFT, curses.KEY_RIGHT):
            self._change_value(-1 if key == curses.KEY_LEFT else 1)
        return True

    def _activate_form_item(self) -> None:
        items = self._form_items()
        item = items[self.form_index]
        if item == "run":
            self._run_form()
        elif isinstance(item, Field):
            if item.kind == "text":
                self._open_picker(self.form_index)
            elif item.kind == "bool":
                item.value = not bool(item.value)

    def _change_value(self, delta: int) -> None:
        items = self._form_items()
        item = items[self.form_index]
        if not isinstance(item, Field):
            return
        if item.kind == "bool":
            item.value = not bool(item.value)

    def _handle_edit(self, key: Any) -> bool:
        if key in (curses.KEY_RESIZE,):
            return True
        if key in ("\n", "\r", curses.KEY_ENTER):
            item = self._form_items()[self.form_index]
            if isinstance(item, Field):
                item.value = self.edit_buffer.strip()
            self.editing = False
            self.edit_buffer = ""
            return True
        if key == 27:
            self.editing = False
            self.edit_buffer = ""
            return True
        if key in (curses.KEY_BACKSPACE, 127, 8):
            self.edit_buffer = self.edit_buffer[:-1]
        elif key in (21, "\x15"):
            self.edit_buffer = ""
        elif isinstance(key, str) and key.isprintable():
            self.edit_buffer += key
        return True

    def _run_form(self) -> None:
        self.form_error = validate_form(self.fields)
        if self.form_error:
            return
        if not _models_ready():
            self._show_running("Downloading models...")
            code, stdout, stderr = run_cli(model_fetch_args())
            if code != 0:
                self.result_title = "Models"
                self.result_source = None
                self.result_text = format_result("model", code, stdout, stderr)
                self._enter_result("form")
                return
        args = build_rate_args(self.fields)
        self._show_running("Reading the photo and building the rating...")
        code, stdout, stderr = run_cli(args)
        self.result_title = "Rating"
        self.result_notes_visible = False
        self.result_source = ("rate", code, stdout, stderr)
        self.result_text = format_result("rate", code, stdout, stderr, show_notes=False)
        self._enter_result("form")

    def _open_picker(self, field_index: int) -> None:
        field = self.fields[field_index]
        value = str(field.value).strip()
        directory = Path.cwd()
        if value:
            candidate = Path(value).expanduser()
            parent = candidate.parent if candidate.parent != Path("") else Path.cwd()
            if parent.is_dir():
                directory = parent
        self.picker_field_index = field_index
        self._load_picker(directory)
        self.view = "picker"

    def _load_picker(self, directory: Path) -> None:
        try:
            directory = directory.expanduser().resolve()
        except OSError:
            directory = Path.cwd().resolve()
        items, error = build_picker_items(directory)
        self.picker_dir = directory
        self.picker_items = items
        self.picker_index = 0
        self.picker_scroll = 0
        self.picker_error = error

    def _manual_from_picker(self) -> None:
        self.view = "form"
        self.form_index = self.picker_field_index
        field = self.fields[self.picker_field_index]
        self.editing = True
        self.edit_buffer = str(field.value)
        self.form_error = ""

    def _handle_picker(self, key: Any) -> bool:
        items = self.picker_items
        if key in ("q", "Q"):
            return False
        if key == 27:
            self.view = "form"
            return True
        if key in (curses.KEY_UP, "k"):
            self.picker_index = (self.picker_index - 1) % len(items)
        elif key in (curses.KEY_DOWN, "j"):
            self.picker_index = (self.picker_index + 1) % len(items)
        elif key == curses.KEY_PPAGE:
            self.picker_index = max(0, self.picker_index - 8)
        elif key == curses.KEY_NPAGE:
            self.picker_index = min(len(items) - 1, self.picker_index + 8)
        elif key == curses.KEY_HOME:
            self.picker_index = 0
        elif key == curses.KEY_END:
            self.picker_index = len(items) - 1
        elif key in (curses.KEY_BACKSPACE, 127, 8, curses.KEY_LEFT):
            parent = self.picker_dir.parent
            if parent != self.picker_dir:
                self._load_picker(parent)
        elif key in ("t", "T"):
            self._manual_from_picker()
        elif key in ("\n", "\r", curses.KEY_ENTER, " "):
            item = items[self.picker_index]
            if item.kind == "manual":
                self._manual_from_picker()
            elif item.kind in ("up", "dir") and item.path is not None:
                self._load_picker(item.path)
            elif item.kind == "image" and item.path is not None:
                self.fields[self.picker_field_index].value = _picker_value(item.path)
                self.view = "form"
                self.form_index = self.picker_field_index
        return True

    def _enter_result(self, back: str) -> None:
        self.result_scroll = 0
        self.result_back = back
        self.view = "result"
        curses.curs_set(0)

    def _handle_result(self, key: Any) -> bool:
        if key in ("q", "Q"):
            return False
        if key in ("b", "B"):
            self.view = self.result_back
            if self.view == "form":
                self.form_error = ""
            return True
        if key in ("n", "N") and self.result_source is not None:
            self.result_notes_visible = not self.result_notes_visible
            self.result_text = format_result(
                *self.result_source, show_notes=self.result_notes_visible
            )
            return True
        if key in (curses.KEY_UP, "k"):
            self.result_scroll = max(0, self.result_scroll - 1)
        elif key in (curses.KEY_DOWN, "j"):
            self.result_scroll += 1
        elif key == curses.KEY_HOME:
            self.result_scroll = 0
        elif key == curses.KEY_END:
            self.result_scroll = 10**9
        return True

    def _show_running(self, message: str) -> None:
        self.screen.erase()
        height, width = self.screen.getmaxyx()
        self._add(
            height // 2,
            max(2, (width - len(message)) // 2),
            message,
            self.color(1, curses.A_BOLD),
        )
        self.screen.refresh()

    def _draw(self) -> None:
        self.screen.erase()
        height, width = self.screen.getmaxyx()
        if height < 16 or width < 60:
            self._add(
                0,
                1,
                "Terminal too small: resize to at least 60x16.",
                self.color(4, curses.A_BOLD),
            )
            self.screen.refresh()
            return
        if self.view == "form":
            self._draw_form(height, width)
        elif self.view == "picker":
            self._draw_picker(height, width)
        else:
            self._draw_result(height, width)
        self.screen.refresh()

    def _draw_header(self, width: int, right_text: str = "") -> None:
        self._add(0, 0, " " * (width - 1), self.color(1, curses.A_REVERSE))
        self._add(0, 2, " FACERATER ", self.color(1, curses.A_REVERSE | curses.A_BOLD))
        if right_text:
            x = max(2, width - len(right_text) - 3)
            self._add(
                0,
                x,
                right_text,
                self.color(1, curses.A_REVERSE | curses.A_BOLD),
            )
        self._add(1, 2, "━" * (width - 4), curses.A_DIM)

    def _draw_form(self, height: int, width: int) -> None:
        self._draw_header(width, "RATE A PHOTO")
        label_width = 20
        value_x = 4 + label_width + 2
        max_value = max(10, width - value_x - 2)
        items = self._form_items()
        start_y = 4
        editing_item: Field | None = None
        editing_row = 0
        for index, item in enumerate(items):
            y = start_y + index
            selected = index == self.form_index
            if isinstance(item, Field):
                display = str(item.value) if str(item.value) else "— choose a file —"
                self._add(
                    y,
                    4,
                    f"{'▸' if selected else ' '} {item.label}",
                    self.color(1, curses.A_BOLD) if selected else curses.A_DIM,
                )
                if selected and self.editing:
                    editing_item = item
                    editing_row = y
                    visible = self.edit_buffer[-max_value:]
                    self._add(y, value_x, visible, self.color(3, curses.A_BOLD))
                else:
                    self._add(
                        y,
                        value_x,
                        display,
                        self.color(2, curses.A_BOLD)
                        if selected
                        else (self.color(2) if str(item.value) else curses.A_DIM),
                    )
            else:
                attr = (
                    self.color(1, curses.A_REVERSE | curses.A_BOLD)
                    if selected
                    else self.color(2, curses.A_BOLD)
                )
                self._add(y, 4 + label_width, "  Rate  ", attr)

        selected_item = items[self.form_index]
        if isinstance(selected_item, Field):
            help_text = selected_item.help
        else:
            help_text = "Creates the rating and annotated poster."
        y = start_y + len(items) + 1
        self._add(y, 4, "─" * (width - 8), curses.A_DIM)
        y += 1
        for line in self._page_lines(help_text, width - 10):
            self._add(y, 4, line, curses.A_DIM)
            y += 1
        if self.form_error:
            y += 1
            self._add(y, 4, f"! {self.form_error}", self.color(4, curses.A_BOLD))

        footer_y = height - 2
        if self.editing:
            self._add(
                footer_y,
                4,
                "Type a path  ·  Enter: save  ·  Esc: cancel  ·  Ctrl-U: clear",
                curses.A_DIM,
            )
        else:
            self._add(
                footer_y,
                4,
                "Up/Down: move  ·  Enter/Space: choose/toggle/run  ·  Esc/q: quit",
                curses.A_DIM,
            )
            self._add(
                height - 1,
                4,
                "Local attractiveness models  ·  photos stay on this machine",
                curses.A_DIM,
            )
        if editing_item is not None:
            curses.curs_set(1)
            visible = self.edit_buffer[-max_value:]
            cursor_x = value_x + min(len(visible), max_value - 1)
            cursor_x = min(cursor_x, width - 2)
            try:
                self.screen.move(editing_row, cursor_x)
            except curses.error:
                pass
        else:
            curses.curs_set(0)

    def _draw_picker(self, height: int, width: int) -> None:
        field = self.fields[self.picker_field_index]
        self._draw_header(width, f"CHOOSE {field.label.upper()}")
        directory_text = str(self.picker_dir)
        if len(directory_text) > width - 8:
            directory_text = "…" + directory_text[-(width - 11) :]
        self._add(2, 4, "PATH", curses.A_DIM)
        self._add(2, 10, directory_text, self.color(3))
        self._add(3, 4, "─" * (width - 8), curses.A_DIM)
        if self.picker_error:
            self._add(
                4, 4, f"! Could not open folder: {self.picker_error}", self.color(4)
            )

        top = 5
        footer_space = 4
        visible = max(1, height - top - footer_space)
        if self.picker_index < self.picker_scroll:
            self.picker_scroll = self.picker_index
        elif self.picker_index >= self.picker_scroll + visible:
            self.picker_scroll = self.picker_index - visible + 1
        max_scroll = max(0, len(self.picker_items) - visible)
        self.picker_scroll = max(0, min(self.picker_scroll, max_scroll))

        for row in range(visible):
            index = self.picker_scroll + row
            if index >= len(self.picker_items):
                break
            item = self.picker_items[index]
            selected = index == self.picker_index
            text = f"{'▸' if selected else ' '} {item.label}"
            if item.detail:
                text += f"   {item.detail}"
            if selected:
                text = text[: width - 6].ljust(width - 6)
                attr = curses.A_REVERSE | curses.A_BOLD
            else:
                attr = 0
            self._add(top + row, 4, text, attr)

        has_images = any(item.kind == "image" for item in self.picker_items)
        if not has_images:
            self._add(
                height - footer_space,
                4,
                "No images here. Open a folder or press t to type a path.",
                self.color(3),
            )
        position = f"{self.picker_index + 1} / {len(self.picker_items)}"
        self._add(height - 2, 4, position, curses.A_DIM)
        self._add(
            height - 1,
            4,
            "Up/Down: move  ·  Enter: open/select  ·  Backspace: parent  ·  t: path  ·  Esc: cancel",
            curses.A_DIM,
        )

    def _draw_result(self, height: int, width: int) -> None:
        self._draw_header(width, self.result_title.upper())
        lines = self._page_lines(self.result_text, width - 8)
        visible = max(1, height - 6)
        max_scroll = max(0, len(lines) - visible)
        self.result_scroll = max(0, min(self.result_scroll, max_scroll))
        for row in range(visible):
            index = self.result_scroll + row
            if index >= len(lines):
                break
            self._add(3 + row, 2, lines[index])
        progress = (
            f"{self.result_scroll + 1}-"
            f"{min(len(lines), self.result_scroll + visible)} / {len(lines)}"
        )
        notes_key = "n: hide notes" if self.result_notes_visible else "n: notes"
        self._add(
            height - 2,
            4,
            f"Up/Down scroll  ·  {notes_key}  ·  b back  ·  q quit",
            curses.A_DIM,
        )
        self._add(height - 1, 4, progress, curses.A_DIM)


def run_tui() -> int:
    """Launch the interactive curses UI. Returns a process exit code."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(
            "facerater tui: an interactive terminal is required. Use `scripts/run.sh` "
            "in a terminal, or use the non-interactive CLI (`check` / `rate`).",
            file=sys.stderr,
        )
        return 2
    if not os.environ.get("TERM"):
        os.environ["TERM"] = "xterm-256color"
    try:
        return int(curses.wrapper(lambda screen: _Tui(screen).run()))
    except KeyboardInterrupt:
        return 130
    except (curses.error, OSError) as exc:
        print(f"facerater tui: could not start the curses UI: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(run_tui())
