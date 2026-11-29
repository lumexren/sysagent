"""Desktop context capture (active window, primary selection, clipboard) & launcher helpers."""

from __future__ import annotations

import json
import os
import shutil
import subprocess


def _run_short(cmd: list[str], timeout: float = 1.5) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return ""


def get_active_window_title(timeout: float = 1.5) -> str:
    """Best-effort active window title across Hyprland, Sway, KDE Wayland, and X11."""
    if shutil.which("hyprctl"):
        raw = _run_short(["hyprctl", "activewindow", "-j"], timeout=timeout)
        if raw.startswith("{"):
            try:
                data = json.loads(raw)
                title = str(data.get("title") or "").strip()
                cls = str(data.get("class") or "").strip()
                if title and cls and cls.lower() not in title.lower():
                    return f"{cls}: {title}"[:160]
                if title or cls:
                    return (title or cls)[:160]
            except json.JSONDecodeError:
                pass

    if shutil.which("swaymsg"):
        raw = _run_short(["swaymsg", "-t", "get_tree"], timeout=timeout)
        if raw.startswith("{"):
            try:
                root = json.loads(raw)
                stack = [root]
                while stack:
                    node = stack.pop()
                    if isinstance(node, dict):
                        if node.get("focused") and node.get("name"):
                            return str(node["name"])[:160]
                        stack.extend(node.get("nodes") or [])
                        stack.extend(node.get("floating_nodes") or [])
            except json.JSONDecodeError:
                pass

    if shutil.which("kdotool"):
        out = _run_short(["kdotool", "getactivewindow", "getwindowname"], timeout=timeout)
        if out:
            return out[:160]

    if shutil.which("xdotool"):
        out = _run_short(["xdotool", "getactivewindow", "getwindowname"], timeout=timeout)
        if out:
            return out[:160]

    return ""


def get_primary_selection(max_chars: int = 2500, timeout: float = 1.5) -> str:
    """Read currently highlighted/selected text from Wayland or X11 primary selection."""
    for cmd in (
        ["wl-paste", "--primary", "--no-newline"],
        ["xclip", "-o", "-selection", "primary"],
        ["xsel", "-op"],
    ):
        if shutil.which(cmd[0]):
            out = _run_short(cmd, timeout=timeout)
            if out:
                return out[:max_chars]
    return ""


def get_clipboard_text(max_chars: int = 2500, timeout: float = 1.5) -> str:
    """Read clipboard text from Wayland or X11 clipboard."""
    for cmd in (
        ["wl-paste", "--no-newline"],
        ["xclip", "-o", "-selection", "clipboard"],
        ["xsel", "-ob"],
    ):
        if shutil.which(cmd[0]):
            out = _run_short(cmd, timeout=timeout)
            if out:
                return out[:max_chars]
    return ""


def capture_desktop_context(
    include_selection: bool = True,
    include_window: bool = True,
) -> dict[str, str]:
    """Capture active window & highlighted text before launcher UI steals focus."""
    ctx: dict[str, str] = {}
    if include_window:
        win = get_active_window_title()
        if win:
            ctx["active_window"] = win
    if include_selection:
        sel = get_primary_selection()
        if sel:
            ctx["selection"] = sel
    return ctx


def pick_launcher_ui() -> str | None:
    """Select the preferred desktop launcher UI tool (env override or auto-detect)."""
    override = os.environ.get("SYSAGENT_LAUNCHER", "").strip().lower()
    if override:
        if override == "stdin":
            return None
        if shutil.which(override):
            return override
    for candidate in ("rofi", "wofi", "fuzzel", "kdialog", "zenity"):
        if shutil.which(candidate):
            return candidate
    return None


def prompt_launcher_ui(
    ui_tool: str | None,
    title: str,
    prompt_lbl: str,
    context_hint: str = "",
) -> str | None:
    """Show a desktop quick-input dialog and return the entered text (or None if cancelled)."""
    lbl = f"{prompt_lbl} [{context_hint}]" if context_hint else prompt_lbl
    if ui_tool == "rofi":
        proc = subprocess.run(
            ["rofi", "-dmenu", "-p", lbl, "-l", "0"],
            input="",
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip() if proc.returncode == 0 else None
    if ui_tool == "wofi":
        proc = subprocess.run(
            ["wofi", "--dmenu", "--prompt", lbl, "--lines", "1"],
            input="",
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip() if proc.returncode == 0 else None
    if ui_tool == "fuzzel":
        proc = subprocess.run(
            ["fuzzel", "--dmenu", "--prompt", f"{lbl}: ", "--lines", "0"],
            input="",
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip() if proc.returncode == 0 else None
    if ui_tool == "kdialog":
        proc = subprocess.run(
            ["kdialog", "--title", title, "--inputbox", lbl],
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip() if proc.returncode == 0 else None
    if ui_tool == "zenity":
        proc = subprocess.run(
            ["zenity", "--entry", f"--title={title}", f"--text={lbl}"],
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip() if proc.returncode == 0 else None
    return input("Quick > ").strip()


def format_context_prompt(
    user_prompt: str,
    ctx: dict[str, str],
    clipboard_text: str = "",
) -> str:
    """Expand shorthand commands (!explain, !translate, !fix-sel, !clip) and attach desktop context."""
    raw = (user_prompt or "").strip()
    win = str(ctx.get("active_window") or "").strip()
    sel = str(ctx.get("selection") or "").strip()
    snippet = sel or clipboard_text.strip()

    low = raw.lower()
    if low == "!clip":
        target = clipboard_text.strip() or sel
        body = f"Analyze or fix this clipboard content:\n{target}" if target else raw
    elif low == "!explain":
        body = (
            f"Explain clearly and concisely what this means or does:\n{snippet}"
            if snippet
            else "No text was selected or copied to explain."
        )
    elif low == "!translate":
        body = (
            f"Translate the following text accurately (to Turkish if English, or to English if Turkish):\n{snippet}"
            if snippet
            else "No text was selected or copied to translate."
        )
    elif low == "!fix-sel":
        body = (
            f"Diagnose and fix this error or code snippet:\n{snippet}"
            if snippet
            else "No error or code snippet was selected or copied."
        )
    else:
        body = raw
        if sel:
            body = f"{body}\n\n[Selected Text]\n{sel}"

    if win:
        return f"[Active Window: {win}]\n{body}"
    return body
