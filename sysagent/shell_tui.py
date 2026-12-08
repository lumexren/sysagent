"""Agentic interactive terminal UI (antigravity-cli style) for SysAgent."""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

SLASH_COMMANDS: dict[str, str] = {
    "/plan": "Toggle read-only Plan mode (or press Shift+Tab)",
    "/model": "Show or switch active model (/model local-mind|argon|flash|auto)",
    "/compact": "Summarize and start a compacted session",
    "/diff": "Show syntax-highlighted git diff in current directory",
    "/undo": "Revert the last turn/batch file changes",
    "/inbox": "Review pending Brain questions and Evolve proposals",
    "/screen": "Capture and analyze screen locally via multimodal GGUF",
    "/brief": "Show Cortex daily system & cognitive health brief",
    "/macros": "List saved & habit-synthesized workflow macros",
    "/run": "Execute a named workflow macro (/run <name>)",
    "/policy": "Manage contextual safety policies (/policy list|add|delete)",
    "/sessions": "List recent saved chat sessions",
    "/resume": "Resume an earlier session by id or topic",
    "/new": "Start a fresh chat session",
    "/reset": "Clear current session history and start fresh",
    "/paste": "Send clipboard content as a multi-line prompt (!clip)",
    "/status": "Show daemon & system health",
    "/doctor": "Run full system & component diagnostics",
    "/digest": "Show daily system & brain digest",
    "/live": "Show live daemon, brain thoughts & evolve activity",
    "/fix": "Analyze last failed terminal command",
    "/prompts": "Show prompt registry status",
    "/local": "Show local self-trained model status",
    "/neural": "Neural engine status, train, or pulse <query>",
    "/clear": "Clear terminal screen",
    "/help": "Show all shell commands and shortcuts",
    "/exit": "Quit shell",
}

_MODES = ("smart", "plan", "auto")
_GIT_CACHE: dict[str, tuple[float, str]] = {}


@dataclass
class ShellState:
    """Mutable session state for the interactive agentic shell."""

    agent_name: str
    session_id: str
    cwd: Path
    pinned_model: str | None = None
    mode: str = "smart"
    cortex_flow: str = "normal"
    turns: int = 0
    last_elapsed_s: float = 0.0

    def cycle_mode(self) -> str:
        """Cycle through smart -> plan -> auto -> smart."""
        idx = _MODES.index(self.mode) if self.mode in _MODES else 0
        self.mode = _MODES[(idx + 1) % len(_MODES)]
        return self.mode

    def apply_mode_prefix(self, prompt: str) -> str:
        """Prepend read-only planning instructions when in Plan mode."""
        if self.mode == "plan":
            return (
                "[PLAN MODE — READ-ONLY: Do not edit files or run mutating commands. "
                "Inspect and propose a clear step-by-step plan for user approval.]\n\n"
                + prompt
            )
        return prompt


def short_cwd(cwd: Path) -> str:
    """Format working directory with ~ shorthand."""
    home = Path.home()
    try:
        rel = cwd.relative_to(home)
        return "~" if str(rel) == "." else f"~/{rel}"
    except ValueError:
        return str(cwd)


def get_git_status_badge(cwd: Path) -> str:
    """Return a short cached git branch + dirty `*` indicator for `cwd`."""
    key = str(cwd)
    now = time.monotonic()
    cached = _GIT_CACHE.get(key)
    if cached and (now - cached[0]) < 1.5:
        return cached[1]
    badge = ""
    try:
        br = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=0.5,
        )
        if br.returncode == 0 and br.stdout.strip():
            branch = br.stdout.strip()
            st = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=0.5,
            )
            dirty = "*" if (st.returncode == 0 and bool(st.stdout.strip())) else ""
            badge = f"{branch}{dirty}"
    except Exception:
        badge = ""
    _GIT_CACHE[key] = (now, badge)
    return badge


def format_toolbar_fragments(state: ShellState) -> list[tuple[str, str]]:
    """Build styled prompt_toolkit bottom toolbar fragments."""
    mode_styles = {
        "smart": "bg:#1f6feb fg:#ffffff bold",
        "plan": "bg:#d29922 fg:#000000 bold",
        "auto": "bg:#238636 fg:#ffffff bold",
    }
    m_style = mode_styles.get(state.mode, "bg:#444444 fg:#ffffff bold")
    model_lbl = state.pinned_model or "auto"
    git_badge = get_git_status_badge(state.cwd)
    cwd_lbl = short_cwd(state.cwd) + (f" ({git_badge})" if git_badge else "")
    frags: list[tuple[str, str]] = [
        (m_style, f" {state.mode.upper()} "),
        ("bg:#22272e fg:#79c0ff", f" model:{model_lbl} "),
        ("bg:#22272e fg:#adbac7", f" {cwd_lbl} "),
        ("bg:#22272e fg:#8ddb8c", f" flow:{state.cortex_flow} "),
        ("bg:#22272e fg:#768390", f" turns:{state.turns} "),
    ]
    if state.last_elapsed_s > 0:
        frags.append(("bg:#22272e fg:#768390", f" {state.last_elapsed_s:.1f}s "))
    frags.append(("bg:#22272e fg:#6e7681", " | Shift+Tab: mode  Alt+Enter: newline  /help "))
    return frags


try:
    from prompt_toolkit.completion import Completer, Completion
except Exception:  # pragma: no cover
    Completer = object  # type: ignore[assignment,misc]
    Completion = None  # type: ignore[assignment,misc]


class SysAgentCompleter(Completer):  # type: ignore[valid-type,misc]
    """Interactive slash-command, model-alias, and `@path` file completer."""

    def __init__(
        self,
        get_cwd: Callable[[], Path],
        model_aliases: dict[str, str] | None = None,
    ) -> None:
        self._get_cwd = get_cwd
        self._model_aliases = dict(model_aliases or {})

    def get_completions(self, document: Any, complete_event: Any):  # type: ignore[override]
        if Completion is None:
            return
        text = document.text_before_cursor
        if text.startswith("/model "):
            partial = text[len("/model ") :].strip().lower()
            candidates = [("auto", "adaptive routing")] + [
                (alias, target) for alias, target in self._model_aliases.items()
            ]
            for name, meta in candidates:
                if name.lower().startswith(partial):
                    yield Completion(name, start_position=-len(partial), display_meta=meta)
            return

        if text.startswith("/") and " " not in text:
            for cmd, desc in SLASH_COMMANDS.items():
                if cmd.startswith(text.lower()):
                    yield Completion(cmd, start_position=-len(text), display_meta=desc)
            return

        at_idx = text.rfind("@")
        if at_idx != -1 and (at_idx == 0 or text[at_idx - 1].isspace()):
            frag = text[at_idx + 1 :]
            if " " in frag:
                return
            cwd = self._get_cwd()
            try:
                if "/" in frag:
                    parent_rel, prefix = frag.rsplit("/", 1)
                    base = (cwd / parent_rel).expanduser() if not parent_rel.startswith("~") else Path(parent_rel).expanduser()
                    pfx_dir = parent_rel + "/"
                else:
                    base = cwd
                    prefix = frag
                    pfx_dir = ""
                if not base.is_dir():
                    return
                entries = sorted(base.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
                count = 0
                for ent in entries:
                    if ent.name.startswith(".") and not prefix.startswith("."):
                        continue
                    if not ent.name.lower().startswith(prefix.lower()):
                        continue
                    rel = f"{pfx_dir}{ent.name}{'/' if ent.is_dir() else ''}"
                    meta = "dir" if ent.is_dir() else f"{ent.stat().st_size} B"
                    yield Completion(rel, start_position=-len(frag), display_meta=meta)
                    count += 1
                    if count >= 25:
                        break
            except Exception:
                return


def create_shell_session(
    state: ShellState,
    history_path: Path,
    model_aliases: dict[str, str] | None = None,
) -> Any | None:
    """Create a configured prompt_toolkit PromptSession, or None if unavailable."""
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
        from prompt_toolkit.formatted_text import FormattedText
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.styles import Style
    except Exception:
        return None

    history_path.parent.mkdir(parents=True, exist_ok=True)
    kb = KeyBindings()

    @kb.add("s-tab")
    def _cycle_mode(event: Any) -> None:
        state.cycle_mode()
        event.app.invalidate()

    @kb.add("escape", "enter")
    def _newline(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    @kb.add("enter")
    def _accept(event: Any) -> None:
        event.current_buffer.validate_and_handle()

    style = Style.from_dict(
        {
            "completion-menu.completion": "bg:#22272e #adbac7",
            "completion-menu.completion.current": "bg:#1f6feb #ffffff bold",
            "completion-menu.meta.completion": "bg:#2d333b #8b949e",
            "completion-menu.meta.completion.current": "bg:#1f6feb #dbeafe",
            "bottom-toolbar": "bg:#22272e #adbac7",
        }
    )

    return PromptSession(
        history=FileHistory(str(history_path)),
        auto_suggest=AutoSuggestFromHistory(),
        completer=SysAgentCompleter(lambda: state.cwd, model_aliases=model_aliases),
        complete_while_typing=True,
        key_bindings=kb,
        bottom_toolbar=lambda: FormattedText(format_toolbar_fragments(state)),
        style=style,
        multiline=True,
    )


def render_welcome_banner(state: ShellState, console: Console | None = None) -> None:
    """Render compact antigravity-cli-style welcome banner."""
    con = console or Console()
    git_badge = get_git_status_badge(state.cwd)
    loc = short_cwd(state.cwd) + (f" ({git_badge})" if git_badge else "")
    body = Text()
    body.append(f"{state.agent_name} Shell", style="bold cyan")
    body.append(f"  session:{state.session_id}  ", style="dim")
    body.append(f"model:{state.pinned_model or 'auto'}  ", style="yellow")
    body.append(f"dir:{loc}\n", style="blue")
    body.append("/help commands  |  @file attach  |  !<cmd> bash  |  Shift+Tab mode  |  Ctrl+C cancel", style="dim")
    con.print(Panel(body, border_style="cyan", padding=(0, 1)))


def render_help_table(console: Console | None = None) -> None:
    """Render slash commands and keyboard shortcuts in a Rich table."""
    con = console or Console()
    tbl = Table(title="SysAgent Shell Commands", show_header=True, header_style="bold cyan")
    tbl.add_column("Command / Key", style="bold green", width=20)
    tbl.add_column("Description", style="white")
    for cmd, desc in SLASH_COMMANDS.items():
        tbl.add_row(cmd, desc)
    tbl.add_row("!<cmd>", "Run bash command directly without LLM")
    tbl.add_row("@<path>", "Attach file snippet or folder listing to prompt")
    tbl.add_row("Shift+Tab", "Cycle mode: smart -> plan -> auto")
    tbl.add_row("Alt+Enter", "Insert newline in prompt")
    tbl.add_row("Ctrl+C", "Cancel active reply turn")
    con.print(tbl)


def render_tool_card(name: str, arguments: dict[str, Any], console: Console | None = None) -> None:
    """Render a compact tool-invocation line."""
    con = console or Console()
    args_str = json.dumps(arguments, ensure_ascii=False)
    if len(args_str) > 90:
        args_str = args_str[:87] + "..."
    txt = Text()
    txt.append("● ", style="bold cyan")
    txt.append(name, style="bold white")
    txt.append(f"({args_str})", style="dim")
    con.print(txt)


def render_tool_result_card(
    name: str,
    approved: bool,
    summary: str = "",
    elapsed_s: float | None = None,
    console: Console | None = None,
) -> None:
    """Render a compact tool completion card with status and duration."""
    con = console or Console()
    txt = Text()
    txt.append("  └─ ", style="dim")
    if approved:
        txt.append("✓ ok", style="bold green")
    else:
        txt.append("✗ denied", style="bold red")
    if elapsed_s is not None:
        txt.append(f" ({elapsed_s:.2f}s)", style="dim")
    if summary:
        txt.append(f" — {summary[:100]}", style="dim")
    con.print(txt)


def render_approval_panel(
    event: dict[str, Any],
    show_full_diff: bool = False,
    console: Console | None = None,
) -> int:
    """Render a Rich approval panel with preview and syntax-highlighted diff; returns hidden diff line count."""
    con = console or Console()
    risk = str(event.get("risk_level") or "moderate").upper()
    border = "red" if risk == "HIGH" else "yellow"
    body = Text()
    body.append(f"Risk: {risk}\n", style=f"bold {border}")
    body.append(str(event.get("reason") or ""), style="white")
    if event.get("preview"):
        body.append(f"\nPreview: {event['preview']}", style="cyan")
    con.print(Panel(body, title="Approval Required", border_style=border, padding=(0, 1)))

    diff_raw = str(event.get("diff") or "")
    hidden = 0
    if diff_raw:
        lines = diff_raw.splitlines()
        if not show_full_diff and len(lines) > 16:
            hidden = len(lines) - 16
            lines = lines[:16]
        con.print(Syntax("\n".join(lines), "diff", theme="monokai", line_numbers=False))
        if hidden > 0:
            con.print(f"[dim]  (... +{hidden} more lines, type 'd' to toggle full diff)[/]")
    return hidden


def render_assistant_markdown(text: str, console: Console | None = None) -> None:
    """Render the final assistant response as Rich Markdown."""
    con = console or Console()
    clean = (text or "").strip()
    if not clean:
        return
    con.print()
    con.print(Markdown(clean, code_theme="monokai"))
    con.print()


def render_git_diff(cwd: Path, console: Console | None = None) -> None:
    """Render `git diff` in `cwd` using syntax highlighting."""
    con = console or Console()
    try:
        proc = subprocess.run(["git", "diff"], cwd=cwd, capture_output=True, text=True, timeout=5)
        diff_txt = proc.stdout.strip()
        if not diff_txt:
            con.print("[dim]Working tree clean (no unstaged git diff).[/]")
            return
        lines = diff_txt.splitlines()
        if len(lines) > 120:
            diff_txt = "\n".join(lines[:120]) + f"\n... (+{len(lines) - 120} more lines)"
        con.print(Syntax(diff_txt, "diff", theme="monokai", line_numbers=False))
    except Exception as exc:
        con.print(f"[red]git diff failed: {exc}[/]")
