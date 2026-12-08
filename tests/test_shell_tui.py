"""Unit tests for the antigravity-cli-style interactive shell TUI."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rich.console import Console

from sysagent.shell_tui import (
    ShellState,
    SysAgentCompleter,
    format_toolbar_fragments,
    get_git_status_badge,
    render_approval_panel,
    render_assistant_markdown,
    render_help_table,
    render_tool_card,
    render_tool_result_card,
    render_welcome_banner,
)


class ShellTuiTests(unittest.TestCase):
    """Verify ShellState, completion, toolbar, and Rich rendering helpers."""

    def test_shell_state_mode_cycle_and_plan_prefix(self) -> None:
        st = ShellState(agent_name="Vex", session_id="cli-1", cwd=Path.cwd())
        self.assertEqual(st.mode, "smart")
        self.assertEqual(st.apply_mode_prefix("hello"), "hello")

        self.assertEqual(st.cycle_mode(), "plan")
        prefixed = st.apply_mode_prefix("refactor safety.py")
        self.assertIn("PLAN MODE — READ-ONLY", prefixed)
        self.assertTrue(prefixed.endswith("refactor safety.py"))

        self.assertEqual(st.cycle_mode(), "auto")
        self.assertEqual(st.cycle_mode(), "smart")

    def test_completer_slash_model_and_at_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "notes.md").write_text("hi", encoding="utf-8")
            (root / "src").mkdir()
            comp = SysAgentCompleter(lambda: root, model_aliases={"local": "local-mind", "argon": "gemini-4-argon"})

            slash_hits = [c.text for c in comp.get_completions(SimpleNamespace(text_before_cursor="/pl"), None)]
            self.assertIn("/plan", slash_hits)

            model_hits = [c.text for c in comp.get_completions(SimpleNamespace(text_before_cursor="/model l"), None)]
            self.assertIn("local", model_hits)

            at_hits = [c.text for c in comp.get_completions(SimpleNamespace(text_before_cursor="read @n"), None)]
            self.assertIn("notes.md", at_hits)

    def test_toolbar_git_badge_and_rich_renderers(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        badge = get_git_status_badge(repo_root)
        self.assertTrue(len(badge) > 0)

        st = ShellState(
            agent_name="Vex",
            session_id="cli-abc",
            cwd=repo_root,
            pinned_model="local-mind",
            mode="plan",
            cortex_flow="deep_focus",
            turns=2,
            last_elapsed_s=1.4,
        )
        frags = format_toolbar_fragments(st)
        joined = "".join(txt for _, txt in frags)
        self.assertIn("PLAN", joined)
        self.assertIn("local-mind", joined)
        self.assertIn("deep_focus", joined)
        self.assertIn("Shift+Tab", joined)

        con = Console(record=True, width=100)
        render_welcome_banner(st, console=con)
        render_help_table(console=con)
        render_tool_card("read_file", {"path": "safety.py"}, console=con)
        render_tool_result_card("read_file", True, summary="240 lines", elapsed_s=0.12, console=con)
        hidden = render_approval_panel(
            {
                "risk_level": "moderate",
                "reason": "File edit",
                "preview": "Edit a.py",
                "diff": "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n",
            },
            console=con,
        )
        self.assertEqual(hidden, 0)
        render_assistant_markdown("## Done\n- Checked `safety.py`", console=con)
        out = con.export_text()
        self.assertIn("Vex Shell", out)
        self.assertIn("read_file", out)
        self.assertIn("Approval Required", out)
        self.assertIn("Done", out)


if __name__ == "__main__":
    unittest.main()
