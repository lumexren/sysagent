"""Unit tests for the antigravity-cli-style interactive shell TUI."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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

    def test_inbox_routes_and_interactive_actions(self) -> None:
        from sysagent.cli_ops import _cmd_inbox

        posted: list[tuple[str, dict | None]] = []

        def _fake_get(url: str, **_kw):
            if url.endswith("/api/brain"):
                return SimpleNamespace(
                    raise_for_status=lambda: None,
                    json=lambda: {
                        "questions": [
                            {"id": 60, "question": "Leak on antigravity?", "context": "pid=2486"},
                            {"id": 61, "question": "Noise service?", "context": "foo.service"},
                        ]
                    },
                )
            if url.endswith("/api/evolve"):
                return SimpleNamespace(
                    raise_for_status=lambda: None,
                    json=lambda: {
                        "proposals": [
                            {"id": 10, "status": "pending", "decision": "optimize", "title": "Tune cache", "diff": "-a\n+b"},
                            {"id": 11, "status": "pending", "decision": "refactor", "title": "Split helper"},
                        ]
                    },
                )
            raise AssertionError(f"Unexpected GET {url}")

        def _fake_post(url: str, **kw):
            posted.append((url, kw.get("json")))
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"status": "ok"})

        with (
            patch("sysagent.cli_ops.ipc_get", side_effect=_fake_get),
            patch("sysagent.cli_ops.ipc_post", side_effect=_fake_post),
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", side_effect=["i", "d", "a", "r"]),
        ):
            _cmd_inbox("http://sysagent.local")

        self.assertEqual(
            posted[0],
            ("http://sysagent.local/api/brain/answer/60", {"answer": "ignore", "learn_rule": True, "background": True}),
        )
        self.assertEqual(posted[1][0], "http://sysagent.local/api/brain/dismiss/61")
        self.assertEqual(posted[2][0], "http://sysagent.local/api/evolve/apply/10")
        self.assertEqual(posted[3][0], "http://sysagent.local/api/evolve/reject/11")

        posted.clear()
        with (
            patch("sysagent.cli_ops.ipc_get", side_effect=_fake_get),
            patch("sysagent.cli_ops.ipc_post", side_effect=_fake_post),
        ):
            _cmd_inbox("http://sysagent.local", clear_questions=True)
        self.assertEqual([u for u, _ in posted], ["http://sysagent.local/api/brain/dismiss/60", "http://sysagent.local/api/brain/dismiss/61"])

    def test_brain_answer_ignore_short_circuits_and_background_queues(self) -> None:
        import asyncio
        from unittest.mock import AsyncMock
        from sysagent.brain import CognitiveBrain
        from sysagent.config import Settings
        from sysagent.storage import Storage

        with tempfile.TemporaryDirectory() as td:
            st = Storage(Path(td) / "brain_ans.db")
            try:
                q_ign = st.create_brain_question("Kill leaking proc?", "ctx", "kill_leak:999")
                q_yes = st.create_brain_question("Forge plugin?", "ctx", "forge_seq")
                fake_agent = SimpleNamespace(
                    auth=SimpleNamespace(is_configured=False),
                    run_turn=AsyncMock(return_value="done"),
                    reset_session=lambda _sid: None,
                )
                brain = CognitiveBrain(Settings(), SimpleNamespace(), st, fake_agent)

                async def _run():
                    r1 = await brain.answer_question(q_ign, "ignore", learn_rule=True)
                    self.assertEqual(r1["status"], "answered")
                    fake_agent.run_turn.assert_not_awaited()
                    rules = st.list_brain_rules()
                    self.assertTrue(any(r["action_policy"] == "ignore" for r in rules))

                    r2 = await brain.answer_question(q_yes, "yes", learn_rule=True, background=True)
                    self.assertTrue(r2.get("queued"))
                    await asyncio.sleep(0)

                asyncio.run(_run())
            finally:
                st.close()


if __name__ == "__main__":
    unittest.main()
