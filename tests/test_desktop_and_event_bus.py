"""Tests for context-aware desktop launcher and Linux inotify/D-Bus event bus."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sysagent.config import Settings
from sysagent.desktop_context import format_context_prompt, pick_launcher_ui
from sysagent.event_bus import InotifyDirWatcher, RealtimeEvent, parse_dbus_signal_header
from sysagent.storage import Storage
from sysagent.watcher import SystemWatcher


class DesktopAndEventBusTests(unittest.TestCase):
    """Verify desktop context prompt formatting, real inotify events, and D-Bus automation dispatch."""

    def test_desktop_context_prompt_formatting_and_launcher_override(self) -> None:
        ctx = {"active_window": "Alacritty", "selection": "Segmentation fault (core dumped)"}
        full = format_context_prompt("ne hatası bu?", ctx)
        self.assertIn("[Active Window: Alacritty]", full)
        self.assertIn("[Selected Text]\nSegmentation fault (core dumped)", full)
        self.assertIn("ne hatası bu?", full)

        exp = format_context_prompt("!explain", ctx)
        self.assertIn("[Active Window: Alacritty]", exp)
        self.assertIn("Explain clearly", exp)
        self.assertIn("Segmentation fault", exp)

        tr = format_context_prompt("!translate", {"selection": "Disk full"}, clipboard_text="")
        self.assertIn("Translate", tr)
        self.assertIn("Disk full", tr)

        fix_clip = format_context_prompt("!fix-sel", {}, clipboard_text="ModuleNotFoundError: foo")
        self.assertIn("Diagnose and fix", fix_clip)
        self.assertIn("ModuleNotFoundError: foo", fix_clip)

        with patch.dict(os.environ, {"SYSAGENT_LAUNCHER": "stdin"}):
            self.assertIsNone(pick_launcher_ui())

    def test_real_linux_inotify_and_dbus_automation_dispatch(self) -> None:
        sig = parse_dbus_signal_header(
            "signal time=1700000000.123 sender=:1.12 -> destination=(null destination) "
            "serial=42 path=/org/freedesktop/NetworkManager; "
            "interface=org.freedesktop.NetworkManager; member=StateChanged"
        )
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertEqual(sig["interface"], "org.freedesktop.NetworkManager")
        self.assertEqual(sig["member"], "StateChanged")
        self.assertIsNone(parse_dbus_signal_header("method call sender=:1.1"))

        if not sys.platform.startswith("linux"):
            return

        async def _run() -> None:
            loop = asyncio.get_running_loop()
            with tempfile.TemporaryDirectory() as td:
                watch_dir = Path(td) / "watch"
                watch_dir.mkdir(parents=True, exist_ok=True)
                st = Storage(Path(td) / "ev.db")
                triggered: list[tuple[str, str]] = []

                async def _cb(auto: dict, ctx: str) -> None:
                    triggered.append((str(auto["name"]), ctx))

                try:
                    st.create_automation("OnLogCreate", "file_created", "*.log", "Inspect log")
                    st.create_automation("OnNetChange", "dbus_event", "*NetworkManager.StateChanged*", "Check net")

                    watcher = SystemWatcher(
                        Settings(watch_dirs=[str(watch_dir)]),
                        storage=st,
                        automation_callback=_cb,
                    )

                    # Real inotify test
                    ino = InotifyDirWatcher()
                    seen_ino: list[RealtimeEvent] = []
                    got_ev = asyncio.Event()

                    async def _on_ino(ev: RealtimeEvent) -> None:
                        seen_ino.append(ev)
                        await watcher.handle_realtime_event(ev)
                        got_ev.set()

                    started = ino.start(loop, [str(watch_dir)], _on_ino)
                    self.assertTrue(started)
                    try:
                        (watch_dir / "app.log").write_text("boom\n", encoding="utf-8")
                        await asyncio.wait_for(got_ev.wait(), timeout=2.0)
                    finally:
                        ino.stop()

                    self.assertTrue(any(e.source == "inotify" and e.path and e.path.name == "app.log" for e in seen_ino))
                    self.assertTrue(any(name == "OnLogCreate" for name, _ in triggered))

                    # D-Bus realtime dispatch + debounce test
                    dbus_ev = RealtimeEvent(
                        source="dbus",
                        event_type="dbus_event",
                        detail="org.freedesktop.NetworkManager.StateChanged (/org/freedesktop/NetworkManager)",
                        meta=sig,
                    )
                    n1 = await watcher.handle_realtime_event(dbus_ev)
                    n2 = await watcher.handle_realtime_event(dbus_ev)
                    self.assertEqual(n1, 1)
                    self.assertEqual(n2, 0)  # debounced within 30s
                    self.assertTrue(any(name == "OnNetChange" for name, _ in triggered))
                finally:
                    st.close()

        asyncio.run(_run())

    def test_watcher_slow_check_throttle_inotify_skip_and_memory_trim(self) -> None:
        import subprocess

        from sysagent.server import _trim_process_memory

        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "w"
            wdir.mkdir(parents=True, exist_ok=True)
            watcher = SystemWatcher(Settings(watch_dirs=[str(wdir)]))
            watcher._slow_check_interval_sec = 45.0
            with (
                patch.object(watcher, "_check_failed_systemd_units") as m_units,
                patch.object(watcher, "_check_security_and_devices") as m_sec,
                patch.object(watcher, "_check_disk_maintenance") as m_disk,
            ):
                watcher._check_once()
                watcher._check_once()
                self.assertEqual(m_units.call_count, 1)
                self.assertEqual(m_sec.call_count, 1)
                self.assertEqual(m_disk.call_count, 1)

        if sys.platform.startswith("linux"):
            self.assertTrue(_trim_process_memory())

        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import sys, sysagent.cli; print('uvicorn' in sys.modules, 'google.genai' in sys.modules)",
            ],
            text=True,
        ).strip()
        self.assertEqual(out, "False False")

    def test_local_mind_routing_casual_chat_and_acp_persona_prompt(self) -> None:
        from sysagent.auth import _AgyCliInteractions
        from sysagent.self_ops import choose_model

        st_cfg = Settings(model="local-mind", light_model="gemini-3.8-flash")
        self.assertEqual(choose_model("naber", st_cfg), "local-mind")
        self.assertEqual(choose_model("hangi modelsin adını söyle", st_cfg), "local-mind")

        cli = _AgyCliInteractions("/usr/bin/agy")
        prompt_txt, _ = cli._build_prompt(
            "hangi modelsin",
            "You are Vex.",
            [],
            None,
            model_name="gemini-3.8-flash",
        )
        self.assertIn("ACTIVE MODEL: gemini-3.8-flash", prompt_txt)
        self.assertIn("reply naturally and directly", prompt_txt)

    def test_local_gguf_perf_flags_sampling_and_hysteresis(self) -> None:
        from sysagent.local_gguf import _LocalGGUFMixin
        from sysagent.local_inference import _llama_server_perf_flags

        flags = _llama_server_perf_flags()
        self.assertEqual(flags, ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--cache-reuse", "256"])

        chat_p = _LocalGGUFMixin._build_sampling_params("chat")
        self.assertEqual(chat_p["temperature"], 0.55)
        self.assertEqual(chat_p["min_p"], 0.05)
        self.assertEqual(chat_p["repeat_penalty"], 1.08)
        self.assertTrue(chat_p["cache_prompt"])
        self.assertEqual(chat_p["chat_template_kwargs"], {"enable_thinking": False})

        reason_p = _LocalGGUFMixin._build_sampling_params("reasoning")
        self.assertEqual(reason_p["temperature"], 0.15)
        self.assertNotIn("chat_template_kwargs", reason_p)

        tool_p = _LocalGGUFMixin._build_sampling_params("chat", with_tools=True)
        self.assertEqual(tool_p["temperature"], 0.15)
        self.assertNotIn("chat_template_kwargs", tool_p)

    def test_neural_validation_calibration_online_role_and_cortex_battery_heal(self) -> None:
        from types import SimpleNamespace

        from sysagent.cortex import NeuralBrainCortex
        from sysagent.neural import NeuralEngine

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            st = Storage(root / "nc.db")
            try:
                eng = NeuralEngine(
                    st,
                    npz_file=root / "nn.npz",
                    meta_file=root / "nn.json",
                )
                samples = [
                    {"user": f"check cpu and ram metrics #{i}", "role": "general", "tool_calls": [{"name": "system_status", "arguments": {}}]}
                    for i in range(6)
                ] + [
                    {"user": f"edit python function bug #{i}", "role": "coding", "tool_calls": [{"name": "edit_file", "arguments": {"path": "a.py"}}]}
                    for i in range(6)
                ] + [
                    {"user": f"analyze root cause trace #{i}", "role": "reasoning", "tool_calls": [{"name": "read_journal_logs", "arguments": {}}]}
                    for i in range(5)
                ] + [
                    {"user": f"hello how are you doing #{i}", "role": "chat", "tool_calls": []}
                    for i in range(5)
                ]
                status = eng.train(samples=samples, epochs=12)
                self.assertIn("val_role_accuracy", status)
                self.assertIn("temp_tool", status)
                self.assertIn("temp_role", status)
                self.assertGreater(float(status["temp_role"]), 0.0)

                before_r = eng.predict_role_probs("unique diagnostic query xyz")["reasoning"]
                self.assertTrue(eng.online_role_step("unique diagnostic query xyz", "reasoning", reward=1.0, lr=0.05))
                after_r = eng.predict_role_probs("unique diagnostic query xyz")["reasoning"]
                self.assertGreaterEqual(after_r, before_r)

                fake_watcher = SimpleNamespace(
                    current_context="normal",
                    get_health_snapshot=lambda: {"cpu_percent": 5.0, "ram_percent": 30.0, "max_temp_c": 45.0},
                )
                cortex = NeuralBrainCortex(fake_watcher, st)
                with (
                    patch("sysagent.cortex.psutil.cpu_percent", return_value=5.0),
                    patch("sysagent.cortex.psutil.sensors_battery", return_value=SimpleNamespace(percent=18.0, power_plugged=False)),
                ):
                    flow = cortex.evaluate_flow_state()
                self.assertTrue(flow["low_battery"])
                self.assertFalse(flow["allow_heavy_background"])

                heal = cortex._apply_safe_heal()
                self.assertIn("reaped_acp", heal)
                self.assertIn("trimmed_heap", heal)
            finally:
                st.close()

    def test_brain_fast_path_before_gguf_local_act_decay_and_question_dedup(self) -> None:
        import json as _json
        import time as _time
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from sysagent.brain import CognitiveBrain
        from sysagent.local_mind_client import LocalMindClient

        with tempfile.TemporaryDirectory() as td:
            st = Storage(Path(td) / "brain_up.db")
            try:
                # 1) Rule decay & prune + penalize_matching_brain_rule
                stale_id = st.add_brain_rule("stale disk noise", "ignore", confidence=38)
                fresh_id = st.add_brain_rule("high ram alert", "free_vram", confidence=95)
                with st._lock, st._connect() as conn:
                    conn.execute(
                        "UPDATE brain_rules SET updated_at = datetime('now', 'localtime', '-40 days') WHERE id = ?",
                        (stale_id,),
                    )
                res_decay = st.decay_and_prune_brain_rules(stale_days=30, decay_step=5, min_confidence=35)
                self.assertEqual(res_decay["decayed"], 1)
                self.assertEqual(res_decay["pruned"], 1)
                self.assertIsNone(next((r for r in st.list_brain_rules() if r["id"] == stale_id), None))

                pen_id = st.penalize_matching_brain_rule("high ram alert triggered", delta=-15)
                self.assertEqual(pen_id, fresh_id)
                fresh_rule = next(r for r in st.list_brain_rules() if r["id"] == fresh_id)
                self.assertEqual(fresh_rule["confidence"], 80)
                self.assertEqual(fresh_rule["hits"], 1)

                # 2) Fast-path rule executes BEFORE local GGUF and cloud LLM
                for _ in range(6):
                    st.reinforce_brain_rule(fresh_id, delta=5)
                ev = [{"timestamp": "12:00:00", "category": "health", "severity": "warning", "message": "high ram alert"}]
                watcher = SimpleNamespace(
                    get_events=lambda limit=15: ev,
                    get_health_snapshot=lambda: {"cpu_percent": 10.0, "ram_percent": 92.0},
                    current_context="normal",
                    _send_desktop_notification=lambda *a, **kw: None,
                )
                agent = SimpleNamespace(
                    run_turn=AsyncMock(return_value="freed"),
                    reset_session=lambda sid: None,
                    _get_client=lambda: LocalMindClient(st),
                    auth=SimpleNamespace(is_configured=True, call_interactions=AsyncMock()),
                )
                cb = CognitiveBrain(Settings(), watcher, st, agent)
                cb._last_cue_refresh = _time.monotonic()
                cb.refresh_learned_cues = AsyncMock(return_value={})
                with (
                    patch("sysagent.local_mind.find_gguf_model", return_value=Path("/tmp/fake.gguf")),
                    patch("sysagent.local_mind.LocalMind.run_gguf_inference") as mock_gguf,
                ):
                    out_fast = asyncio.run(cb.think_once(force=False))
                self.assertEqual(out_fast["decision"], "act")
                mock_gguf.assert_not_called()
                agent.auth.call_interactions.assert_not_called()

                # 3) Local reasoning GGUF `act` decision skips cloud LLM
                st.delete_brain_rule(fresh_id)
                ev2 = [{"timestamp": "12:00:05", "category": "systemd", "severity": "warning", "message": "unit foo degraded"}]
                watcher.get_events = lambda limit=15: ev2
                gguf_json = _json.dumps(
                    {
                        "decision": "act",
                        "confidence": 90,
                        "thought": "safe unit check",
                        "action_prompt": "inspect systemd unit foo",
                    }
                )
                with (
                    patch("sysagent.local_mind.find_gguf_model", return_value=Path("/tmp/reason.gguf")),
                    patch("sysagent.local_mind.LocalMind.run_gguf_inference", return_value=gguf_json),
                ):
                    out_loc = asyncio.run(cb.think_once(force=False))
                self.assertEqual(out_loc["decision"], "act")
                self.assertIn("[local:reasoning]", out_loc["thought"])
                agent.auth.call_interactions.assert_not_called()
            finally:
                st.close()

    def test_closed_loop_cortex_evolve_gate_and_online_role_wiring(self) -> None:
        import inspect
        from types import SimpleNamespace

        from sysagent.agent import AgentManager
        from sysagent.evolve import SelfEvolver

        with tempfile.TemporaryDirectory() as td:
            st = Storage(Path(td) / "ev_gate.db")
            try:
                fake_agent = SimpleNamespace(
                    cortex=SimpleNamespace(
                        last_flow={
                            "mode": "idle_maintenance",
                            "suppress_low_priority": False,
                            "allow_heavy_background": False,
                            "low_battery": True,
                        }
                    )
                )
                ev = SelfEvolver(Settings(), SimpleNamespace(), st, fake_agent)
                res = asyncio.run(ev.evolve_once(force=False))
                self.assertEqual(res["status"], "deferred")
                self.assertIn("low_battery", res["reason"])
            finally:
                st.close()

        self.assertIn("online_role_step", inspect.getsource(AgentManager.run_turn))


if __name__ == "__main__":
    unittest.main()
