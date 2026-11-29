"""Tests for continuous working memory, predictive surprise gate, and Cortex inner monologue loop."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import sysagent.server as srv
from sysagent.config import Settings
from sysagent.cortex import NeuralBrainCortex
from sysagent.neural import NeuralEngine
from sysagent.storage import Storage


class CognitiveLoopTests(unittest.TestCase):
    """Verify recurrent working memory, curiosity queue, and self-verifying hypotheses."""

    def test_working_memory_surprise_curiosity_and_hypothesis_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            st = Storage(root / "cog.db")
            try:
                eng = NeuralEngine(st)
                samples = [
                    {"user": f"check cpu and ram #{i}", "role": "general", "tool_calls": [{"name": "system_status", "arguments": {}}]}
                    for i in range(8)
                ] + [
                    {"user": f"edit python bug #{i}", "role": "coding", "tool_calls": [{"name": "edit_file", "arguments": {"path": "a.py"}}]}
                    for i in range(8)
                ]
                eng.train(samples=samples, epochs=10)

                # Repeated similar events keep novelty/surprise lower than a sudden novel shift
                p1 = eng.perceive_stream_event("inotify file_created /tmp/a.log")
                self.assertEqual(p1["wm_steps"], 1)
                self.assertFalse(p1["attention_triggered"])

                p2 = eng.perceive_stream_event("inotify file_created /tmp/b.log")
                p_novel = eng.perceive_stream_event(
                    "dbus dbus_event org.freedesktop.UPower.Device critical thermal battery drop"
                )
                self.assertGreater(p_novel["surprise"], p2["surprise"])
                self.assertGreaterEqual(p_novel["curiosity_queue_len"], 1)

                # Force an attention-worthy item in curiosity_queue if uncertainty didn't queue it
                if not eng.meta.get("curiosity_queue"):
                    eng._detach_for_write()
                    eng.meta["curiosity_queue"] = [
                        {
                            "text": "dbus org.freedesktop.UPower critical thermal battery drop",
                            "surprise": 0.72,
                            "entropy": 0.65,
                            "ts": "2026-11-29 23:00:00",
                        }
                    ]
                    eng._save()

                events_box = [
                    {"message": "dbus org.freedesktop.UPower critical thermal battery drop"}
                ]
                fake_watcher = SimpleNamespace(
                    current_context="normal",
                    get_events=lambda limit=15: list(events_box),
                    get_health_snapshot=lambda: {"cpu_percent": 10.0, "ram_percent": 30.0},
                )
                cortex = NeuralBrainCortex(Settings(), st, watcher=fake_watcher)

                with patch.dict(os.environ, {"SYSAGENT_TESTING": "1"}):
                    c1 = cortex.inner_monologue_cycle(force=True)
                    self.assertEqual(c1["status"], "ok")
                    self.assertEqual(c1["formed"], 1)
                    self.assertEqual(c1["active_hypotheses"], 1)

                    # Two verification passes with matching events confirm the hypothesis into lessons
                    c2 = cortex.inner_monologue_cycle(force=True)
                    c3 = cortex.inner_monologue_cycle(force=True)

                self.assertGreaterEqual(c2["verified"], 1)
                self.assertEqual(c3["confirmed"], 1)
                lessons = st.list_lessons(limit=10)
                self.assertTrue(
                    any(l["context"] == "cortex_hypothesis_confirmed" for l in lessons)
                )
                hyps = cortex._load_hypotheses()
                self.assertEqual(hyps[0]["status"], "confirmed")
            finally:
                st.close()

    def test_cortex_think_and_hypotheses_routes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Storage(Path(td) / "routes_cog.db")
            orig_storage = srv.storage
            orig_brain_storage = srv.brain.storage
            orig_cortex_storage = srv.brain.cortex.storage
            srv.storage = db
            srv.brain.storage = db
            srv.brain.cortex.storage = db
            try:
                client = TestClient(srv.create_app())
                r_hyp = client.get("/api/cortex/hypotheses")
                self.assertEqual(r_hyp.status_code, 200)
                self.assertIn("hypotheses", r_hyp.json())
                self.assertIn("working_memory", r_hyp.json())

                with patch.dict(os.environ, {"SYSAGENT_TESTING": "1"}):
                    r_th = client.post("/api/cortex/think")
                self.assertEqual(r_th.status_code, 200)
                self.assertEqual(r_th.json()["status"], "ok")
            finally:
                srv.storage = orig_storage
                srv.brain.storage = orig_brain_storage
                srv.brain.cortex.storage = orig_cortex_storage
                db.close()


if __name__ == "__main__":
    unittest.main()
