"""Tests for continuous working memory, predictive surprise gate, and Cortex inner monologue loop."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import sysagent.local_mind as lm
import sysagent.server as srv
from sysagent.config import Settings
from sysagent.cortex import NeuralBrainCortex
from sysagent.neural import NeuralEngine
from sysagent.storage import Storage
from sysagent.top import build_dashboard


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

    def test_codebase_ast_external_deps_and_web_research_loop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = Storage(root / "research.db")
            orig_ds, orig_m, orig_w, orig_df, orig_l = (
                lm.DATASET_DIR,
                lm.MODELS_DIR,
                lm.WEIGHTS_FILE,
                lm.DISTILLED_FILE,
                lm.LORA_TRAIN_FILE,
            )
            orig_storage = srv.storage
            orig_brain_storage = srv.brain.storage
            orig_cortex_storage = srv.brain.cortex.storage
            try:
                lm.DATASET_DIR = root / "dataset"
                lm.MODELS_DIR = root / "models"
                lm.WEIGHTS_FILE = lm.MODELS_DIR / "local_mind_weights.json"
                lm.DISTILLED_FILE = lm.DATASET_DIR / "distilled_turns.jsonl"
                lm.LORA_TRAIN_FILE = lm.DATASET_DIR / "lora_chatml.txt"
                srv.storage = db
                srv.brain.storage = db
                srv.brain.cortex.storage = db

                mind = lm.LocalMind(storage=db)
                cb = mind.train_on_own_codebase(force=True)
                self.assertEqual(cb["status"], "ok")
                self.assertIn("psutil", cb["external_deps"])
                self.assertIn("psutil", mind.weights.get("codebase_external_deps", []))

                def _fake_execute_tool(name: str, arguments: dict, **_kwargs):
                    if name == "web_search":
                        return json.dumps(
                            {
                                "query": arguments["query"],
                                "results": [
                                    {
                                        "title": "psutil documentation — process and system utilities",
                                        "url": "https://psutil.readthedocs.io/en/latest/",
                                    }
                                ],
                            }
                        )
                    if name == "fetch_url":
                        return json.dumps(
                            {
                                "url": arguments["url"],
                                "content": "psutil is a cross-platform library for retrieving information on running processes and system utilization.",
                            }
                        )
                    return "{}"

                with (
                    patch("sysagent.tools.execute_tool", side_effect=_fake_execute_tool),
                    patch.dict(os.environ, {"SYSAGENT_TESTING": "1"}),
                ):
                    res = mind.research_codebase_concepts(topic="psutil", max_topics=1)
                    self.assertEqual(res["status"], "ok")
                    self.assertEqual(res["count"], 1)
                    self.assertEqual(res["researched"][0]["topic"], "psutil")

                    # Dedup check: auto-selecting with only psutil in external_deps skips recently researched topic
                    mind.weights["codebase_external_deps"] = ["psutil"]
                    res_dup = mind.research_codebase_concepts(max_topics=1)
                    self.assertEqual(res_dup["status"], "up_to_date")

                    # Route check
                    client = TestClient(srv.create_app())
                    r_api = client.post("/api/cortex/research", json={"topic": "httpx", "max_topics": 1})
                    self.assertEqual(r_api.status_code, 200)
                    self.assertEqual(r_api.json()["status"], "ok")
                    self.assertEqual(srv.brain.cortex.last_research.get("count"), 1)

                lessons = db.list_lessons(limit=10)
                self.assertTrue(any(l["context"] == "codebase_web_research" for l in lessons))
                memories = db.list_memories()
                self.assertTrue(any(m["key"] == "codebase_concept:psutil" for m in memories))
                distilled_txt = lm.DISTILLED_FILE.read_text(encoding="utf-8")
                self.assertIn("self_codebase_research", distilled_txt)
            finally:
                lm.DATASET_DIR, lm.MODELS_DIR, lm.WEIGHTS_FILE, lm.DISTILLED_FILE, lm.LORA_TRAIN_FILE = (
                    orig_ds,
                    orig_m,
                    orig_w,
                    orig_df,
                    orig_l,
                )
                srv.storage = orig_storage
                srv.brain.storage = orig_brain_storage
                srv.brain.cortex.storage = orig_cortex_storage
                db.close()

    def test_error_web_research_daily_brief_and_top_cortex_mind(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = Storage(root / "err_brief.db")
            orig_ds, orig_m, orig_w, orig_df, orig_l = (
                lm.DATASET_DIR,
                lm.MODELS_DIR,
                lm.WEIGHTS_FILE,
                lm.DISTILLED_FILE,
                lm.LORA_TRAIN_FILE,
            )
            orig_storage = srv.storage
            orig_brain_storage = srv.brain.storage
            orig_cortex_storage = srv.brain.cortex.storage
            try:
                lm.DATASET_DIR = root / "dataset"
                lm.MODELS_DIR = root / "models"
                lm.WEIGHTS_FILE = lm.MODELS_DIR / "local_mind_weights.json"
                lm.DISTILLED_FILE = lm.DATASET_DIR / "distilled_turns.jsonl"
                lm.LORA_TRAIN_FILE = lm.DATASET_DIR / "lora_chatml.txt"
                srv.storage = db
                srv.brain.storage = db
                srv.brain.cortex.storage = db

                def _fake_exec(name: str, arguments: dict, **_kwargs):
                    if name == "web_search":
                        return json.dumps(
                            {
                                "query": arguments["query"],
                                "results": [
                                    {
                                        "title": "systemd Failed to start service fix",
                                        "url": "https://wiki.archlinux.org/title/Systemd",
                                    }
                                ],
                            }
                        )
                    if name == "fetch_url":
                        return json.dumps({"content": "Check ExecStart path and journalctl --user -xeu service."})
                    return "{}"

                fake_watcher = SimpleNamespace(
                    current_context="normal",
                    get_events=lambda limit=25: [
                        {"category": "systemd", "severity": "error", "message": "Failed to start foo.service"}
                    ],
                    get_health_snapshot=lambda: {"cpu_percent": 15.0, "ram_percent": 40.0},
                )
                cortex = NeuralBrainCortex(Settings(), db, watcher=fake_watcher)
                with (
                    patch("sysagent.tools.execute_tool", side_effect=_fake_exec),
                    patch.dict(os.environ, {"SYSAGENT_TESTING": "1"}),
                ):
                    err_res = cortex.research_recent_errors(force=True, max_errors=1)
                    self.assertEqual(err_res["status"], "ok")
                    self.assertEqual(err_res["count"], 1)

                    client = TestClient(srv.create_app())
                    r_err = client.post(
                        "/api/cortex/research",
                        json={"error_text": "2026-11-29 10:00:00 segfault at 0xdeadbeef pid=42"},
                    )
                    self.assertEqual(r_err.status_code, 200)
                    self.assertEqual(r_err.json()["status"], "ok")

                    r_brief = client.get("/api/cortex/brief")
                    self.assertEqual(r_brief.status_code, 200)
                    self.assertEqual(r_brief.json()["status"], "ok")
                    self.assertIn("summary", r_brief.json())

                lessons = db.list_lessons(limit=10)
                self.assertTrue(any(l["context"] == "error_web_research" for l in lessons))

                layout = build_dashboard(
                    {
                        "online": True,
                        "status": {"agent_name": "SysAgent", "model": "local-mind", "health": {}},
                        "events": [],
                        "snapshots": {},
                        "cortex_mind": {
                            "working_memory": {"steps": 4, "surprise_ema": 0.42, "curiosity_len": 2},
                            "hypotheses": [{"status": "pending"}, {"status": "confirmed"}],
                            "cortex": {"last_research": {"researched": [{"topic": "psutil"}]}},
                        },
                    }
                )
                self.assertIsNotNone(layout)
            finally:
                lm.DATASET_DIR, lm.MODELS_DIR, lm.WEIGHTS_FILE, lm.DISTILLED_FILE, lm.LORA_TRAIN_FILE = (
                    orig_ds,
                    orig_m,
                    orig_w,
                    orig_df,
                    orig_l,
                )
                srv.storage = orig_storage
                srv.brain.storage = orig_brain_storage
                srv.brain.cortex.storage = orig_cortex_storage
                db.close()

    def test_hybrid_search_vision_screen_macros_and_policies_routes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = Storage(root / "features.db")
            orig_ds, orig_m, orig_w, orig_df, orig_l = (
                lm.DATASET_DIR,
                lm.MODELS_DIR,
                lm.WEIGHTS_FILE,
                lm.DISTILLED_FILE,
                lm.LORA_TRAIN_FILE,
            )
            orig_storage = srv.storage
            orig_brain_storage = srv.brain.storage
            orig_cortex_storage = srv.brain.cortex.storage
            try:
                lm.DATASET_DIR = root / "dataset"
                lm.MODELS_DIR = root / "models"
                lm.WEIGHTS_FILE = lm.MODELS_DIR / "local_mind_weights.json"
                lm.DISTILLED_FILE = lm.DATASET_DIR / "distilled_turns.jsonl"
                lm.LORA_TRAIN_FILE = lm.DATASET_DIR / "lora_chatml.txt"
                srv.storage = db
                srv.brain.storage = db
                srv.brain.cortex.storage = db

                db.set_memory("audio_fix", "pipewire buffer underrun crackle fix quantum=1024")
                db.set_memory("unrelated", "docker compose network bridge")
                mind = lm.LocalMind(storage=db)

                def _fake_embed(txt: str):
                    low = txt.lower()
                    if "ses" in low or "pipewire" in low or "cızırtı" in low:
                        return [1.0, 0.0, 0.0]
                    return [0.0, 1.0, 0.0]

                with patch.object(mind, "embed_text", side_effect=_fake_embed):
                    hits = mind.hybrid_search_knowledge("ses cızırtısı", limit=5)
                self.assertTrue(any(h.get("id") == "audio_fix" for h in hits))
                top_hit = next(h for h in hits if h.get("id") == "audio_fix")
                self.assertGreaterEqual(top_hit["semantic_score"], 0.99)

                # Test analyze_screen with fake image + mocked multimodal GGUF
                shot = root / "shot.png"
                shot.write_bytes(b"\x89PNG\r\n\x1a\n")
                client = TestClient(srv.create_app())
                with patch.object(lm.LocalMind, "run_gguf_inference", return_value="Terminal shows exit code 1."):
                    r_sc = client.post(
                        "/api/screen/analyze",
                        json={"question": "What error is shown?", "image_path": str(shot)},
                    )
                self.assertEqual(r_sc.status_code, 200)
                self.assertEqual(r_sc.json()["status"], "ok")
                self.assertIn("exit code 1", r_sc.json()["analysis"])

                # Test habit synthesis + macros CRUD routes
                for _ in range(3):
                    db.record_activity("chat", "check system status and disk")
                r_syn = client.post("/api/macros/synthesize")
                self.assertEqual(r_syn.status_code, 200)
                self.assertGreaterEqual(r_syn.json()["count"], 1)

                r_add = client.post(
                    "/api/macros",
                    json={"name": "dev-start", "steps": ["check git status", "run pytest"]},
                )
                self.assertEqual(r_add.status_code, 200)
                r_list = client.get("/api/macros")
                self.assertTrue(any(m["name"] == "dev-start" for m in r_list.json()["macros"]))
                r_del = client.delete("/api/macros/dev-start")
                self.assertTrue(r_del.json()["deleted"])

                # Test policy routes
                r_padd = client.post(
                    "/api/policies",
                    json={"id": "allow_git", "action": "allow", "command_prefix": "git", "path_prefix": "~/Projects"},
                )
                self.assertEqual(r_padd.status_code, 200)
                r_plist = client.get("/api/policies")
                self.assertTrue(any(p["id"] == "allow_git" for p in r_plist.json()["policies"]))
                r_pdel = client.delete("/api/policies/allow_git")
                self.assertTrue(r_pdel.json()["deleted"])
            finally:
                lm.DATASET_DIR, lm.MODELS_DIR, lm.WEIGHTS_FILE, lm.DISTILLED_FILE, lm.LORA_TRAIN_FILE = (
                    orig_ds,
                    orig_m,
                    orig_w,
                    orig_df,
                    orig_l,
                )
                srv.storage = orig_storage
                srv.brain.storage = orig_brain_storage
                srv.brain.cortex.storage = orig_cortex_storage
                db.close()

    def test_dynamic_ctx_stale_questions_auto_push_and_wm_feed(self) -> None:
        from sysagent.local_inference import _resolve_dynamic_ctx_size
        from sysagent.self_learn import create_git_checkpoint
        from sysagent.watcher import SystemWatcher

        with patch.dict(os.environ, {"SYSAGENT_LOCAL_CTX": ""}):
            vram_ok = {"available": True, "free_mb": 6000}
            with patch("psutil.virtual_memory", return_value=SimpleNamespace(available=2.5 * (1024**3))):
                self.assertEqual(_resolve_dynamic_ctx_size("4096", vram_info=vram_ok), "2048")
            with patch("psutil.virtual_memory", return_value=SimpleNamespace(available=4.2 * (1024**3))):
                self.assertEqual(_resolve_dynamic_ctx_size("4096", vram_info=vram_ok), "3072")
            with patch("psutil.virtual_memory", return_value=SimpleNamespace(available=8.0 * (1024**3))):
                self.assertEqual(_resolve_dynamic_ctx_size("4096", vram_info=vram_ok), "4096")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = Storage(root / "stability.db")
            orig_ds, orig_m, orig_w, orig_df, orig_l = (
                lm.DATASET_DIR,
                lm.MODELS_DIR,
                lm.WEIGHTS_FILE,
                lm.DISTILLED_FILE,
                lm.LORA_TRAIN_FILE,
            )
            try:
                lm.DATASET_DIR = root / "dataset"
                lm.MODELS_DIR = root / "models"
                lm.WEIGHTS_FILE = lm.MODELS_DIR / "local_mind_weights.json"
                lm.DISTILLED_FILE = lm.DATASET_DIR / "distilled_turns.jsonl"
                lm.LORA_TRAIN_FILE = lm.DATASET_DIR / "lora_chatml.txt"
                old_id = db.create_brain_question("Old question alpha?", "ctx", "rule_a")
                fresh_id = db.create_brain_question("Fresh question beta?", "ctx", "rule_b")
                with db._lock, db._connect() as conn:
                    conn.execute(
                        "UPDATE brain_questions SET created_at = '2020-01-01T00:00:00' WHERE id = ?",
                        (old_id,),
                    )
                expired_cnt = db.expire_stale_brain_questions(max_age_hours=24)
                self.assertEqual(expired_cnt, 1)
                self.assertEqual(db.get_brain_question(old_id)["status"], "expired")
                self.assertEqual(db.get_brain_question(fresh_id)["status"], "pending")

                # Verify SystemWatcher periodic working_memory feed
                watcher = SystemWatcher(Settings(), storage=db)
                watcher._last_wm_feed_ts = -1e9
                snap = {"cpu_percent": 12.0, "ram_percent": 40.0, "disk_percent": 30.0, "max_temp_c": 45.0}
                with (
                    patch.object(watcher, "get_health_snapshot", return_value=snap),
                    patch.object(watcher, "_check_focus_and_usage"),
                    patch.dict(os.environ, {"SYSAGENT_TESTING": "1"}),
                ):
                    watcher._check_once()
                wm_status = NeuralEngine(db).get_status()["working_memory"]
                self.assertGreaterEqual(wm_status["steps"], 1)

                # Verify create_git_checkpoint auto_push behavior
                repo = root / "repo"
                (repo / ".git").mkdir(parents=True)
                target = repo / "mod.py"
                target.write_text("x = 1\n", encoding="utf-8")

                calls: list[list[str]] = []

                def _fake_run(cmd, **_kw):
                    calls.append(list(cmd))
                    if cmd[:3] == ["git", "diff", "--cached"]:
                        return SimpleNamespace(returncode=1, stdout="")
                    if cmd[:3] == ["git", "rev-parse", "--short"]:
                        return SimpleNamespace(returncode=0, stdout="abc1234\n")
                    return SimpleNamespace(returncode=0, stdout="SysAgent\n")

                env_clean = dict(os.environ)
                env_clean.pop("SYSAGENT_TESTING", None)
                with (
                    patch.dict(os.environ, env_clean, clear=True),
                    patch("subprocess.run", side_effect=_fake_run),
                ):
                    rev = create_git_checkpoint(repo, 99, target, "Optimize mod", auto_push=True)
                self.assertEqual(rev, "abc1234")
                self.assertTrue(any(c[:3] == ["git", "push", "origin"] for c in calls))

                calls.clear()
                with (
                    patch.dict(os.environ, {"SYSAGENT_TESTING": "1"}),
                    patch("subprocess.run", side_effect=_fake_run),
                ):
                    create_git_checkpoint(repo, 100, target, "Optimize mod 2", auto_push=True)
                self.assertFalse(any(c[:2] == ["git", "push"] for c in calls))
            finally:
                lm.DATASET_DIR, lm.MODELS_DIR, lm.WEIGHTS_FILE, lm.DISTILLED_FILE, lm.LORA_TRAIN_FILE = (
                    orig_ds,
                    orig_m,
                    orig_w,
                    orig_df,
                    orig_l,
                )
                db.close()


if __name__ == "__main__":
    unittest.main()
