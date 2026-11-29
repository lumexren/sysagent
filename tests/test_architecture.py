"""Unit tests for the declarative tool registry and modularized FastAPI routers."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

import sysagent.server as srv
from sysagent.safety import assess_tool_call
from sysagent.self_ops import ToolCache
from sysagent.storage import Storage
from sysagent.tool_registry import _REGISTRY, ToolContext, list_registered_tools, register_tool
from sysagent.tools import execute_tool


class ArchitectureTests(unittest.TestCase):
    """Verify declarative tool registration, metadata propagation, and modular routers."""

    def test_declarative_tool_registry_and_metadata_sync(self) -> None:
        registered = set(list_registered_tools())
        for expected in (
            "system_status",
            "remember_fact",
            "recall_memories",
            "kg_add_relation",
            "kg_query",
            "create_goal_plan",
            "update_goal_step",
            "record_lesson",
            "list_audit_log",
            "read_clipboard",
        ):
            self.assertIn(expected, registered)

        with tempfile.TemporaryDirectory() as td:
            st = Storage(Path(td) / "arch.db")
            watcher = MagicMock()
            watcher.get_health_snapshot.return_value = {"cpu": 12.0}
            try:
                out = execute_tool("remember_fact", {"key": "arch_k", "value": "v1"}, watcher, st)
                self.assertEqual(json.loads(out)["status"], "saved")
                recalled = json.loads(execute_tool("recall_memories", {}, watcher, st))
                self.assertTrue(any(m["key"] == "arch_k" for m in recalled["memories"]))

                @register_tool("demo_arch_tool", safe=True, cacheable=True)
                def _demo(ctx: ToolContext) -> str:
                    return json.dumps({"echo": ctx.args.get("x")})

                try:
                    self.assertFalse(assess_tool_call("demo_arch_tool", {}, mode="smart").requires_approval)
                    res = execute_tool("demo_arch_tool", {"x": 42}, watcher, st)
                    self.assertEqual(json.loads(res)["echo"], 42)
                    tc = ToolCache(ttl_sec=30.0)
                    tc.set("demo_arch_tool", {"x": 42}, res)
                    self.assertEqual(tc.get("demo_arch_tool", {"x": 42}), res)
                finally:
                    _REGISTRY.pop("demo_arch_tool", None)
            finally:
                st.close()

    def test_modular_routers_mounted_on_create_app(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Storage(Path(td) / "router_test.db")
            orig_storage = srv.storage
            orig_brain_storage = srv.brain.storage
            orig_evolver_storage = srv.evolver.storage
            orig_self_storage = srv.self_monitor.storage
            srv.storage = db
            srv.brain.storage = db
            srv.evolver.storage = db
            srv.self_monitor.storage = db
            try:
                client = TestClient(srv.create_app())
                for path in (
                    "/api/brain",
                    "/api/self",
                    "/api/evolve",
                    "/api/local",
                    "/api/neural",
                    "/api/memories",
                    "/api/search",
                ):
                    resp = client.get(path)
                    self.assertEqual(resp.status_code, 200, f"GET {path} failed: {resp.text}")
            finally:
                srv.storage = orig_storage
                srv.brain.storage = orig_brain_storage
                srv.evolver.storage = orig_evolver_storage
                srv.self_monitor.storage = orig_self_storage
                db.close()


if __name__ == "__main__":
    unittest.main()
