"""Unit tests for safety policies and self-evolution blast-radius guards."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import psutil

from sysagent.evolve_safety import PROTECTED_CORE_MODULES, analyze_module_impact, check_blast_radius
from sysagent.safety import (
    add_safety_policy,
    assess_tool_call,
    compute_dry_run_preview,
    delete_safety_policy,
    is_auto_trust_allowed,
    list_safety_policies,
    neural_risk_note,
    record_approval_decision,
)
from sysagent.storage import Storage


class TestSafetyShellPolicies(unittest.TestCase):
    def test_env_read_only_vs_exec(self):
        self.assertFalse(assess_tool_call("run_command", {"command": "env"}).requires_approval)
        self.assertTrue(
            assess_tool_call("run_command", {"command": "env python3 -c 'print(1)'"}).requires_approval
        )
        self.assertTrue(
            assess_tool_call("run_command", {"command": "env FOO=1 bash"}).requires_approval
        )

    def test_find_read_only_vs_dangerous_flags(self):
        self.assertFalse(
            assess_tool_call("run_command", {"command": "find . -name '*.py' -maxdepth 2"}).requires_approval
        )
        self.assertTrue(
            assess_tool_call("run_command", {"command": "find /tmp -name '*.tmp' -delete"}).requires_approval
        )
        self.assertTrue(
            assess_tool_call("run_command", {"command": "find . -exec python3 {} +"}).requires_approval
        )
        self.assertTrue(
            assess_tool_call("run_command", {"command": "find . -execdir sh -c id +"}).requires_approval
        )

    def test_git_allowlist_and_mutators(self):
        for safe_cmd in [
            "git status",
            "git -C /tmp/repo status -s",
            "git log -n 5 --oneline",
            "git diff HEAD~1",
            "git show HEAD",
            "git branch --list",
            "git tag -l",
            "git remote -v",
            "git rev-parse HEAD",
        ]:
            with self.subTest(safe_cmd=safe_cmd):
                self.assertFalse(assess_tool_call("run_command", {"command": safe_cmd}).requires_approval)

        for risky_cmd in [
            "git config --global user.name attacker",
            "git -c core.sshCommand=evil fetch",
            "git branch -D main",
            "git branch new-branch",
            "git tag v1.0",
            "git tag -d v1.0",
            "git remote add origin https://example.com/repo.git",
            "git stash drop",
            "git push origin main",
            "git reflog expire --all",
        ]:
            with self.subTest(risky_cmd=risky_cmd):
                self.assertTrue(assess_tool_call("run_command", {"command": risky_cmd}).requires_approval)

    def test_systemctl_allowlist_and_mutators(self):
        for safe_cmd in [
            "systemctl --user status sysagent",
            "systemctl is-active sshd",
            "systemctl --user --no-pager list-units --type=service",
            "systemctl list-timers --all",
            "systemctl cat sysagent.service",
        ]:
            with self.subTest(safe_cmd=safe_cmd):
                self.assertFalse(assess_tool_call("run_command", {"command": safe_cmd}).requires_approval)

        for risky_cmd in [
            "systemctl --user restart sysagent",
            "systemctl stop nginx",
            "systemctl daemon-reload",
            "systemctl set-environment FOO=bar",
            "systemctl edit sysagent",
        ]:
            with self.subTest(risky_cmd=risky_cmd):
                self.assertTrue(assess_tool_call("run_command", {"command": risky_cmd}).requires_approval)


class TestAutoTrustAndEvolveSafety(unittest.TestCase):
    def test_never_auto_trust_mutating_tools(self):
        for tool in ("forge_skill", "write_file", "edit_file", "trash_file"):
            self.assertFalse(is_auto_trust_allowed(tool, {"path": "/tmp/a"}))
        self.assertTrue(is_auto_trust_allowed("run_command", {"command": "pytest tests"}))
        self.assertFalse(is_auto_trust_allowed("run_command", {"command": "python3 x.py"}))

    def test_protected_core_modules_coverage(self):
        for mod in ("safety.py", "evolve_safety.py", "evolve_patch.py", "auth.py", "config.py", "tools.py"):
            self.assertIn(mod, PROTECTED_CORE_MODULES)

    def test_blast_radius_rejects_large_core_deletion(self):
        orig = "\n".join(f"line_{i}" for i in range(200))
        shrunk = "\n".join(f"line_{i}" for i in range(100))
        ok, reason = check_blast_radius("evolve_safety.py", orig, shrunk)
        self.assertFalse(ok)
        self.assertIn("Blast-radius guard", reason)

    def test_neural_risk_note_uses_injected_engine(self):
        engine = MagicMock()
        engine.spreading_activation.return_value = [
            {"key": "immunity_rm", "activation": 0.82, "text": "Previous rollback on rm"}
        ]
        note = neural_risk_note("run_command", {"command": "rm x"}, storage=None, neural_engine=engine)
        self.assertIn("Neural warning (0.82)", note)
        engine.spreading_activation.assert_called_once()


class TestDryRunKillPreview(unittest.TestCase):
    def test_kill_live_pid_includes_process_details(self):
        pid = os.getpid()
        proc_name = psutil.Process(pid).name()
        preview = compute_dry_run_preview("run_command", {"command": f"kill -9 {pid}"})
        self.assertIn("Target process:", preview)
        self.assertIn(f"PID {pid}: {proc_name}", preview)
        self.assertIn("MB", preview)

    def test_sudo_kill_with_signal_flag_resolves_process(self):
        pid = os.getpid()
        proc_name = psutil.Process(pid).name()
        preview = compute_dry_run_preview("run_command", {"command": f"sudo kill -s TERM {pid}"})
        self.assertIn("Target process:", preview)
        self.assertIn(f"PID {pid}: {proc_name}", preview)

    def test_kill_nonexistent_pid_reports_not_running(self):
        preview = compute_dry_run_preview("run_command", {"command": "kill -9 99999999"})
        self.assertIn("PID 99999999: not running", preview)

    def test_pkill_full_and_no_match(self):
        fake_proc = SimpleNamespace(
            info={
                "pid": 46046,
                "name": "python3",
                "username": "eren",
                "cmdline": ["python3", "-m", "my_unique_worker_xyz"],
                "memory_info": SimpleNamespace(rss=64 * 1024 * 1024),
            }
        )
        with patch("psutil.process_iter", return_value=[fake_proc]):
            matched = compute_dry_run_preview("run_command", {"command": "pkill -f my_unique_worker_xyz"})
            self.assertIn("Matching processes (1):", matched)
            self.assertIn("PID 46046: python3 (64 MB)", matched)

            unmatched = compute_dry_run_preview("run_command", {"command": "pkill -f nonexistent_proc_zzz"})
            self.assertIn("No running processes matching 'nonexistent_proc_zzz'", unmatched)

    def test_rm_systemctl_and_pkg_impact_previews(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "sample.bin"
            f.write_bytes(b"x" * 2048)
            rm_prev = compute_dry_run_preview("run_command", {"command": f"rm -f {f}"})
            self.assertIn("rm impact: 1 file(s), 0 dir(s)", rm_prev)
            self.assertIn("KB", rm_prev)

        fake_sub = SimpleNamespace(
            stdout="ActiveState=active\nMainPID=1234\nMemoryCurrent=10485760\nRequiredBy=\nWantedBy=default.target\n"
        )
        with patch("subprocess.run", return_value=fake_sub):
            svc_prev = compute_dry_run_preview("run_command", {"command": "systemctl --user restart sysagent"})
            self.assertIn("Service sysagent: active (PID 1234", svc_prev)
            self.assertIn("default.target", svc_prev)

        pkg_prev = compute_dry_run_preview("run_command", {"command": "pacman -Rns vlc"})
        self.assertIn("Package remove (pacman): vlc", pkg_prev)

    def test_approval_history_memory_and_module_impact_analysis(self):
        with tempfile.TemporaryDirectory() as td:
            st = Storage(Path(td) / "safety_mem.db")
            try:
                record_approval_decision("run_command", {"command": "kill -9 1234"}, False, st)
                record_approval_decision("run_command", {"command": "kill -15 5678"}, False, st)
                note = neural_risk_note("run_command", {"command": "kill -9 9999"}, st, neural_engine=MagicMock())
                self.assertIn("Past denials: you denied similar `kill` 2x before", note)
            finally:
                st.close()

        impact = analyze_module_impact("safety.py")
        self.assertEqual(impact["module"], "safety")
        self.assertIn("agent", impact["direct_dependents"])
        self.assertIn("test_safety.py", impact["affected_tests"])

    def test_contextual_safety_policies_and_analyze_screen_safe(self):
        self.assertFalse(assess_tool_call("analyze_screen", {}).requires_approval)
        with tempfile.TemporaryDirectory() as td:
            st = Storage(Path(td) / "pol.db")
            try:
                add_safety_policy(st, "allow_pytest", "allow", command_prefix="pytest", path_prefix="/tmp/proj")
                add_safety_policy(st, "deny_etc_write", "deny", path_prefix="/etc")
                self.assertEqual(len(list_safety_policies(st)), 2)

                ok = assess_tool_call(
                    "run_command",
                    {"command": "pytest -q"},
                    storage=st,
                    cwd="/tmp/proj/app",
                )
                self.assertFalse(ok.requires_approval)
                self.assertIn("allow_pytest", ok.reason)

                # Risky patterns override allow policies
                risky = assess_tool_call(
                    "run_command",
                    {"command": "pytest && rm -rf /"},
                    storage=st,
                    cwd="/tmp/proj/app",
                )
                self.assertTrue(risky.requires_approval)

                denied = assess_tool_call(
                    "write_file",
                    {"path": "/etc/hosts", "content": "x"},
                    storage=st,
                )
                self.assertTrue(denied.requires_approval)
                self.assertEqual(denied.risk_level, "high")
                self.assertTrue(delete_safety_policy(st, "allow_pytest"))
            finally:
                st.close()


if __name__ == "__main__":
    unittest.main()
