"""Smart approval classifier for system tool calls."""

from __future__ import annotations

import re
import shlex
import weakref
from dataclasses import dataclass
from typing import Any

from .logging_setup import get_logger

logger = get_logger(__name__)


SAFE_TOOLS = frozenset(
    {
        "read_file",
        "list_directory",
        "search_files",
        "system_status",
        "list_processes",
        "list_systemd_units",
        "list_events",
        "send_notification",
        "remember_fact",
        "recall_memories",
        "forget_memory",
        "create_automation",
        "list_automations",
        "delete_automation",
        "read_clipboard",
        "take_screenshot",
        "analyze_screen",
        "read_journal_logs",
        "list_audit_log",
        "undo_last_action",
        "undo_batch_actions",
        "search_memory_and_history",
        "desktop_control",
        "start_focus_timer",
        "get_app_usage",
        "reload_plugins",
        "kg_add_relation",
        "kg_query",
        "run_parallel_workers",
        "switch_model",
        "record_lesson",
        "create_goal_plan",
        "update_goal_step",
        "web_search",
        "fetch_url",
        "inspect_self_component",
    }
)

SAFE_SHELL_COMMANDS = frozenset(
    {
        "ls",
        "ll",
        "la",
        "pwd",
        "whoami",
        "id",
        "uname",
        "hostname",
        "uptime",
        "date",
        "df",
        "du",
        "free",
        "top",
        "htop",
        "ps",
        "pgrep",
        "ss",
        "netstat",
        "ip",
        "ifconfig",
        "ping",
        "dig",
        "nslookup",
        "cat",
        "head",
        "tail",
        "less",
        "wc",
        "grep",
        "rg",
        "fd",
        "which",
        "whereis",
        "file",
        "stat",
        "printenv",
        "echo",
        "journalctl",
        "dmesg",
        "lscpu",
        "lsblk",
        "lsusb",
        "lspci",
        "sensors",
    }
)

_FIND_DANGEROUS_FLAGS = frozenset(
    {
        "-exec",
        "-execdir",
        "-ok",
        "-okdir",
        "-delete",
        "-fprint",
        "-fprint0",
        "-fprintf",
        "-fls",
    }
)

_SAFE_GIT_SUBCOMMANDS = frozenset(
    {
        "status",
        "log",
        "diff",
        "show",
        "rev-parse",
        "describe",
        "ls-files",
        "ls-tree",
        "blame",
        "shortlog",
        "reflog",
        "cat-file",
        "branch",
        "tag",
        "remote",
    }
)

_GIT_DANGEROUS_GLOBAL_FLAGS = frozenset(
    {"-c", "--config-env", "--exec-path", "--upload-pack", "--receive-pack"}
)

_GIT_MUTATING_BRANCH_TAG_FLAGS = frozenset(
    {
        "-d",
        "-D",
        "-m",
        "-M",
        "-c",
        "-C",
        "-f",
        "--force",
        "--delete",
        "--move",
        "--copy",
        "--edit-description",
        "--set-upstream-to",
        "--unset-upstream",
        "-a",
        "-s",
        "-u",
        "--annotate",
        "--sign",
    }
)

_SAFE_SYSTEMCTL_SUBCOMMANDS = frozenset(
    {
        "status",
        "is-active",
        "is-enabled",
        "is-failed",
        "is-system-running",
        "list-units",
        "list-unit-files",
        "list-timers",
        "list-sockets",
        "list-dependencies",
        "list-jobs",
        "show",
        "cat",
    }
)

_SYSTEMCTL_FLAGS_WITH_VALUE = frozenset({"-t", "--type", "--state", "-n", "--lines", "-p", "--property", "-H", "--host", "-M", "--machine"})


def _is_safe_conditional_command(base_cmd: str, tokens: list[str]) -> bool:
    """Validate read-only usage of shell commands that also have mutating subcommands/flags."""
    args = tokens[1:]
    if base_cmd == "env":
        # Safe only when printing environment variables (no command execution).
        return len(args) == 0

    if base_cmd == "find":
        return not any(tok in _FIND_DANGEROUS_FLAGS for tok in args)

    if base_cmd == "git":
        idx = 0
        while idx < len(args) and args[idx].startswith("-"):
            flag = args[idx]
            flag_name = flag.split("=", 1)[0]
            if flag_name in _GIT_DANGEROUS_GLOBAL_FLAGS:
                return False
            if flag in {"-C", "--git-dir", "--work-tree"}:
                idx += 2
            else:
                idx += 1
        if idx >= len(args):
            return False
        sub = args[idx]
        if sub not in _SAFE_GIT_SUBCOMMANDS:
            return False
        sub_args = args[idx + 1 :]
        if sub in {"branch", "tag"}:
            # Allow only listing/read-only flags; reject mutating flags or creating a new branch/tag.
            for a in sub_args:
                if a.split("=", 1)[0] in _GIT_MUTATING_BRANCH_TAG_FLAGS:
                    return False
                if not a.startswith("-"):
                    return False
        elif sub == "remote":
            # Only `git remote` or `git remote -v` / `--verbose`
            if any(a not in {"-v", "--verbose"} for a in sub_args):
                return False
        elif sub == "reflog" and any(a in {"expire", "delete"} for a in sub_args):
            return False
        return True

    if base_cmd == "systemctl":
        idx = 0
        while idx < len(args) and args[idx].startswith("-"):
            flag = args[idx]
            if flag in _SYSTEMCTL_FLAGS_WITH_VALUE:
                idx += 2
            else:
                idx += 1
        if idx >= len(args):
            return True  # bare `systemctl` / `systemctl --user` lists units
        return args[idx] in _SAFE_SYSTEMCTL_SUBCOMMANDS

    return False

RISKY_PATTERNS = [
    r"[;&|`$><\r\n]",  # Shell chaining, newlines, pipes to mutators, redirection, command substitution
    r"\bsudo\b",
    r"\brm\b",
    r"\bmv\b",
    r"\bcp\b",
    r"\bchmod\b",
    r"\bchown\b",
    r"\bkill\b",
    r"\bpkill\b",
    r"\bkillall\b",
    r"\breboot\b",
    r"\bshutdown\b",
    r"\bpoweroff\b",
    r"\bdd\b",
    r"\bmkfs\b",
    r"\bapt\b",
    r"\bpacman\b",
    r"\bdnf\b",
    r"\byum\b",
    r"\bpip\b",
    r"\bnpm\b",
    r"\bcurl\b",
    r"\bwget\b",
    r"\bsystemctl\s+(start|stop|restart|enable|disable|mask|unmask|daemon-reload)",
    r"\bgit\s+(push|commit|reset|checkout|rebase|merge|clean|rm|add)",
]


@dataclass
class SafetyAssessment:
    """Result of evaluating whether a tool call needs user approval."""

    requires_approval: bool
    reason: str
    risk_level: str  # "safe" | "moderate" | "high"


def list_safety_policies(storage: Any) -> list[dict[str, Any]]:
    """Return user-defined contextual safety policies from persistent storage."""
    if storage is None:
        return []
    try:
        import json

        raw = storage.get_memory("safety_policies")
        if raw:
            data = json.loads(raw)
            if isinstance(data, list):
                return [p for p in data if isinstance(p, dict) and p.get("id")]
    except Exception:
        pass
    return []


def add_safety_policy(
    storage: Any,
    rule_id: str,
    action: str,
    command_prefix: str = "",
    path_prefix: str = "",
    tool_name: str = "",
) -> dict[str, Any]:
    """Create or update a contextual safety policy (`allow`, `ask`, or `deny`)."""
    import json
    from datetime import datetime

    act = str(action or "").strip().lower()
    if act not in {"allow", "ask", "deny"}:
        raise ValueError("Policy action must be one of: allow, ask, deny")
    rid = str(rule_id or "").strip()
    if not rid:
        raise ValueError("Policy id cannot be empty")
    if not any([command_prefix.strip(), path_prefix.strip(), tool_name.strip()]):
        raise ValueError("Policy must specify at least one matcher (command_prefix, path_prefix, or tool_name)")

    policies = list_safety_policies(storage)
    entry = {
        "id": rid,
        "action": act,
        "command_prefix": command_prefix.strip(),
        "path_prefix": path_prefix.strip(),
        "tool_name": tool_name.strip(),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    policies = [p for p in policies if p.get("id") != rid]
    policies.append(entry)
    storage.set_memory("safety_policies", json.dumps(policies[:100], ensure_ascii=False))
    return entry


def delete_safety_policy(storage: Any, rule_id: str) -> bool:
    """Remove a contextual safety policy by id."""
    import json

    if storage is None:
        return False
    policies = list_safety_policies(storage)
    kept = [p for p in policies if str(p.get("id") or "") != str(rule_id or "").strip()]
    if len(kept) == len(policies):
        return False
    storage.set_memory("safety_policies", json.dumps(kept, ensure_ascii=False))
    return True


def evaluate_safety_policies(
    tool_name: str,
    arguments: dict[str, Any],
    storage: Any,
    cwd: str | None = None,
) -> SafetyAssessment | None:
    """Evaluate contextual safety policies in strict priority order: deny -> ask -> allow."""
    policies = list_safety_policies(storage)
    if not policies:
        return None

    from pathlib import Path

    cmd = str(arguments.get("command", "") or "").strip() if tool_name == "run_command" else ""
    norm_cmd = cmd
    if cmd:
        try:
            toks = shlex.split(cmd)
        except ValueError:
            toks = cmd.split()
        idx = 0
        while idx < len(toks) and Path(toks[idx]).name in ("sudo", "doas"):
            idx += 1
            while idx < len(toks) and toks[idx].startswith("-"):
                idx += 1
        norm_cmd = " ".join(toks[idx:])

    candidate_paths: list[str] = []
    if arguments.get("path"):
        candidate_paths.append(str(Path(str(arguments["path"])).expanduser()))
    if cwd:
        candidate_paths.append(str(Path(str(cwd)).expanduser()))
    if norm_cmd:
        for tok in norm_cmd.split()[1:]:
            if tok.startswith(("/", "~")):
                candidate_paths.append(str(Path(tok).expanduser()))

    def _matches(pol: dict[str, Any]) -> bool:
        p_tool = str(pol.get("tool_name") or "").strip()
        if p_tool and p_tool != tool_name:
            return False
        p_cmd = str(pol.get("command_prefix") or "").strip()
        if p_cmd:
            if tool_name != "run_command":
                return False
            if not (norm_cmd == p_cmd or norm_cmd.startswith(p_cmd + " ")):
                return False
        p_path = str(pol.get("path_prefix") or "").strip()
        if p_path:
            expanded_prefix = str(Path(p_path).expanduser()).rstrip("/")
            if not any(
                cp == expanded_prefix or cp.startswith(expanded_prefix + "/")
                for cp in candidate_paths
            ):
                return False
        return True

    for action in ("deny", "ask", "allow"):
        for pol in policies:
            if pol.get("action") != action or not _matches(pol):
                continue
            rid = str(pol.get("id") or "policy")
            if action == "deny":
                return SafetyAssessment(True, f"Denied by safety policy `{rid}`", "high")
            if action == "ask":
                return SafetyAssessment(True, f"Approval required by safety policy `{rid}`", "high")
            if action == "allow":
                if tool_name == "run_command" and any(re.search(pat, cmd) for pat in RISKY_PATTERNS):
                    continue
                return SafetyAssessment(False, f"Allowed by safety policy `{rid}`", "safe")
    return None


def assess_tool_call(
    tool_name: str,
    arguments: dict[str, Any],
    mode: str = "smart",
    plugin_safe: bool | None = None,
    storage: Any = None,
    cwd: str | None = None,
) -> SafetyAssessment:
    """Determine whether a tool call requires user confirmation."""
    if mode == "autonomous":
        return SafetyAssessment(False, "Autonomous mode enabled", "safe")

    if mode == "always_ask":
        return SafetyAssessment(True, "Always-ask mode enabled", "moderate")

    if storage is not None:
        pol = evaluate_safety_policies(tool_name, arguments, storage, cwd=cwd)
        if pol is not None:
            return pol

    if plugin_safe is True:
        return SafetyAssessment(False, f"Trusted plugin tool: {tool_name}", "safe")
    if plugin_safe is False:
        return SafetyAssessment(True, f"Plugin tool requires approval: {tool_name}", "moderate")

    if tool_name == "desktop_control" and str(arguments.get("action")) == "launch_app":
        return SafetyAssessment(True, f"Launch application: {arguments.get('value', '')}", "moderate")

    from .tool_registry import get_safe_tool_names

    if tool_name in SAFE_TOOLS or tool_name in get_safe_tool_names():
        return SafetyAssessment(False, "Read-only / non-destructive tool", "safe")

    if tool_name in {"write_file", "edit_file"}:
        path = str(arguments.get("path", ""))
        return SafetyAssessment(
            True, f"File write/modify operation: {path}", "moderate"
        )

    if tool_name == "trash_file":
        return SafetyAssessment(True, f"Move to trash: {arguments.get('path', '')}", "moderate")

    if tool_name == "forge_skill":
        tname = str(arguments.get("tool_name", ""))
        return SafetyAssessment(
            True, f"Create and load custom Python plugin tool: {tname}", "moderate"
        )

    if tool_name == "run_command":
        cmd = str(arguments.get("command", "")).strip()
        if not cmd:
            return SafetyAssessment(True, "Empty command", "moderate")

        for pattern in RISKY_PATTERNS:
            if re.search(pattern, cmd):
                return SafetyAssessment(
                    True,
                    f"Potentially destructive or risky command: `{cmd}`",
                    "high",
                )

        try:
            tokens = shlex.split(cmd)
        except ValueError:
            return SafetyAssessment(True, f"Could not parse command: `{cmd}`", "high")

        if not tokens:
            return SafetyAssessment(True, "Empty command", "moderate")

        base_cmd = tokens[0].split("/")[-1]
        if base_cmd in SAFE_SHELL_COMMANDS or _is_safe_conditional_command(base_cmd, tokens):
            return SafetyAssessment(
                False, f"Read-only system command: `{base_cmd}`", "safe"
            )

        return SafetyAssessment(
            True, f"Command not on allowlist: `{cmd}`", "moderate"
        )

    return SafetyAssessment(True, f"Unknown tool: {tool_name}", "high")


def _describe_kill_targets(cmd: str) -> str:
    """Resolve live process details for kill, pkill, and killall commands."""
    from pathlib import Path
    import re

    try:
        import psutil
    except ImportError:
        return ""

    # Split chained shell commands (&&, ||, ;) into segments
    segments = [s.strip() for s in re.split(r"\s*(?:&&|\|\||;)\s*", cmd) if s.strip()]
    for seg_str in segments:
        try:
            tokens = shlex.split(seg_str)
        except ValueError:
            tokens = seg_str.split()
        if not tokens:
            continue

        # Strip leading sudo / doas and their flags
        idx = 0
        while idx < len(tokens) and Path(tokens[idx]).name in ("sudo", "doas"):
            idx += 1
            while idx < len(tokens) and tokens[idx].startswith("-"):
                flag = tokens[idx]
                idx += 1
                if flag in ("-u", "-g", "-C", "-h", "-p") and idx < len(tokens):
                    idx += 1

        if idx >= len(tokens):
            continue

        prog = Path(tokens[idx]).name
        args = tokens[idx + 1 :]

        if prog == "kill":
            pids: list[int] = []
            i = 0
            while i < len(args):
                tok = args[i]
                if tok in ("-s", "--signal"):
                    i += 2
                    continue
                if tok.startswith("--signal=") or tok in ("-l", "-L") or tok.startswith("-"):
                    i += 1
                    continue
                if tok.isdigit():
                    pids.append(int(tok))
                i += 1

            if not pids:
                continue

            descriptions: list[str] = []
            for pid in pids[:4]:
                try:
                    proc = psutil.Process(pid)
                    name = proc.name()
                    try:
                        user = proc.username()
                    except (psutil.AccessDenied, psutil.NoSuchProcess):
                        user = "?"
                    try:
                        rss_mb = proc.memory_info().rss / (1024 * 1024)
                    except (psutil.AccessDenied, psutil.NoSuchProcess):
                        rss_mb = 0.0
                    try:
                        cmdline = " ".join(proc.cmdline()).strip()
                    except (psutil.AccessDenied, psutil.NoSuchProcess):
                        cmdline = ""

                    entry = f"PID {pid}: {name} ({user}, {rss_mb:.0f} MB)"
                    if cmdline and cmdline != name:
                        entry += f" — {cmdline[:70]}"
                    descriptions.append(entry)
                except psutil.NoSuchProcess:
                    descriptions.append(f"PID {pid}: not running")
                except psutil.AccessDenied:
                    descriptions.append(f"PID {pid}: access denied")
                except psutil.ZombieProcess:
                    descriptions.append(f"PID {pid}: zombie")

            extra = f" (+{len(pids) - 4} more)" if len(pids) > 4 else ""
            prefix = "Target process: " if len(pids) == 1 else "Target processes: "
            return prefix + "; ".join(descriptions) + extra

        if prog in ("pkill", "killall"):
            match_full = False
            exact = prog == "killall"
            ignore_case = False
            patterns: list[str] = []
            value_flags = {"-u", "-U", "-g", "-G", "-P", "-t", "-s", "--signal"}
            i = 0
            while i < len(args):
                tok = args[i]
                if tok in value_flags:
                    i += 2
                    continue
                if tok.startswith("--signal="):
                    i += 1
                    continue
                if tok in ("-f", "--full"):
                    match_full = True
                    i += 1
                    continue
                if tok in ("-x", "--exact"):
                    exact = True
                    i += 1
                    continue
                if tok in ("-i", "-I", "--ignore-case"):
                    ignore_case = True
                    i += 1
                    continue
                if tok.startswith("-"):
                    if "f" in tok[1:] and prog == "pkill":
                        match_full = True
                    if "x" in tok[1:]:
                        exact = True
                    if "i" in tok[1:] or "I" in tok[1:]:
                        ignore_case = True
                    i += 1
                    continue
                patterns.append(tok)
                i += 1

            if not patterns:
                continue

            pat = patterns[-1]
            flags = re.IGNORECASE if ignore_case else 0
            try:
                regex = re.compile(f"^(?:{pat})$" if exact else pat, flags)
            except re.error:
                regex = None

            matches: list[tuple[int, str, float, str]] = []
            for proc in psutil.process_iter(["pid", "name", "username", "cmdline", "memory_info"]):
                try:
                    info = proc.info
                    pname = info.get("name") or ""
                    pcmd = " ".join(info.get("cmdline") or []).strip()
                    haystack = pcmd if (prog == "pkill" and match_full and pcmd) else pname
                    if not haystack:
                        continue
                    if regex is not None:
                        matched = bool(regex.search(haystack))
                    elif ignore_case:
                        matched = pat.lower() == haystack.lower() if exact else pat.lower() in haystack.lower()
                    else:
                        matched = pat == haystack if exact else pat in haystack
                    if matched:
                        mem = info.get("memory_info")
                        rss_mb = (mem.rss / (1024 * 1024)) if mem else 0.0
                        matches.append((int(info["pid"]), pname, rss_mb, pcmd))
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    continue

            if not matches:
                return f"No running processes matching '{pat}'"

            formatted: list[str] = []
            for pid, pname, rss_mb, pcmd in matches[:4]:
                item = f"PID {pid}: {pname} ({rss_mb:.0f} MB)"
                if len(matches) == 1 and pcmd and pcmd != pname:
                    item += f" — {pcmd[:60]}"
                formatted.append(item)
            extra = f" (+{len(matches) - 4} more)" if len(matches) > 4 else ""
            return f"Matching processes ({len(matches)}): " + "; ".join(formatted) + extra

    return ""


def _fmt_bytes(n: int) -> str:
    val = float(max(0, int(n)))
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{val:.0f} {unit}" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{val:.1f} GB"


def _describe_shell_impact(cmd: str) -> str:
    """Provide rich live previews for kill, file-mutating, systemctl, and package commands."""
    kill_preview = _describe_kill_targets(cmd)
    if kill_preview:
        return kill_preview

    from pathlib import Path
    import glob
    import re
    import subprocess

    segments = [s.strip() for s in re.split(r"\s*(?:&&|\|\||;)\s*", cmd) if s.strip()]
    for seg_str in segments:
        try:
            tokens = shlex.split(seg_str)
        except ValueError:
            tokens = seg_str.split()
        if not tokens:
            continue

        idx = 0
        while idx < len(tokens) and Path(tokens[idx]).name in ("sudo", "doas"):
            idx += 1
            while idx < len(tokens) and tokens[idx].startswith("-"):
                flag = tokens[idx]
                idx += 1
                if flag in ("-u", "-g", "-C", "-h", "-p") and idx < len(tokens):
                    idx += 1
        if idx >= len(tokens):
            continue

        prog = Path(tokens[idx]).name
        args = tokens[idx + 1 :]

        if prog in ("rm", "mv", "chmod", "chown"):
            non_flags = [a for a in args if not a.startswith("-")]
            if prog in ("chmod", "chown") and len(non_flags) >= 2:
                non_flags = non_flags[1:]
            targets: list[Path] = []
            for tok in non_flags:
                expanded = str(Path(tok).expanduser())
                hits = glob.glob(expanded)
                if hits:
                    targets.extend(Path(h) for h in hits[:20])
                elif Path(expanded).exists():
                    targets.append(Path(expanded))
            if targets:
                n_files = 0
                n_dirs = 0
                total_bytes = 0
                scanned = 0
                for tp in targets:
                    try:
                        if tp.is_symlink() or tp.is_file():
                            n_files += 1
                            total_bytes += tp.stat().st_size
                        elif tp.is_dir():
                            n_dirs += 1
                            for sub in tp.rglob("*"):
                                scanned += 1
                                if scanned > 500:
                                    break
                                if sub.is_file():
                                    n_files += 1
                                    try:
                                        total_bytes += sub.stat().st_size
                                    except OSError:
                                        pass
                    except OSError:
                        continue
                names = [p.name or str(p) for p in targets[:4]]
                more = f" (+{len(targets) - 4} more)" if len(targets) > 4 else ""
                return (
                    f"{prog} impact: {n_files} file(s), {n_dirs} dir(s) ({_fmt_bytes(total_bytes)}) — "
                    + ", ".join(names)
                    + more
                )

        if prog == "systemctl":
            is_user = "--user" in args
            sub_acts = {"stop", "restart", "disable", "mask", "kill", "reload", "try-restart"}
            action = next((a for a in args if a in sub_acts), "")
            units = [a for a in args if not a.startswith("-") and a not in sub_acts]
            if action and units:
                unit_notes: list[str] = []
                for unit in units[:3]:
                    try:
                        uflag = ["--user"] if is_user else []
                        proc = subprocess.run(
                            [
                                "systemctl",
                                *uflag,
                                "show",
                                unit,
                                "-p",
                                "ActiveState",
                                "-p",
                                "MainPID",
                                "-p",
                                "MemoryCurrent",
                                "-p",
                                "RequiredBy",
                                "-p",
                                "WantedBy",
                            ],
                            capture_output=True,
                            text=True,
                            timeout=2,
                        )
                        props: dict[str, str] = {}
                        for ln in proc.stdout.splitlines():
                            if "=" in ln:
                                k, v = ln.split("=", 1)
                                props[k.strip()] = v.strip()
                        state = props.get("ActiveState") or "unknown"
                        pid = props.get("MainPID") or "0"
                        mem_raw = props.get("MemoryCurrent") or ""
                        mem_txt = ""
                        if mem_raw.isdigit() and int(mem_raw) > 0:
                            mem_txt = f", {_fmt_bytes(int(mem_raw))}"
                        deps = " ".join(
                            x for x in (props.get("RequiredBy", ""), props.get("WantedBy", "")) if x
                        ).strip()
                        dep_txt = f", deps: {deps[:45]}" if deps else ""
                        unit_notes.append(f"Service {unit}: {state} (PID {pid}{mem_txt}){dep_txt}")
                    except Exception:
                        unit_notes.append(f"Service {unit}: {action}")
                if unit_notes:
                    return "; ".join(unit_notes)

        if prog in ("pacman", "apt", "apt-get", "dnf", "pip", "pip3"):
            pkgs = [a for a in args if not a.startswith("-")]
            action = "install"
            if prog in ("pip", "pip3"):
                if pkgs and pkgs[0] in ("install", "uninstall", "download"):
                    action = pkgs[0]
                    pkgs = pkgs[1:]
            elif prog == "pacman":
                if any(a.startswith("-R") for a in args):
                    action = "remove"
                elif any("u" in a for a in args if a.startswith("-S")):
                    action = "upgrade"
            else:
                if pkgs and pkgs[0] in ("install", "remove", "purge", "autoremove", "upgrade", "update"):
                    action = pkgs[0]
                    pkgs = pkgs[1:]
            if pkgs:
                more = f" (+{len(pkgs) - 6} more)" if len(pkgs) > 6 else ""
                return f"Package {action} ({prog}): {', '.join(pkgs[:6])}{more}"

    return ""


def compute_dry_run_preview(tool_name: str, arguments: dict[str, Any]) -> str:
    """Compute a lightweight impact preview (dry-run) for an approval-gated tool call."""
    from pathlib import Path
    import glob

    if tool_name == "edit_file":
        p = Path(str(arguments.get("path", ""))).expanduser()
        old_lines = len(str(arguments.get("target", "")).splitlines())
        new_lines = len(str(arguments.get("replacement", "")).splitlines())
        return f"Edit {p} ({old_lines} -> {new_lines} lines in target block)"

    if tool_name == "write_file":
        p = Path(str(arguments.get("path", ""))).expanduser()
        new_lines = len(str(arguments.get("content", "")).splitlines())
        if p.exists() and p.is_file():
            old_lines = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
            return f"Overwrite existing file {p} ({old_lines} -> {new_lines} lines)"
        return f"Create new file {p} ({new_lines} lines)"

    if tool_name == "forge_skill":
        tname = str(arguments.get("tool_name", ""))
        code = str(arguments.get("python_code", ""))
        try:
            compile(code, f"{tname}.py", "exec")
            syntax = "syntax OK"
        except SyntaxError as exc:
            syntax = f"syntax error: {exc}"
        return f"Write plugin {tname}.py ({syntax}, {len(code.splitlines())} lines)"

    if tool_name == "run_command":
        cmd = str(arguments.get("command", "")).strip()
        shell_preview = _describe_shell_impact(cmd)
        if shell_preview:
            return shell_preview
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            tokens = cmd.split()
        matched_paths: list[str] = []
        for tok in tokens[1:]:
            if tok.startswith("-"):
                continue
            expanded = str(Path(tok).expanduser())
            hits = glob.glob(expanded)
            if hits:
                matched_paths.extend(hits[:5])
            elif Path(expanded).exists():
                matched_paths.append(expanded)
        if matched_paths:
            return f"Targets found ({len(matched_paths)}+): {', '.join(matched_paths[:5])}"
        return f"Shell command impact: `{cmd[:120]}`"

    return ""


def compute_approval_diff(
    tool_name: str, arguments: dict[str, Any], max_lines: int = 200
) -> str:
    """Compute a unified diff string for file/plugin-mutating approval prompts."""
    import difflib
    from pathlib import Path
    from .config import DATA_DIR

    orig = ""
    new_txt = ""
    label = "file"

    if tool_name == "edit_file":
        p = Path(str(arguments.get("path", ""))).expanduser()
        label = p.name or "file"
        target = str(arguments.get("target", ""))
        replacement = str(arguments.get("replacement", ""))
        if p.is_file():
            orig_file = p.read_text(encoding="utf-8", errors="replace")
            if target and target in orig_file:
                orig = orig_file
                new_txt = orig_file.replace(target, replacement)
            else:
                orig = target
                new_txt = replacement
        else:
            orig = target
            new_txt = replacement
    elif tool_name == "write_file":
        p = Path(str(arguments.get("path", ""))).expanduser()
        label = p.name or "file"
        orig = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
        new_txt = str(arguments.get("content", ""))
    elif tool_name == "forge_skill":
        tname = str(arguments.get("tool_name", "")).strip()
        label = f"{tname or 'skill'}.py"
        p = DATA_DIR / "plugins" / label
        orig = p.read_text(encoding="utf-8", errors="replace") if (tname and p.is_file()) else ""
        new_txt = str(arguments.get("python_code", ""))
    else:
        return ""

    if orig == new_txt:
        return ""

    diff_lines = list(
        difflib.unified_diff(
            orig.splitlines(),
            new_txt.splitlines(),
            fromfile=f"a/{label}",
            tofile=f"b/{label}",
            n=3,
            lineterm="",
        )
    )
    if not diff_lines:
        return ""
    if len(diff_lines) > max_lines:
        extra = len(diff_lines) - max_lines
        diff_lines = [*diff_lines[:max_lines], f"... (+{extra} more diff lines)"]
    return "\n".join(diff_lines)


# Commands that can run arbitrary code or destroy data: approving them 3 times must never silence the prompt.
NEVER_AUTO_TRUST = frozenset(
    {
        "rm", "rmdir", "dd", "mkfs", "shred", "sudo", "su", "doas", "chmod", "chown", "kill", "pkill",
        "killall", "bash", "sh", "zsh", "fish", "python", "python3", "perl", "ruby", "node", "eval",
        "exec", "curl", "wget", "ssh", "scp", "rsync", "systemctl", "mv", "cp", "xargs", "env", "nohup",
        "pip", "pip3", "npm", "apt", "dnf", "pacman", "yay", "flatpak", "snap",
    }
)


NEVER_AUTO_TRUST_TOOLS = frozenset(
    {"forge_skill", "write_file", "edit_file", "trash_file"}
)

_NEURAL_ENGINE_CACHE: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()


def _get_cached_neural_engine(storage: Any) -> Any:
    """Return a cached NeuralEngine per storage instance to avoid repeated cold loads."""
    try:
        cached = _NEURAL_ENGINE_CACHE.get(storage)
        if cached is not None:
            return cached
        from .neural import NeuralEngine

        engine = NeuralEngine(storage)
        _NEURAL_ENGINE_CACHE[storage] = engine
        return engine
    except TypeError:
        from .neural import NeuralEngine

        return NeuralEngine(storage)


def _approval_signature(tool_name: str, arguments: dict[str, Any]) -> str:
    """Normalize a tool call into a compact signature for adaptive approval memory."""
    if tool_name != "run_command":
        return str(tool_name)
    cmd = str(arguments.get("command", "")).strip()
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        tokens = cmd.split()
    from pathlib import Path

    idx = 0
    while idx < len(tokens) and Path(tokens[idx]).name in ("sudo", "doas"):
        idx += 1
        while idx < len(tokens) and tokens[idx].startswith("-"):
            idx += 1
    if idx >= len(tokens):
        return "run_command"
    prog = Path(tokens[idx]).name
    rest = [t for t in tokens[idx + 1 :] if not t.startswith("-")]
    if prog in ("systemctl", "git", "pip", "pip3", "apt", "apt-get", "dnf") and rest:
        return f"{prog} {rest[0]}"
    return prog


def record_approval_decision(
    tool_name: str,
    arguments: dict[str, Any],
    approved: bool,
    storage: Any,
) -> None:
    """Persist user approve/deny decisions so future prompts can surface past rejections."""
    if storage is None:
        return
    try:
        import json
        from datetime import datetime

        sig = _approval_signature(tool_name, arguments)
        raw = storage.get_memory("approval_history")
        history: dict[str, dict[str, Any]] = json.loads(raw) if raw else {}
        if not isinstance(history, dict):
            history = {}
        entry = history.get(sig)
        if not isinstance(entry, dict):
            entry = {"approved": 0, "denied": 0}
        key = "approved" if approved else "denied"
        entry[key] = int(entry.get(key, 0) or 0) + 1
        entry["last_ts"] = datetime.now().isoformat(timespec="seconds")
        history[sig] = entry
        if len(history) > 100:
            oldest = sorted(history.items(), key=lambda kv: str(kv[1].get("last_ts", "")))[: len(history) - 100]
            for k, _ in oldest:
                history.pop(k, None)
        storage.set_memory("approval_history", json.dumps(history, ensure_ascii=False))
        if not approved:
            storage.set_memory(
                f"approval_denied:{sig}",
                f"User previously denied `{sig}` ({entry['denied']}x)",
            )
    except Exception as exc:
        logger.debug("record_approval_decision failed: %s", exc)


def neural_risk_note(
    tool_name: str,
    arguments: dict[str, Any],
    storage: Any,
    neural_engine: Any = None,
) -> str:
    """Query NeuralEngine associative memory and approval history for risk warnings."""
    if storage is None and neural_engine is None:
        return ""
    notes: list[str] = []
    if storage is not None:
        try:
            import json

            raw = storage.get_memory("approval_history")
            if raw:
                history = json.loads(raw)
                sig = _approval_signature(tool_name, arguments)
                entry = history.get(sig) if isinstance(history, dict) else None
                if isinstance(entry, dict) and int(entry.get("denied", 0) or 0) >= 1:
                    cnt = int(entry["denied"])
                    notes.append(f"Past denials: you denied similar `{sig}` {cnt}x before")
        except Exception as exc:
            logger.debug("approval_history lookup failed for %s: %s", tool_name, exc)

    try:
        import json

        engine = neural_engine if neural_engine is not None else _get_cached_neural_engine(storage)
        q = f"{tool_name} {json.dumps(arguments, ensure_ascii=False)[:180]}"
        hits = engine.spreading_activation(q, top_k=2)
        for h in hits:
            key = str(h.get("key") or "").lower()
            act = float(h.get("activation", 0.0) or 0.0)
            if act >= 0.55 and any(k in key for k in ("immunity", "failed", "rollback", "regressed")):
                notes.append(f"Neural warning ({act:.2f}): {str(h.get('text') or '')[:140]}")
                break
    except Exception as exc:
        logger.debug("neural_risk_note lookup failed for %s: %s", tool_name, exc)
    return " | ".join(notes)


def is_auto_trust_allowed(tool_name: str, arguments: dict[str, Any]) -> bool:
    """Whether repeated approvals may turn this call into an auto-trusted (no-prompt) pattern."""
    if tool_name in NEVER_AUTO_TRUST_TOOLS:
        return False
    if tool_name != "run_command":
        return True
    first = str(arguments.get("command", "")).strip().split(None, 1)
    return bool(first) and first[0].split("/")[-1] not in NEVER_AUTO_TRUST
