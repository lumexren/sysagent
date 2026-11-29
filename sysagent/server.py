"""FastAPI daemon server for SysAgent (WebSocket + REST API)."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from . import __version__
from .agent import AgentManager
from .auth import AuthManager
from .brain import CognitiveBrain
from .config import get_settings, persist_env_var
from .evolve import SelfEvolver
from .i18n import get_translations, resolve_locale, t
from .logging_setup import configure_logging, get_logger
from .plugins import PluginRegistry
from .prompts import PromptRegistry
from .self_ops import SelfMonitor, export_brain_bundle, import_brain_bundle
from .self_learn import evolve_status_summary, learn_status_summary
from .storage import Storage
from .watcher import SystemWatcher

_BOOT_TIME = time.monotonic()
logger = get_logger(__name__)

settings = get_settings()
auth = AuthManager(settings)
storage = Storage()
plugins = PluginRegistry()
watcher = SystemWatcher(settings, storage=storage)
agent = AgentManager(settings, watcher, storage, plugins=plugins, auth=auth)
brain = CognitiveBrain(settings, watcher, storage, agent)
evolver = SelfEvolver(settings, watcher, storage, agent)
agent.cortex = brain.cortex
evolver.cortex = brain.cortex
self_monitor = SelfMonitor(storage, watcher, plugins=plugins, agent=agent, evolver=evolver)
from .self_guard import SelfGuard

self_guard = SelfGuard(settings, storage, watcher=watcher, agent=agent, evolver=evolver)
self_monitor.self_guard = self_guard
watcher.runtime_refs = {
    "brain": brain,
    "cortex": brain.cortex,
    "evolver": evolver,
    "self_guard": self_guard,
    "self_monitor": self_monitor,
    "agent": agent,
}


async def _run_automation(auto: dict[str, Any], trigger_context: str) -> None:
    prompt = f"[Automation '{auto['name']}'] Trigger: {trigger_context}\nTask: {auto['prompt']}"
    run_sid = f"auto-{auto['id']}-{uuid.uuid4().hex[:6]}"
    try:
        reply = await agent.run_turn(run_sid, prompt)
    finally:
        agent.reset_session(run_sid)
    watcher._send_desktop_notification(f"{settings.agent_name}: {auto['name']}", reply[:200])


async def _inspect_alert(alert_message: str) -> None:
    prompt = (
        f"A background system alert was triggered and the user clicked 'Inspect':\n{alert_message}\n"
        "Inspect the relevant system state using read-only tools and summarize what is happening and what to do."
    )
    run_sid = f"inspect-{uuid.uuid4().hex[:6]}"
    try:
        reply = await agent.run_turn(run_sid, prompt)
    finally:
        agent.reset_session(run_sid)
    watcher._send_desktop_notification(f"{settings.agent_name} Analysis", reply[:240])


watcher.automation_callback = _run_automation
watcher.inspect_callback = _inspect_alert


def _sd_notify(state: str) -> bool:
    """Send a systemd sd_notify datagram (READY=1, WATCHDOG=1, STOPPING=1) if NOTIFY_SOCKET is set."""
    addr = os.environ.get("NOTIFY_SOCKET", "").strip()
    if not addr:
        return False
    target = ("\0" + addr[1:]) if addr.startswith("@") else addr
    sock: socket.socket | None = None
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        sock.sendto(state.encode("utf-8"), target)
        return True
    except OSError:
        return False
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_logging(daemon=True)
    logger.info("Starting SysAgent Daemon v%s", __version__)
    auth.initialize()
    testing_mode = os.environ.get("SYSAGENT_TESTING") == "1"
    watchdog_task: asyncio.Task[None] | None = None
    idle_reap_task: asyncio.Task[None] | None = None
    if not testing_mode:
        await asyncio.to_thread(self_guard.on_startup)
        watcher.start()
        brain.start()
        evolver.start()
        self_monitor.start()
        _sd_notify("READY=1")
        try:
            watchdog_usec = int(os.environ.get("WATCHDOG_USEC", "0") or "0")
        except ValueError:
            watchdog_usec = 0
        if watchdog_usec > 0:
            interval = max(1.0, (watchdog_usec / 1_000_000.0) / 2.5)

            async def _watchdog_loop() -> None:
                while True:
                    await asyncio.sleep(interval)
                    _sd_notify("WATCHDOG=1")

            watchdog_task = asyncio.create_task(_watchdog_loop())

        async def _acp_idle_reap_loop() -> None:
            from .agy_acp import reap_idle_acp_transports

            while True:
                await asyncio.sleep(60.0)
                try:
                    await asyncio.to_thread(reap_idle_acp_transports)
                except Exception:
                    pass

        idle_reap_task = asyncio.create_task(_acp_idle_reap_loop())
    sock = Path(settings.socket_path)

    async def _chmod_socket_when_ready() -> None:
        for _ in range(40):
            if sock.exists():
                try:
                    sock.chmod(0o600)
                except OSError as exc:
                    logger.warning("Could not chmod socket %s: %s", sock, exc)
                return
            await asyncio.sleep(0.1)

    chmod_task = asyncio.create_task(_chmod_socket_when_ready())
    try:
        yield
    finally:
        chmod_task.cancel()
        if watchdog_task is not None:
            watchdog_task.cancel()
        if idle_reap_task is not None:
            idle_reap_task.cancel()
        logger.info("Stopping SysAgent Daemon")
        if not testing_mode:
            _sd_notify("STOPPING=1")
            await self_monitor.stop()
            await evolver.stop()
            await brain.stop()
            await watcher.stop()
            try:
                from .agy_acp import close_shared_acp_transport

                close_shared_acp_transport()
            except Exception:
                pass
            try:
                from .local_gguf import _release_all_warm_models

                _release_all_warm_models()
            except Exception:
                pass
            self_guard.mark_clean_shutdown()


router = APIRouter()


async def auth_middleware(request: Request, call_next):
    if settings.auth_token and request.url.path.startswith("/api/"):
        auth_hdr = request.headers.get("authorization", "")
        query_tok = request.query_params.get("token", "")
        bearer = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
        if bearer != settings.auth_token and query_tok != settings.auth_token:
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    return await call_next(request)


class ApprovalDecision(BaseModel):
    approved: bool


class LocaleUpdate(BaseModel):
    locale: str


class NameUpdate(BaseModel):
    name: str


class TerminalCommand(BaseModel):
    command: str


@router.get("/")
async def index() -> dict[str, str]:
    return {"service": settings.agent_name, "status": "running"}


def _build_status_payload() -> dict[str, Any]:
    a_status = auth.status
    return {
        "status": "running",
        "agent_name": settings.agent_name,
        "model": settings.model,
        "models": {
            "chat": settings.model,
            "light": settings.light_model,
            "evolve": settings.evolve_model,
            "worker": settings.worker_model,
        },
        "approval_mode": settings.approval_mode,
        "locale": settings.locale,
        "api_key_configured": a_status["configured"],
        "auth_mode": a_status["mode"],
        "health": watcher.get_health_snapshot(),
        "workspace_context": watcher.current_context,
        "quota_today": storage.get_model_quota_today(),
        "pending_approvals": len(agent.pending_approvals),
        "pending_brain_questions": len(storage.list_brain_questions("pending")),
        "brain_rules": len(storage.list_brain_rules()),
        "evolve": evolve_status_summary(storage, evolver, settings),
        "learn": learn_status_summary(storage),
        "evolve_proposals": len(storage.list_evolve_proposals(limit=50)),
        "memories": len(storage.list_memories()),
        "lessons": len(storage.list_lessons()),
        "cortex": brain.cortex.last_flow,
        "uptime_sec": int(time.monotonic() - _BOOT_TIME),
    }


@router.get("/api/status")
async def api_status() -> dict[str, Any]:
    return await asyncio.to_thread(_build_status_payload)


@router.get("/api/i18n")
async def api_i18n(locale: str | None = None) -> dict[str, Any]:
    target = locale or settings.locale
    return {"locale": resolve_locale(target), "strings": get_translations(target)}


@router.post("/api/locale")
async def api_set_locale(body: LocaleUpdate) -> dict[str, str]:
    settings.locale = body.locale.strip() or "auto"
    persist_env_var("SYSAGENT_LOCALE", settings.locale)
    return {"status": "updated", "locale": settings.locale}


@router.post("/api/name")
async def api_set_name(body: NameUpdate) -> dict[str, str]:
    new_name = body.name.strip()
    if not new_name:
        raise HTTPException(status_code=400, detail="Agent name cannot be empty")
    settings.agent_name = new_name
    persist_env_var("SYSAGENT_NAME", new_name)
    return {"status": "updated", "agent_name": settings.agent_name}


@router.post("/api/auth/reload")
async def api_auth_reload() -> dict[str, Any]:
    res = auth.reload()
    for field_name in vars(auth.settings):
        setattr(settings, field_name, getattr(auth.settings, field_name))
    return res


@router.get("/api/events")
async def api_events(limit: int = 30) -> dict[str, Any]:
    return {"events": watcher.get_events(limit=limit)}


@router.get("/api/notifications")
async def api_notifications(limit: int = 20) -> dict[str, Any]:
    return {"notifications": watcher.notifier.list_recent(limit=limit)}


@router.post("/api/approve/{approval_id}")
async def api_approve(approval_id: str, body: ApprovalDecision) -> dict[str, Any]:
    ok = agent.resolve_approval(approval_id, body.approved)
    if not ok:
        raise HTTPException(status_code=404, detail="Approval request not found or expired")
    return {"status": "resolved", "approved": body.approved}


@router.post("/api/reset/{session_id}")
async def api_reset(session_id: str) -> dict[str, str]:
    agent.reset_session(session_id)
    return {"status": "reset", "session_id": session_id}


@router.get("/api/sessions")
async def api_sessions() -> dict[str, Any]:
    return {"sessions": storage.list_sessions()}


@router.get("/api/sessions/{session_id}/messages")
async def api_session_messages(session_id: str) -> dict[str, Any]:
    return {"messages": storage.get_messages(session_id)}


@router.get("/api/checkpoints")
async def api_checkpoints(q: str = "", limit: int = 12) -> dict[str, Any]:
    lim = min(50, max(1, int(limit)))
    if q.strip():
        cps = await asyncio.to_thread(storage.search_session_checkpoints, q.strip(), lim)
    else:
        cps = await asyncio.to_thread(storage.list_session_checkpoints, lim)
    return {"checkpoints": cps}


@router.post("/api/sessions/resume")
async def api_sessions_resume(body: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = body or {}
    query = str(payload.get("query") or payload.get("topic") or "").strip()
    req_sid = str(payload.get("session_id") or "").strip()

    matched_sid: str | None = None
    best_cp: dict[str, Any] | None = None
    candidates: list[dict[str, Any]] = []

    if req_sid:
        sessions = await asyncio.to_thread(storage.list_sessions, 60)
        matched_sid = next(
            (s["session_id"] for s in sessions if s["session_id"] == req_sid),
            None,
        ) or next(
            (s["session_id"] for s in sessions if s["session_id"].startswith(req_sid)),
            None,
        )

    if matched_sid is None and query:
        sessions = await asyncio.to_thread(storage.list_sessions, 60)
        matched_sid = next(
            (s["session_id"] for s in sessions if s["session_id"] == query or s["session_id"].startswith(query)),
            None,
        )
        if matched_sid is None:
            candidates = await asyncio.to_thread(storage.search_session_checkpoints, query, 5)
            if candidates:
                best_cp = candidates[0]
                matched_sid = str(best_cp["session_id"])
            else:
                q_low = query.lower()
                for s in sessions:
                    if q_low in str(s.get("title") or "").lower():
                        matched_sid = str(s["session_id"])
                        break
    elif matched_sid is None:
        candidates = await asyncio.to_thread(storage.list_session_checkpoints, 5)
        if candidates:
            best_cp = candidates[0]
            matched_sid = str(best_cp["session_id"])

    if not matched_sid:
        return {
            "found": False,
            "session_id": None,
            "checkpoint": None,
            "messages": [],
            "context_preview": "",
            "candidates": candidates,
        }

    if best_cp is None:
        cp_rows = await asyncio.to_thread(storage.list_session_checkpoints, 1, matched_sid)
        best_cp = cp_rows[0] if cp_rows else None
    msgs = await asyncio.to_thread(storage.get_messages, matched_sid, 12)
    preview = Storage.format_checkpoint_context(best_cp) if best_cp else ""
    return {
        "found": True,
        "session_id": matched_sid,
        "checkpoint": best_cp,
        "messages": msgs,
        "context_preview": preview,
        "candidates": candidates,
    }


@router.get("/api/memories")
async def api_memories() -> dict[str, Any]:
    return {"memories": storage.list_memories()}


@router.delete("/api/memories/{key}")
async def api_delete_memory(key: str) -> dict[str, Any]:
    return {"deleted": storage.delete_memory(key)}


@router.get("/api/automations")
async def api_automations() -> dict[str, Any]:
    return {"automations": await asyncio.to_thread(storage.list_automations)}


@router.post("/api/automations")
async def api_create_automation(body: dict[str, Any]) -> dict[str, Any]:
    name = str(body.get("name") or "").strip()
    trigger_type = str(body.get("trigger_type") or "").strip()
    trigger_value = str(body.get("trigger_value") or "").strip()
    prompt = str(body.get("prompt") or "").strip()
    if not (name and trigger_type and trigger_value and prompt):
        raise HTTPException(status_code=400, detail="name, trigger_type, trigger_value, and prompt are required")
    auto_id = await asyncio.to_thread(
        storage.create_automation, name, trigger_type, trigger_value, prompt
    )
    return {"id": auto_id, "name": name, "trigger_type": trigger_type, "trigger_value": trigger_value}


@router.post("/api/automations/{auto_id}/toggle")
async def api_toggle_automation(auto_id: int) -> dict[str, Any]:
    state = await asyncio.to_thread(storage.toggle_automation, auto_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Automation not found")
    return {"id": auto_id, "enabled": state}


@router.delete("/api/automations/{auto_id}")
async def api_delete_automation(auto_id: int) -> dict[str, Any]:
    return {"deleted": await asyncio.to_thread(storage.delete_automation, auto_id)}


@router.get("/api/brain")
async def api_brain() -> dict[str, Any]:
    return {
        "enabled": settings.brain_enabled,
        "confidence_threshold": settings.brain_confidence_threshold,
        "quiet_hours": settings.quiet_hours,
        "quiet_now": brain.is_quiet_hours(),
        "questions": storage.list_brain_questions("pending"),
        "rules": storage.list_brain_rules(),
        "thoughts": storage.list_brain_thoughts(limit=20),
        "cortex": await asyncio.to_thread(brain.cortex.get_status),
    }


@router.get("/api/cortex")
async def api_cortex() -> dict[str, Any]:
    return await asyncio.to_thread(brain.cortex.get_status)


@router.post("/api/cortex/dream")
async def api_cortex_dream() -> dict[str, Any]:
    return await asyncio.to_thread(brain.cortex.run_dream_cycle, True)


@router.post("/api/cortex/heal")
async def api_cortex_heal() -> dict[str, Any]:
    return await asyncio.to_thread(brain.cortex.evaluate_predictive_healer, True, True)


@router.post("/api/cortex/flow")
async def api_cortex_flow(body: dict[str, Any] | None = None) -> dict[str, Any]:
    mode = (body or {}).get("mode")
    return await asyncio.to_thread(brain.cortex.set_flow_override, mode)


@router.post("/api/brain/think")
async def api_brain_think() -> dict[str, Any]:
    return await brain.think_once(force=True)


@router.get("/api/brain/digest")
async def api_brain_digest() -> dict[str, Any]:
    return await brain.generate_daily_digest()


@router.get("/api/brain/questions")
async def api_brain_questions(status: str = "pending") -> dict[str, Any]:
    return {"questions": storage.list_brain_questions(status)}


@router.post("/api/brain/answer/{qid}")
async def api_brain_answer(qid: int, answer_body: dict[str, Any]) -> dict[str, Any]:
    answer_text = str(answer_body.get("answer", ""))
    learn_rule = bool(answer_body.get("learn_rule", True))
    try:
        return await brain.answer_question(qid, answer_text, learn_rule=learn_rule)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/brain/dismiss/{qid}")
async def api_brain_dismiss(qid: int) -> dict[str, str]:
    storage.resolve_brain_question(qid, "dismissed")
    return {"status": "dismissed"}


@router.get("/api/brain/rules")
async def api_brain_rules() -> dict[str, Any]:
    return {"rules": storage.list_brain_rules()}


@router.put("/api/brain/rules/{rule_id}")
async def api_update_brain_rule(rule_id: int, body: dict[str, Any]) -> dict[str, Any]:
    ok = storage.update_brain_rule(rule_id, str(body.get("pattern", "")), str(body.get("action_policy", "")))
    if not ok:
        raise HTTPException(status_code=404, detail="Rule not found")
    return {"status": "updated", "id": rule_id}


@router.delete("/api/brain/rules/{rule_id}")
async def api_delete_brain_rule(rule_id: int) -> dict[str, Any]:
    return {"deleted": storage.delete_brain_rule(rule_id)}


@router.get("/api/plugins")
async def api_plugins() -> dict[str, Any]:
    return {"plugins": list(plugins.tools.keys()), "plugins_dir": str(plugins.plugins_dir)}


@router.get("/api/evolve")
async def api_evolve() -> dict[str, Any]:
    return {
        "enabled": settings.evolve_enabled,
        "auto_apply": settings.evolve_auto_apply,
        "max_cpu": settings.evolve_max_cpu,
        "max_ram": settings.evolve_max_ram,
        "proposals": storage.list_evolve_proposals(limit=20),
    }


@router.post("/api/evolve/run")
async def api_evolve_run() -> dict[str, Any]:
    return await evolver.evolve_once(force=True)


@router.get("/api/evolve/proposals")
async def api_evolve_proposals() -> dict[str, Any]:
    return {"proposals": storage.list_evolve_proposals()}


@router.get("/api/processes")
async def api_processes() -> dict[str, Any]:
    try:
        proc = await asyncio.create_subprocess_exec(
            "ps", "-eo", "pid,%cpu,%mem,comm", "--sort=-%cpu",
            stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        stdout, _ = await proc.communicate()
        lines = stdout.decode("utf-8", errors="ignore").strip().splitlines()
        procs = []
        for line in lines[1:31]:
            parts = line.strip().split(None, 3)
            if len(parts) == 4:
                procs.append({
                    "pid": int(parts[0]),
                    "cpu": float(parts[1]),
                    "mem": float(parts[2]),
                    "name": parts[3]
                })
        return {"processes": procs}
    except Exception as exc:
        return {"processes": [], "error": str(exc)}


@router.post("/api/processes/{pid}/kill")
async def api_kill_process(pid: int) -> dict[str, Any]:
    try:
        proc = await asyncio.create_subprocess_exec(
            "kill", "-9", str(pid), stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        _, stderr = await proc.communicate()
        if proc.returncode != 0:
            detail = stderr.decode("utf-8", errors="ignore").strip() or f"kill failed (rc={proc.returncode})"
            raise HTTPException(status_code=400, detail=detail)
        return {"status": "killed", "pid": pid}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/api/terminal/run")
async def api_terminal_run(body: TerminalCommand) -> dict[str, Any]:
    cmd = body.command.strip()
    if not cmd:
        return {"stdout": "", "stderr": "Empty command", "returncode": 1}
    try:
        proc = await asyncio.create_subprocess_shell(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30.0)
        return {
            "stdout": stdout.decode("utf-8", errors="ignore"),
            "stderr": stderr.decode("utf-8", errors="ignore"),
            "returncode": proc.returncode
        }
    except TimeoutError:
        try:
            proc.kill()
            await proc.wait()
        except ProcessLookupError:
            pass
        return {"stdout": "", "stderr": "Command timed out (30s limit)", "returncode": -1}
    except Exception as exc:
        return {"stdout": "", "stderr": str(exc), "returncode": -1}


@router.get("/api/logs")
async def api_logs(unit: str = "sysagent.service", lines: int = 50) -> dict[str, Any]:
    clean_lines = str(min(200, max(1, int(lines))))
    try:
        proc = await asyncio.create_subprocess_exec(
            "journalctl", f"--user-unit={unit}", "-n", clean_lines, "--no-pager",
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        stdout_bytes, _ = await proc.communicate()
        log_text = stdout_bytes.decode("utf-8", errors="ignore")
        if not log_text.strip():
            proc2 = await asyncio.create_subprocess_exec(
                "journalctl", "-u", unit, "-n", clean_lines, "--no-pager",
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            stdout_bytes2, _ = await proc2.communicate()
            log_text = stdout_bytes2.decode("utf-8", errors="ignore")
        return {"unit": unit, "logs": log_text}
    except Exception as exc:
        return {"unit": unit, "logs": f"Error fetching logs: {exc!s}"}


@router.post("/api/control/{action}")
async def api_quick_control(action: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    from .tools import execute_tool

    body = body or {}
    val = str(body.get("value", ""))
    try:
        if action == "screenshot":
            res = await asyncio.to_thread(execute_tool, "take_screenshot", {}, watcher, storage, plugins)
            if isinstance(res, str) and '"error":' in res:
                raise HTTPException(status_code=500, detail=json.loads(res)["error"])
            return {"status": "success", "message": "Screenshot captured"}
        if action == "volume_set":
            pct = max(0, min(100, int(val or 50)))
            res_str = await asyncio.to_thread(
                execute_tool, "desktop_control", {"action": "volume_set", "value": str(pct)}, watcher, storage, plugins
            )
            data = json.loads(res_str) if isinstance(res_str, str) else {}
            return {"status": "success" if data.get("status") == "ok" else "failed", "value": pct}
        if action == "dnd":
            return {"status": "success", "dnd": val}
        if action == "pomodoro":
            mins = max(1, int(val or 25))
            res_str = await asyncio.to_thread(
                execute_tool, "start_focus_timer", {"minutes": mins, "label": f"Pomodoro ({mins}m)"}, watcher, storage, plugins
            )
            watcher._send_desktop_notification("Pomodoro Started", f"{mins}-minute focus session started.")
            data = json.loads(res_str) if isinstance(res_str, str) else {}
            return {"status": "success", "minutes": mins, "timer_id": data.get("id")}
        raise HTTPException(status_code=400, detail="Unknown control action")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/api/evolve/apply/{proposal_id}")
async def api_evolve_apply(proposal_id: int) -> dict[str, Any]:
    ok = await asyncio.to_thread(evolver.apply_proposal, proposal_id)
    if not ok:
        raise HTTPException(status_code=400, detail="Proposal not found or failed tests")
    return {"status": "applied", "id": proposal_id}


@router.post("/api/evolve/reject/{proposal_id}")
async def api_evolve_reject(proposal_id: int) -> dict[str, str]:
    storage.update_evolve_status(proposal_id, "rejected")
    return {"status": "rejected"}


@router.post("/api/evolve/rollback")
async def api_evolve_rollback() -> dict[str, Any]:
    return {"rolled_back": await asyncio.to_thread(evolver.rollback_last_evolve)}


@router.get("/api/self")
async def api_self_health() -> dict[str, Any]:
    return await asyncio.to_thread(self_monitor.get_self_health)


@router.get("/api/self/guard")
async def api_self_guard() -> dict[str, Any]:
    return await asyncio.to_thread(self_guard.get_status)


@router.post("/api/self/canary")
async def api_self_canary() -> dict[str, Any]:
    return await asyncio.to_thread(self_guard.run_canary_probes)


@router.post("/api/self/calibrate")
async def api_self_calibrate() -> dict[str, Any]:
    return await asyncio.to_thread(self_guard.calibrate_thresholds)


@router.post("/api/self/profile")
async def api_self_profile() -> dict[str, Any]:
    return await asyncio.to_thread(self_guard.run_memory_profiler)


@router.post("/api/self/eval")
async def api_self_eval() -> dict[str, Any]:
    return await asyncio.to_thread(self_guard.run_eval_gate)


@router.get("/api/self/drift")
async def api_self_drift() -> dict[str, Any]:
    return await asyncio.to_thread(self_guard.run_drift_audit)


@router.get("/api/self/breakers")
async def api_self_breakers() -> dict[str, Any]:
    from .self_resilience import get_circuit_breaker

    return {"breakers": get_circuit_breaker().snapshot()}


@router.get("/api/self/quota")
async def api_self_quota() -> dict[str, Any]:
    from .self_resilience import get_quota_governor

    return get_quota_governor().get_status()


@router.get("/api/self/twin")
async def api_self_twin() -> dict[str, Any]:
    from .self_learn import analyze_causal_digital_twin

    return await asyncio.to_thread(analyze_causal_digital_twin, storage, watcher)


@router.get("/api/self/blast")
async def api_self_blast(target: str = "execute_tool") -> dict[str, Any]:
    from .evolve_ast import analyze_symbol_blast_radius

    return await asyncio.to_thread(analyze_symbol_blast_radius, target, None, storage)


@router.get("/api/self/dpo")
async def api_self_dpo(auto_repair: bool = True) -> dict[str, Any]:
    return await asyncio.to_thread(self_guard.audit_dpo_preferences, auto_repair)


@router.post("/api/self/doctor")
async def api_self_doctor() -> dict[str, Any]:
    from .self_learn import run_doctor_auto_repair

    return await asyncio.to_thread(run_doctor_auto_repair, storage, plugins)


@router.get("/api/prompts")
async def api_list_prompts() -> dict[str, Any]:
    return {"prompts": PromptRegistry(storage).list_status()}


@router.post("/api/prompts/evolve")
async def api_prompts_evolve() -> dict[str, Any]:
    return await evolver.evolve_prompts_once()


@router.post("/api/prompts/{key}/rollback")
async def api_prompts_rollback(key: str) -> dict[str, Any]:
    res = PromptRegistry(storage).rollback_prompt(key)
    if res.get("status") == "error":
        raise HTTPException(status_code=404, detail=res.get("error", "Unknown prompt key"))
    return res


@router.post("/api/self/maintain")
async def api_self_maintain() -> dict[str, Any]:
    return await asyncio.to_thread(self_monitor.run_maintenance)


@router.get("/api/local")
async def api_local_status() -> dict[str, Any]:
    from .local_mind import LocalMind

    return LocalMind(storage).get_status()


@router.post("/api/local/train")
async def api_local_train(run_lora: bool = False) -> dict[str, Any]:
    from .local_mind import LocalMind

    return await asyncio.to_thread(LocalMind(storage).train, run_lora)


@router.post("/api/local/download")
async def api_local_download(preset: str = "qwen2.5-1.5b") -> dict[str, Any]:
    from .local_mind import download_default_gguf

    path = await asyncio.to_thread(download_default_gguf, preset)
    return {"status": "downloaded", "preset": preset, "path": str(path)}


@router.post("/api/local/distill")
async def api_local_distill(count_per_teacher: int = 2) -> dict[str, Any]:
    from .local_mind import LocalMind

    return await asyncio.to_thread(LocalMind(storage).distill_from_teachers, count_per_teacher)


@router.get("/api/local/curriculum")
async def api_local_curriculum() -> dict[str, Any]:
    from .local_mind import LocalMind

    return await asyncio.to_thread(LocalMind(storage).build_distillation_curriculum)


@router.get("/api/neural")
async def api_neural_status() -> dict[str, Any]:
    from .neural import NeuralEngine

    return NeuralEngine(storage).get_status()


@router.post("/api/neural/train")
async def api_neural_train() -> dict[str, Any]:
    from .neural import NeuralEngine

    return await asyncio.to_thread(NeuralEngine(storage).train)


@router.post("/api/neural/pulse")
async def api_neural_pulse(body: dict[str, Any] | None = None) -> dict[str, Any]:
    from .neural import NeuralEngine

    q = str((body or {}).get("query") or "system status")
    return await asyncio.to_thread(NeuralEngine(storage).pulse, q, watcher.get_health_snapshot())


@router.get("/api/self/export")
async def api_self_export() -> dict[str, Any]:
    return export_brain_bundle(storage)


@router.post("/api/self/import")
async def api_self_import(bundle: dict[str, Any]) -> dict[str, int]:
    counts = import_brain_bundle(bundle, storage)
    plugins.reload()
    return counts


@router.get("/api/plans")
async def api_plans() -> dict[str, Any]:
    return {"plans": storage.list_goal_plans(limit=15)}


@router.get("/api/lessons")
async def api_lessons() -> dict[str, Any]:
    return {"lessons": storage.list_lessons(limit=20)}


@router.post("/api/undo-batch")
async def api_undo_batch(batch_id: str | None = None) -> dict[str, Any]:
    from .tools import execute_tool

    raw = await asyncio.to_thread(
        execute_tool,
        "undo_batch_actions",
        {"batch_id": batch_id} if batch_id else {},
        watcher,
        storage,
        plugins,
    )
    return json.loads(raw) if isinstance(raw, str) else {"result": raw}


@router.get("/api/snapshots")
async def api_snapshots(limit: int = 15) -> dict[str, Any]:
    from .snapshots import unified_snapshots

    return await asyncio.to_thread(unified_snapshots, storage, limit)


@router.post("/api/rollback")
async def api_rollback(body: dict[str, Any] | None = None) -> dict[str, Any]:
    from .snapshots import perform_rollback

    payload = body or {}
    target = str(payload.get("target", "auto"))
    target_id = payload.get("id")
    return await asyncio.to_thread(
        perform_rollback,
        target,
        str(target_id) if target_id is not None else None,
        storage,
        watcher,
        plugins,
        evolver,
    )


def _run_search(term: str, limit: int = 25) -> list[dict[str, Any]]:
    cap = max(1, min(100, int(limit or 25)))
    results: list[dict[str, Any]] = []
    if term:
        low = term.lower()
        for s in storage.list_sessions(20):
            if low in s["title"].lower():
                results.append({"type": "session", "title": s["title"], "detail": s["session_id"]})
        results.extend(storage.search_knowledge(term, limit=cap))
    return results[:cap]


@router.get("/api/search")
async def api_search(q: str = "", limit: int = 25) -> dict[str, Any]:
    return {"results": await asyncio.to_thread(_run_search, q.strip(), limit)}


@router.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket) -> None:
    if settings.auth_token:
        tok = websocket.query_params.get("token", "")
        if tok != settings.auth_token:
            await websocket.close(code=4401)
            return
    await websocket.accept()
    session_id = websocket.query_params.get("session_id", "default")
    turn_task: asyncio.Task[None] | None = None

    async def emit(payload: dict[str, Any]) -> None:
        try:
            await websocket.send_text(json.dumps(payload, ensure_ascii=False))
        except (WebSocketDisconnect, RuntimeError):
            pass

    async def handle_message(text: str, locale_override: str | None = None) -> None:
        import traceback

        cancelled = False
        try:
            await agent.run_turn(session_id, text, emit=emit, locale=locale_override)
        except asyncio.CancelledError:
            cancelled = True
            for aid, pend in list(agent.pending_approvals.items()):
                if pend.session_id == session_id:
                    agent.resolve_approval(aid, False)
        except Exception as exc:
            tb_lines = traceback.format_exc().strip().splitlines()
            loc_hint = next((ln.strip() for ln in reversed(tb_lines) if ln.strip().startswith("File ")), "")
            storage.add_brain_thought("ignore", 0, f"Chat runtime error ({loc_hint}): {exc}")
            await emit({"type": "error", "message": f"{exc} ({loc_hint})" if loc_hint else str(exc)})
        finally:
            await emit({"type": "done", "cancelled": cancelled} if cancelled else {"type": "done"})

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                await emit({"type": "error", "message": "Invalid JSON message."})
                continue
            if not isinstance(data, dict):
                await emit({"type": "error", "message": "Message must be a JSON object."})
                continue
            msg_type = data.get("type", "message")

            if msg_type == "approval_response":
                approval_id = str(data.get("approval_id", ""))
                approved = bool(data.get("approved", False))
                agent.resolve_approval(approval_id, approved)
            elif msg_type == "cancel":
                for aid, pend in list(agent.pending_approvals.items()):
                    if pend.session_id == session_id:
                        agent.resolve_approval(aid, False)
                agent.cancel_active_turn(session_id)
                if turn_task and not turn_task.done():
                    turn_task.cancel()
                else:
                    await emit({"type": "done", "cancelled": True})
            elif msg_type == "set_model":
                new_model = str(data.get("model") or "").strip()
                if not new_model:
                    await emit({"type": "error", "message": "Model name is required."})
                elif new_model.lower() in {"auto", "default", "reset"}:
                    agent._session_models.pop(session_id, None)
                    if hasattr(agent, "_pinned_models"):
                        agent._pinned_models.pop(session_id, None)
                    agent.sessions.pop(session_id, None)
                    storage.upsert_session(session_id, None)
                    await emit({"type": "system", "message": "Model routing reset to auto."})
                else:
                    agent._session_models[session_id] = new_model
                    if hasattr(agent, "_pinned_models"):
                        agent._pinned_models[session_id] = new_model
                    agent.sessions.pop(session_id, None)
                    storage.upsert_session(session_id, None)
                    if data.get("persist_default"):
                        settings.model = new_model
                        from .config import persist_env_var

                        persist_env_var("SYSAGENT_MODEL", new_model)
                    await emit({"type": "system", "message": f"Model set to {new_model}"})
            elif msg_type == "reset":
                agent.reset_session(session_id)
                await emit({"type": "system", "message": t("chat_reset", settings.locale)})
            elif msg_type == "message":
                user_text = str(data.get("text", "")).strip()
                if not user_text:
                    continue
                if turn_task and not turn_task.done():
                    await emit(
                        {"type": "error", "message": t("prev_task_running", settings.locale)}
                    )
                    continue
                locale_override = data.get("locale")
                turn_task = asyncio.create_task(handle_message(user_text, locale_override))
    except WebSocketDisconnect:
        if turn_task and not turn_task.done():
            agent.cancel_active_turn(session_id)
            turn_task.cancel()


@router.websocket("/ws/evolve")
async def ws_evolve(websocket: WebSocket) -> None:
    if settings.auth_token:
        tok = websocket.query_params.get("token", "")
        if tok != settings.auth_token:
            await websocket.close(code=4401)
            return
    await websocket.accept()

    async def emit_event(payload: dict[str, Any]) -> None:
        try:
            await websocket.send_text(json.dumps(payload, ensure_ascii=False))
        except (WebSocketDisconnect, RuntimeError):
            pass

    try:
        res = await evolver.evolve_once(force=True, emit_event=emit_event)
        await emit_event({"type": "result", "data": res})
    except Exception as exc:
        await emit_event({"type": "error", "message": str(exc)})
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


def create_app() -> FastAPI:
    """Create and configure the SysAgent FastAPI daemon application."""
    instance = FastAPI(title="SysAgent Daemon", version=__version__, lifespan=lifespan)
    instance.middleware("http")(auth_middleware)
    instance.include_router(router)
    instance.state.settings = settings
    instance.state.storage = storage
    instance.state.watcher = watcher
    instance.state.agent = agent
    instance.state.brain = brain
    instance.state.evolver = evolver
    instance.state.self_monitor = self_monitor
    return instance


app = create_app()
