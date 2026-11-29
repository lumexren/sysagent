"""Declaratively registered built-in tools for SysAgent."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timedelta
from typing import Any

from .tool_registry import ToolContext, register_tool


@register_tool("system_status", safe=True, cacheable=True)
def _tool_system_status(ctx: ToolContext) -> str:
    return json.dumps(ctx.watcher.get_health_snapshot(), ensure_ascii=False)


@register_tool("list_events", safe=True, cacheable=True)
def _tool_list_events(ctx: ToolContext) -> str:
    limit = int(ctx.args.get("limit") or 20)
    return json.dumps({"events": ctx.watcher.get_events(limit=limit)}, ensure_ascii=False)


@register_tool("send_notification", safe=True, cacheable=False)
def _tool_send_notification(ctx: ToolContext) -> str:
    ctx.watcher._send_desktop_notification(str(ctx.args["title"]), str(ctx.args["body"]))
    return json.dumps({"status": "sent"}, ensure_ascii=False)


@register_tool("remember_fact", safe=True, cacheable=False)
def _tool_remember_fact(ctx: ToolContext) -> str:
    expires_at = ctx.args.get("expires_at")
    ctx.storage.set_memory(
        str(ctx.args["key"]),
        str(ctx.args["value"]),
        expires_at=str(expires_at) if expires_at else None,
    )
    return json.dumps({"status": "saved", "key": ctx.args["key"]}, ensure_ascii=False)


@register_tool("recall_memories", safe=True, cacheable=True)
def _tool_recall_memories(ctx: ToolContext) -> str:
    include_expired = bool(ctx.args.get("include_expired", False))
    return json.dumps(
        {"memories": ctx.storage.list_memories(include_expired=include_expired)},
        ensure_ascii=False,
    )


@register_tool("forget_memory", safe=True, cacheable=False)
def _tool_forget_memory(ctx: ToolContext) -> str:
    deleted = ctx.storage.delete_memory(str(ctx.args["key"]))
    return json.dumps({"deleted": deleted}, ensure_ascii=False)


@register_tool("create_automation", safe=False, cacheable=False)
def _tool_create_automation(ctx: ToolContext) -> str:
    auto_id = ctx.storage.create_automation(
        str(ctx.args["name"]),
        str(ctx.args["trigger_type"]),
        str(ctx.args["trigger_value"]),
        str(ctx.args["prompt"]),
    )
    return json.dumps({"status": "created", "id": auto_id}, ensure_ascii=False)


@register_tool("list_automations", safe=True, cacheable=False)
def _tool_list_automations(ctx: ToolContext) -> str:
    return json.dumps({"automations": ctx.storage.list_automations()}, ensure_ascii=False)


@register_tool("delete_automation", safe=False, cacheable=False)
def _tool_delete_automation(ctx: ToolContext) -> str:
    deleted = ctx.storage.delete_automation(int(ctx.args["automation_id"]))
    return json.dumps({"deleted": deleted}, ensure_ascii=False)


@register_tool("list_audit_log", safe=True, cacheable=False)
def _tool_list_audit_log(ctx: ToolContext) -> str:
    limit = int(ctx.args.get("limit") or 20)
    return json.dumps({"audit_log": ctx.storage.list_audit_log(limit=limit)}, ensure_ascii=False)


@register_tool("search_memory_and_history", safe=True, cacheable=True)
def _tool_search_memory_and_history(ctx: ToolContext) -> str:
    q = str(ctx.args["query"]).strip()
    limit = min(40, max(1, int(ctx.args.get("limit") or 15)))
    hits = ctx.storage.search_knowledge(q, limit=limit)
    return json.dumps({"query": q, "results": hits}, ensure_ascii=False)


@register_tool("kg_add_relation", safe=True, cacheable=False)
def _tool_kg_add_relation(ctx: ToolContext) -> str:
    ctx.storage.add_kg_edge(
        str(ctx.args["subject"]), str(ctx.args["relation"]), str(ctx.args["object"])
    )
    return json.dumps({"status": "saved"}, ensure_ascii=False)


@register_tool("kg_query", safe=True, cacheable=True)
def _tool_kg_query(ctx: ToolContext) -> str:
    edges = ctx.storage.query_kg(ctx.args.get("entity"))
    return json.dumps({"relations": edges}, ensure_ascii=False)


@register_tool("record_lesson", safe=True, cacheable=False)
def _tool_record_lesson(ctx: ToolContext) -> str:
    lid = ctx.storage.add_lesson(
        str(ctx.args["context"]), str(ctx.args["insight"]), str(ctx.args["resolution"])
    )
    return json.dumps({"status": "recorded", "id": lid}, ensure_ascii=False)


@register_tool("create_goal_plan", safe=True, cacheable=False)
def _tool_create_goal_plan(ctx: ToolContext) -> str:
    steps = [
        {"title": str(s), "status": "pending", "note": ""}
        for s in (ctx.args.get("steps") or [])
    ]
    pid = ctx.storage.create_goal_plan(
        str(ctx.args["goal"]), json.dumps(steps, ensure_ascii=False)
    )
    return json.dumps({"status": "created", "plan_id": pid, "steps": steps}, ensure_ascii=False)


@register_tool("update_goal_step", safe=True, cacheable=False)
def _tool_update_goal_step(ctx: ToolContext) -> str:
    plan = ctx.storage.get_goal_plan(int(ctx.args["plan_id"]))
    if not plan:
        return json.dumps({"error": "Plan not found"})
    steps: list[dict[str, Any]] = json.loads(plan["steps_json"])
    idx = int(ctx.args["step_index"])
    if idx < 0 or idx >= len(steps):
        return json.dumps({"error": f"Invalid step_index {idx}"})
    steps[idx]["status"] = str(ctx.args["status"])
    if ctx.args.get("note"):
        steps[idx]["note"] = str(ctx.args["note"])
    all_done = all(s["status"] in {"done", "skipped"} for s in steps)
    overall = "completed" if all_done else "active"
    ctx.storage.update_goal_plan(plan["id"], json.dumps(steps, ensure_ascii=False), overall)
    return json.dumps(
        {"status": "updated", "plan_status": overall, "steps": steps},
        ensure_ascii=False,
    )


@register_tool("start_focus_timer", safe=True, cacheable=False)
def _tool_start_focus_timer(ctx: ToolContext) -> str:
    mins = max(1, int(ctx.args["minutes"]))
    label = str(ctx.args.get("label") or f"Focus ({mins}m)")
    ends_at = (datetime.now() + timedelta(minutes=mins)).strftime("%Y-%m-%d %H:%M:%S")
    tid = ctx.storage.create_focus_timer(label, ends_at)
    return json.dumps(
        {"status": "started", "id": tid, "label": label, "ends_at": ends_at},
        ensure_ascii=False,
    )


@register_tool("get_app_usage", safe=True, cacheable=False)
def _tool_get_app_usage(ctx: ToolContext) -> str:
    date_str = ctx.args.get("date")
    return json.dumps({"usage": ctx.storage.get_app_usage(date_str)}, ensure_ascii=False)


@register_tool("reload_plugins", safe=True, cacheable=False)
def _tool_reload_plugins(ctx: ToolContext) -> str:
    count = ctx.plugins.reload() if ctx.plugins else 0
    return json.dumps({"status": "reloaded", "plugin_tools": count})


@register_tool("read_clipboard", safe=True, cacheable=False)
def _tool_read_clipboard(_ctx: ToolContext) -> str:
    for cmd in (["wl-paste", "--no-newline"], ["xclip", "-o", "-selection", "clipboard"], ["xsel", "-ob"]):
        if shutil.which(cmd[0]):
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            if proc.returncode == 0:
                return json.dumps({"clipboard": proc.stdout[:6000]}, ensure_ascii=False)
    return json.dumps({"error": "No clipboard content or clipboard tool unavailable."}, ensure_ascii=False)
