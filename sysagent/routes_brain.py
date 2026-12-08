"""Brain, memory, automation, cortex, and knowledge-search API routes."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException


def build_brain_router(srv: Any) -> APIRouter:
    """Create the APIRouter for memories, automations, brain/cortex, plans, lessons, and search."""
    router = APIRouter()

    @router.get("/api/memories")
    async def api_memories() -> dict[str, Any]:
        return {"memories": srv.storage.list_memories()}

    @router.delete("/api/memories/{key}")
    async def api_delete_memory(key: str) -> dict[str, Any]:
        return {"deleted": srv.storage.delete_memory(key)}

    @router.get("/api/automations")
    async def api_automations() -> dict[str, Any]:
        return {"automations": await asyncio.to_thread(srv.storage.list_automations)}

    @router.post("/api/automations")
    async def api_create_automation(body: dict[str, Any]) -> dict[str, Any]:
        name = str(body.get("name") or "").strip()
        trigger_type = str(body.get("trigger_type") or "").strip()
        trigger_value = str(body.get("trigger_value") or "").strip()
        prompt = str(body.get("prompt") or "").strip()
        if not (name and trigger_type and trigger_value and prompt):
            raise HTTPException(
                status_code=400,
                detail="name, trigger_type, trigger_value, and prompt are required",
            )
        auto_id = await asyncio.to_thread(
            srv.storage.create_automation, name, trigger_type, trigger_value, prompt
        )
        return {
            "id": auto_id,
            "name": name,
            "trigger_type": trigger_type,
            "trigger_value": trigger_value,
        }

    @router.post("/api/automations/{auto_id}/toggle")
    async def api_toggle_automation(auto_id: int) -> dict[str, Any]:
        state = await asyncio.to_thread(srv.storage.toggle_automation, auto_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Automation not found")
        return {"id": auto_id, "enabled": state}

    @router.delete("/api/automations/{auto_id}")
    async def api_delete_automation(auto_id: int) -> dict[str, Any]:
        return {"deleted": await asyncio.to_thread(srv.storage.delete_automation, auto_id)}

    @router.get("/api/brain")
    async def api_brain() -> dict[str, Any]:
        return {
            "enabled": srv.settings.brain_enabled,
            "confidence_threshold": srv.settings.brain_confidence_threshold,
            "quiet_hours": srv.settings.quiet_hours,
            "quiet_now": srv.brain.is_quiet_hours(),
            "questions": srv.storage.list_brain_questions("pending"),
            "rules": srv.storage.list_brain_rules(),
            "thoughts": srv.storage.list_brain_thoughts(limit=20),
            "cortex": await asyncio.to_thread(srv.brain.cortex.get_status),
        }

    @router.get("/api/cortex")
    async def api_cortex() -> dict[str, Any]:
        return await asyncio.to_thread(srv.brain.cortex.get_status)

    @router.post("/api/cortex/dream")
    async def api_cortex_dream() -> dict[str, Any]:
        return await asyncio.to_thread(srv.brain.cortex.run_dream_cycle, True)

    @router.post("/api/cortex/heal")
    async def api_cortex_heal() -> dict[str, Any]:
        return await asyncio.to_thread(srv.brain.cortex.evaluate_predictive_healer, True, True)

    @router.post("/api/cortex/flow")
    async def api_cortex_flow(body: dict[str, Any] | None = None) -> dict[str, Any]:
        mode = (body or {}).get("mode")
        return await asyncio.to_thread(srv.brain.cortex.set_flow_override, mode)

    @router.post("/api/cortex/think")
    async def api_cortex_think() -> dict[str, Any]:
        return await asyncio.to_thread(srv.brain.cortex.inner_monologue_cycle, True)

    @router.post("/api/cortex/research")
    async def api_cortex_research(body: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = body or {}
        err_text = str(payload.get("error_text") or "").strip() or None
        if err_text:
            return await asyncio.to_thread(
                srv.brain.cortex.research_recent_errors, True, err_text, 1
            )
        topic = str(payload.get("topic") or "").strip() or None
        max_topics = max(1, min(5, int(payload.get("max_topics") or 2)))
        return await asyncio.to_thread(
            srv.brain.cortex.research_codebase_cycle, True, topic, max_topics
        )

    @router.get("/api/cortex/brief")
    async def api_cortex_brief() -> dict[str, Any]:
        return await asyncio.to_thread(srv.brain.cortex.generate_daily_brief, False)

    @router.get("/api/cortex/hypotheses")
    async def api_cortex_hypotheses() -> dict[str, Any]:
        from .neural import NeuralEngine

        wm = NeuralEngine(srv.storage).get_status().get("working_memory")
        return {
            "hypotheses": srv.brain.cortex._load_hypotheses(),
            "working_memory": wm,
        }

    @router.post("/api/brain/think")
    async def api_brain_think() -> dict[str, Any]:
        return await srv.brain.think_once(force=True)

    @router.get("/api/brain/digest")
    async def api_brain_digest() -> dict[str, Any]:
        return await srv.brain.generate_daily_digest()

    @router.get("/api/brain/questions")
    async def api_brain_questions(status: str = "pending") -> dict[str, Any]:
        return {"questions": srv.storage.list_brain_questions(status)}

    @router.post("/api/brain/answer/{qid}")
    async def api_brain_answer(qid: int, answer_body: dict[str, Any]) -> dict[str, Any]:
        answer_text = str(answer_body.get("answer", ""))
        learn_rule = bool(answer_body.get("learn_rule", True))
        background = bool(answer_body.get("background", False))
        try:
            return await srv.brain.answer_question(
                qid, answer_text, learn_rule=learn_rule, background=background
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/api/brain/dismiss/{qid}")
    async def api_brain_dismiss(qid: int) -> dict[str, str]:
        srv.storage.resolve_brain_question(qid, "dismissed")
        return {"status": "dismissed"}

    @router.get("/api/brain/rules")
    async def api_brain_rules() -> dict[str, Any]:
        return {"rules": srv.storage.list_brain_rules()}

    @router.put("/api/brain/rules/{rule_id}")
    async def api_update_brain_rule(rule_id: int, body: dict[str, Any]) -> dict[str, Any]:
        ok = srv.storage.update_brain_rule(
            rule_id, str(body.get("pattern", "")), str(body.get("action_policy", ""))
        )
        if not ok:
            raise HTTPException(status_code=404, detail="Rule not found")
        return {"status": "updated", "id": rule_id}

    @router.delete("/api/brain/rules/{rule_id}")
    async def api_delete_brain_rule(rule_id: int) -> dict[str, Any]:
        return {"deleted": srv.storage.delete_brain_rule(rule_id)}

    @router.get("/api/plans")
    async def api_plans() -> dict[str, Any]:
        return {"plans": srv.storage.list_goal_plans(limit=15)}

    @router.get("/api/lessons")
    async def api_lessons() -> dict[str, Any]:
        return {"lessons": srv.storage.list_lessons(limit=20)}

    def _run_search(term: str, limit: int = 25) -> list[dict[str, Any]]:
        cap = max(1, min(100, int(limit or 25)))
        results: list[dict[str, Any]] = []
        if term:
            low = term.lower()
            for s in srv.storage.list_sessions(20):
                if low in s["title"].lower():
                    results.append({"type": "session", "title": s["title"], "detail": s["session_id"]})
            try:
                from .local_mind import LocalMind

                results.extend(LocalMind(srv.storage).hybrid_search_knowledge(term, limit=cap))
            except Exception:
                results.extend(srv.storage.search_knowledge(term, limit=cap))
        return results[:cap]

    @router.get("/api/search")
    async def api_search(q: str = "", limit: int = 25) -> dict[str, Any]:
        return {"results": await asyncio.to_thread(_run_search, q.strip(), limit)}

    @router.post("/api/screen/analyze")
    async def api_screen_analyze(body: dict[str, Any] | None = None) -> dict[str, Any]:
        import json as _json
        from .tools import execute_tool

        payload = body or {}
        args: dict[str, Any] = {}
        if payload.get("question"):
            args["question"] = str(payload["question"])
        if payload.get("image_path"):
            args["image_path"] = str(payload["image_path"])
        raw = await asyncio.to_thread(
            execute_tool, "analyze_screen", args, srv.watcher, srv.storage, srv.plugins, srv.auth
        )
        try:
            return _json.loads(raw) if isinstance(raw, str) else {"status": "ok", "raw": raw}
        except Exception:
            return {"status": "ok", "analysis": str(raw)}

    @router.get("/api/macros")
    async def api_macros_list() -> dict[str, Any]:
        return {"macros": await asyncio.to_thread(srv.brain.cortex.list_macros)}

    @router.post("/api/macros")
    async def api_macros_save(body: dict[str, Any]) -> dict[str, Any]:
        name = str(body.get("name") or "").strip()
        steps = body.get("steps") or []
        if isinstance(steps, str):
            steps = [s.strip() for s in steps.split(";") if s.strip()]
        description = str(body.get("description") or "").strip()
        try:
            macro = await asyncio.to_thread(srv.brain.cortex.save_macro, name, list(steps), description)
            return {"status": "ok", "macro": macro}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.delete("/api/macros/{name}")
    async def api_macros_delete(name: str) -> dict[str, Any]:
        return {"deleted": await asyncio.to_thread(srv.brain.cortex.delete_macro, name)}

    @router.post("/api/macros/synthesize")
    async def api_macros_synthesize() -> dict[str, Any]:
        created = await asyncio.to_thread(srv.brain.cortex.synthesize_habit_macros)
        return {"status": "ok", "created": created, "count": len(created)}

    @router.post("/api/macros/{name}/run")
    async def api_macros_run(name: str) -> dict[str, Any]:
        macros = await asyncio.to_thread(srv.brain.cortex.list_macros)
        macro = next((m for m in macros if str(m.get("name") or "").lower() == name.lower()), None)
        if macro is None:
            raise HTTPException(status_code=404, detail=f"Macro not found: {name}")
        results: list[dict[str, Any]] = []
        for step in macro.get("steps") or []:
            res = await srv.agent.run_turn(session_id=f"macro:{macro['name']}", user_message=str(step), interactive=False)
            results.append({"step": step, "reply": str((res or {}).get("reply") or "")})
        await asyncio.to_thread(srv.brain.cortex.increment_macro_run, macro["name"])
        return {"status": "ok", "macro": macro["name"], "results": results}

    @router.get("/api/policies")
    async def api_policies_list() -> dict[str, Any]:
        from .safety import list_safety_policies

        return {"policies": await asyncio.to_thread(list_safety_policies, srv.storage)}

    @router.post("/api/policies")
    async def api_policies_add(body: dict[str, Any]) -> dict[str, Any]:
        from .safety import add_safety_policy

        try:
            pol = await asyncio.to_thread(
                add_safety_policy,
                srv.storage,
                str(body.get("id") or ""),
                str(body.get("action") or ""),
                str(body.get("command_prefix") or ""),
                str(body.get("path_prefix") or ""),
                str(body.get("tool_name") or ""),
            )
            return {"status": "ok", "policy": pol}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.delete("/api/policies/{rule_id}")
    async def api_policies_delete(rule_id: str) -> dict[str, Any]:
        from .safety import delete_safety_policy

        return {"deleted": await asyncio.to_thread(delete_safety_policy, srv.storage, rule_id)}

    return router
