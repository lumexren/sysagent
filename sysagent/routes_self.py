"""Self-evolution, self-guard, local_mind, neural, prompts, and snapshot/rollback API routes."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, HTTPException

from .prompts import PromptRegistry
from .self_ops import export_brain_bundle, import_brain_bundle


def build_self_router(srv: Any) -> APIRouter:
    """Create the APIRouter for evolve, self-health/guard, prompts, local_mind, neural, and rollback."""
    router = APIRouter()

    @router.get("/api/evolve")
    async def api_evolve() -> dict[str, Any]:
        return {
            "enabled": srv.settings.evolve_enabled,
            "auto_apply": srv.settings.evolve_auto_apply,
            "max_cpu": srv.settings.evolve_max_cpu,
            "max_ram": srv.settings.evolve_max_ram,
            "proposals": srv.storage.list_evolve_proposals(limit=20),
        }

    @router.post("/api/evolve/run")
    async def api_evolve_run() -> dict[str, Any]:
        return await srv.evolver.evolve_once(force=True)

    @router.get("/api/evolve/proposals")
    async def api_evolve_proposals() -> dict[str, Any]:
        return {"proposals": srv.storage.list_evolve_proposals()}

    @router.post("/api/evolve/apply/{proposal_id}")
    async def api_evolve_apply(proposal_id: int) -> dict[str, Any]:
        ok = await asyncio.to_thread(srv.evolver.apply_proposal, proposal_id)
        if not ok:
            raise HTTPException(status_code=400, detail="Proposal not found or failed tests")
        return {"status": "applied", "id": proposal_id}

    @router.post("/api/evolve/reject/{proposal_id}")
    async def api_evolve_reject(proposal_id: int) -> dict[str, str]:
        srv.storage.update_evolve_status(proposal_id, "rejected")
        return {"status": "rejected"}

    @router.post("/api/evolve/rollback")
    async def api_evolve_rollback() -> dict[str, Any]:
        return {"rolled_back": await asyncio.to_thread(srv.evolver.rollback_last_evolve)}

    @router.get("/api/self")
    async def api_self_health() -> dict[str, Any]:
        return await asyncio.to_thread(srv.self_monitor.get_self_health)

    @router.get("/api/self/guard")
    async def api_self_guard() -> dict[str, Any]:
        return await asyncio.to_thread(srv.self_guard.get_status)

    @router.post("/api/self/canary")
    async def api_self_canary() -> dict[str, Any]:
        return await asyncio.to_thread(srv.self_guard.run_canary_probes)

    @router.post("/api/self/calibrate")
    async def api_self_calibrate() -> dict[str, Any]:
        return await asyncio.to_thread(srv.self_guard.calibrate_thresholds)

    @router.post("/api/self/profile")
    async def api_self_profile() -> dict[str, Any]:
        return await asyncio.to_thread(srv.self_guard.run_memory_profiler)

    @router.post("/api/self/eval")
    async def api_self_eval() -> dict[str, Any]:
        return await asyncio.to_thread(srv.self_guard.run_eval_gate)

    @router.get("/api/self/drift")
    async def api_self_drift() -> dict[str, Any]:
        return await asyncio.to_thread(srv.self_guard.run_drift_audit)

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

        return await asyncio.to_thread(analyze_causal_digital_twin, srv.storage, srv.watcher)

    @router.get("/api/self/blast")
    async def api_self_blast(target: str = "execute_tool") -> dict[str, Any]:
        from .evolve_ast import analyze_symbol_blast_radius

        return await asyncio.to_thread(analyze_symbol_blast_radius, target, None, srv.storage)

    @router.get("/api/self/dpo")
    async def api_self_dpo(auto_repair: bool = True) -> dict[str, Any]:
        return await asyncio.to_thread(srv.self_guard.audit_dpo_preferences, auto_repair)

    @router.post("/api/self/doctor")
    async def api_self_doctor() -> dict[str, Any]:
        from .self_learn import run_doctor_auto_repair

        return await asyncio.to_thread(run_doctor_auto_repair, srv.storage, srv.plugins)

    @router.get("/api/prompts")
    async def api_list_prompts() -> dict[str, Any]:
        return {"prompts": PromptRegistry(srv.storage).list_status()}

    @router.post("/api/prompts/evolve")
    async def api_prompts_evolve() -> dict[str, Any]:
        return await srv.evolver.evolve_prompts_once()

    @router.post("/api/prompts/{key}/rollback")
    async def api_prompts_rollback(key: str) -> dict[str, Any]:
        res = PromptRegistry(srv.storage).rollback_prompt(key)
        if res.get("status") == "error":
            raise HTTPException(status_code=404, detail=res.get("error", "Unknown prompt key"))
        return res

    @router.post("/api/self/maintain")
    async def api_self_maintain() -> dict[str, Any]:
        return await asyncio.to_thread(srv.self_monitor.run_maintenance)

    @router.get("/api/local")
    async def api_local_status() -> dict[str, Any]:
        from .local_mind import LocalMind

        return LocalMind(srv.storage).get_status()

    @router.post("/api/local/train")
    async def api_local_train(run_lora: bool = False) -> dict[str, Any]:
        from .local_mind import LocalMind

        return await asyncio.to_thread(LocalMind(srv.storage).train, run_lora)

    @router.post("/api/local/download")
    async def api_local_download(preset: str = "qwen2.5-1.5b") -> dict[str, Any]:
        from .local_mind import download_default_gguf

        path = await asyncio.to_thread(download_default_gguf, preset)
        return {"status": "downloaded", "preset": preset, "path": str(path)}

    @router.post("/api/local/distill")
    async def api_local_distill(count_per_teacher: int = 2) -> dict[str, Any]:
        from .local_mind import LocalMind

        return await asyncio.to_thread(LocalMind(srv.storage).distill_from_teachers, count_per_teacher)

    @router.get("/api/local/curriculum")
    async def api_local_curriculum() -> dict[str, Any]:
        from .local_mind import LocalMind

        return await asyncio.to_thread(LocalMind(srv.storage).build_distillation_curriculum)

    @router.get("/api/neural")
    async def api_neural_status() -> dict[str, Any]:
        from .neural import NeuralEngine

        return NeuralEngine(srv.storage).get_status()

    @router.post("/api/neural/train")
    async def api_neural_train() -> dict[str, Any]:
        from .neural import NeuralEngine

        return await asyncio.to_thread(NeuralEngine(srv.storage).train)

    @router.post("/api/neural/pulse")
    async def api_neural_pulse(body: dict[str, Any] | None = None) -> dict[str, Any]:
        from .neural import NeuralEngine

        q = str((body or {}).get("query") or "system status")
        return await asyncio.to_thread(
            NeuralEngine(srv.storage).pulse, q, srv.watcher.get_health_snapshot()
        )

    @router.get("/api/self/export")
    async def api_self_export() -> dict[str, Any]:
        return export_brain_bundle(srv.storage)

    @router.post("/api/self/import")
    async def api_self_import(bundle: dict[str, Any]) -> dict[str, int]:
        counts = import_brain_bundle(bundle, srv.storage)
        srv.plugins.reload()
        return counts

    @router.post("/api/undo-batch")
    async def api_undo_batch(batch_id: str | None = None) -> dict[str, Any]:
        from .tools import execute_tool

        raw = await asyncio.to_thread(
            execute_tool,
            "undo_batch_actions",
            {"batch_id": batch_id} if batch_id else {},
            srv.watcher,
            srv.storage,
            srv.plugins,
        )
        return json.loads(raw) if isinstance(raw, str) else {"result": raw}

    @router.get("/api/snapshots")
    async def api_snapshots(limit: int = 15) -> dict[str, Any]:
        from .snapshots import unified_snapshots

        return await asyncio.to_thread(unified_snapshots, srv.storage, limit)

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
            srv.storage,
            srv.watcher,
            srv.plugins,
            srv.evolver,
        )

    return router
