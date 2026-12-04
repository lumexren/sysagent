"""NeuralEngine + CognitiveBrain fusion layer."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil

from .config import Settings
from .storage import Storage


class NeuralBrainCortex:
    """Fuses real-time NeuralEngine forecasts/synapses with CognitiveBrain rules and habits."""

    def __init__(
        self,
        settings: Settings,
        storage: Storage,
        watcher: Any = None,
        brain: Any = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.watcher = watcher
        self.brain = brain
        self._last_heal_ts: float = 0.0
        self._last_dream_ts: float = 0.0
        self._last_habit_ts: float = 0.0
        self._last_monologue_ts: float = 0.0
        self._flow_override: str | None = None
        self.last_heal: dict[str, Any] | None = None
        self.last_dream: dict[str, Any] | None = None
        self.last_monologue: dict[str, Any] | None = None
        self._last_research_ts: float = 0.0
        self.last_research: dict[str, Any] = {}
        self._last_error_research_ts: float = 0.0
        self.last_error_research: dict[str, Any] = {}
        self.last_brief: dict[str, Any] = {}
        self.last_flow: dict[str, Any] = {
            "mode": "normal",
            "suppress_low_priority": False,
            "allow_heavy_background": True,
            "reason": "initial",
        }

    def evaluate_flow_state(self) -> dict[str, Any]:
        """Classify active user flow mode from watcher context + NeuralEngine world forecast."""
        if self._flow_override:
            mode = self._flow_override
            state = {
                "mode": mode,
                "suppress_low_priority": mode in {"deep_focus", "meeting_media"},
                "allow_heavy_background": mode == "idle_maintenance",
                "reason": "user_override",
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            }
            self.last_flow = state
            return state

        ctx = str(getattr(self.watcher, "current_context", "normal") or "normal")
        wf: dict[str, Any] = {}
        try:
            from .neural import NeuralEngine

            wf = NeuralEngine(self.storage).predict_world_state()
        except Exception:
            wf = {}

        cpu = psutil.cpu_percent(interval=None)
        pred_role = str(wf.get("predicted_role") or "")
        bottleneck = float(wf.get("bottleneck_prob", 0.0) or 0.0)

        low_battery = False
        try:
            bat = psutil.sensors_battery()
            low_battery = bool(bat is not None and not bat.power_plugged and float(bat.percent) < 30.0)
        except Exception:
            low_battery = False

        hot_thermal = False
        try:
            health = self.watcher.get_health_snapshot()
            temp_c = health.get("max_temp_c") if isinstance(health, dict) else None
            hot_thermal = bool(temp_c is not None and float(temp_c) >= 80.0)
        except Exception:
            hot_thermal = False

        if ctx == "media_meeting":
            mode = "meeting_media"
            reason = "active media/meeting context"
        elif ctx == "developer" or pred_role in {"developer", "coding"}:
            mode = "deep_focus"
            reason = f"coding/developer flow (ctx={ctx}, neural_role={pred_role or 'n/a'})"
        elif cpu < 15.0 and bottleneck < 0.35:
            mode = "idle_maintenance"
            reason = f"low load (cpu={cpu:.1f}%, bottleneck={bottleneck:.2f})"
        else:
            mode = "normal"
            reason = f"standard workload (cpu={cpu:.1f}%)"

        if low_battery:
            reason += " [low battery]"
        if hot_thermal:
            reason += " [high thermal]"

        state = {
            "mode": mode,
            "suppress_low_priority": mode in {"deep_focus", "meeting_media"},
            "allow_heavy_background": (
                mode == "idle_maintenance"
                and bottleneck < 0.5
                and not low_battery
                and not hot_thermal
            ),
            "low_battery": low_battery,
            "hot_thermal": hot_thermal,
            "reason": reason,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.last_flow = state
        return state

    def set_flow_override(self, mode: str | None) -> dict[str, Any]:
        """Allow the user to explicitly override (or clear) the active Flow Guardian mode."""
        valid = {"deep_focus", "meeting_media", "idle_maintenance", "normal"}
        self._flow_override = mode if mode in valid else None
        if mode in valid:
            self.storage.add_brain_thought("act", 90, f"Flow Guardian override -> {mode}")
        return self.evaluate_flow_state()

    def _apply_safe_heal(self) -> dict[str, Any]:
        """Run non-destructive preventative relief (unload warm GGUF, reap idle ACP, trim heap, WAL checkpoint)."""
        import ctypes
        import gc
        import sys

        from .local_inference import _release_all_warm_models

        unloaded = _release_all_warm_models()
        reaped_acp = 0
        try:
            from .agy_acp import reap_idle_acp_transports

            reaped_acp = reap_idle_acp_transports()
        except Exception:
            reaped_acp = 0

        gc.collect()
        trimmed_heap = False
        if sys.platform.startswith("linux"):
            try:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
                trimmed_heap = True
            except Exception:
                trimmed_heap = False

        pruned = self.storage.prune_and_checkpoint(stale_days=30)
        self.storage.add_brain_thought(
            "act",
            90,
            f"Predictive Self-Healer applied: unloaded_gguf={unloaded}, reaped_acp={reaped_acp}, trimmed_heap={trimmed_heap}, pruned_wal={pruned}",
        )
        try:
            from .neural import NeuralEngine

            NeuralEngine(self.storage).online_step("predictive self heal ram cpu", "system_status", reward=1.0)
        except Exception:
            pass
        return {
            "unloaded_gguf": unloaded,
            "reaped_acp": reaped_acp,
            "trimmed_heap": trimmed_heap,
            "pruned_thoughts": pruned,
        }

    def evaluate_predictive_healer(
        self,
        force: bool = False,
        notify: bool = True,
        twin_snapshots: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Predict impending bottleneck/anomaly or process memory leak, match root causes, and offer relief."""
        now = time.monotonic()
        if not force and twin_snapshots is None and (now - self._last_heal_ts) < 1200.0:
            return {"status": "cooldown", "last_heal": self.last_heal}

        wf: dict[str, Any] = {}
        hits: list[dict[str, Any]] = []
        try:
            from .neural import NeuralEngine

            eng = NeuralEngine(self.storage)
            wf = eng.predict_world_state()
            hits = eng.spreading_activation("ram cpu disk bottleneck anomaly spike", top_k=3)
        except Exception:
            wf = {}

        twin: dict[str, Any] = {}
        leaks: list[dict[str, Any]] = []
        try:
            from .self_learn import analyze_causal_digital_twin

            twin = analyze_causal_digital_twin(
                self.storage, self.watcher, snapshots=twin_snapshots
            )
            leaks = list(twin.get("memory_leaks") or [])
        except Exception:
            twin = {}

        prob = float(wf.get("bottleneck_prob", 0.0) or 0.0)
        anomaly = bool(wf.get("anomaly_detected")) or bool(leaks)
        if not force and not anomaly and prob < 0.70:
            return {
                "status": "healthy",
                "bottleneck_prob": prob,
                "anomaly_detected": anomaly,
                "digital_twin": twin,
            }

        top_proc = ""
        try:
            procs = sorted(
                psutil.process_iter(["name", "memory_percent"]),
                key=lambda p: p.info.get("memory_percent") or 0.0,
                reverse=True,
            )
            if procs:
                top_proc = f"{procs[0].info['name']} ({(procs[0].info.get('memory_percent') or 0.0):.1f}% RAM)"
        except Exception:
            pass

        leak_qid: int | None = None
        if leaks:
            top_leak = leaks[0]
            cause_hint = (
                f"memory_leak:{top_leak['name']}(PID {top_leak['pid']}, "
                f"+{top_leak['slope_mb_per_min']} MB/min, OOM ~{top_leak['oom_eta_min']}m)"
            )
            try:
                leak_qid = self.storage.create_brain_question(
                    f"Process '{top_leak['name']}' (PID {top_leak['pid']}) is leaking "
                    f"+{top_leak['slope_mb_per_min']} MB/min (OOM ETA ~{top_leak['oom_eta_min']}m). "
                    f"Terminate PID {top_leak['pid']} or free RAM?",
                    f"Causal Digital Twin leak detection: {top_leak}",
                    f"kill_leak:{top_leak['pid']}",
                )
            except Exception:
                leak_qid = None
        else:
            lessons = self.storage.list_lessons(limit=5)
            lesson_hint = (
                str(lessons[0].get("insight") or lessons[0].get("resolution") or "")[:60]
                if lessons
                else ""
            )
            cause_hint = str(hits[0].get("key")) if hits else (lesson_hint or top_proc or "resource spike")

        summary = (
            f"10m forecast: CPU {wf.get('pred_cpu_10m', '?')}%, RAM {wf.get('pred_ram_10m', '?')}% "
            f"(bottleneck={prob:.2f}). Likely factor: {cause_hint}."
        )
        if top_proc:
            summary += f" Top RAM: {top_proc}."

        self._last_heal_ts = now
        result = {
            "status": "alerted",
            "bottleneck_prob": prob,
            "anomaly_detected": anomaly,
            "cause_hint": cause_hint,
            "top_process": top_proc,
            "summary": summary,
            "digital_twin": twin,
            "leak_question_id": leak_qid,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        self.last_heal = result

        if notify and self.watcher is not None and hasattr(self.watcher, "_send_desktop_notification"):
            def _on_action(act: str) -> None:
                if act == "heal":
                    self._apply_safe_heal()
                elif act == "ignore":
                    self.storage.record_notification_feedback("cortex:predictive_heal", "dismiss")
                    try:
                        from .neural import NeuralEngine

                        NeuralEngine(self.storage).online_step(
                            "predictive self heal", "system_status", reward=-0.6
                        )
                    except Exception:
                        pass

            self.watcher._send_desktop_notification(
                f"{self.settings.agent_name} — Predictive Health",
                summary,
                urgency="critical" if prob >= 0.85 else "normal",
                category="health",
                actions=[("heal", "Free RAM & Clean"), ("ignore", "Ignore")],
                on_action=_on_action,
            )
        return result

    def consolidate_episodic_project_graph(self) -> dict[str, Any]:
        """Extract project names, touched files, and solved topics from session_checkpoints into the Knowledge Graph."""
        projects: set[str] = set()
        edges_added = 0
        project_topics: dict[str, list[str]] = {}
        try:
            checkpoints = self.storage.list_session_checkpoints(limit=40)
        except Exception:
            checkpoints = []

        for cp in checkpoints:
            cwd = str(cp.get("cwd") or "").strip()
            files = cp.get("files") if isinstance(cp.get("files"), list) else []
            topic = str(cp.get("topic") or "").strip()
            proj_name = ""
            if cwd:
                p_cwd = Path(cwd)
                if p_cwd.name and p_cwd.name not in {"home", "eren", "tmp", "/"}:
                    proj_name = p_cwd.name
            if not proj_name and files:
                first_f = Path(str(files[0]))
                parts = [pt for pt in first_f.parts if pt not in {"/", "home", "eren", "Projects", "tmp", "sysagent"}]
                if "Projects" in first_f.parts:
                    idx = first_f.parts.index("Projects")
                    if idx + 1 < len(first_f.parts):
                        proj_name = first_f.parts[idx + 1]
                elif parts:
                    proj_name = first_f.parent.name or parts[0]
            if not proj_name:
                continue

            proj_node = f"project:{proj_name}"
            projects.add(proj_name)
            if topic:
                bucket = project_topics.setdefault(proj_name, [])
                if topic[:80] not in bucket:
                    bucket.append(topic[:80])
                try:
                    self.storage.add_kg_edge(proj_node, "recent_topic", topic[:80])
                    edges_added += 1
                except Exception:
                    pass
            for f_str in files[:6]:
                fname = Path(str(f_str)).name
                if fname:
                    try:
                        self.storage.add_kg_edge(proj_node, "touched_file", fname)
                        edges_added += 1
                    except Exception:
                        pass

        for pname, topics in project_topics.items():
            try:
                self.storage.set_memory(
                    f"project:{pname}",
                    f"Active project '{pname}'; recent work: {' | '.join(topics[:4])}"[:360],
                )
            except Exception:
                pass

        return {
            "projects_indexed": len(projects),
            "kg_edges_added": edges_added,
            "projects": sorted(projects),
        }

    def run_dream_cycle(self, force: bool = False) -> dict[str, Any]:
        """Consolidate memories, decay stale rules, distill recurring patterns, and sync Neural synapses."""
        now = time.monotonic()
        if not force:
            quiet = bool(self.brain and self.brain.is_quiet_hours())
            cpu = psutil.cpu_percent(interval=None)
            ram = psutil.virtual_memory().percent
            if not quiet or cpu >= 35.0 or ram >= 75.0 or (now - self._last_dream_ts) < 43200.0:
                return {"status": "skipped", "reason": "not_quiet_or_cooldown"}

        decayed_mem = 0
        expired_mem = 0
        conflicts_resolved = 0
        decayed_rules = 0
        pruned_thoughts = 0
        expired_questions = 0
        try:
            decayed_mem = int(self.storage.decay_memories() or 0)
        except Exception:
            pass
        try:
            expired_mem = int(self.storage.prune_expired_memories() or 0)
        except Exception:
            pass
        try:
            conflicts_resolved = int(self.storage.resolve_memory_conflicts() or 0)
        except Exception:
            pass
        try:
            decayed_rules = int(self.storage.decay_stale_rules() or 0)
        except Exception:
            pass
        try:
            pruned_thoughts = int(self.storage.prune_and_checkpoint(stale_days=21) or 0)
        except Exception:
            pass
        try:
            expired_questions = int(self.storage.expire_stale_brain_questions(max_age_hours=168) or 0)
        except Exception:
            pass
        pruned_code_mems = 0
        try:
            from .self_ops import prune_stale_codebase_memories

            pruned_code_mems = int(prune_stale_codebase_memories(self.storage) or 0)
        except Exception:
            pass
        codebase_trained = 0
        codebase_researched = 0
        try:
            from .local_mind import LocalMind

            cb_res = LocalMind(self.storage).train_on_own_codebase(force=False)
            codebase_trained = int(cb_res.get("samples", 0) or 0)
            if os.environ.get("SYSAGENT_TESTING") != "1":
                LocalMind(self.storage).sync_semantic_index(max_new=8)
        except Exception:
            pass
        try:
            res_web = self.research_codebase_cycle(force=False, max_topics=1)
            codebase_researched = int(res_web.get("count", 0) or 0)
        except Exception:
            pass

        episodic_projects = self.consolidate_episodic_project_graph()
        thoughts = self.storage.list_brain_thoughts(limit=80)
        decision_counts = Counter(str(t.get("decision") or "") for t in thoughts)

        synapses = 0
        try:
            from .neural import NeuralEngine

            eng = NeuralEngine(self.storage)
            eng.sync_associative_memory()
            synapses = int(eng.get_status().get("synapses", 0))
        except Exception:
            pass

        self._last_dream_ts = now
        report = {
            "status": "completed",
            "decayed_memories": decayed_mem,
            "expired_memories": expired_mem,
            "conflicts_resolved": conflicts_resolved,
            "decayed_rules": decayed_rules,
            "pruned_thoughts": pruned_thoughts,
            "expired_questions": expired_questions,
            "pruned_codebase_memories": pruned_code_mems,
            "codebase_trained_samples": codebase_trained,
            "codebase_researched": codebase_researched,
            "episodic_projects": episodic_projects,
            "thought_summary": dict(decision_counts),
            "synapses": synapses,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        self.last_dream = report
        try:
            self.generate_daily_brief(notify=False)
        except Exception:
            pass
        self.storage.add_brain_thought(
            "dream",
            95,
            f"Dream consolidation: pruned={pruned_thoughts}, decayed_rules={decayed_rules}, synapses={synapses}",
        )
        return report

    def suggest_habit_automations(self, notify: bool = False) -> list[dict[str, Any]]:
        """Combine recurring habits with Neural activation to suggest unscheduled automations."""
        habits = self.storage.get_recurring_habits(min_count=3)
        existing_prompts = {
            str(a.get("prompt", "")).strip().lower() for a in self.storage.list_automations()
        }
        suggestions: list[dict[str, Any]] = []

        eng = None
        try:
            from .neural import NeuralEngine

            eng = NeuralEngine(self.storage)
        except Exception:
            eng = None

        for h in habits[:8]:
            action_txt = str(h.get("detail") or h.get("action") or h.get("category") or "").strip()
            if not action_txt:
                continue
            hour = int(h.get("hour_bucket", h.get("hour", 9)) or 9)
            tval = f"{hour % 24:02d}:00"
            prompt = f"Check and assist with recurring habit: {action_txt}"
            if prompt.lower() in existing_prompts:
                continue
            boost = 0.0
            if eng is not None:
                try:
                    acts = eng.spreading_activation(action_txt, top_k=2)
                    boost = max((float(a.get("activation", 0.0) or 0.0) for a in acts), default=0.0)
                except Exception:
                    boost = 0.0
            occ = int(h.get("hits", h.get("count", 3)) or 3)
            conf = round(min(0.99, 0.55 + 0.05 * occ + 0.25 * boost), 2)
            slug = "".join(ch if ch.isalnum() else "-" for ch in action_txt.lower())[:24].strip("-") or "habit"
            suggestions.append(
                {
                    "name": f"habit-{slug}",
                    "trigger_type": "daily_time",
                    "trigger_value": tval,
                    "prompt": prompt,
                    "occurrences": occ,
                    "confidence": conf,
                }
            )

        suggestions.sort(key=lambda s: float(s["confidence"]), reverse=True)

        now = time.monotonic()
        if (
            notify
            and suggestions
            and (now - self._last_habit_ts) >= 21600.0
            and self.watcher is not None
            and hasattr(self.watcher, "_send_desktop_notification")
        ):
            top = suggestions[0]
            self._last_habit_ts = now

            def _on_habit(act: str) -> None:
                if act == "automate":
                    self.storage.create_automation(
                        top["name"], top["trigger_type"], top["trigger_value"], top["prompt"]
                    )
                    self.storage.add_brain_thought(
                        "act", 90, f"Habit Copilot created automation '{top['name']}' ({top['trigger_value']})"
                    )
                else:
                    self.storage.record_notification_feedback(f"habit:{top['name']}", "dismiss")

            self.watcher._send_desktop_notification(
                f"{self.settings.agent_name} — Habit Suggestion",
                f"Automate '{top['name']}' daily at {top['trigger_value']}? ({top['prompt'][:120]})",
                urgency="low",
                category="info",
                actions=[("automate", "Automate"), ("dismiss", "Dismiss")],
                on_action=_on_habit,
            )

        return suggestions[:5]

    def _load_hypotheses(self) -> list[dict[str, Any]]:
        raw = self.storage.get_memory("cortex:hypotheses")
        if not raw:
            return []
        try:
            data = json.loads(raw)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_hypotheses(self, items: list[dict[str, Any]]) -> None:
        try:
            self.storage.set_memory("cortex:hypotheses", json.dumps(items[-12:], ensure_ascii=False))
        except Exception:
            pass

    def inner_monologue_cycle(self, force: bool = False) -> dict[str, Any]:
        """Form testable hypotheses from high-surprise curiosity items and verify them against live events."""
        now = time.monotonic()
        if not force and (now - self._last_monologue_ts) < 900.0:
            return {"status": "cooldown", "last_monologue": self.last_monologue}
        if not force and not self.last_flow.get("allow_heavy_background", True):
            return {"status": "deferred", "reason": self.last_flow.get("mode", "focus")}

        from .neural import NeuralEngine

        eng = NeuralEngine(self.storage)
        hypotheses = self._load_hypotheses()
        recent_events: list[str] = []
        if self.watcher is not None and hasattr(self.watcher, "get_events"):
            try:
                recent_events = [
                    str(e.get("message") or "")
                    for e in self.watcher.get_events(limit=15)
                    if isinstance(e, dict) and e.get("message")
                ]
            except Exception:
                recent_events = []

        verified = 0
        confirmed = 0
        refuted = 0
        for h in hypotheses:
            if h.get("status") != "pending":
                continue
            verified += 1
            h["checks"] = int(h.get("checks", 0) or 0) + 1
            expected = str(h.get("expected_signal") or "")
            best_sim = max(
                (eng.feature_similarity(expected, ev_txt) for ev_txt in recent_events),
                default=0.0,
            )
            if best_sim >= 0.42:
                h["confirmed"] = int(h.get("confirmed", 0) or 0) + 1
                if h["confirmed"] >= 2:
                    h["status"] = "confirmed"
                    confirmed += 1
                    self.storage.add_lesson(
                        "cortex_hypothesis_confirmed",
                        str(h.get("claim") or "")[:180],
                        expected[:200],
                    )
                    self.storage.add_brain_thought(
                        "think",
                        88,
                        f"Hypothesis confirmed: {str(h.get('claim') or '')[:180]}",
                    )
            elif h["checks"] >= 6:
                h["status"] = "refuted"
                refuted += 1

        formed = 0
        queue = list(eng.meta.get("curiosity_queue") or [])
        if queue:
            top_item = queue.pop(0)
            q_text = str(top_item.get("text") or "").strip()
            if q_text:
                assoc = eng.spreading_activation(q_text, top_k=3)
                claim = f"Recurring high-surprise pattern around: {q_text[:120]}"
                expected_sig = q_text[:160]
                if os.environ.get("SYSAGENT_TESTING") != "1":
                    try:
                        from .local_mind import LocalMind, find_gguf_model

                        if find_gguf_model("reasoning", strict=True):
                            prompt = (
                                f"Observed novel system event: {q_text}\n"
                                f"Related associative nodes: {json.dumps(assoc, ensure_ascii=False)}\n"
                                'Form a concise, testable hypothesis as JSON: {"claim": "...", "expected_signal": "..."}'
                            )
                            raw_r = LocalMind(self.storage).run_gguf_inference(
                                prompt, preferred_role="reasoning", max_tokens=140
                            )
                            if raw_r and "{" in raw_r:
                                obj = json.loads(raw_r[raw_r.find("{") : raw_r.rfind("}") + 1])
                                if isinstance(obj, dict) and obj.get("claim") and obj.get("expected_signal"):
                                    claim = str(obj["claim"])[:200]
                                    expected_sig = str(obj["expected_signal"])[:200]
                    except Exception:
                        pass

                hypotheses.append(
                    {
                        "id": uuid.uuid4().hex[:8],
                        "claim": claim,
                        "expected_signal": expected_sig,
                        "surprise": float(top_item.get("surprise", 0.0) or 0.0),
                        "checks": 0,
                        "confirmed": 0,
                        "status": "pending",
                        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
                formed = 1
                self.storage.add_brain_thought("think", 75, f"[inner-monologue] {claim[:200]}")
            eng._detach_for_write()
            eng.meta["curiosity_queue"] = queue
            eng._save()

        if formed or confirmed:
            try:
                eng.sync_associative_memory()
            except Exception:
                pass
        try:
            self.research_recent_errors(force=False, max_errors=1)
        except Exception:
            pass

        self._save_hypotheses(hypotheses)
        self._last_monologue_ts = now
        summary = {
            "status": "ok",
            "verified": verified,
            "confirmed": confirmed,
            "refuted": refuted,
            "formed": formed,
            "active_hypotheses": sum(1 for h in hypotheses if h.get("status") == "pending"),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        self.last_monologue = summary
        return summary

    def research_codebase_cycle(
        self,
        force: bool = False,
        topic: str | None = None,
        max_topics: int = 2,
    ) -> dict[str, Any]:
        """Autonomously search the web for libraries/concepts used in SysAgent's codebase."""
        now = time.monotonic()
        if not force:
            if os.environ.get("SYSAGENT_TESTING") == "1":
                return {"status": "skipped", "reason": "testing"}
            if (now - self._last_research_ts) < 21600.0:
                return {"status": "cooldown", "last_research": self.last_research}
            if not self.last_flow.get("allow_heavy_background", True):
                return {"status": "deferred", "reason": self.last_flow.get("mode", "focus")}

        from .local_mind import LocalMind

        res = LocalMind(self.storage).research_codebase_concepts(topic=topic, max_topics=max_topics)
        self._last_research_ts = now
        self.last_research = res
        if int(res.get("count", 0) or 0) > 0:
            topics_txt = ", ".join(str(x.get("topic") or "") for x in (res.get("researched") or []))
            self.storage.add_brain_thought(
                "research",
                85,
                f"Codebase web research completed ({res['count']}): {topics_txt[:160]}",
            )
        return res

    def research_recent_errors(
        self,
        force: bool = False,
        error_text: str | None = None,
        max_errors: int = 1,
    ) -> dict[str, Any]:
        """Autonomously research recurring watcher/runtime errors on the web and store fixes."""
        from .local_mind import LocalMind

        explicit = str(error_text or "").strip()
        if explicit:
            res = LocalMind(self.storage).research_error_signature(explicit)
            self.last_error_research = res
            if res.get("status") == "ok":
                self.storage.add_brain_thought(
                    "error_research",
                    84,
                    f"Error researched: {str(res.get('signature') or '')[:140]}",
                )
            return res

        now = time.monotonic()
        if not force:
            if os.environ.get("SYSAGENT_TESTING") == "1":
                return {"status": "skipped", "reason": "testing"}
            if (now - self._last_error_research_ts) < 21600.0:
                return {"status": "cooldown", "last_error_research": self.last_error_research}
            if not self.last_flow.get("allow_heavy_background", True):
                return {"status": "deferred", "reason": self.last_flow.get("mode", "focus")}

        events: list[dict[str, Any]] = []
        if self.watcher is not None and hasattr(self.watcher, "get_events"):
            try:
                events = [e for e in self.watcher.get_events(limit=25) if isinstance(e, dict)]
            except Exception:
                events = []

        candidates: list[str] = []
        for ev in events:
            msg = str(ev.get("message") or "").strip()
            cat = str(ev.get("category") or ev.get("source") or "").lower()
            sev = str(ev.get("severity") or "").lower()
            low = msg.lower()
            if msg and (
                sev == "error"
                or cat in {"error", "crash", "systemd", "alert"}
                or any(tok in low for tok in ("failed", "traceback", "exception", "segfault", "oom"))
            ):
                candidates.append(msg)

        if not candidates:
            return {"status": "no_errors", "researched": [], "count": 0}

        mind = LocalMind(self.storage)
        researched: list[dict[str, Any]] = []
        for msg in candidates[: max(1, min(3, int(max_errors)))]:
            out = mind.research_error_signature(msg)
            if out.get("status") == "ok":
                researched.append(out)

        self._last_error_research_ts = now
        summary = {"status": "ok", "researched": researched, "count": len(researched)}
        self.last_error_research = summary
        if researched:
            self.storage.add_brain_thought(
                "error_research",
                84,
                f"Auto-researched {len(researched)} watcher error(s)",
            )
        return summary

    def generate_daily_brief(self, notify: bool = False) -> dict[str, Any]:
        """Generate a concise system & cognitive health brief (failed units, cache size, lessons)."""
        import subprocess
        from pathlib import Path

        failed_units: list[str] = []
        try:
            proc = subprocess.run(
                ["systemctl", "--user", "--failed", "--no-legend", "--plain"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            for ln in proc.stdout.splitlines():
                parts = ln.strip().split()
                if parts:
                    failed_units.append(parts[0])
        except Exception:
            failed_units = []

        cache_mb = 0.0
        cache_dir = Path.home() / ".cache"
        try:
            if cache_dir.is_dir():
                scanned = 0
                total_b = 0
                for sub in cache_dir.iterdir():
                    if sub.is_file():
                        total_b += sub.stat().st_size
                    elif sub.is_dir():
                        for f in sub.rglob("*"):
                            scanned += 1
                            if scanned > 400:
                                break
                            if f.is_file():
                                try:
                                    total_b += f.stat().st_size
                                except OSError:
                                    pass
                cache_mb = round(total_b / (1024 * 1024), 1)
        except Exception:
            cache_mb = 0.0

        hyps = self._load_hypotheses()
        confirmed_hyps = sum(1 for h in hyps if h.get("status") == "confirmed")
        lessons = self.storage.list_lessons(limit=10)
        web_lessons = sum(
            1 for l in lessons if l.get("context") in {"codebase_web_research", "error_web_research"}
        )

        brief_text = (
            f"Failed units: {len(failed_units)} ({', '.join(failed_units[:3]) or 'none'}) | "
            f"~/.cache sample: {cache_mb:.1f} MB | "
            f"Confirmed hypotheses: {confirmed_hyps} | Web lessons: {web_lessons}"
        )
        brief = {
            "status": "ok",
            "failed_units": failed_units[:10],
            "cache_sample_mb": cache_mb,
            "confirmed_hypotheses": confirmed_hyps,
            "active_hypotheses": sum(1 for h in hyps if h.get("status") == "pending"),
            "web_lessons": web_lessons,
            "last_dream": self.last_dream,
            "summary": brief_text,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        self.last_brief = brief
        try:
            self.storage.set_memory("last_daily_brief", json.dumps(brief, ensure_ascii=False))
        except Exception:
            pass

        if notify and self.watcher is not None and hasattr(self.watcher, "_send_desktop_notification"):
            flow = self.last_flow or {}
            if not flow.get("suppress_low_priority"):
                try:
                    self.watcher._send_desktop_notification(
                        "SysAgent — Daily System Brief",
                        brief_text[:240],
                        urgency="low",
                        category="brief",
                    )
                except Exception:
                    pass
        return brief

    def list_macros(self) -> list[dict[str, Any]]:
        """Return saved multi-step workflow macros from persistent storage."""
        try:
            raw = self.storage.get_memory("_internal:macros")
            if raw:
                data = json.loads(raw)
                if isinstance(data, list):
                    return [m for m in data if isinstance(m, dict) and m.get("name")]
        except Exception:
            pass
        return []

    def _save_macros(self, macros: list[dict[str, Any]]) -> None:
        self.storage.set_memory("_internal:macros", json.dumps(macros[:60], ensure_ascii=False))

    def save_macro(
        self,
        name: str,
        steps: list[str],
        description: str = "",
        source: str = "user",
    ) -> dict[str, Any]:
        """Create or update a named workflow macro."""
        import re as _re

        slug = _re.sub(r"[^a-z0-9_-]+", "-", str(name or "").strip().lower()).strip("-")
        if not slug:
            raise ValueError("Macro name cannot be empty.")
        clean_steps = [str(s).strip() for s in steps if str(s).strip()]
        if not clean_steps:
            raise ValueError("Macro must contain at least one step.")

        macros = self.list_macros()
        now_iso = datetime.now().isoformat(timespec="seconds")
        existing = next((m for m in macros if m.get("name") == slug), None)
        if existing is not None:
            existing["steps"] = clean_steps
            existing["description"] = description.strip() or existing.get("description") or clean_steps[0][:100]
            existing["updated_at"] = now_iso
            item = existing
        else:
            item = {
                "name": slug,
                "steps": clean_steps,
                "description": description.strip() or clean_steps[0][:100],
                "source": source,
                "runs": 0,
                "created_at": now_iso,
                "updated_at": now_iso,
            }
            macros.append(item)
        self._save_macros(macros)
        return item

    def delete_macro(self, name: str) -> bool:
        """Delete a saved workflow macro by name."""
        target = str(name or "").strip().lower()
        macros = self.list_macros()
        kept = [m for m in macros if str(m.get("name") or "").lower() != target]
        if len(kept) == len(macros):
            return False
        self._save_macros(kept)
        return True

    def increment_macro_run(self, name: str) -> dict[str, Any] | None:
        """Increment run counter and timestamp for an executed macro."""
        target = str(name or "").strip().lower()
        macros = self.list_macros()
        for m in macros:
            if str(m.get("name") or "").lower() == target:
                m["runs"] = int(m.get("runs", 0) or 0) + 1
                m["last_run_at"] = datetime.now().isoformat(timespec="seconds")
                self._save_macros(macros)
                return m
        return None

    def synthesize_habit_macros(self, min_count: int = 3) -> list[dict[str, Any]]:
        """Convert recurring user habits into reusable one-command workflow macros."""
        import re as _re

        habits = self.storage.get_recurring_habits(min_count=min_count)
        existing_steps = {
            " | ".join(str(s).strip().lower() for s in (m.get("steps") or []))
            for m in self.list_macros()
        }
        existing_names = {str(m.get("name") or "").lower() for m in self.list_macros()}
        created: list[dict[str, Any]] = []
        for h in habits:
            prompt = str(h.get("prompt") or h.get("detail") or "").strip()
            if not prompt or prompt.lower() in existing_steps:
                continue
            words = _re.findall(r"[a-z0-9]+", prompt.lower())[:3]
            base_slug = "habit-" + ("-".join(words) if words else "workflow")
            slug = base_slug
            idx = 2
            while slug in existing_names:
                slug = f"{base_slug}-{idx}"
                idx += 1
            hits = int(h.get("hits") or h.get("count") or min_count)
            item = self.save_macro(
                slug,
                [prompt],
                description=f"Synthesized from {hits}x recurring habit",
                source="habit",
            )
            existing_names.add(slug)
            existing_steps.add(prompt.lower())
            created.append(item)
        return created

    def tick(self) -> dict[str, Any]:
        """Run one lightweight Cortex cycle (Flow -> Predictive Healer -> Dream -> Monologue -> Habit Copilot)."""
        flow = self.evaluate_flow_state()
        heal = self.evaluate_predictive_healer(force=False, notify=not flow["suppress_low_priority"])
        dream = self.run_dream_cycle(force=False)
        monologue = self.inner_monologue_cycle(force=False)
        habits = self.suggest_habit_automations(notify=not flow["suppress_low_priority"])
        return {
            "flow": flow,
            "heal": heal,
            "dream": dream,
            "monologue": monologue,
            "habit_suggestions": len(habits),
        }

    def get_status(self) -> dict[str, Any]:
        return {
            "flow": self.evaluate_flow_state(),
            "last_heal": self.last_heal,
            "last_dream": self.last_dream,
            "last_monologue": self.last_monologue,
            "last_research": self.last_research,
            "last_error_research": self.last_error_research,
            "last_brief": self.last_brief,
            "hypotheses": self._load_hypotheses(),
            "habit_suggestions": self.suggest_habit_automations(notify=False),
        }
