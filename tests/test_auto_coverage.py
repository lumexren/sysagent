# TARGETS_JSON: {"agent.py": [{"kind": "func", "sym": "build_system_instruction"}, {"cls": "AgentManager", "kind": "method", "sym": "resolve_approval"}, {"cls": "AgentManager", "kind": "method", "sym": "run_turn"}, {"cls": "AgentManager", "kind": "method", "sym": "verify_and_transactional_rollback"}], "agy_acp.py": [{"cls": "AgyAcpTransport", "kind": "method", "sym": "is_alive"}, {"cls": "AgyAcpTransport", "kind": "method", "sym": "cancel_session"}, {"cls": "AgyAcpTransport", "kind": "method", "sym": "close_session_key"}, {"cls": "AgyAcpTransport", "kind": "method", "sym": "has_live_session"}, {"kind": "func", "sym": "reap_idle_acp_transports"}], "auth.py": [{"kind": "func", "sym": "build_genai_client"}, {"kind": "func", "sym": "get_auth_status"}, {"kind": "func", "sym": "logout_oauth"}, {"cls": "AuthManager", "kind": "method", "sym": "reload"}, {"kind": "func", "sym": "run_oauth_login"}], "bench.py": [{"kind": "func", "sym": "benchmark_local_models"}], "brain.py": [{"cls": "CognitiveBrain", "kind": "method", "sym": "answer_question"}, {"cls": "CognitiveBrain", "kind": "method", "sym": "generate_daily_digest"}, {"cls": "CognitiveBrain", "kind": "method", "sym": "is_quiet_hours"}, {"cls": "CognitiveBrain", "kind": "method", "sym": "stop"}, {"cls": "CognitiveBrain", "kind": "method", "sym": "refresh_learned_cues"}], "config.py": [{"cls": "Settings", "kind": "attr", "sym": "base_url"}, {"kind": "func", "sym": "persist_env_var"}, {"kind": "func", "sym": "get_cli_bin_name"}], "cortex.py": [{"cls": "NeuralBrainCortex", "kind": "method", "sym": "tick"}, {"cls": "NeuralBrainCortex", "kind": "method", "sym": "consolidate_episodic_project_graph"}, {"cls": "NeuralBrainCortex", "kind": "method", "sym": "research_codebase_cycle"}, {"cls": "NeuralBrainCortex", "kind": "method", "sym": "generate_daily_brief"}, {"cls": "NeuralBrainCortex", "kind": "method", "sym": "research_recent_errors"}, {"cls": "NeuralBrainCortex", "kind": "method", "sym": "delete_macro"}, {"cls": "NeuralBrainCortex", "kind": "method", "sym": "increment_macro_run"}, {"cls": "NeuralBrainCortex", "kind": "method", "sym": "list_macros"}, {"cls": "NeuralBrainCortex", "kind": "method", "sym": "save_macro"}, {"cls": "NeuralBrainCortex", "kind": "method", "sym": "synthesize_habit_macros"}], "desktop_context.py": [{"kind": "func", "sym": "capture_desktop_context"}, {"kind": "func", "sym": "get_active_window_title"}, {"kind": "func", "sym": "get_clipboard_text"}, {"kind": "func", "sym": "get_primary_selection"}, {"kind": "func", "sym": "prompt_launcher_ui"}], "event_bus.py": [{"cls": "InotifyDirWatcher", "kind": "attr", "sym": "watched_dirs"}], "evolve.py": [{"cls": "SelfEvolver", "kind": "method", "sym": "apply_proposal"}, {"cls": "SelfEvolver", "kind": "method", "sym": "evolve_prompts_once"}, {"cls": "SelfEvolver", "kind": "method", "sym": "rollback_last_evolve"}], "evolve_ast.py": [{"kind": "func", "sym": "format_func_sig"}, {"kind": "func", "sym": "analyze_symbol_blast_radius"}, {"kind": "func", "sym": "build_codebase_call_graph"}], "evolve_patch.py": [{"kind": "func", "sym": "apply_patch_text"}, {"kind": "func", "sym": "hot_reload_module"}], "evolve_safety.py": [{"kind": "func", "sym": "check_blast_radius"}, {"kind": "func", "sym": "analyze_module_impact"}], "i18n.py": [{"kind": "func", "sym": "get_translations"}, {"kind": "func", "sym": "resolve_locale"}], "ipc.py": [{"kind": "func", "sym": "ipc_delete"}, {"kind": "func", "sym": "ipc_get"}, {"kind": "func", "sym": "ipc_post"}, {"kind": "func", "sym": "ipc_ws_connect"}, {"kind": "func", "sym": "make_http_client"}], "local_distill.py": [{"cls": "_LocalDistillMixin", "kind": "method", "sym": "research_error_signature"}], "local_inference.py": [{"kind": "func", "sym": "ensure_llama_server"}, {"kind": "func", "sym": "get_llama_cpp_model"}, {"kind": "func", "sym": "get_warm_model_name"}, {"kind": "func", "sym": "inference_lock"}, {"kind": "func", "sym": "touch_warm_model"}, {"kind": "func", "sym": "can_fit_gguf_model"}, {"kind": "func", "sym": "choose_model_with_hysteresis"}, {"kind": "func", "sym": "get_runtime_memory_status"}, {"kind": "func", "sym": "get_vram_info"}, {"kind": "func", "sym": "get_warm_model_idle_sec"}, {"kind": "func", "sym": "get_warm_model_path"}, {"kind": "func", "sym": "can_fit_dual_slot"}, {"kind": "func", "sym": "get_aux_warm_model_name"}, {"kind": "func", "sym": "get_aux_warm_model_path"}], "local_mind.py": [{"cls": "LocalMind", "kind": "method", "sym": "distill_from_teachers"}, {"cls": "LocalMind", "kind": "method", "sym": "embed_text"}, {"kind": "func", "sym": "find_all_gguf_models"}, {"kind": "func", "sym": "find_gguf_model"}, {"cls": "LocalMind", "kind": "method", "sym": "penalize_tool"}, {"cls": "LocalMind", "kind": "method", "sym": "resolve_uncertain_batch"}, {"cls": "LocalMind", "kind": "method", "sym": "retrieve_similar_examples"}, {"cls": "LocalMind", "kind": "method", "sym": "run_gguf_inference"}, {"cls": "LocalMind", "kind": "method", "sym": "sample_user_utterances"}, {"cls": "LocalMind", "kind": "method", "sym": "synthesize_reply"}, {"cls": "LocalMind", "kind": "method", "sym": "try_local_cascade"}, {"kind": "func", "sym": "unload_idle_servers"}, {"cls": "LocalMind", "kind": "method", "sym": "weakest_specialist_role"}, {"cls": "LocalMind", "kind": "method", "sym": "train_on_own_codebase"}, {"kind": "func", "sym": "extract_inline_images"}, {"kind": "func", "sym": "find_mmproj_for_model"}, {"cls": "LocalMind", "kind": "method", "sym": "prewarm_for_routine"}, {"cls": "LocalMind", "kind": "method", "sym": "build_distillation_curriculum"}, {"cls": "LocalMind", "kind": "method", "sym": "underrepresented_tools"}, {"cls": "LocalMind", "kind": "method", "sym": "prune_failed_arg_template"}, {"cls": "LocalMind", "kind": "method", "sym": "record_arg_repair"}, {"cls": "LocalMind", "kind": "method", "sym": "sync_semantic_index"}, {"cls": "LocalMind", "kind": "method", "sym": "local_actor_critic_review"}, {"cls": "LocalMind", "kind": "method", "sym": "record_preference_pair"}, {"cls": "LocalMind", "kind": "method", "sym": "retrieve_contrastive_hints"}], "local_mind_client.py": [{"kind": "func", "sym": "download_default_gguf"}], "logging_setup.py": [{"kind": "func", "sym": "default_log_path"}], "mcp_server.py": [{"kind": "func", "sym": "handle_mcp_request"}, {"kind": "func", "sym": "run_mcp_stdio"}], "neural.py": [{"cls": "NeuralEngine", "kind": "method", "sym": "encode_features"}, {"cls": "NeuralEngine", "kind": "method", "sym": "predict_role_probs"}, {"cls": "NeuralEngine", "kind": "method", "sym": "predict_world_state"}, {"cls": "NeuralEngine", "kind": "method", "sym": "online_preference_step"}, {"cls": "NeuralEngine", "kind": "method", "sym": "feature_similarity"}], "notification.py": [{"cls": "NotificationHandle", "kind": "method", "sym": "cancel"}, {"cls": "NotificationCenter", "kind": "method", "sym": "list_recent"}, {"cls": "NotificationCenter", "kind": "method", "sym": "send"}], "plugins.py": [{"cls": "PluginRegistry", "kind": "method", "sym": "is_safe"}], "prompts.py": [{"cls": "PromptRegistry", "kind": "method", "sym": "get_template"}, {"cls": "PromptRegistry", "kind": "method", "sym": "list_status"}, {"cls": "PromptRegistry", "kind": "method", "sym": "render"}, {"cls": "PromptRegistry", "kind": "method", "sym": "rollback_prompt"}, {"cls": "PromptRegistry", "kind": "method", "sym": "evaluate_prompt_candidate"}], "safety.py": [{"kind": "func", "sym": "compute_dry_run_preview"}, {"kind": "func", "sym": "neural_risk_note"}, {"kind": "func", "sym": "compute_approval_diff"}, {"kind": "func", "sym": "record_approval_decision"}, {"kind": "func", "sym": "evaluate_safety_policies"}], "self_guard.py": [{"cls": "SelfGuard", "kind": "method", "sym": "calibrate_thresholds"}, {"cls": "SelfGuard", "kind": "method", "sym": "mark_clean_shutdown"}, {"cls": "SelfGuard", "kind": "method", "sym": "on_startup"}, {"cls": "SelfGuard", "kind": "method", "sym": "run_canary_probes"}, {"cls": "SelfGuard", "kind": "method", "sym": "run_crash_autopsy"}, {"cls": "SelfGuard", "kind": "method", "sym": "run_memory_profiler"}, {"cls": "SelfGuard", "kind": "method", "sym": "synthesize_skill_candidates"}, {"kind": "func", "sym": "get_calibration"}, {"kind": "func", "sym": "match_cached_fix"}, {"cls": "SelfGuard", "kind": "method", "sym": "get_resilience_status"}, {"cls": "SelfGuard", "kind": "method", "sym": "run_drift_audit"}, {"cls": "SelfGuard", "kind": "method", "sym": "run_eval_gate"}, {"cls": "SelfGuard", "kind": "method", "sym": "audit_dpo_preferences"}], "self_learn.py": [{"kind": "func", "sym": "cluster_signature"}, {"kind": "func", "sym": "create_git_checkpoint"}, {"kind": "func", "sym": "evolve_status_summary"}, {"kind": "func", "sym": "learn_status_summary"}, {"kind": "func", "sym": "run_local_self_play"}, {"kind": "func", "sym": "prune_dead_macro_skills"}, {"kind": "func", "sym": "investigate_root_cause"}, {"kind": "func", "sym": "mine_episodic_workflows"}, {"kind": "func", "sym": "run_doctor_auto_repair"}, {"kind": "func", "sym": "verify_remediation_impact"}], "self_ops.py": [{"kind": "func", "sym": "choose_model"}, {"kind": "func", "sym": "compact_tool_schemas"}, {"kind": "func", "sym": "detect_style_feedback"}, {"kind": "func", "sym": "export_brain_bundle"}, {"cls": "SelfMonitor", "kind": "method", "sym": "get_self_health"}, {"kind": "func", "sym": "import_brain_bundle"}, {"cls": "ToolCache", "kind": "method", "sym": "invalidate_all"}, {"cls": "SelfMonitor", "kind": "method", "sym": "run_maintenance"}, {"kind": "func", "sym": "sync_capabilities_doc"}, {"kind": "func", "sym": "truncate_tool_output"}, {"cls": "ToolCache", "kind": "method", "sym": "calibrate_from_metrics"}, {"cls": "ToolCache", "kind": "method", "sym": "get_ttl"}], "self_resilience.py": [{"cls": "CircuitBreakerRegistry", "kind": "method", "sym": "is_open"}, {"kind": "func", "sym": "refresh_boot_module_hash"}, {"cls": "CircuitBreakerRegistry", "kind": "method", "sym": "release_probe"}, {"kind": "func", "sym": "analyze_command_preflight"}], "snapshots.py": [{"kind": "func", "sym": "list_config_snapshots"}, {"kind": "func", "sym": "perform_rollback"}, {"kind": "func", "sym": "restore_config_snapshot"}, {"kind": "func", "sym": "save_config_snapshot"}, {"kind": "func", "sym": "unified_snapshots"}], "storage.py": [{"cls": "Storage", "kind": "method", "sym": "add_app_usage"}, {"cls": "Storage", "kind": "method", "sym": "create_automation"}, {"cls": "Storage", "kind": "method", "sym": "create_focus_timer"}, {"cls": "Storage", "kind": "method", "sym": "delete_automation"}, {"cls": "Storage", "kind": "method", "sym": "delete_memory"}, {"cls": "Storage", "kind": "method", "sym": "delete_session"}, {"cls": "Storage", "kind": "method", "sym": "get_app_usage"}, {"cls": "Storage", "kind": "method", "sym": "get_interaction_id"}, {"cls": "Storage", "kind": "method", "sym": "get_latest_undoable"}, {"cls": "Storage", "kind": "method", "sym": "get_messages"}, {"cls": "Storage", "kind": "method", "sym": "get_notification_cooldown_multiplier"}, {"cls": "Storage", "kind": "method", "sym": "get_recent_cross_session_messages"}, {"cls": "Storage", "kind": "method", "sym": "get_relevant_context"}, {"cls": "Storage", "kind": "method", "sym": "get_undoable_batch"}, {"cls": "Storage", "kind": "method", "sym": "list_audit_log"}, {"cls": "Storage", "kind": "method", "sym": "list_sessions"}, {"cls": "Storage", "kind": "method", "sym": "list_workflows"}, {"cls": "Storage", "kind": "method", "sym": "mark_automation_ran"}, {"cls": "Storage", "kind": "method", "sym": "mark_undone"}, {"cls": "Storage", "kind": "method", "sym": "pop_due_focus_timers"}, {"cls": "Storage", "kind": "method", "sym": "upsert_session"}, {"cls": "Storage", "kind": "method", "sym": "get_memory"}, {"cls": "Storage", "kind": "method", "sym": "prune_and_checkpoint"}, {"cls": "Storage", "kind": "method", "sym": "decay_memories"}, {"cls": "Storage", "kind": "method", "sym": "prune_expired_memories"}, {"cls": "Storage", "kind": "method", "sym": "resolve_memory_conflicts"}, {"cls": "Storage", "kind": "method", "sym": "toggle_automation"}, {"cls": "Storage", "kind": "method", "sym": "list_automations"}, {"cls": "Storage", "kind": "method", "sym": "format_checkpoint_context"}, {"cls": "Storage", "kind": "method", "sym": "list_session_checkpoints"}, {"cls": "Storage", "kind": "method", "sym": "save_session_checkpoint"}, {"cls": "Storage", "kind": "method", "sym": "search_session_checkpoints"}, {"cls": "Storage", "kind": "method", "sym": "consolidate_knowledge_graph"}], "storage_brain.py": [{"cls": "_BrainStorageMixin", "kind": "method", "sym": "add_brain_rule"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "create_brain_question"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "decay_stale_rules"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "delete_brain_rule"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "get_active_prompt"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "get_brain_question"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "get_evolve_proposal"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "get_goal_plan"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "get_model_quota_today"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "get_recurring_habits"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "get_tool_metrics"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "is_ignored_by_brain_rule"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "list_brain_rules"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "list_brain_thoughts"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "list_goal_plans"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "list_lessons"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "list_prompt_versions"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "prune_database"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "query_kg"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "record_activity"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "record_model_request"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "reinforce_brain_rule"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "resolve_brain_question"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "rollback_prompt_version"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "update_brain_rule"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "update_evolve_status"}, {"cls": "_BrainStorageMixin", "kind": "method", "sym": "update_goal_plan"}], "tool_registry.py": [{"kind": "func", "sym": "get_cacheable_tool_names"}, {"kind": "func", "sym": "get_safe_tool_names"}, {"kind": "func", "sym": "get_tool_handler"}, {"kind": "func", "sym": "get_tool_spec"}], "tools.py": [{"kind": "func", "sym": "get_all_tool_declarations"}, {"kind": "func", "sym": "compress_tool_output"}], "watcher.py": [{"cls": "SystemWatcher", "kind": "method", "sym": "add_event"}, {"cls": "SystemWatcher", "kind": "method", "sym": "get_events"}, {"cls": "SystemEvent", "kind": "method", "sym": "to_dict"}, {"cls": "SystemWatcher", "kind": "method", "sym": "get_event_bus_status"}], "workers.py": [{"cls": "WorkerPool", "kind": "method", "sym": "run_parallel"}]}
"""Auto-synthesized signature and availability coverage tests."""

import importlib
import inspect
import os

os.environ.setdefault("SYSAGENT_BRAIN_ENABLED", "false")
os.environ.setdefault("SYSAGENT_EVOLVE_ENABLED", "false")

_mod_agent = importlib.import_module("sysagent.agent")
assert callable(_mod_agent.build_system_instruction) and inspect.signature(_mod_agent.build_system_instruction) is not None
assert callable(_mod_agent.AgentManager.resolve_approval) and inspect.signature(_mod_agent.AgentManager.resolve_approval) is not None
assert callable(_mod_agent.AgentManager.run_turn) and inspect.signature(_mod_agent.AgentManager.run_turn) is not None
assert callable(_mod_agent.AgentManager.verify_and_transactional_rollback) and inspect.signature(_mod_agent.AgentManager.verify_and_transactional_rollback) is not None
_mod_agy_acp = importlib.import_module("sysagent.agy_acp")
assert callable(_mod_agy_acp.AgyAcpTransport.is_alive) and inspect.signature(_mod_agy_acp.AgyAcpTransport.is_alive) is not None
assert callable(_mod_agy_acp.AgyAcpTransport.cancel_session) and inspect.signature(_mod_agy_acp.AgyAcpTransport.cancel_session) is not None
assert callable(_mod_agy_acp.AgyAcpTransport.close_session_key) and inspect.signature(_mod_agy_acp.AgyAcpTransport.close_session_key) is not None
assert callable(_mod_agy_acp.AgyAcpTransport.has_live_session) and inspect.signature(_mod_agy_acp.AgyAcpTransport.has_live_session) is not None
assert callable(_mod_agy_acp.reap_idle_acp_transports) and inspect.signature(_mod_agy_acp.reap_idle_acp_transports) is not None
_mod_auth = importlib.import_module("sysagent.auth")
assert callable(_mod_auth.build_genai_client) and inspect.signature(_mod_auth.build_genai_client) is not None
assert callable(_mod_auth.get_auth_status) and inspect.signature(_mod_auth.get_auth_status) is not None
assert callable(_mod_auth.logout_oauth) and inspect.signature(_mod_auth.logout_oauth) is not None
assert callable(_mod_auth.AuthManager.reload) and inspect.signature(_mod_auth.AuthManager.reload) is not None
assert callable(_mod_auth.run_oauth_login) and inspect.signature(_mod_auth.run_oauth_login) is not None
_mod_bench = importlib.import_module("sysagent.bench")
assert callable(_mod_bench.benchmark_local_models) and inspect.signature(_mod_bench.benchmark_local_models) is not None
_mod_brain = importlib.import_module("sysagent.brain")
assert callable(_mod_brain.CognitiveBrain.answer_question) and inspect.signature(_mod_brain.CognitiveBrain.answer_question) is not None
assert callable(_mod_brain.CognitiveBrain.generate_daily_digest) and inspect.signature(_mod_brain.CognitiveBrain.generate_daily_digest) is not None
assert callable(_mod_brain.CognitiveBrain.is_quiet_hours) and inspect.signature(_mod_brain.CognitiveBrain.is_quiet_hours) is not None
assert callable(_mod_brain.CognitiveBrain.stop) and inspect.signature(_mod_brain.CognitiveBrain.stop) is not None
assert callable(_mod_brain.CognitiveBrain.refresh_learned_cues) and inspect.signature(_mod_brain.CognitiveBrain.refresh_learned_cues) is not None
_mod_config = importlib.import_module("sysagent.config")
assert hasattr(_mod_config.Settings, 'base_url')
assert callable(_mod_config.persist_env_var) and inspect.signature(_mod_config.persist_env_var) is not None
assert callable(_mod_config.get_cli_bin_name) and inspect.signature(_mod_config.get_cli_bin_name) is not None
_mod_cortex = importlib.import_module("sysagent.cortex")
assert callable(_mod_cortex.NeuralBrainCortex.tick) and inspect.signature(_mod_cortex.NeuralBrainCortex.tick) is not None
assert callable(_mod_cortex.NeuralBrainCortex.consolidate_episodic_project_graph) and inspect.signature(_mod_cortex.NeuralBrainCortex.consolidate_episodic_project_graph) is not None
assert callable(_mod_cortex.NeuralBrainCortex.research_codebase_cycle) and inspect.signature(_mod_cortex.NeuralBrainCortex.research_codebase_cycle) is not None
assert callable(_mod_cortex.NeuralBrainCortex.generate_daily_brief) and inspect.signature(_mod_cortex.NeuralBrainCortex.generate_daily_brief) is not None
assert callable(_mod_cortex.NeuralBrainCortex.research_recent_errors) and inspect.signature(_mod_cortex.NeuralBrainCortex.research_recent_errors) is not None
assert callable(_mod_cortex.NeuralBrainCortex.delete_macro) and inspect.signature(_mod_cortex.NeuralBrainCortex.delete_macro) is not None
assert callable(_mod_cortex.NeuralBrainCortex.increment_macro_run) and inspect.signature(_mod_cortex.NeuralBrainCortex.increment_macro_run) is not None
assert callable(_mod_cortex.NeuralBrainCortex.list_macros) and inspect.signature(_mod_cortex.NeuralBrainCortex.list_macros) is not None
assert callable(_mod_cortex.NeuralBrainCortex.save_macro) and inspect.signature(_mod_cortex.NeuralBrainCortex.save_macro) is not None
assert callable(_mod_cortex.NeuralBrainCortex.synthesize_habit_macros) and inspect.signature(_mod_cortex.NeuralBrainCortex.synthesize_habit_macros) is not None
_mod_desktop_context = importlib.import_module("sysagent.desktop_context")
assert callable(_mod_desktop_context.capture_desktop_context) and inspect.signature(_mod_desktop_context.capture_desktop_context) is not None
assert callable(_mod_desktop_context.get_active_window_title) and inspect.signature(_mod_desktop_context.get_active_window_title) is not None
assert callable(_mod_desktop_context.get_clipboard_text) and inspect.signature(_mod_desktop_context.get_clipboard_text) is not None
assert callable(_mod_desktop_context.get_primary_selection) and inspect.signature(_mod_desktop_context.get_primary_selection) is not None
assert callable(_mod_desktop_context.prompt_launcher_ui) and inspect.signature(_mod_desktop_context.prompt_launcher_ui) is not None
_mod_event_bus = importlib.import_module("sysagent.event_bus")
assert hasattr(_mod_event_bus.InotifyDirWatcher, 'watched_dirs')
_mod_evolve = importlib.import_module("sysagent.evolve")
assert callable(_mod_evolve.SelfEvolver.apply_proposal) and inspect.signature(_mod_evolve.SelfEvolver.apply_proposal) is not None
assert callable(_mod_evolve.SelfEvolver.evolve_prompts_once) and inspect.signature(_mod_evolve.SelfEvolver.evolve_prompts_once) is not None
assert callable(_mod_evolve.SelfEvolver.rollback_last_evolve) and inspect.signature(_mod_evolve.SelfEvolver.rollback_last_evolve) is not None
_mod_evolve_ast = importlib.import_module("sysagent.evolve_ast")
assert callable(_mod_evolve_ast.format_func_sig) and inspect.signature(_mod_evolve_ast.format_func_sig) is not None
assert callable(_mod_evolve_ast.analyze_symbol_blast_radius) and inspect.signature(_mod_evolve_ast.analyze_symbol_blast_radius) is not None
assert callable(_mod_evolve_ast.build_codebase_call_graph) and inspect.signature(_mod_evolve_ast.build_codebase_call_graph) is not None
_mod_evolve_patch = importlib.import_module("sysagent.evolve_patch")
assert callable(_mod_evolve_patch.apply_patch_text) and inspect.signature(_mod_evolve_patch.apply_patch_text) is not None
assert callable(_mod_evolve_patch.hot_reload_module) and inspect.signature(_mod_evolve_patch.hot_reload_module) is not None
_mod_evolve_safety = importlib.import_module("sysagent.evolve_safety")
assert callable(_mod_evolve_safety.check_blast_radius) and inspect.signature(_mod_evolve_safety.check_blast_radius) is not None
assert callable(_mod_evolve_safety.analyze_module_impact) and inspect.signature(_mod_evolve_safety.analyze_module_impact) is not None
_mod_i18n = importlib.import_module("sysagent.i18n")
assert callable(_mod_i18n.get_translations) and inspect.signature(_mod_i18n.get_translations) is not None
assert callable(_mod_i18n.resolve_locale) and inspect.signature(_mod_i18n.resolve_locale) is not None
_mod_ipc = importlib.import_module("sysagent.ipc")
assert callable(_mod_ipc.ipc_delete) and inspect.signature(_mod_ipc.ipc_delete) is not None
assert callable(_mod_ipc.ipc_get) and inspect.signature(_mod_ipc.ipc_get) is not None
assert callable(_mod_ipc.ipc_post) and inspect.signature(_mod_ipc.ipc_post) is not None
assert callable(_mod_ipc.ipc_ws_connect) and inspect.signature(_mod_ipc.ipc_ws_connect) is not None
assert callable(_mod_ipc.make_http_client) and inspect.signature(_mod_ipc.make_http_client) is not None
_mod_local_distill = importlib.import_module("sysagent.local_distill")
assert callable(_mod_local_distill._LocalDistillMixin.research_error_signature) and inspect.signature(_mod_local_distill._LocalDistillMixin.research_error_signature) is not None
_mod_local_inference = importlib.import_module("sysagent.local_inference")
assert callable(_mod_local_inference.ensure_llama_server) and inspect.signature(_mod_local_inference.ensure_llama_server) is not None
assert callable(_mod_local_inference.get_llama_cpp_model) and inspect.signature(_mod_local_inference.get_llama_cpp_model) is not None
assert callable(_mod_local_inference.get_warm_model_name) and inspect.signature(_mod_local_inference.get_warm_model_name) is not None
assert callable(_mod_local_inference.inference_lock) and inspect.signature(_mod_local_inference.inference_lock) is not None
assert callable(_mod_local_inference.touch_warm_model) and inspect.signature(_mod_local_inference.touch_warm_model) is not None
assert callable(_mod_local_inference.can_fit_gguf_model) and inspect.signature(_mod_local_inference.can_fit_gguf_model) is not None
assert callable(_mod_local_inference.choose_model_with_hysteresis) and inspect.signature(_mod_local_inference.choose_model_with_hysteresis) is not None
assert callable(_mod_local_inference.get_runtime_memory_status) and inspect.signature(_mod_local_inference.get_runtime_memory_status) is not None
assert callable(_mod_local_inference.get_vram_info) and inspect.signature(_mod_local_inference.get_vram_info) is not None
assert callable(_mod_local_inference.get_warm_model_idle_sec) and inspect.signature(_mod_local_inference.get_warm_model_idle_sec) is not None
assert callable(_mod_local_inference.get_warm_model_path) and inspect.signature(_mod_local_inference.get_warm_model_path) is not None
assert callable(_mod_local_inference.can_fit_dual_slot) and inspect.signature(_mod_local_inference.can_fit_dual_slot) is not None
assert callable(_mod_local_inference.get_aux_warm_model_name) and inspect.signature(_mod_local_inference.get_aux_warm_model_name) is not None
assert callable(_mod_local_inference.get_aux_warm_model_path) and inspect.signature(_mod_local_inference.get_aux_warm_model_path) is not None
_mod_local_mind = importlib.import_module("sysagent.local_mind")
assert callable(_mod_local_mind.LocalMind.distill_from_teachers) and inspect.signature(_mod_local_mind.LocalMind.distill_from_teachers) is not None
assert callable(_mod_local_mind.LocalMind.embed_text) and inspect.signature(_mod_local_mind.LocalMind.embed_text) is not None
assert callable(_mod_local_mind.find_all_gguf_models) and inspect.signature(_mod_local_mind.find_all_gguf_models) is not None
assert callable(_mod_local_mind.find_gguf_model) and inspect.signature(_mod_local_mind.find_gguf_model) is not None
assert callable(_mod_local_mind.LocalMind.penalize_tool) and inspect.signature(_mod_local_mind.LocalMind.penalize_tool) is not None
assert callable(_mod_local_mind.LocalMind.resolve_uncertain_batch) and inspect.signature(_mod_local_mind.LocalMind.resolve_uncertain_batch) is not None
assert callable(_mod_local_mind.LocalMind.retrieve_similar_examples) and inspect.signature(_mod_local_mind.LocalMind.retrieve_similar_examples) is not None
assert callable(_mod_local_mind.LocalMind.run_gguf_inference) and inspect.signature(_mod_local_mind.LocalMind.run_gguf_inference) is not None
assert callable(_mod_local_mind.LocalMind.sample_user_utterances) and inspect.signature(_mod_local_mind.LocalMind.sample_user_utterances) is not None
assert callable(_mod_local_mind.LocalMind.synthesize_reply) and inspect.signature(_mod_local_mind.LocalMind.synthesize_reply) is not None
assert callable(_mod_local_mind.LocalMind.try_local_cascade) and inspect.signature(_mod_local_mind.LocalMind.try_local_cascade) is not None
assert callable(_mod_local_mind.unload_idle_servers) and inspect.signature(_mod_local_mind.unload_idle_servers) is not None
assert callable(_mod_local_mind.LocalMind.weakest_specialist_role) and inspect.signature(_mod_local_mind.LocalMind.weakest_specialist_role) is not None
assert callable(_mod_local_mind.LocalMind.train_on_own_codebase) and inspect.signature(_mod_local_mind.LocalMind.train_on_own_codebase) is not None
assert callable(_mod_local_mind.extract_inline_images) and inspect.signature(_mod_local_mind.extract_inline_images) is not None
assert callable(_mod_local_mind.find_mmproj_for_model) and inspect.signature(_mod_local_mind.find_mmproj_for_model) is not None
assert callable(_mod_local_mind.LocalMind.prewarm_for_routine) and inspect.signature(_mod_local_mind.LocalMind.prewarm_for_routine) is not None
assert callable(_mod_local_mind.LocalMind.build_distillation_curriculum) and inspect.signature(_mod_local_mind.LocalMind.build_distillation_curriculum) is not None
assert callable(_mod_local_mind.LocalMind.underrepresented_tools) and inspect.signature(_mod_local_mind.LocalMind.underrepresented_tools) is not None
assert callable(_mod_local_mind.LocalMind.prune_failed_arg_template) and inspect.signature(_mod_local_mind.LocalMind.prune_failed_arg_template) is not None
assert callable(_mod_local_mind.LocalMind.record_arg_repair) and inspect.signature(_mod_local_mind.LocalMind.record_arg_repair) is not None
assert callable(_mod_local_mind.LocalMind.sync_semantic_index) and inspect.signature(_mod_local_mind.LocalMind.sync_semantic_index) is not None
assert callable(_mod_local_mind.LocalMind.local_actor_critic_review) and inspect.signature(_mod_local_mind.LocalMind.local_actor_critic_review) is not None
assert callable(_mod_local_mind.LocalMind.record_preference_pair) and inspect.signature(_mod_local_mind.LocalMind.record_preference_pair) is not None
assert callable(_mod_local_mind.LocalMind.retrieve_contrastive_hints) and inspect.signature(_mod_local_mind.LocalMind.retrieve_contrastive_hints) is not None
_mod_local_mind_client = importlib.import_module("sysagent.local_mind_client")
assert callable(_mod_local_mind_client.download_default_gguf) and inspect.signature(_mod_local_mind_client.download_default_gguf) is not None
_mod_logging_setup = importlib.import_module("sysagent.logging_setup")
assert callable(_mod_logging_setup.default_log_path) and inspect.signature(_mod_logging_setup.default_log_path) is not None
_mod_mcp_server = importlib.import_module("sysagent.mcp_server")
assert callable(_mod_mcp_server.handle_mcp_request) and inspect.signature(_mod_mcp_server.handle_mcp_request) is not None
assert callable(_mod_mcp_server.run_mcp_stdio) and inspect.signature(_mod_mcp_server.run_mcp_stdio) is not None
_mod_neural = importlib.import_module("sysagent.neural")
assert callable(_mod_neural.NeuralEngine.encode_features) and inspect.signature(_mod_neural.NeuralEngine.encode_features) is not None
assert callable(_mod_neural.NeuralEngine.predict_role_probs) and inspect.signature(_mod_neural.NeuralEngine.predict_role_probs) is not None
assert callable(_mod_neural.NeuralEngine.predict_world_state) and inspect.signature(_mod_neural.NeuralEngine.predict_world_state) is not None
assert callable(_mod_neural.NeuralEngine.online_preference_step) and inspect.signature(_mod_neural.NeuralEngine.online_preference_step) is not None
assert callable(_mod_neural.NeuralEngine.feature_similarity) and inspect.signature(_mod_neural.NeuralEngine.feature_similarity) is not None
_mod_notification = importlib.import_module("sysagent.notification")
assert callable(_mod_notification.NotificationHandle.cancel) and inspect.signature(_mod_notification.NotificationHandle.cancel) is not None
assert callable(_mod_notification.NotificationCenter.list_recent) and inspect.signature(_mod_notification.NotificationCenter.list_recent) is not None
assert callable(_mod_notification.NotificationCenter.send) and inspect.signature(_mod_notification.NotificationCenter.send) is not None
_mod_plugins = importlib.import_module("sysagent.plugins")
assert callable(_mod_plugins.PluginRegistry.is_safe) and inspect.signature(_mod_plugins.PluginRegistry.is_safe) is not None
_mod_prompts = importlib.import_module("sysagent.prompts")
assert callable(_mod_prompts.PromptRegistry.get_template) and inspect.signature(_mod_prompts.PromptRegistry.get_template) is not None
assert callable(_mod_prompts.PromptRegistry.list_status) and inspect.signature(_mod_prompts.PromptRegistry.list_status) is not None
assert callable(_mod_prompts.PromptRegistry.render) and inspect.signature(_mod_prompts.PromptRegistry.render) is not None
assert callable(_mod_prompts.PromptRegistry.rollback_prompt) and inspect.signature(_mod_prompts.PromptRegistry.rollback_prompt) is not None
assert callable(_mod_prompts.PromptRegistry.evaluate_prompt_candidate) and inspect.signature(_mod_prompts.PromptRegistry.evaluate_prompt_candidate) is not None
_mod_safety = importlib.import_module("sysagent.safety")
assert callable(_mod_safety.compute_dry_run_preview) and inspect.signature(_mod_safety.compute_dry_run_preview) is not None
assert callable(_mod_safety.neural_risk_note) and inspect.signature(_mod_safety.neural_risk_note) is not None
assert callable(_mod_safety.compute_approval_diff) and inspect.signature(_mod_safety.compute_approval_diff) is not None
assert callable(_mod_safety.record_approval_decision) and inspect.signature(_mod_safety.record_approval_decision) is not None
assert callable(_mod_safety.evaluate_safety_policies) and inspect.signature(_mod_safety.evaluate_safety_policies) is not None
_mod_self_guard = importlib.import_module("sysagent.self_guard")
assert callable(_mod_self_guard.SelfGuard.calibrate_thresholds) and inspect.signature(_mod_self_guard.SelfGuard.calibrate_thresholds) is not None
assert callable(_mod_self_guard.SelfGuard.mark_clean_shutdown) and inspect.signature(_mod_self_guard.SelfGuard.mark_clean_shutdown) is not None
assert callable(_mod_self_guard.SelfGuard.on_startup) and inspect.signature(_mod_self_guard.SelfGuard.on_startup) is not None
assert callable(_mod_self_guard.SelfGuard.run_canary_probes) and inspect.signature(_mod_self_guard.SelfGuard.run_canary_probes) is not None
assert callable(_mod_self_guard.SelfGuard.run_crash_autopsy) and inspect.signature(_mod_self_guard.SelfGuard.run_crash_autopsy) is not None
assert callable(_mod_self_guard.SelfGuard.run_memory_profiler) and inspect.signature(_mod_self_guard.SelfGuard.run_memory_profiler) is not None
assert callable(_mod_self_guard.SelfGuard.synthesize_skill_candidates) and inspect.signature(_mod_self_guard.SelfGuard.synthesize_skill_candidates) is not None
assert callable(_mod_self_guard.get_calibration) and inspect.signature(_mod_self_guard.get_calibration) is not None
assert callable(_mod_self_guard.match_cached_fix) and inspect.signature(_mod_self_guard.match_cached_fix) is not None
assert callable(_mod_self_guard.SelfGuard.get_resilience_status) and inspect.signature(_mod_self_guard.SelfGuard.get_resilience_status) is not None
assert callable(_mod_self_guard.SelfGuard.run_drift_audit) and inspect.signature(_mod_self_guard.SelfGuard.run_drift_audit) is not None
assert callable(_mod_self_guard.SelfGuard.run_eval_gate) and inspect.signature(_mod_self_guard.SelfGuard.run_eval_gate) is not None
assert callable(_mod_self_guard.SelfGuard.audit_dpo_preferences) and inspect.signature(_mod_self_guard.SelfGuard.audit_dpo_preferences) is not None
_mod_self_learn = importlib.import_module("sysagent.self_learn")
assert callable(_mod_self_learn.cluster_signature) and inspect.signature(_mod_self_learn.cluster_signature) is not None
assert callable(_mod_self_learn.create_git_checkpoint) and inspect.signature(_mod_self_learn.create_git_checkpoint) is not None
assert callable(_mod_self_learn.evolve_status_summary) and inspect.signature(_mod_self_learn.evolve_status_summary) is not None
assert callable(_mod_self_learn.learn_status_summary) and inspect.signature(_mod_self_learn.learn_status_summary) is not None
assert callable(_mod_self_learn.run_local_self_play) and inspect.signature(_mod_self_learn.run_local_self_play) is not None
assert callable(_mod_self_learn.prune_dead_macro_skills) and inspect.signature(_mod_self_learn.prune_dead_macro_skills) is not None
assert callable(_mod_self_learn.investigate_root_cause) and inspect.signature(_mod_self_learn.investigate_root_cause) is not None
assert callable(_mod_self_learn.mine_episodic_workflows) and inspect.signature(_mod_self_learn.mine_episodic_workflows) is not None
assert callable(_mod_self_learn.run_doctor_auto_repair) and inspect.signature(_mod_self_learn.run_doctor_auto_repair) is not None
assert callable(_mod_self_learn.verify_remediation_impact) and inspect.signature(_mod_self_learn.verify_remediation_impact) is not None
_mod_self_ops = importlib.import_module("sysagent.self_ops")
assert callable(_mod_self_ops.choose_model) and inspect.signature(_mod_self_ops.choose_model) is not None
assert callable(_mod_self_ops.compact_tool_schemas) and inspect.signature(_mod_self_ops.compact_tool_schemas) is not None
assert callable(_mod_self_ops.detect_style_feedback) and inspect.signature(_mod_self_ops.detect_style_feedback) is not None
assert callable(_mod_self_ops.export_brain_bundle) and inspect.signature(_mod_self_ops.export_brain_bundle) is not None
assert callable(_mod_self_ops.SelfMonitor.get_self_health) and inspect.signature(_mod_self_ops.SelfMonitor.get_self_health) is not None
assert callable(_mod_self_ops.import_brain_bundle) and inspect.signature(_mod_self_ops.import_brain_bundle) is not None
assert callable(_mod_self_ops.ToolCache.invalidate_all) and inspect.signature(_mod_self_ops.ToolCache.invalidate_all) is not None
assert callable(_mod_self_ops.SelfMonitor.run_maintenance) and inspect.signature(_mod_self_ops.SelfMonitor.run_maintenance) is not None
assert callable(_mod_self_ops.sync_capabilities_doc) and inspect.signature(_mod_self_ops.sync_capabilities_doc) is not None
assert callable(_mod_self_ops.truncate_tool_output) and inspect.signature(_mod_self_ops.truncate_tool_output) is not None
assert callable(_mod_self_ops.ToolCache.calibrate_from_metrics) and inspect.signature(_mod_self_ops.ToolCache.calibrate_from_metrics) is not None
assert callable(_mod_self_ops.ToolCache.get_ttl) and inspect.signature(_mod_self_ops.ToolCache.get_ttl) is not None
_mod_self_resilience = importlib.import_module("sysagent.self_resilience")
assert callable(_mod_self_resilience.CircuitBreakerRegistry.is_open) and inspect.signature(_mod_self_resilience.CircuitBreakerRegistry.is_open) is not None
assert callable(_mod_self_resilience.refresh_boot_module_hash) and inspect.signature(_mod_self_resilience.refresh_boot_module_hash) is not None
assert callable(_mod_self_resilience.CircuitBreakerRegistry.release_probe) and inspect.signature(_mod_self_resilience.CircuitBreakerRegistry.release_probe) is not None
assert callable(_mod_self_resilience.analyze_command_preflight) and inspect.signature(_mod_self_resilience.analyze_command_preflight) is not None
_mod_snapshots = importlib.import_module("sysagent.snapshots")
assert callable(_mod_snapshots.list_config_snapshots) and inspect.signature(_mod_snapshots.list_config_snapshots) is not None
assert callable(_mod_snapshots.perform_rollback) and inspect.signature(_mod_snapshots.perform_rollback) is not None
assert callable(_mod_snapshots.restore_config_snapshot) and inspect.signature(_mod_snapshots.restore_config_snapshot) is not None
assert callable(_mod_snapshots.save_config_snapshot) and inspect.signature(_mod_snapshots.save_config_snapshot) is not None
assert callable(_mod_snapshots.unified_snapshots) and inspect.signature(_mod_snapshots.unified_snapshots) is not None
_mod_storage = importlib.import_module("sysagent.storage")
assert callable(_mod_storage.Storage.add_app_usage) and inspect.signature(_mod_storage.Storage.add_app_usage) is not None
assert callable(_mod_storage.Storage.create_automation) and inspect.signature(_mod_storage.Storage.create_automation) is not None
assert callable(_mod_storage.Storage.create_focus_timer) and inspect.signature(_mod_storage.Storage.create_focus_timer) is not None
assert callable(_mod_storage.Storage.delete_automation) and inspect.signature(_mod_storage.Storage.delete_automation) is not None
assert callable(_mod_storage.Storage.delete_memory) and inspect.signature(_mod_storage.Storage.delete_memory) is not None
assert callable(_mod_storage.Storage.delete_session) and inspect.signature(_mod_storage.Storage.delete_session) is not None
assert callable(_mod_storage.Storage.get_app_usage) and inspect.signature(_mod_storage.Storage.get_app_usage) is not None
assert callable(_mod_storage.Storage.get_interaction_id) and inspect.signature(_mod_storage.Storage.get_interaction_id) is not None
assert callable(_mod_storage.Storage.get_latest_undoable) and inspect.signature(_mod_storage.Storage.get_latest_undoable) is not None
assert callable(_mod_storage.Storage.get_messages) and inspect.signature(_mod_storage.Storage.get_messages) is not None
assert callable(_mod_storage.Storage.get_notification_cooldown_multiplier) and inspect.signature(_mod_storage.Storage.get_notification_cooldown_multiplier) is not None
assert callable(_mod_storage.Storage.get_recent_cross_session_messages) and inspect.signature(_mod_storage.Storage.get_recent_cross_session_messages) is not None
assert callable(_mod_storage.Storage.get_relevant_context) and inspect.signature(_mod_storage.Storage.get_relevant_context) is not None
assert callable(_mod_storage.Storage.get_undoable_batch) and inspect.signature(_mod_storage.Storage.get_undoable_batch) is not None
assert callable(_mod_storage.Storage.list_audit_log) and inspect.signature(_mod_storage.Storage.list_audit_log) is not None
assert callable(_mod_storage.Storage.list_sessions) and inspect.signature(_mod_storage.Storage.list_sessions) is not None
assert callable(_mod_storage.Storage.list_workflows) and inspect.signature(_mod_storage.Storage.list_workflows) is not None
assert callable(_mod_storage.Storage.mark_automation_ran) and inspect.signature(_mod_storage.Storage.mark_automation_ran) is not None
assert callable(_mod_storage.Storage.mark_undone) and inspect.signature(_mod_storage.Storage.mark_undone) is not None
assert callable(_mod_storage.Storage.pop_due_focus_timers) and inspect.signature(_mod_storage.Storage.pop_due_focus_timers) is not None
assert callable(_mod_storage.Storage.upsert_session) and inspect.signature(_mod_storage.Storage.upsert_session) is not None
assert callable(_mod_storage.Storage.get_memory) and inspect.signature(_mod_storage.Storage.get_memory) is not None
assert callable(_mod_storage.Storage.prune_and_checkpoint) and inspect.signature(_mod_storage.Storage.prune_and_checkpoint) is not None
assert callable(_mod_storage.Storage.decay_memories) and inspect.signature(_mod_storage.Storage.decay_memories) is not None
assert callable(_mod_storage.Storage.prune_expired_memories) and inspect.signature(_mod_storage.Storage.prune_expired_memories) is not None
assert callable(_mod_storage.Storage.resolve_memory_conflicts) and inspect.signature(_mod_storage.Storage.resolve_memory_conflicts) is not None
assert callable(_mod_storage.Storage.toggle_automation) and inspect.signature(_mod_storage.Storage.toggle_automation) is not None
assert callable(_mod_storage.Storage.list_automations) and inspect.signature(_mod_storage.Storage.list_automations) is not None
assert callable(_mod_storage.Storage.format_checkpoint_context) and inspect.signature(_mod_storage.Storage.format_checkpoint_context) is not None
assert callable(_mod_storage.Storage.list_session_checkpoints) and inspect.signature(_mod_storage.Storage.list_session_checkpoints) is not None
assert callable(_mod_storage.Storage.save_session_checkpoint) and inspect.signature(_mod_storage.Storage.save_session_checkpoint) is not None
assert callable(_mod_storage.Storage.search_session_checkpoints) and inspect.signature(_mod_storage.Storage.search_session_checkpoints) is not None
assert callable(_mod_storage.Storage.consolidate_knowledge_graph) and inspect.signature(_mod_storage.Storage.consolidate_knowledge_graph) is not None
_mod_storage_brain = importlib.import_module("sysagent.storage_brain")
assert callable(_mod_storage_brain._BrainStorageMixin.add_brain_rule) and inspect.signature(_mod_storage_brain._BrainStorageMixin.add_brain_rule) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.create_brain_question) and inspect.signature(_mod_storage_brain._BrainStorageMixin.create_brain_question) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.decay_stale_rules) and inspect.signature(_mod_storage_brain._BrainStorageMixin.decay_stale_rules) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.delete_brain_rule) and inspect.signature(_mod_storage_brain._BrainStorageMixin.delete_brain_rule) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.get_active_prompt) and inspect.signature(_mod_storage_brain._BrainStorageMixin.get_active_prompt) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.get_brain_question) and inspect.signature(_mod_storage_brain._BrainStorageMixin.get_brain_question) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.get_evolve_proposal) and inspect.signature(_mod_storage_brain._BrainStorageMixin.get_evolve_proposal) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.get_goal_plan) and inspect.signature(_mod_storage_brain._BrainStorageMixin.get_goal_plan) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.get_model_quota_today) and inspect.signature(_mod_storage_brain._BrainStorageMixin.get_model_quota_today) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.get_recurring_habits) and inspect.signature(_mod_storage_brain._BrainStorageMixin.get_recurring_habits) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.get_tool_metrics) and inspect.signature(_mod_storage_brain._BrainStorageMixin.get_tool_metrics) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.is_ignored_by_brain_rule) and inspect.signature(_mod_storage_brain._BrainStorageMixin.is_ignored_by_brain_rule) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.list_brain_rules) and inspect.signature(_mod_storage_brain._BrainStorageMixin.list_brain_rules) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.list_brain_thoughts) and inspect.signature(_mod_storage_brain._BrainStorageMixin.list_brain_thoughts) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.list_goal_plans) and inspect.signature(_mod_storage_brain._BrainStorageMixin.list_goal_plans) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.list_lessons) and inspect.signature(_mod_storage_brain._BrainStorageMixin.list_lessons) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.list_prompt_versions) and inspect.signature(_mod_storage_brain._BrainStorageMixin.list_prompt_versions) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.prune_database) and inspect.signature(_mod_storage_brain._BrainStorageMixin.prune_database) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.query_kg) and inspect.signature(_mod_storage_brain._BrainStorageMixin.query_kg) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.record_activity) and inspect.signature(_mod_storage_brain._BrainStorageMixin.record_activity) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.record_model_request) and inspect.signature(_mod_storage_brain._BrainStorageMixin.record_model_request) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.reinforce_brain_rule) and inspect.signature(_mod_storage_brain._BrainStorageMixin.reinforce_brain_rule) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.resolve_brain_question) and inspect.signature(_mod_storage_brain._BrainStorageMixin.resolve_brain_question) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.rollback_prompt_version) and inspect.signature(_mod_storage_brain._BrainStorageMixin.rollback_prompt_version) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.update_brain_rule) and inspect.signature(_mod_storage_brain._BrainStorageMixin.update_brain_rule) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.update_evolve_status) and inspect.signature(_mod_storage_brain._BrainStorageMixin.update_evolve_status) is not None
assert callable(_mod_storage_brain._BrainStorageMixin.update_goal_plan) and inspect.signature(_mod_storage_brain._BrainStorageMixin.update_goal_plan) is not None
_mod_tool_registry = importlib.import_module("sysagent.tool_registry")
assert callable(_mod_tool_registry.get_cacheable_tool_names) and inspect.signature(_mod_tool_registry.get_cacheable_tool_names) is not None
assert callable(_mod_tool_registry.get_safe_tool_names) and inspect.signature(_mod_tool_registry.get_safe_tool_names) is not None
assert callable(_mod_tool_registry.get_tool_handler) and inspect.signature(_mod_tool_registry.get_tool_handler) is not None
assert callable(_mod_tool_registry.get_tool_spec) and inspect.signature(_mod_tool_registry.get_tool_spec) is not None
_mod_tools = importlib.import_module("sysagent.tools")
assert callable(_mod_tools.get_all_tool_declarations) and inspect.signature(_mod_tools.get_all_tool_declarations) is not None
assert callable(_mod_tools.compress_tool_output) and inspect.signature(_mod_tools.compress_tool_output) is not None
_mod_watcher = importlib.import_module("sysagent.watcher")
assert callable(_mod_watcher.SystemWatcher.add_event) and inspect.signature(_mod_watcher.SystemWatcher.add_event) is not None
assert callable(_mod_watcher.SystemWatcher.get_events) and inspect.signature(_mod_watcher.SystemWatcher.get_events) is not None
assert callable(_mod_watcher.SystemEvent.to_dict) and inspect.signature(_mod_watcher.SystemEvent.to_dict) is not None
assert callable(_mod_watcher.SystemWatcher.get_event_bus_status) and inspect.signature(_mod_watcher.SystemWatcher.get_event_bus_status) is not None
_mod_workers = importlib.import_module("sysagent.workers")
assert callable(_mod_workers.WorkerPool.run_parallel) and inspect.signature(_mod_workers.WorkerPool.run_parallel) is not None

print("AUTO_COVERAGE_TESTS_OK")
