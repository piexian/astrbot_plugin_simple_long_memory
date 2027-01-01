"""把嵌套插件配置展平为内部代码读取的扁平键视图。"""

from __future__ import annotations

from typing import Any

FIELD_PATHS: dict[tuple[str, ...], tuple[str, ...]] = {
    (): (
        "kb_name",
        "auto_memorize",
        "extraction_provider_id",
        "decision_provider_id",
    ),
    ("sharing",): (
        "global_memory",
        "share_group_across_groups",
        "share_contacts_across_bots",
        "enable_admin_tools",
        "admin_delete_require_confirm",
    ),
    ("recall",): (
        "max_memories_per_inject",
        "use_reranker",
        "recall_sparse_fusion",
        "recall_dense_weight",
        "optimize_recall_query",
        "optimize_recall_query_timeout",
        "recall_query_max_chars",
        "recall_timeout_seconds",
    ),
    ("recall", "weights"): (
        "recall_weight_importance",
        "recall_weight_frequency",
        "recall_weight_recency",
        "recall_disclosure_bonus",
        "recall_recency_halflife_days",
        "disclosure_scan_limit",
    ),
    ("recall", "links"): (
        "linked_memories_max",
        "linked_min_confidence",
    ),
    ("extraction",): (
        "archive_enabled",
        "archive_unprompted_groups",
        "archive_retention_days",
        "extraction_interval",
        "extraction_min_content_length",
        "memory_ttl_days",
        "max_memory_list_scan",
        "memory_delete_scan_page_size",
    ),
    ("maintenance",): (
        "enabled",
        "model_id",
        "window",
        "cron",
        "max_llm_calls",
        "llm_timeout",
        "max_ops_per_cycle",
        "summaries_enabled",
        "summary_max_items",
        "summary_max_chars",
        "summary_retention_days",
        "persona_summaries_enabled",
        "persona_summary_max_items",
        "persona_summary_max_chars",
    ),
    ("maintenance", "extract"): (
        "extract_enabled",
        "curator_model_id",
        "segment_time_gap_minutes",
        "segment_max_chars",
        "extract_max_blocks_per_cycle",
        "extract_llm_budget_ratio",
    ),
    ("maintenance", "organizer"): (
        "organizer_enabled",
        "organizer_model_id",
        "organizer_batch_size",
        "organizer_merge_batch_size",
    ),
    ("maintenance", "analyst"): (
        "analyst_enabled",
        "analyst_max_new_links",
        "analyst_max_merges",
        "analyst_max_contradictions",
        "analyst_batch_size",
    ),
    ("maintenance", "reviewer"): (
        "reviewer_enabled",
        "reviewer_model_id",
        "reviewer_prompt_extra",
        "verification_max_per_cycle",
        "verification_confidence_threshold",
        "pending_queue_max",
    ),
    ("maintenance", "purge"): (
        "auto_purge_enabled",
        "auto_purge_after_days",
        "auto_purge_cron",
    ),
    ("maintenance", "notify_and_persona"): (
        "review_notify_enabled",
        "review_notify_umo",
        "persona_mode",
        "persona_summary",
    ),
}

_NO_MAINTENANCE_PREFIX_SUBGROUPS = frozenset({"purge", "notify_and_persona"})


def _group_at(config: dict[str, Any], path: tuple[str, ...]) -> Any:
    current: Any = config
    for part in path:
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _flat_key(path: tuple[str, ...], key: str) -> str:
    if path and path[0] == "maintenance":
        if len(path) == 1 or path[1] not in _NO_MAINTENANCE_PREFIX_SUBGROUPS:
            return f"maintenance_{key}"
    return key


def build_flat_config_view(config: Any) -> dict[str, Any]:
    """仅从 4 个顶层键与 sharing/recall/extraction/maintenance 分组读取扁平键。"""
    if not isinstance(config, dict):
        return {}
    flat: dict[str, Any] = {}
    for path, keys in FIELD_PATHS.items():
        group = _group_at(config, path)
        if not isinstance(group, dict):
            continue
        for key in keys:
            if key in group:
                flat[_flat_key(path, key)] = group[key]
    return flat
