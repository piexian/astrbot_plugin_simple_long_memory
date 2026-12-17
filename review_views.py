"""待审操作视图数据结构与文本回退构造。

将 `memory_review`（消息内精简卡片）与 `memory_review_detail`（右侧工作台详情）
的数据投影、关联记忆 URI 收集与纯文本详情格式化集中在同一模块，保持前后端字段一致。
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import astrbot.api.message_components as Comp

REVIEW_VIEW_NAME = "memory_review"
"""ChatUI 审核列表卡片视图名，入口为 views/memory_review/index.html。"""

REVIEW_DETAIL_VIEW_NAME = "memory_review_detail"
"""ChatUI 右侧工作台详情视图名，入口为 views/memory_review_detail/index.html。"""

REVIEW_CARD_SUMMARY_MAX_CHARS = 120
"""列表卡片与文本回退中单条待审摘要的截断长度。"""

REVIEW_PREVIEW_SNIPPET_CHARS = 48
"""关联操作在列表摘要中每侧记忆预览的截断长度。"""

REVIEW_EXCERPT_MAX_CHARS = 4000
"""工作台详情中来源对话摘录的长度上限，避免单条快照过大。"""

REVIEW_WORKBENCH_SWITCHER_LABEL_CHARS = 60
"""工作台顶部切换下拉项的摘要长度上限。"""


def collect_op_uris(op: Any) -> list[str]:
    """收集单条待审操作引用的所有记忆 URI（去重保序）。"""
    if not isinstance(op, dict):
        return []
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(raw: Any) -> None:
        uri = str(raw or "").strip()
        if uri and uri not in seen:
            seen.add(uri)
            ordered.append(uri)

    for key in ("uri", "old_uri", "new_uri", "source", "target"):
        _add(op.get(key))
    uris = op.get("uris")
    if isinstance(uris, list):
        for uri in uris:
            _add(uri)
    return ordered


def collect_review_uris(items: list[dict[str, Any]]) -> list[str]:
    """收集一组待审条目引用的所有记忆 URI（去重保序）。"""
    ordered: list[str] = []
    seen: set[str] = set()
    for item in items:
        for uri in collect_op_uris(item.get("op")):
            if uri not in seen:
                seen.add(uri)
                ordered.append(uri)
    return ordered


def review_op_stale_reason(
    op: Any,
    resolved: dict[str, dict[str, Any]],
) -> str:
    """判断待审操作引用的存量记忆是否已失效；有效返回空串，否则返回 missing/deprecated。"""
    if not isinstance(op, dict):
        return ""
    if str(op.get("type") or "").strip() == "create":
        return ""
    uris = collect_op_uris(op)
    if not uris:
        return ""
    has_deprecated = False
    for uri in uris:
        record = resolved.get(uri)
        if not record:
            return "missing"
        meta = (
            record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        )
        if bool(meta.get("deprecated", False)):
            has_deprecated = True
    return "deprecated" if has_deprecated else ""


def review_op_has_active_memory(
    op: Any,
    resolved: dict[str, dict[str, Any]],
) -> bool:
    """判断待审操作是否仍包含至少一条存在且未废弃的记忆。"""
    for uri in collect_op_uris(op):
        record = resolved.get(uri)
        if not record:
            continue
        meta = (
            record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        )
        if not bool(meta.get("deprecated", False)):
            return True
    return False


def _compact_text(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 1)].rstrip() + "…"


def _resolved_snippet(uri: str, resolved: dict[str, dict[str, Any]] | None) -> str:
    if not uri:
        return ""
    record = (resolved or {}).get(uri)
    if not record:
        return ""
    content = str(record.get("content") or "").strip()
    if not content:
        return ""
    return _compact_text(content, REVIEW_PREVIEW_SNIPPET_CHARS)


def review_item_summary(
    op: dict[str, Any],
    resolved: dict[str, dict[str, Any]] | None = None,
) -> str:
    """从待审操作提取一句安全摘要；存在已解析记忆时优先展示实际内容片段。"""
    for key in ("content", "new_content", "merged_content"):
        value = str(op.get(key) or "").strip()
        if value:
            return value[:REVIEW_CARD_SUMMARY_MAX_CHARS]

    op_type = str(op.get("type") or "").strip()
    reason = str(op.get("reason") or "").strip()

    if op_type == "new_link":
        source = str(op.get("source") or "").strip()
        target = str(op.get("target") or "").strip()
        relation = str(op.get("relation") or "related").strip()
        src_snip = _resolved_snippet(source, resolved)
        tgt_snip = _resolved_snippet(target, resolved)
        if src_snip or tgt_snip:
            left = src_snip or source
            right = tgt_snip or target
            return f"[{relation}] {left} ↔ {right}"[:REVIEW_CARD_SUMMARY_MAX_CHARS]
        parts = [p for p in (source, target, reason[:60]) if p]
        return " ".join(parts)[:REVIEW_CARD_SUMMARY_MAX_CHARS]

    if op_type == "contradiction":
        old_uri = str(op.get("old_uri") or "").strip()
        new_uri = str(op.get("new_uri") or "").strip()
        old_snip = _resolved_snippet(old_uri, resolved)
        new_snip = _resolved_snippet(new_uri, resolved)
        if old_snip or new_snip:
            left = old_snip or old_uri
            right = new_snip or new_uri
            return f"{left} ⇢ {right}"[:REVIEW_CARD_SUMMARY_MAX_CHARS]
        parts = [p for p in (old_uri, new_uri, reason[:60]) if p]
        return " ".join(parts)[:REVIEW_CARD_SUMMARY_MAX_CHARS]

    if op_type == "archive":
        uri = str(op.get("uri") or "").strip()
        mem_snip = _resolved_snippet(uri, resolved)
        if mem_snip:
            suffix = f"（{reason[:40]}）" if reason else ""
            return f"{mem_snip}{suffix}"[:REVIEW_CARD_SUMMARY_MAX_CHARS]

    parts = [
        str(op.get(key) or "").strip()
        for key in ("uri", "old_uri", "new_uri", "source", "target")
    ]
    uris = op.get("uris")
    if isinstance(uris, list):
        parts.extend(str(uri).strip() for uri in uris if str(uri).strip())
    parts.append(reason[:60])
    return " ".join(part for part in parts if part)[:REVIEW_CARD_SUMMARY_MAX_CHARS]


def _normalize_confidence(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return round(parsed, 3)


def _normalize_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()]


def _format_memory_snapshot(
    role: str,
    uri: str,
    record: dict[str, Any] | None,
) -> dict[str, Any]:
    """把知识库查到的单条记忆格式化为工作台可展示的完整快照。"""
    if not record:
        return {
            "role": role,
            "uri": uri,
            "found": False,
            "deprecated": False,
            "content": "",
            "domain": "",
            "scope": "",
            "subject": "",
            "disclosure": "",
            "importance": None,
            "entities": [],
            "topics": [],
            "umo": "",
            "created_at": "",
            "updated_at": "",
            "recall_count": None,
        }

    meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    importance = meta.get("importance")
    recall_count = meta.get("recall_count")
    return {
        "role": role,
        "uri": uri,
        "found": True,
        "deprecated": bool(meta.get("deprecated", False)),
        "content": str(
            record.get("content") or meta.get("memory_content") or ""
        ).strip(),
        "domain": str(meta.get("domain") or "").strip(),
        "scope": str(meta.get("memory_scope") or "").strip(),
        "subject": str(meta.get("subject") or meta.get("owner_user_id") or "").strip(),
        "disclosure": str(meta.get("disclosure") or "").strip(),
        "importance": int(importance)
        if isinstance(importance, int) and not isinstance(importance, bool)
        else None,
        "entities": _normalize_str_list(meta.get("entities")),
        "topics": _normalize_str_list(meta.get("topics")),
        "umo": str(meta.get("umo") or "").strip(),
        "created_at": str(meta.get("created_at") or "").strip(),
        "updated_at": str(meta.get("updated_at") or "").strip(),
        "recall_count": int(recall_count)
        if isinstance(recall_count, int) and not isinstance(recall_count, bool)
        else None,
    }


def build_review_card_data(
    pending: list[dict[str, Any]],
    *,
    resolved: dict[str, dict[str, Any]] | None = None,
    overflow_count: int = 0,
    notice: str = "",
    error: str = "",
) -> dict[str, Any]:
    """构造消息内精简审核卡片数据。"""
    items: list[dict[str, Any]] = []
    for item in pending:
        op = item.get("op") if isinstance(item.get("op"), dict) else {}
        entry: dict[str, Any] = {
            "id": item.get("id", 0),
            "op_type": str(item.get("op_type") or op.get("type") or ""),
            "reason": str(item.get("verdict_reason") or ""),
            "summary": review_item_summary(op, resolved),
            "created_at": str(item.get("created_at") or ""),
        }
        op_reason = str(op.get("reason") or "").strip()
        if op_reason:
            entry["op_reason"] = _compact_text(op_reason, 120)
        relation = str(op.get("relation") or "").strip()
        if relation:
            entry["relation"] = relation
        confidence = _normalize_confidence(op.get("confidence"))
        if confidence is not None:
            entry["confidence"] = confidence
        items.append(entry)

    data: dict[str, Any] = {
        "total": len(items),
        "overflow_count": max(0, int(overflow_count or 0)),
        "items": items,
    }
    if notice:
        data["notice"] = notice
    if error:
        data["error"] = error
    return data


def build_review_detail_item(
    item: dict[str, Any],
    resolved: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """构造单条待审项的完整详情，供右侧工作台与纯文本回退共用。"""
    op = item.get("op") if isinstance(item.get("op"), dict) else {}
    op_type = str(item.get("op_type") or op.get("type") or "").strip()
    resolved_map = resolved or {}

    memories: list[dict[str, Any]] = []
    proposed_content = ""
    proposed_meta: dict[str, Any] = {}

    if op_type == "new_link":
        for role, key in (("source", "source"), ("target", "target")):
            uri = str(op.get(key) or "").strip()
            if uri:
                memories.append(
                    _format_memory_snapshot(role, uri, resolved_map.get(uri))
                )
    elif op_type == "contradiction":
        for role, key in (("old", "old_uri"), ("new", "new_uri")):
            uri = str(op.get(key) or "").strip()
            if uri:
                memories.append(
                    _format_memory_snapshot(role, uri, resolved_map.get(uri))
                )
    elif op_type == "update":
        uri = str(op.get("uri") or "").strip()
        if uri:
            memories.append(
                _format_memory_snapshot("original", uri, resolved_map.get(uri))
            )
        proposed_content = str(op.get("new_content") or "").strip()
    elif op_type == "merge":
        raw_uris = op.get("uris")
        if isinstance(raw_uris, list):
            for raw_uri in raw_uris:
                uri = str(raw_uri or "").strip()
                if uri:
                    memories.append(
                        _format_memory_snapshot(
                            "merge_source", uri, resolved_map.get(uri)
                        )
                    )
        proposed_content = str(op.get("merged_content") or "").strip()
    elif op_type == "archive":
        uri = str(op.get("uri") or "").strip()
        if uri:
            memories.append(
                _format_memory_snapshot("target_archive", uri, resolved_map.get(uri))
            )
    elif op_type == "create":
        proposed_content = str(op.get("content") or "").strip()
        importance = op.get("importance")
        proposed_meta = {
            "domain": str(op.get("domain") or "").strip(),
            "scope": str(op.get("scope") or "").strip(),
            "subject": str(op.get("subject") or "").strip(),
            "subjects": _normalize_str_list(op.get("subjects")),
            "importance": (
                int(importance)
                if isinstance(importance, int) and not isinstance(importance, bool)
                else None
            ),
            "disclosure": str(op.get("disclosure") or "").strip(),
            "entities": _normalize_str_list(op.get("entities")),
            "topics": _normalize_str_list(op.get("topics")),
            "umo": str(op.get("umo") or "").strip(),
        }
    else:
        for role, key in (
            ("target", "uri"),
            ("old", "old_uri"),
            ("new", "new_uri"),
            ("source", "source"),
            ("target", "target"),
        ):
            uri = str(op.get(key) or "").strip()
            if uri:
                memories.append(
                    _format_memory_snapshot(role, uri, resolved_map.get(uri))
                )
        for key in ("content", "new_content", "merged_content"):
            val = str(op.get(key) or "").strip()
            if val:
                proposed_content = val
                break

    excerpt = str(op.get("source_excerpt") or "").strip()
    if len(excerpt) > REVIEW_EXCERPT_MAX_CHARS:
        excerpt = excerpt[: REVIEW_EXCERPT_MAX_CHARS - 1].rstrip() + "…"

    return {
        "id": item.get("id", 0),
        "op_type": op_type,
        "created_at": str(item.get("created_at") or ""),
        "session_id": str(item.get("session_id") or ""),
        "controversial": bool(item.get("controversial", False)),
        "verdict_reason": str(item.get("verdict_reason") or "").strip(),
        "op_reason": str(op.get("reason") or "").strip(),
        "relation": str(op.get("relation") or "").strip(),
        "confidence": _normalize_confidence(op.get("confidence")),
        "proposed_content": proposed_content,
        "proposed_meta": proposed_meta,
        "source_excerpt": excerpt,
        "truncated_block": bool(op.get("truncated_block", False)),
        "memories": memories,
    }


def build_review_workbench_data(
    pending: list[dict[str, Any]],
    selected_id: int | None,
    *,
    resolved: dict[str, dict[str, Any]] | None = None,
    overflow_count: int = 0,
    notice: str = "",
    error: str = "",
) -> dict[str, Any]:
    """构造右侧工作台数据：紧凑待审切换列表 + 当前选中条目的完整详情。"""
    resolved_map = resolved or {}
    selected_item: dict[str, Any] | None = None
    if pending:
        if selected_id is not None:
            selected_item = next(
                (q for q in pending if q.get("id") == selected_id), None
            )
        if selected_item is None:
            selected_item = pending[0]

    switcher_items = [
        {
            "id": q.get("id", 0),
            "op_type": str(q.get("op_type") or (q.get("op") or {}).get("type", "")),
            "preview": _compact_text(
                review_item_summary(
                    q.get("op") if isinstance(q.get("op"), dict) else {},
                    resolved_map,
                ),
                REVIEW_WORKBENCH_SWITCHER_LABEL_CHARS,
            ),
            "created_at": str(q.get("created_at") or ""),
        }
        for q in pending
    ]

    data: dict[str, Any] = {
        "total": len(pending),
        "overflow_count": max(0, int(overflow_count or 0)),
        "selected_id": selected_item.get("id") if selected_item is not None else None,
        "items": switcher_items,
        "selected": (
            build_review_detail_item(selected_item, resolved_map)
            if selected_item is not None
            else None
        ),
    }
    if notice:
        data["notice"] = notice
    if error:
        data["error"] = error
    return data


_ROLE_LABELS = {
    "source": "源记忆",
    "target": "目标记忆",
    "old": "旧记忆（批准后将被废弃）",
    "new": "新记忆（保留）",
    "original": "当前原记忆",
    "merge_source": "待合并源记忆",
    "target_archive": "待归档记忆",
}


def format_review_detail_text(detail: dict[str, Any]) -> str:
    """将单条待审详情格式化为纯文本（供非 ChatUI 平台与视图回退使用）。"""
    item_id = detail.get("id", 0)
    op_type = detail.get("op_type") or "?"
    lines = [f"待审详情 #{item_id} [{op_type}]"]

    meta_parts: list[str] = []
    if detail.get("created_at"):
        meta_parts.append(f"时间: {detail['created_at']}")
    if detail.get("relation"):
        meta_parts.append(f"关系: {detail['relation']}")
    if detail.get("confidence") is not None:
        meta_parts.append(f"置信度: {detail['confidence']}")
    if meta_parts:
        lines.append(" | ".join(meta_parts))

    if detail.get("verdict_reason"):
        lines.append(f"\n审核结论:\n{detail['verdict_reason']}")
    if detail.get("op_reason"):
        lines.append(f"\n提案理由:\n{detail['op_reason']}")

    if detail.get("proposed_content"):
        label = (
            "建议更新内容"
            if op_type == "update"
            else "合并后内容"
            if op_type == "merge"
            else "建议写入内容"
        )
        lines.append(f"\n{label}:\n{detail['proposed_content']}")

    proposed_meta = detail.get("proposed_meta") or {}
    meta_fields: list[str] = []
    for key, label in (
        ("domain", "域"),
        ("scope", "作用域"),
        ("subject", "主体"),
        ("importance", "重要性"),
        ("disclosure", "触发条件"),
        ("umo", "来源会话"),
    ):
        val = proposed_meta.get(key)
        if val not in (None, ""):
            meta_fields.append(f"{label}: {val}")
    if proposed_meta.get("entities"):
        meta_fields.append(f"实体: {', '.join(proposed_meta['entities'])}")
    if proposed_meta.get("topics"):
        meta_fields.append(f"主题: {', '.join(proposed_meta['topics'])}")
    if meta_fields:
        lines.append("\n记忆元数据:\n" + "\n".join(f"- {m}" for m in meta_fields))

    memories = detail.get("memories") or []
    if memories:
        lines.append("\n关联记忆内容:")
        for mem in memories:
            role_label = _ROLE_LABELS.get(mem.get("role", ""), mem.get("role", "记忆"))
            uri = mem.get("uri") or "?"
            if not mem.get("found"):
                lines.append(f"- [{role_label}] {uri}: （记忆不存在或已被删除）")
                continue
            status = " [已废弃]" if mem.get("deprecated") else ""
            lines.append(f"- [{role_label}] {uri}{status}")
            lines.append(f"  内容: {mem.get('content') or '（空）'}")
            extras = [
                f"{k}={mem[k]}"
                for k in ("domain", "scope", "subject", "created_at")
                if mem.get(k)
            ]
            if mem.get("disclosure"):
                extras.append(f"触发={mem['disclosure']}")
            if extras:
                lines.append(f"  属性: {' | '.join(extras)}")

    if detail.get("source_excerpt"):
        trunc = "（原始对话块已截断）" if detail.get("truncated_block") else ""
        lines.append(f"\n来源对话摘录{trunc}:\n{detail['source_excerpt']}")

    lines.append(f"\n/memory review approve {item_id} 批准")
    lines.append(f"/memory review reject {item_id} 废案")
    return "\n".join(lines)


def review_item_fingerprint(item: dict[str, Any]) -> str:
    """计算待审项 ID 与操作的规范化指纹，用于批量审批前复核状态。"""
    raw = json.dumps(
        {"id": item.get("id"), "op": item.get("op")},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_review_action_row(
    item: dict[str, Any],
    *,
    next_id: int | None = None,
    prefix: str = "/",
) -> Comp.ActionRow:
    """构造外部 IM 审核按钮行；回调仅携带 ID 与指纹，正文经详情命令查看。"""
    item_id = item.get("id")
    fingerprint = review_item_fingerprint(item)
    buttons = [
        Comp.Button(
            id=f"simple_long_memory:review_{suffix}",
            label=label,
            action=Comp.Button.CallbackAction(
                data={"id": item_id, "fingerprint": fingerprint}
            ),
            style=style,
        )
        for suffix, label, style in [
            ("approve", "通过", Comp.Button.Style.SUCCESS),
            ("reject", "废案", Comp.Button.Style.DANGER),
            ("detail", "查看详情", Comp.Button.Style.PRIMARY),
            ("next", "下一条", Comp.Button.Style.DEFAULT),
        ]
    ]
    if next_id is not None:
        next_hint = f"下一条：{prefix}memory review detail {next_id}"
    else:
        next_hint = f"查看下一条：{prefix}memory review list"
    fallback_text = "\n".join(
        [
            f"通过：{prefix}memory review approve {item_id}",
            f"废案：{prefix}memory review reject {item_id}",
            f"查看详情：{prefix}memory review detail {item_id}",
            next_hint,
        ]
    )
    return Comp.ActionRow(
        buttons=buttons,
        action_timeout=300,
        fallback_text=fallback_text,
    )
