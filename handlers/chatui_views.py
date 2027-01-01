"""WebChat 视图数据和文字回退。"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent

from ..core.prompts import VALID_TOOL_DOMAINS
from ..core.protocol import (
    MemoryMetadata,
    MemoryScope,
    build_user_id,
    format_memory_for_user,
    memory_owner_label,
)
from . import ADMIN_MANAGED_SCOPES, _ensure_initialized, _normalize_query_user_id

if TYPE_CHECKING:
    from ..core.manager import MemoryManager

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
        if record is None:
            return "missing"
        assert record is not None
        record_data: dict[str, Any] = record or {}
        raw_meta = record_data.get("metadata")
        meta = raw_meta if isinstance(raw_meta, dict) else {}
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
        if record is None:
            continue
        assert record is not None
        record_data: dict[str, Any] = record or {}
        raw_meta = record_data.get("metadata")
        meta = raw_meta if isinstance(raw_meta, dict) else {}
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
    if record is None:
        return ""
    assert record is not None
    record_data: dict[str, Any] = record or {}
    content = str(record_data.get("content") or "").strip()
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
    if record is None:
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
    assert record is not None
    record_data: dict[str, Any] = record or {}

    raw_meta = record_data.get("metadata")
    meta = raw_meta if isinstance(raw_meta, dict) else {}
    importance = meta.get("importance")
    recall_count = meta.get("recall_count")
    return {
        "role": role,
        "uri": uri,
        "found": True,
        "deprecated": bool(meta.get("deprecated", False)),
        "content": str(
            record_data.get("content") or meta.get("memory_content") or ""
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
        raw_op = item.get("op")
        op = raw_op if isinstance(raw_op, dict) else {}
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
    raw_op = item.get("op")
    op = raw_op if isinstance(raw_op, dict) else {}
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


def _review_item_op(item: dict[str, Any]) -> dict[str, Any]:
    raw_op = item.get("op")
    return raw_op if isinstance(raw_op, dict) else {}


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
                review_item_summary(_review_item_op(q), resolved_map),
                REVIEW_WORKBENCH_SWITCHER_LABEL_CHARS,
            ),
            "created_at": str(q.get("created_at") or ""),
        }
        for q in pending
    ]

    selected_detail: dict[str, Any] | None = None
    if selected_item is not None:
        selected_detail = build_review_detail_item(selected_item, resolved_map)

    data: dict[str, Any] = {
        "total": len(pending),
        "overflow_count": max(0, int(overflow_count or 0)),
        "selected_id": selected_item.get("id") if selected_item is not None else None,
        "items": switcher_items,
        "selected": selected_detail,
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


def _format_memory_detail(detail: dict[str, Any]) -> str:
    """把 get_memory_detail 结果渲染为完整正文、元数据与双向一跳关联。"""
    memory = detail["memory"]
    raw_meta = memory.get("metadata") or {}
    meta = MemoryMetadata.from_dict(raw_meta)
    lines = [
        "[记忆详情]",
        f"  URI: {meta.uri}",
        f"  状态: {'已废弃' if meta.deprecated else '活跃'}",
        f"  类型: {raw_meta.get('memory_type') or meta.memory_type}",
        f"  废弃时间: {raw_meta.get('deprecated_at') or 'N/A'}",
        f"  作用域: {meta.memory_scope}",
        f"  域: {meta.domain or 'unknown'}",
        f"  归属: {memory_owner_label(meta)}",
        f"  重要度: {meta.importance}",
        f"  召回次数: {meta.recall_count}",
        f"  触发条件: {meta.disclosure or '无'}",
        f"  创建时间: {raw_meta.get('created_at') or 'N/A'}",
        f"  更新时间: {raw_meta.get('updated_at') or 'N/A'}",
        f"  最后召回: {raw_meta.get('last_recalled_at') or 'N/A'}",
        f"  正文:\n{memory.get('content') or ''}",
    ]
    for title, key in (("出边关联", "outgoing"), ("入边关联", "incoming")):
        lines.append(f"{title}:")
        edges = detail[key]
        if not edges:
            lines.append("  无")
        for edge in edges:
            line = (
                f"  - {edge['peer_uri']} | {edge['relation_type']}"
                f" | 置信度: {edge['confidence']:.2f}"
            )
            if edge["peer_deprecated"]:
                line += " | 已废弃"
            if edge["reason"]:
                line += f" | {edge['reason']}"
            lines.append(line)
    return "\n".join(lines)


def _format_inbox_status_counts(counts: dict[str, int]) -> str:
    """显示缓冲表当前各状态的行数，待提取积压另按可重试条件统计。"""
    if not counts:
        return "缓冲行状态: 暂不可用"
    return (
        f"缓冲行状态: 待处理={counts['pending']}，失败={counts['failed']}，"
        f"已处理={counts['processed']}，已跳过={counts['skipped']}，"
        f"拒答隔离={counts['upstream_refused']}，仅实时={counts['realtime_only']}"
    )


def _chatui_view_supported(event: AstrMessageEvent) -> bool:
    """当前平台是否支持 ChatUI 交互视图。"""
    return bool(getattr(event.platform_meta, "support_ui_interaction", False))


MEMORY_BROWSER_VIEW_NAME = "memory_browser"
MEMORY_EDITOR_VIEW_NAME = "memory_editor"
MEMORY_BROWSER_PAGE_SIZE = 10
MEMORY_RECALL_BROWSE_LIMIT = 100


def _snapshot_version(snapshot: dict[str, Any]) -> int:
    version = snapshot.get("version")
    if type(version) is not int or version < 1:
        raise ValueError("当前编辑快照缺少有效版本，请重新打开记忆")
    return version


def _memory_browser_item(memory: dict[str, Any]) -> dict[str, Any]:
    """将记忆记录投影为浏览卡片白名单字段。"""
    meta = MemoryMetadata.from_dict(memory.get("metadata") or {})
    content = str(memory.get("content") or meta.memory_content or "").strip()
    if not content:
        for line in str(memory.get("text") or "").splitlines():
            if line.startswith("memory: "):
                content = line.removeprefix("memory: ").strip()
                break
        else:
            content = str(memory.get("text") or "")
    try:
        importance = max(1, min(5, int(meta.importance)))
    except (TypeError, ValueError):
        importance = 3
    return {
        "uri": meta.uri,
        "content": content,
        "scope": meta.memory_scope,
        "domain": meta.domain or "unknown",
        "importance": importance,
        "deprecated": bool(meta.deprecated),
        "owner": memory_owner_label(meta),
    }


def _memory_editor_unavailable_data(
    admin: bool,
    uri: str,
    *,
    notice: str = "",
    error: str = "",
    deleted: bool = False,
) -> dict[str, Any]:
    """已删除或失权时的安全工作台数据，不回传旧快照正文或草稿。"""
    return {
        "admin": admin,
        "uri": uri,
        "content": "",
        "disclosure": "",
        "importance": 3,
        "scope": MemoryScope.PERSONAL,
        "domain": "facts",
        "owner": "",
        "owner_id": "",
        "deprecated": False,
        "can_edit": False,
        "can_manage": False,
        "deleted": deleted,
        "version": 0,
        "links": [],
        "notice": notice,
        "error": error,
    }


def _format_memory_browser_text(data: dict[str, Any]) -> str:
    """生成浏览卡片的纯文本回退。"""
    header = f"记忆浏览：第 {data['page']} 页，共 {data['total']} 条"
    if data.get("query"):
        header += f"，关键词: {data['query']}"
    lines = [header]
    if data.get("error"):
        lines.append(f"错误: {data['error']}")
    if not data.get("items"):
        lines.append("暂无记忆")
    for item in data.get("items", []):
        preview = item["content"][:100] + ("..." if len(item["content"]) > 100 else "")
        lines.append(f"- [{item['uri']}] {preview}")
    return "\n".join(lines)


def _format_memory_editor_text(data: dict[str, Any]) -> str:
    """生成编辑工作台的纯文本回退。"""
    if data.get("error") and not data.get("content") and not data.get("uri"):
        return f"记忆表单：{data['error']}"
    if data.get("deleted"):
        status = "已删除"
    elif data.get("deprecated"):
        status = "已废弃"
    else:
        status = "活跃"
    lines = [
        "[记忆新建]" if not data.get("uri") else "[记忆详情]",
        f"URI: {data.get('uri') or '(未保存)'}",
        f"状态: {status}",
        f"作用域: {data.get('scope')}",
        f"域: {data.get('domain')}",
        f"归属: {data.get('owner') or 'unknown'}",
        f"重要度: {data.get('importance', 3)}",
        f"正文:\n{data.get('content') or ''}",
    ]
    if data.get("error"):
        lines.append(f"错误: {data['error']}")
    return "\n".join(lines)


def _next_review_selection(
    pending_before: list[dict[str, Any]],
    target_id: int,
    pending_after: list[dict[str, Any]],
    *,
    keep_target: bool = False,
) -> int | None:
    """计算裁决后工作台应自动定位的下一条待审 ID。"""
    if keep_target and any(q.get("id") == target_id for q in pending_after):
        return target_id
    if not pending_after:
        return None
    before_index = next(
        (idx for idx, item in enumerate(pending_before) if item.get("id") == target_id),
        0,
    )
    next_index = min(before_index, len(pending_after) - 1)
    return pending_after[next_index].get("id")


class ChatUIViewMixin:
    """WebChat 视图数据和文字回退。"""

    if TYPE_CHECKING:
        memory_mgr: MemoryManager

        _build_review_snapshot_summary: Callable[..., Any]
        _collect_memory_stats: Callable[..., Awaitable[dict[str, Any] | None]]
        _get_cmd_prefix: Callable[..., Any]
        _preview_clear_memories: Callable[..., Any]
        _resolve_review_memories: Callable[..., Any]

    def _render_memory_list_page(
        self,
        event: AstrMessageEvent,
        memories: list[dict[str, Any]],
        *,
        page: int,
        total: int,
        truncated: bool,
        all_users: bool,
        has_admin_filter: bool,
        filter_args: str = "",
        page_size: int = MEMORY_BROWSER_PAGE_SIZE,
    ) -> str:
        """渲染外部 IM 列表页文本，与原 /memory list 输出保持一致。"""
        cmd_prefix = self._get_cmd_prefix(event.unified_msg_origin)
        if has_admin_filter:
            result = format_memory_for_user(
                memories,
                page=page,
                total=total,
                page_size=page_size,
                cmd_prefix=cmd_prefix,
                filter_args=filter_args,
                management=True,
            )
            return f"[管理记忆]\n{result}"
        scope = "全局" if all_users else "个人"
        result = format_memory_for_user(
            memories,
            page=page,
            total=total,
            page_size=page_size,
            all_mode=all_users,
            cmd_prefix=cmd_prefix,
        )
        if truncated:
            result += (
                "\n\n提示: 群聊可见记忆较多，当前总数受扫描上限影响，可能还有更多记录。"
            )
        return f"[{scope}记忆]\n{result}"

    async def _fetch_memory_page(
        self,
        event: AstrMessageEvent,
        *,
        query: str = "",
        page: int = 1,
        page_size: int = MEMORY_BROWSER_PAGE_SIZE,
        all_users: bool = False,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], int, bool]:
        """共用分页查询：管理筛选走 SQL 过滤，关键词走语义召回，空关键词走可见列表。"""
        if filters:
            memories, total = await self.memory_mgr.query_memories_admin(
                event, filters=filters, page=page, page_size=page_size, keyword=query
            )
            return memories, total, False
        if query:
            offset = (page - 1) * page_size
            if offset >= MEMORY_RECALL_BROWSE_LIMIT:
                return [], MEMORY_RECALL_BROWSE_LIMIT, False
            recalled = await self.memory_mgr.recall_memories(
                event,
                query,
                all_users=all_users,
                top_k=MEMORY_RECALL_BROWSE_LIMIT + 1,
                source="command_search",
            )
            capped = recalled[:MEMORY_RECALL_BROWSE_LIMIT]
            items = capped[offset : offset + page_size]
            truncated = len(recalled) > MEMORY_RECALL_BROWSE_LIMIT
            return items, len(capped), truncated
        return await self.memory_mgr.list_memories(
            event, page=page, page_size=page_size, all_users=all_users
        )

    def _build_memory_browser_data(
        self,
        event: AstrMessageEvent,
        memories: list[dict[str, Any]],
        *,
        query: str = "",
        page: int = 1,
        total: int = 0,
        truncated: bool = False,
        all_users: bool = False,
        filters: dict[str, Any] | None = None,
        notice: str = "",
        error: str = "",
    ) -> dict[str, Any]:
        """组装浏览卡片白名单数据；管理筛选生效时 all_users 标记管理状态。"""
        filters = filters or {}
        return {
            "admin": event.is_admin(),
            "query": query,
            "page": page,
            "page_size": MEMORY_BROWSER_PAGE_SIZE,
            "total": total,
            "truncated": truncated,
            "all_users": all_users,
            "scope": filters.get("memory_scope", ""),
            "domain": filters.get("domain", ""),
            "user_id": filters.get("owner_user_id", ""),
            "deprecated": bool(filters.get("deprecated", False)),
            "items": [_memory_browser_item(mem) for mem in memories],
            "notice": notice,
            "error": error,
        }

    async def _query_memory_browser_page(
        self,
        event: AstrMessageEvent,
        *,
        query: str = "",
        page: int = 1,
        all_users: bool = False,
        scope: str = "",
        domain: str = "",
        user_id: str = "",
        deprecated: bool = False,
        notice: str = "",
        error: str = "",
    ) -> dict[str, Any]:
        """校验浏览筛选参数并查询一页记忆；管理筛选仅管理员可用。"""
        if err := _ensure_initialized(self.memory_mgr):
            raise ValueError(err)
        if type(page) is not int or page < 1:
            raise ValueError("页码必须是大于等于 1 的整数")
        is_admin = event.is_admin()
        if not is_admin and (all_users or scope or domain or user_id or deprecated):
            raise PermissionError("管理筛选仅管理员可用")
        filters: dict[str, Any] = {}
        if scope:
            if scope not in ADMIN_MANAGED_SCOPES:
                valid = ", ".join(sorted(ADMIN_MANAGED_SCOPES))
                raise ValueError(f"无效作用域: {scope}（合法值: {valid}）")
            filters["memory_scope"] = scope
        if domain:
            if domain not in VALID_TOOL_DOMAINS:
                valid = ", ".join(sorted(VALID_TOOL_DOMAINS))
                raise ValueError(f"无效域: {domain}（合法值: {valid}）")
            filters["domain"] = domain
        if user_id:
            filters["owner_user_id"] = _normalize_query_user_id(event, user_id)
        if deprecated:
            filters["deprecated"] = True
        memories, total, truncated = await self._fetch_memory_page(
            event,
            query=query,
            page=page,
            all_users=all_users,
            filters=filters or None,
        )
        return self._build_memory_browser_data(
            event,
            memories,
            query=query,
            page=page,
            total=total,
            truncated=truncated,
            all_users=bool(all_users or filters),
            filters=filters,
            notice=notice,
            error=error,
        )

    async def _query_memory_browser_from_snapshot(
        self, event: AstrMessageEvent, snapshot: Any
    ) -> dict[str, Any]:
        """按浏览卡片持久快照重新查询当前页。"""
        snap = snapshot if isinstance(snapshot, dict) else {}
        raw_query = snap.get("query")
        query = raw_query if isinstance(raw_query, str) else ""
        raw_page = snap.get("page")
        page = raw_page if type(raw_page) is int and raw_page >= 1 else 1
        raw_scope = snap.get("scope")
        scope = raw_scope if isinstance(raw_scope, str) else ""
        raw_domain = snap.get("domain")
        domain = raw_domain if isinstance(raw_domain, str) else ""
        raw_user_id = snap.get("user_id")
        user_id = raw_user_id if isinstance(raw_user_id, str) else ""
        return await self._query_memory_browser_page(
            event,
            query=query,
            page=page,
            all_users=bool(snap.get("all_users")),
            scope=scope,
            domain=domain,
            user_id=user_id,
            deprecated=bool(snap.get("deprecated")),
        )

    async def _build_memory_editor_payload(
        self,
        event: AstrMessageEvent,
        uri: str = "",
        *,
        draft: dict[str, Any] | None = None,
        notice: str = "",
        error: str = "",
    ) -> dict[str, Any]:
        """构造新建或已有记忆的右侧工作台白名单数据；已有记录 can_manage 与本人可改权限一致。"""
        is_admin = event.is_admin()
        if not uri:
            form = draft or {}
            scope = form.get("scope")
            domain = form.get("domain")
            importance = form.get("importance")
            normalized_scope = (
                scope.lower()
                if is_admin
                and isinstance(scope, str)
                and scope.lower() in ADMIN_MANAGED_SCOPES
                else MemoryScope.PERSONAL
            )
            default_importance = 5 if normalized_scope == MemoryScope.GLOBAL else 3
            return {
                "admin": is_admin,
                "uri": "",
                "content": (
                    form.get("content") if isinstance(form.get("content"), str) else ""
                ),
                "disclosure": (
                    form.get("disclosure")
                    if isinstance(form.get("disclosure"), str)
                    else ""
                ),
                "importance": (
                    importance
                    if type(importance) is int and 1 <= importance <= 5
                    else default_importance
                ),
                "scope": normalized_scope,
                "domain": (
                    domain.lower()
                    if isinstance(domain, str) and domain.lower() in VALID_TOOL_DOMAINS
                    else "facts"
                ),
                "owner": build_user_id(event.get_platform_id(), event.get_sender_id()),
                "owner_id": (
                    form.get("owner_id")
                    if is_admin and isinstance(form.get("owner_id"), str)
                    else ""
                ),
                "deprecated": False,
                "can_edit": True,
                "can_manage": False,
                "deleted": False,
                "version": 0,
                "links": [],
                "notice": notice,
                "error": error,
            }
        detail = await self.memory_mgr.get_memory_detail(event, uri)
        if detail is None:
            return _memory_editor_unavailable_data(
                is_admin, uri, error=error or "未找到或无权限查看记忆"
            )
        return self._memory_editor_detail_payload(
            event, detail, notice=notice, error=error
        )

    def _memory_editor_detail_payload(
        self,
        event: AstrMessageEvent,
        detail: dict[str, Any],
        *,
        notice: str = "",
        error: str = "",
    ) -> dict[str, Any]:
        """将已读取的记忆详情投影为工作台数据，避免重复查询。"""
        is_admin = event.is_admin()
        memory = detail["memory"]
        raw_meta = memory["metadata"]
        meta = MemoryMetadata.from_dict(raw_meta)
        uri = str(meta.uri or "")
        try:
            clamped_importance = max(1, min(5, int(meta.importance)))
        except (TypeError, ValueError):
            clamped_importance = 3
        deprecated = bool(meta.deprecated)
        can_mutate = self.memory_mgr.can_edit_managed_memory(event, raw_meta)
        links = [
            {
                "uri": edge["peer_uri"],
                "relation_type": edge["relation_type"],
                "direction": direction,
                "confidence": float(edge["confidence"]),
            }
            for direction, key in (("out", "outgoing"), ("in", "incoming"))
            for edge in detail[key]
        ]
        return {
            "admin": is_admin,
            "uri": uri,
            "content": str(memory.get("content") or ""),
            "disclosure": meta.disclosure or "",
            "importance": clamped_importance,
            "scope": meta.memory_scope,
            "domain": meta.domain or "facts",
            "owner": memory_owner_label(meta),
            "owner_id": "",
            "deprecated": deprecated,
            "can_edit": not deprecated and can_mutate,
            "can_manage": can_mutate,
            "deleted": False,
            "version": int(raw_meta.get("version", 1)),
            "links": links,
            "notice": notice,
            "error": error,
        }

    async def _memory_action_error_result(
        self,
        event: AstrMessageEvent,
        interaction: Any,
        error: str,
        *,
        draft: dict[str, Any] | None = None,
    ):
        """将校验或权限错误写回来源视图；仍有权限时刷新并保留草稿，失权或删除时清空正文。"""
        view = interaction.view if interaction is not None else None
        snapshot = view.data if view is not None and isinstance(view.data, dict) else {}
        raw_query = snapshot.get("query")
        snapshot_query = raw_query if isinstance(raw_query, str) else ""
        is_admin = event.is_admin()
        if getattr(view, "name", "") == MEMORY_EDITOR_VIEW_NAME:
            uri = snapshot.get("uri") if isinstance(snapshot.get("uri"), str) else ""
            draft_data = draft if draft is not None else snapshot
            if not uri:
                payload = await self._build_memory_editor_payload(
                    event, draft=draft_data, error=error
                )
                return event.view_result(data=payload)
            try:
                payload = await self._build_memory_editor_payload(
                    event, uri, error=error
                )
            except Exception as exc:
                logger.warning(
                    "[简单长期记忆] 刷新工作台错误状态失败: error_type=%s",
                    type(exc).__name__,
                )
                payload = _memory_editor_unavailable_data(is_admin, uri, error=error)
            return event.view_result(data=payload)
        try:
            if is_admin:
                data = await self._query_memory_browser_from_snapshot(event, snapshot)
            else:
                data = await self._query_memory_browser_page(
                    event,
                    query=snapshot_query,
                    page=(
                        snapshot["page"]
                        if type(snapshot.get("page")) is int and snapshot["page"] >= 1
                        else 1
                    ),
                    error=error,
                )
            data["error"] = error
        except Exception as exc:
            logger.warning(
                "[简单长期记忆] 刷新浏览错误快照失败: error_type=%s",
                type(exc).__name__,
            )
            data = {
                "admin": is_admin,
                "query": "",
                "page": 1,
                "page_size": MEMORY_BROWSER_PAGE_SIZE,
                "total": 0,
                "truncated": False,
                "all_users": False,
                "scope": "",
                "domain": "",
                "user_id": "",
                "deprecated": False,
                "items": [],
                "notice": "",
                "error": error,
            }
        return event.view_result(data=data)

    async def _build_console_payload(
        self,
        event: AstrMessageEvent,
        *,
        all_users: bool = False,
        stage: str = "",
        notice: str = "",
        error: str = "",
        preview: dict[str, Any] | None = None,
        stats: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """构造 memory_console 视图数据，管理字段与预览仅对管理员开放。"""
        is_admin = event.is_admin()
        effective_all = bool(all_users and is_admin)
        if stats is None:
            collected = await self._collect_memory_stats(
                event, all_users=effective_all, include_scopes=True
            )
            stats = collected if collected is not None else {}
        if effective_all and not notice and not error and preview is None:
            notice = _format_inbox_status_counts(stats.get("inbox_status_counts", {}))
        return {
            "admin": is_admin,
            "all_users": effective_all,
            "stats": stats,
            "stage": stage if is_admin else "",
            "notice": notice,
            "error": error,
            "preview": preview if is_admin else None,
        }

    @staticmethod
    def _format_memory_stats_text(stats: dict[str, Any], *, all_users: bool) -> str:
        """把已收集的记忆统计数据格式化为纯文本。"""
        scope = "全局" if all_users else "个人"
        lines = [
            f"[{scope}记忆统计]",
            f"  总数: {stats['total']}",
            f"  永久记忆: {stats['permanent']}",
            f"  普通记忆: {stats['normal']}",
            f"  历史已压缩: {stats['compressed']}",
        ]
        if all_users:
            lines.extend(
                [
                    f"  已废弃: {stats['deprecated']}",
                    f"  关联边: {stats['links']}",
                    f"  待审: {stats['pending']}（含溢出）",
                    f"  待审溢出: {stats['overflow']}",
                    f"  缓冲待提取: {stats['inbox_backlog']}",
                    f"  最老缓冲时间: {stats['inbox_oldest_at'] or '无'}",
                    f"  {_format_inbox_status_counts(stats['inbox_status_counts'])}",
                ]
            )
        return "\n".join(lines)

    async def _memory_stats_text(
        self, event: AstrMessageEvent, *, all_users: bool = False
    ) -> str:
        """生成个人或全局统计文本；全局模式读取插件 KV 中待审与溢出条目。"""
        if all_users and not event.is_admin():
            return "该操作需要管理员权限"
        collected = await self._collect_memory_stats(event, all_users=all_users)
        stats = collected if collected is not None else {}
        return self._format_memory_stats_text(stats, all_users=all_users)

    def _new_console_preview(
        self,
        event: AstrMessageEvent,
        *,
        op: str,
        count: int,
        kb_id: str,
        text: str,
        **extra: Any,
    ) -> dict[str, Any]:
        """生成绑定操作者、会话、知识库与数量的 60 秒危险操作预览快照。"""
        return {
            "op": op,
            "text": text,
            "count": count,
            "kb_name": self.memory_mgr.current_kb_name,
            "kb_id": kb_id,
            "sender_id": str(event.get_sender_id()),
            "umo": event.unified_msg_origin,
            "created_at": time.time(),
            **extra,
        }

    async def _build_clear_preview(
        self,
        event: AstrMessageEvent,
        *,
        all_users: bool = False,
        target_user_id: str = "",
    ) -> dict[str, Any]:
        """生成清空本人、指定用户或全部记忆的预览快照。"""
        count, _ = await self._preview_clear_memories(
            event, all_users=all_users, target_user_id=target_user_id
        )
        kb_name = self.memory_mgr.current_kb_name
        kb_id = await self.memory_mgr.get_kb_id_by_name(kb_name)
        if not kb_id:
            raise ValueError("当前知识库不存在，请检查配置")
        owner = build_user_id(event.get_platform_id(), event.get_sender_id())
        if all_users:
            target_text = "全部记忆（含所有用户与作用域）"
        elif target_user_id:
            target_text = f"指定用户 {target_user_id} 的记忆"
        else:
            target_text = f"本人记忆（{owner}）"
        text = (
            f"清空{target_text}：共 {count} 条（含已废弃），"
            "同范围接触记录将一并清空，且不可撤销。"
        )
        return self._new_console_preview(
            event,
            op="clear",
            count=count,
            kb_id=kb_id,
            text=text,
            scope="all" if all_users else ("user" if target_user_id else "self"),
            all_users=all_users,
            user_id=target_user_id,
        )

    async def _build_rebuild_preview(self, event: AstrMessageEvent) -> dict[str, Any]:
        """生成当前知识库原地重建的预览快照。"""
        kb_name = self.memory_mgr.current_kb_name
        kb_id = await self.memory_mgr.get_kb_id_by_name(kb_name)
        if not kb_id:
            raise ValueError("当前知识库不存在，请检查配置")
        count = await self.memory_mgr.count_kb_memory_records_by_name(kb_name)
        text = (
            f"在当前知识库「{kb_name}」原地重建全部 {count} 条记忆："
            "将重新生成向量索引，期间新写入会进入缓冲。"
        )
        return self._new_console_preview(
            event,
            op="rebuild",
            count=count,
            kb_id=kb_id,
            text=text,
            scope="current",
        )

    async def _build_review_card_payload(
        self,
        pending: list[dict[str, Any]],
        *,
        overflow_count: int = 0,
        notice: str = "",
        error: str = "",
        resolved: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        resolved_map = (
            resolved
            if resolved is not None
            else await self._resolve_review_memories(pending)
        )
        data = build_review_card_data(
            pending,
            resolved=resolved_map,
            overflow_count=overflow_count,
            notice=notice,
            error=error,
        )
        data["snapshot"] = self._build_review_snapshot_summary(pending)
        return data

    async def _build_review_workbench_payload(
        self,
        pending: list[dict[str, Any]],
        selected_id: int | None,
        *,
        overflow_count: int = 0,
        notice: str = "",
        error: str = "",
        resolved: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        resolved_map = (
            resolved
            if resolved is not None
            else await self._resolve_review_memories(pending)
        )
        data = build_review_workbench_data(
            pending,
            selected_id,
            resolved=resolved_map,
            overflow_count=overflow_count,
            notice=notice,
            error=error,
        )
        data["snapshot"] = self._build_review_snapshot_summary(pending)
        return data

    @staticmethod
    def _format_pruned_notice(pruned_count: int) -> str:
        if pruned_count <= 0:
            return ""
        return f"已自动清理 {pruned_count} 条关联记忆已失效的待审项"
