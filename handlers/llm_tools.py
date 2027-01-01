"""普通用户和管理员的记忆工具。"""

from __future__ import annotations

import html
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from astrbot.api.event import AstrMessageEvent

from ..core.archive import ArchiveAuthorizationError
from ..core.mutations import MemoryRebuildingError
from ..core.prompts import ALLOWED_MEMORY_TYPES, VALID_TOOL_DOMAINS, VALID_TOOL_SCOPES
from ..core.prompts import sanitize_memory_content as _sanitize_memory_content
from ..core.protocol import (
    MemoryMetadata,
    MemoryScope,
    MemoryType,
    MemoryURI,
    UMOInfo,
    format_memory_for_injection,
    format_memory_for_user,
    normalize_domain,
)
from ..maintenance.runner import VALID_RUN_STAGES
from . import ADMIN_MANAGED_SCOPES, _ensure_initialized, _normalize_query_user_id

if TYPE_CHECKING:
    from ..core.manager import MemoryManager
from .chatui_views import _format_memory_detail, review_item_summary
from .commands import _confirmation_code, _strict_str

ADMIN_SCOPE_OWNER_FIELDS = {
    MemoryScope.PERSONAL: "owner_user_id",
    MemoryScope.GROUP: "owner_session_id",
    MemoryScope.CONVERSATION: "umo",
}


def _format_admin_removal_preview(
    uri: str,
    scope: str,
    owner_id: str,
    preview: dict[str, Any],
    confirmation_code: str,
    owner_field: str = "",
) -> str:
    """渲染管理员记忆删除预览，不输出完整正文。"""
    records = preview.get("records", [])
    lines = [
        "[Administrator memory removal confirmation]",
        f"URI: {uri}",
        f"Scope: {scope}",
        f"Owner: {owner_id or 'global'}",
        f"Matching active records: {preview.get('count', 0)}",
    ]
    for index, record in enumerate(records[:10], start=1):
        lines.append(
            f"{index}. len={record.get('content_len', 0)}, "
            f"sha256={record.get('content_sha256', '')}, "
            f"preview={record.get('preview', '')}"
        )
    if len(records) > 10:
        lines.append(f"... {len(records) - 10} more matching records")
    target_args = f"uri='{uri}', scope='{scope}'"
    if owner_field:
        target_args += f", owner_id='{owner_id}'"
    lines.append(
        "No deletion has occurred. To confirm the exact current records, call "
        f"memory_admin_mutate(action='delete', {target_args}, confirm='{confirmation_code}')."
    )
    return "\n".join(lines)


class LLMToolMixin:
    """普通用户和管理员的记忆工具。"""

    if TYPE_CHECKING:
        config: dict[str, Any]
        memory_mgr: MemoryManager

        _decide_review_item: Callable[..., Any]
        _gate_tool_content: Callable[..., Any]
        _get_display_timezone: Callable[..., Any]
        _get_viewer_user_id: Callable[..., Any]
        _load_pending_review: Callable[..., Any]
        _memory_stats_text: Callable[..., Any]
        _run_maintenance_stage: Callable[..., Any]

    def _source_archive(self) -> Any | None:
        archive = getattr(self, "_archive", None)
        return archive if callable(getattr(archive, "query", None)) else None

    @staticmethod
    def _format_source_records(records: list[dict[str, Any]]) -> str:
        lines = ["<source_evidence>"]
        for record in records:
            text = html.escape(str(record.get("user_text") or ""), quote=False)
            if len(text) > 2000:
                text = text[:2000] + "..."
            lines.append(
                f"- source_id={record['source_id']}; umo={record['umo']}; "
                f"conversation_id={record['conversation_id']}; "
                f"sender_id={record['sender_id']}; created_at={record['created_at']}; "
                f"status={record['status']}; user_text={text}"
            )
        lines.append("</source_evidence>")
        return "\n".join(lines)

    def _source_tool_access_error(self, event: AstrMessageEvent) -> str | None:
        if event.is_admin():
            return self._check_admin_tool_access(event)
        if not self.memory_mgr:
            return "Error: Memory plugin not initialized"
        return None

    @staticmethod
    def _source_tool_int(
        value: Any, name: str, *, allow_zero: bool = True
    ) -> tuple[int | None, str | None]:
        if isinstance(value, bool) or not isinstance(value, int):
            return None, f"Error: {name} must be an integer"
        if value < 0 or (not allow_zero and value == 0):
            return None, f"Error: {name} must be a positive integer"
        return (None if value == 0 else value), None

    async def tool_source_query(
        self,
        event: AstrMessageEvent,
        source_id: int = 0,
        umo: str = "",
        conversation_id: str = "",
        sender_id: str = "",
        limit: int = 10,
    ) -> str:
        if access_err := self._source_tool_access_error(event):
            return access_err
        archive = self._source_archive()
        if archive is None:
            return "Error: source archive is unavailable"
        source_id_value, error = self._source_tool_int(source_id, "source_id")
        if error:
            return error
        values: dict[str, str] = {}
        for name, value in (
            ("umo", umo),
            ("conversation_id", conversation_id),
            ("sender_id", sender_id),
        ):
            cleaned, err = _strict_str(value, name)
            if err:
                return err
            assert cleaned is not None
            values[name] = cleaned
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 50
        ):
            return "Error: limit must be an integer between 1 and 50"
        try:
            records = await archive.query(
                event,
                source_id=source_id_value,
                umo=values["umo"],
                conversation_id=values["conversation_id"],
                sender_id=values["sender_id"],
                limit=limit,
            )
        except ArchiveAuthorizationError as exc:
            return f"Error: source query unauthorized: {exc}"
        except (TypeError, ValueError) as exc:
            return f"Error: invalid source query: {exc}"
        if not records:
            return "No source records found"
        return self._format_source_records(records)

    @staticmethod
    def _format_source_delete_preview(
        *, umo: str, conversation_id: str, sender_id: str, count: int, code: str
    ) -> str:
        return (
            "[Source evidence deletion confirmation]\n"
            f"UMO: {umo}\n"
            f"conversation_id: {conversation_id}\n"
            f"sender_id: {sender_id}\n"
            f"Matching source rows: {count}\n"
            "No deletion has occurred. Re-submit with "
            f"confirm='{code}' to delete this exact target."
        )

    async def tool_source_delete(
        self,
        event: AstrMessageEvent,
        source_id: int = 0,
        umo: str = "",
        conversation_id: str = "",
        sender_id: str = "",
        confirm: str = "",
    ) -> str:
        if access_err := self._source_tool_access_error(event):
            return access_err
        archive = self._source_archive()
        if archive is None:
            return "Error: source archive is unavailable"
        source_id_value, error = self._source_tool_int(source_id, "source_id")
        if error:
            return error
        values: dict[str, str] = {}
        for name, value in (
            ("umo", umo),
            ("conversation_id", conversation_id),
            ("sender_id", sender_id),
            ("confirm", confirm),
        ):
            cleaned, err = _strict_str(value, name)
            if err:
                return err
            assert cleaned is not None
            values[name] = cleaned
        if event.is_admin():
            try:
                preview = await archive.preview_delete(
                    event,
                    source_id=source_id_value,
                    umo=values["umo"],
                    conversation_id=values["conversation_id"],
                    sender_id=values["sender_id"],
                )
            except ArchiveAuthorizationError as exc:
                return f"Error: source deletion unauthorized: {exc}"
            except (TypeError, ValueError) as exc:
                return f"Error: invalid source deletion target: {exc}"
            if not preview["count"]:
                return "Error: no source records found for the exact target"
            code = _confirmation_code("remove-source", preview["fingerprint"])
            if (
                self.config.get("admin_delete_require_confirm") is not False
                and values["confirm"] != code
            ):
                return self._format_source_delete_preview(
                    umo=values["umo"],
                    conversation_id=values["conversation_id"],
                    sender_id=values["sender_id"],
                    count=int(preview["count"]),
                    code=code,
                )
            result = await archive.delete(
                event,
                source_id=source_id_value,
                umo=values["umo"],
                conversation_id=values["conversation_id"],
                sender_id=values["sender_id"],
                expected_fingerprint=str(preview["fingerprint"]),
            )
            if result["status"] == "changed":
                return (
                    "Error: source target changed since preview; no deletion occurred"
                )
        else:
            if any(
                values[name] for name in ("conversation_id", "sender_id", "confirm")
            ):
                return "Error: ordinary source deletion accepts only source_id and current UMO"
            try:
                result = await archive.delete(
                    event, source_id=source_id_value, umo=values["umo"]
                )
            except ArchiveAuthorizationError as exc:
                return f"Error: source deletion unauthorized: {exc}"
            except (TypeError, ValueError) as exc:
                return f"Error: invalid source deletion target: {exc}"
        if result["status"] == "not_found":
            return "No source records found"
        return (
            "Source evidence deleted: "
            f"source_turns={result['source_turns']}, "
            f"source_memory_links={result['source_memory_links']}, "
            f"inbox_rows={result['inbox_rows']}, "
            f"memory_records={result['memory_records']}"
        )

    def _format_contact_records(self, records: list[dict[str, Any]], scope: str) -> str:
        """格式化已知接触记录，不包含消息正文。"""
        titles = {
            "self": "当前用户的已知会话",
            "current_group": "当前群的已知联系人",
            "user": "指定用户的已知会话",
        }
        lines = [f"[{titles[scope]}；仅为历史接触，不是完整平台通讯录]"]
        show_bot = bool(self.config.get("share_contacts_across_bots", False))
        for record in records:
            user_id = html.escape(str(record["user_id"]), quote=False)
            sender_name = html.escape(str(record["sender_name"] or ""), quote=False)
            date = str(record["last_seen_at"] or "")[:10] or "未知"
            bot_suffix = (
                f"；bot_id={html.escape(str(record['bot_id']), quote=False)}"
                if show_bot
                else ""
            )
            if scope == "current_group":
                display_name = sender_name or user_id
                lines.append(
                    f"- {display_name}（{user_id}）；最近接触 {date}{bot_suffix}"
                )
                continue
            if record["session_type"] == "group":
                label = record["group_name"] or record["group_id"] or "群聊"
            elif record["session_type"] == "private":
                label = "私聊"
            else:
                label = record["session_type"] or "其他会话"
            label = html.escape(str(label), quote=False)
            lines.append(f"- {label}；最近接触 {date}{bot_suffix}")
        return "<user_history_info>\n" + "\n".join(lines) + "\n</user_history_info>"

    async def tool_contacts(
        self,
        event: AstrMessageEvent,
        user_id: str = "",
        scope: str = "self",
        limit: int = 10,
    ) -> str:
        if not self.memory_mgr:
            return "Memory plugin not initialized"
        scope = (scope or "self").lower().strip()
        valid_scopes = ("current_group", "self", "user")
        if scope not in valid_scopes:
            valid = ", ".join(valid_scopes)
            return f"Error: invalid scope '{scope}'. Valid scopes: {valid}"
        try:
            limit_value = int(limit)
        except (TypeError, ValueError):
            return f"Error: limit must be an integer between 1 and 20, got '{limit}'"
        if not 1 <= limit_value <= 20:
            return f"Error: limit must be between 1 and 20, got {limit_value}"
        user_id = (user_id or "").strip()
        if scope != "user" and user_id:
            return "Error: user_id is only allowed when scope='user'"
        if scope == "user":
            if not self.config.get("enable_admin_tools", False):
                return (
                    "Administrator memory management tool is disabled in plugin config"
                )
            if not event.is_admin():
                return "Only administrators can query other users' contact records"
            if not user_id:
                return "Error: user_id is required when scope='user'"
        if (
            scope == "current_group"
            and not UMOInfo.parse(event.unified_msg_origin).is_group
        ):
            return "Error: scope='current_group' requires a group conversation"
        records = await self.memory_mgr.list_contact_records(
            event, scope=scope, user_id=user_id, limit=limit_value
        )
        if not records:
            return "No known contact records"
        return self._format_contact_records(records, scope)

    async def tool_recall(
        self,
        event: AstrMessageEvent,
        query: str,
        domain: str = "",
        scope: str = "",
    ) -> str:
        if not self.memory_mgr:
            return "Memory plugin not initialized"

        # 参数校验：错误即报错，不静默降级
        domain_filter: str | None = None
        if domain:
            domain_lower = domain.lower().strip()
            if domain_lower not in VALID_TOOL_DOMAINS:
                valid = ", ".join(sorted(VALID_TOOL_DOMAINS))
                return f"Error: invalid domain '{domain}'. Valid domains: {valid}"
            domain_filter = domain_lower

        scope_filter: str | None = None
        if scope:
            scope_lower = scope.lower().strip()
            if scope_lower not in (*VALID_TOOL_SCOPES, MemoryScope.GLOBAL):
                valid = ", ".join(sorted((*VALID_TOOL_SCOPES, MemoryScope.GLOBAL)))
                return f"Error: invalid scope '{scope}'. Valid scopes: {valid}"
            scope_filter = scope_lower

        memories = await self.memory_mgr.recall_memories(
            event,
            query,
            domain=domain_filter,
            memory_scope=scope_filter,
            source="tool_recall",
        )
        if not memories:
            return "No relevant memories found"

        result = format_memory_for_injection(
            memories,
            timezone_name=self._get_display_timezone(event.unified_msg_origin),
            viewer_user_id=self._get_viewer_user_id(event),
            viewer_umo=event.unified_msg_origin,
        )
        return f"<user_history_info>\n{result}\n</user_history_info>"

    async def tool_store(
        self,
        event: AstrMessageEvent,
        content: str,
        memory_type: str = "fact",
        disclosure: str = "",
        importance: int = 3,
        scope: str = "personal",
    ) -> str:
        if not self.memory_mgr:
            return "Memory plugin not initialized"

        # 参数校验：错误即报错，不静默降级
        mem_type_lower = memory_type.lower().strip()
        if mem_type_lower not in ALLOWED_MEMORY_TYPES:
            valid = ", ".join(sorted(ALLOWED_MEMORY_TYPES))
            return f"Error: invalid memory_type '{memory_type}'. Valid types: {valid}"

        scope_lower = scope.lower().strip()
        if scope_lower == MemoryScope.GLOBAL:
            return (
                "Error: scope 'global' is not allowed here. "
                "Use the memory_admin_mutate tool instead."
            )
        if scope_lower not in VALID_TOOL_SCOPES:
            valid = ", ".join(sorted(VALID_TOOL_SCOPES))
            return f"Error: invalid scope '{scope}'. Valid scopes: {valid}"

        try:
            importance_val = int(importance)
        except (TypeError, ValueError):
            return f"Error: importance must be an integer between 1 and 5, got '{importance}'"
        if importance_val < 1 or importance_val > 5:
            return f"Error: importance must be between 1 and 5, got {importance_val}"

        # group scope 必须在群聊中使用
        if scope_lower == MemoryScope.GROUP:
            parsed_umo = UMOInfo.parse(event.unified_msg_origin)
            if parsed_umo.session_type != "group":
                return "Error: scope 'group' can only be used in group chats"

        raw_content, err = _strict_str(content, "content")
        if err:
            return err
        assert raw_content is not None
        content = raw_content
        raw_disclosure, err = _strict_str(disclosure, "disclosure")
        if err:
            return err
        assert raw_disclosure is not None
        disclosure = raw_disclosure

        content = _sanitize_memory_content(content)
        if not content:
            return "Invalid memory content"
        disclosure = _sanitize_memory_content(disclosure)[:200] if disclosure else ""

        # 准入闸门：sanitize 后、入库前统一判定；失败 fail closed 不静默降级
        gate_error = await self._gate_tool_content(event, content, disclosure)
        if gate_error:
            return gate_error

        domain = normalize_domain(mem_type_lower)
        uri = str(MemoryURI.generate(domain))

        await self.memory_mgr.store_memory(
            event=event,
            content=content,
            domain=domain,
            uri=uri,
            memory_type=MemoryType.NORMAL,
            disclosure=disclosure,
            importance=importance_val,
            memory_scope=scope_lower,
        )
        return f"Memory stored: {uri}"

    async def tool_update(
        self,
        event: AstrMessageEvent,
        uri: str,
        content: str = "",
        disclosure: str = "",
        importance: float | None = None,
    ) -> str:
        if not self.memory_mgr:
            return "Memory plugin not initialized"
        if not uri or not uri.strip():
            return "Error: uri is required"
        importance_val: int | None = None
        if importance is not None:
            if isinstance(importance, bool) or not isinstance(importance, (int, float)):
                return f"Error: importance must be a number between 0.0 and 1.0, got '{importance}'"
            try:
                weight = float(importance)
            except (TypeError, ValueError, OverflowError):
                return f"Error: importance must be a number between 0.0 and 1.0, got '{importance}'"
            if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
                return (
                    f"Error: importance must be between 0.0 and 1.0, got '{importance}'"
                )
            importance_val = 1 + int(weight * 4 + 0.5)
        raw_content, err = _strict_str(content, "content")
        if err:
            return err
        assert raw_content is not None
        content = raw_content
        raw_disclosure, err = _strict_str(disclosure, "disclosure")
        if err:
            return err
        assert raw_disclosure is not None
        disclosure = raw_disclosure

        uri = uri.strip()
        records = await self.memory_mgr.get_memories_by_uris(
            [uri], include_deprecated=True
        )
        old_memory = records.get(uri)
        if old_memory is None:
            return f"Error: memory not found or not yours: {uri}"
        old_meta = old_memory.get("metadata", {})
        if old_meta.get("deprecated") or not self.memory_mgr._can_user_mutate_owned(
            event, old_meta
        ):
            return f"Error: memory not found or not yours: {uri}"

        new_content = _sanitize_memory_content(content) if content else ""
        if content and not new_content:
            return "Invalid memory content"
        if not content and not disclosure and importance_val is None:
            return "Error: nothing to update"
        final_content = new_content or str(old_memory["content"])
        new_disclosure = (
            _sanitize_memory_content(disclosure)[:200] if disclosure else None
        )
        final_disclosure = (
            new_disclosure
            if new_disclosure is not None
            else str(old_meta.get("disclosure") or "")
        )
        gate_error = await self._gate_tool_content(
            event, final_content, final_disclosure
        )
        if gate_error:
            return gate_error
        try:
            new_uri = await self.memory_mgr.replace_memory(
                old_metadata=old_meta,
                new_content=final_content,
                new_disclosure=new_disclosure,
                updated_by="admin" if event.is_admin() else "user",
                metadata_updates=(
                    {"importance": importance_val}
                    if importance_val is not None
                    else None
                ),
            )
        except Exception as e:
            return f"Error: failed to update memory: {type(e).__name__}"
        return f"Memory updated: {uri} -> {new_uri}"

    def _check_admin_tool_access(self, event: AstrMessageEvent) -> str | None:
        """统一校验管理工具开关、管理员权限与插件初始化。"""
        if self.config.get("enable_admin_tools") is not True:
            return (
                "Error: administrator memory management tools are disabled in plugin config; "
                "no memory was changed; ordinary memory_forget and /memory forget command are separate paths"
            )
        if not event.is_admin():
            return "Error: only administrators can use memory admin tools"
        if err := _ensure_initialized(self.memory_mgr):
            return f"Error: {err}"
        return None

    def _canonical_admin_owner_id(
        self, event: AstrMessageEvent, scope: str, owner_id: str
    ) -> str:
        """按原工具严格匹配规范校验删除归属；global 不允许非空归属。"""
        owner_id = owner_id.strip()
        if scope == MemoryScope.GLOBAL:
            if owner_id:
                raise ValueError("owner_id must be empty for scope 'global'")
            return ""
        if not owner_id:
            field = ADMIN_SCOPE_OWNER_FIELDS[scope]
            raise ValueError(f"owner_id is required for scope '{scope}' ({field})")
        if scope == MemoryScope.CONVERSATION and not UMOInfo.parse(owner_id).is_valid:
            raise ValueError(f"invalid conversation UMO: '{owner_id}'")
        return owner_id

    def _build_admin_query_filters(
        self,
        event: AstrMessageEvent,
        user_id: str,
        scope: str,
        domain: str,
        deprecated: bool,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """构造 search/list 共用的管理查询过滤器，拒绝非法范围。"""
        filters: dict[str, Any] = {"deprecated": deprecated}
        if scope:
            scope_value = scope.lower()
            if scope_value not in ADMIN_MANAGED_SCOPES:
                valid = ", ".join(sorted(ADMIN_MANAGED_SCOPES))
                return None, f"Error: invalid scope '{scope}'. Valid scopes: {valid}"
            filters["memory_scope"] = scope_value
        if domain:
            domain_value = domain.lower()
            if domain_value not in VALID_TOOL_DOMAINS:
                valid = ", ".join(sorted(VALID_TOOL_DOMAINS))
                return None, f"Error: invalid domain '{domain}'. Valid domains: {valid}"
            filters["domain"] = domain_value
        if user_id:
            try:
                filters["owner_user_id"] = _normalize_query_user_id(event, user_id)
            except ValueError as exc:
                return None, f"Error: {exc}"
        return filters, None

    @staticmethod
    def _admin_targets_text(memories: list[dict[str, Any]]) -> str:
        targets = []
        for mem in memories:
            raw_meta = mem.get("metadata") or {}
            meta = MemoryMetadata.from_dict(raw_meta)
            if not meta.uri:
                continue
            if meta.memory_scope == MemoryScope.GLOBAL:
                owner_label = "global (omit owner_id)"
            elif meta.memory_scope == MemoryScope.GROUP:
                owner_label = str(raw_meta.get("owner_session_id") or meta.umo)
            elif meta.memory_scope == MemoryScope.CONVERSATION:
                owner_label = str(raw_meta.get("umo") or "")
            else:
                owner_label = str(
                    raw_meta.get("owner_user_id")
                    or meta.owner_user_id
                    or (meta.owner_user_ids[0] if meta.owner_user_ids else "")
                )
            status = "deprecated" if meta.deprecated else "active"
            targets.append(
                f"- uri={meta.uri}; scope={meta.memory_scope}; "
                f"owner_id={owner_label}; status={status}"
            )
        return "\n".join(dict.fromkeys(targets))

    async def tool_admin_query(
        self,
        event: AstrMessageEvent,
        action: str = "",
        query: str = "",
        uri: str = "",
        user_id: str = "",
        domain: str = "",
        scope: str = "",
        deprecated: bool = False,
        page: int = 1,
        page_size: int = 10,
        top_k: int = 5,
    ) -> str:
        if access_err := self._check_admin_tool_access(event):
            return access_err
        action = action.strip().lower() if isinstance(action, str) else ""
        if action not in {"search", "list", "detail", "stats", "review_list"}:
            return "Error: invalid action. Valid actions: search, list, detail, stats, review_list"
        strings: dict[str, str] = {}
        for name, value in (
            ("query", query),
            ("uri", uri),
            ("user_id", user_id),
            ("domain", domain),
            ("scope", scope),
        ):
            cleaned, err = _strict_str(value, name)
            if err:
                return err
            assert cleaned is not None
            strings[name] = cleaned
        if not isinstance(deprecated, bool):
            return f"Error: deprecated must be a boolean, got '{deprecated}'"
        filters, filter_err = self._build_admin_query_filters(
            event,
            strings["user_id"],
            strings["scope"],
            strings["domain"],
            deprecated,
        )
        if filter_err:
            return filter_err
        filters = filters or {}

        if action == "search":
            query_text = strings["query"]
            if not query_text:
                return "Error: query is required"
            if isinstance(top_k, bool) or not isinstance(top_k, int):
                return (
                    f"Error: top_k must be an integer between 1 and 20, got '{top_k}'"
                )
            if not 1 <= top_k <= 20:
                return f"Error: top_k must be between 1 and 20, got {top_k}"
            if strings["user_id"] or deprecated:
                memories, _ = await self.memory_mgr.query_memories_admin(
                    event, filters=filters, page=1, page_size=top_k, keyword=query_text
                )
            else:
                memories = await self.memory_mgr.recall_memories(
                    event,
                    query_text,
                    domain=filters.get("domain"),
                    top_k=top_k,
                    all_users=True,
                    memory_scope=filters.get("memory_scope"),
                    bump=False,
                    source="tool_admin_query",
                )
            if not memories:
                return (
                    "No deprecated memories found"
                    if deprecated
                    else "No active memories found"
                )
            targets = self._admin_targets_text(memories)
            body = format_memory_for_injection(
                memories,
                timezone_name=self._get_display_timezone(event.unified_msg_origin),
                viewer_user_id=self._get_viewer_user_id(event),
                viewer_umo=event.unified_msg_origin,
            )
            return (
                "<administrator_memory_management_results>\n"
                f"Exact management targets:\n{targets}\n"
                f"{body}\n</administrator_memory_management_results>"
            )

        if action == "list":
            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                return f"Error: page must be an integer >= 1, got '{page}'"
            if (
                isinstance(page_size, bool)
                or not isinstance(page_size, int)
                or not 1 <= page_size <= 50
            ):
                return f"Error: page_size must be an integer between 1 and 50, got '{page_size}'"
            memories, total = await self.memory_mgr.query_memories_admin(
                event, filters=filters, page=page, page_size=page_size
            )
            if not memories and total == 0:
                return (
                    "No active memories found"
                    if not deprecated
                    else "No deprecated memories found"
                )
            targets = self._admin_targets_text(memories)
            listing = format_memory_for_user(
                memories,
                page=page,
                total=total,
                page_size=page_size,
                management=True,
                command="",
            )
            total_pages = max(1, (total + page_size - 1) // page_size)
            return (
                f"Total: {total} (page {page}/{total_pages}, page_size {page_size})\n"
                f"Exact management targets:\n{targets}\n{listing}"
            )

        if action == "detail":
            uri = strings["uri"]
            if not uri:
                return "Error: uri is required"
            try:
                MemoryURI.parse(uri)
            except ValueError as exc:
                return f"Error: invalid memory URI '{uri}': {exc}"
            detail = await self.memory_mgr.get_memory_detail(event, uri)
            if detail is None:
                return f"Error: memory not found: {uri}"
            return _format_memory_detail(detail)

        if action == "stats":
            return await self._memory_stats_text(event, all_users=True)

        (
            pending,
            overflow_count,
            resolved,
            _,
        ) = await self._load_pending_review(prune_stale=False)
        if not pending:
            return f"No pending review items (overflow: {overflow_count})"
        lines = [f"Pending review items ({len(pending)}, overflow: {overflow_count}):"]
        for item in pending:
            op = item.get("op") if isinstance(item.get("op"), dict) else {}
            summary = review_item_summary(op, resolved)
            reason = str(item.get("verdict_reason") or "").strip()
            lines.append(
                f"#{item.get('id')} [{item.get('op_type', '?')}] {summary} | {reason}".rstrip(
                    " |"
                )
            )
        return "\n".join(lines)

    async def tool_admin_mutate(
        self,
        event: AstrMessageEvent,
        action: str = "",
        uri: str = "",
        content: str = "",
        scope: str = "",
        owner_id: str = "",
        domain: str = "",
        memory_type: str = "",
        importance: int | None = None,
        disclosure: str = "",
        confirm: str = "",
    ) -> str:
        if access_err := self._check_admin_tool_access(event):
            return access_err
        action = action.strip().lower() if isinstance(action, str) else ""
        if action not in {"store", "update", "delete", "restore"}:
            return (
                "Error: invalid action. Valid actions: store, update, delete, restore"
            )
        strings: dict[str, str] = {}
        for name, value in (
            ("uri", uri),
            ("content", content),
            ("scope", scope),
            ("owner_id", owner_id),
            ("domain", domain),
            ("memory_type", memory_type),
            ("disclosure", disclosure),
            ("confirm", confirm),
        ):
            cleaned, err = _strict_str(value, name)
            if err:
                return err
            assert cleaned is not None
            strings[name] = cleaned
        if importance is not None and (
            isinstance(importance, bool)
            or not isinstance(importance, int)
            or not 1 <= importance <= 5
        ):
            return f"Error: importance must be an integer between 1 and 5, got '{importance}'"
        scope_value = strings["scope"].lower()
        if scope_value and scope_value not in ADMIN_MANAGED_SCOPES:
            valid = ", ".join(sorted(ADMIN_MANAGED_SCOPES))
            return f"Error: invalid scope '{scope}'. Valid scopes: {valid}"
        domain_value = strings["domain"].lower()
        if domain_value and domain_value not in VALID_TOOL_DOMAINS:
            valid = ", ".join(sorted(VALID_TOOL_DOMAINS))
            return f"Error: invalid domain '{domain}'. Valid domains: {valid}"
        uri = strings["uri"]
        content = strings["content"]
        owner_id = strings["owner_id"]
        memory_type = strings["memory_type"]
        disclosure = strings["disclosure"]
        confirm = strings["confirm"]

        if action == "store":
            if uri or confirm:
                return "Error: store does not accept uri or confirm"
            cleaned = _sanitize_memory_content(content)
            if not cleaned:
                return "Error: content is required for store"
            mem_type = memory_type.lower()
            if not mem_type:
                mem_type = "fact"
            if mem_type not in ALLOWED_MEMORY_TYPES:
                valid = ", ".join(sorted(ALLOWED_MEMORY_TYPES))
                return (
                    f"Error: invalid memory_type '{memory_type}'. Valid types: {valid}"
                )
            stored_uri, err = await self.memory_mgr.add_managed_memory(
                event,
                content=cleaned,
                memory_scope=scope_value or MemoryScope.PERSONAL,
                domain=domain_value or normalize_domain(mem_type),
                importance=importance,
                disclosure=_sanitize_memory_content(disclosure)[:200]
                if disclosure
                else "",
                owner_id=owner_id,
            )
            return f"Error: {err}" if err else f"Memory stored: {stored_uri}"

        if action == "update":
            if memory_type or confirm:
                return "Error: update does not accept memory_type or confirm"
            uri = uri.strip() if isinstance(uri, str) else ""
            if not uri:
                return "Error: uri is required"
            try:
                MemoryURI.parse(uri)
            except ValueError as exc:
                return f"Error: invalid memory URI '{uri}': {exc}"
            if owner_id and not scope_value:
                return "Error: owner_id requires scope when updating"
            cleaned_content = None
            if content:
                cleaned_content = _sanitize_memory_content(content)
                if not cleaned_content:
                    return "Invalid memory content"
            cleaned_disclosure = (
                _sanitize_memory_content(disclosure)[:200] if disclosure else None
            )
            updated_uri, err = await self.memory_mgr.edit_managed_memory(
                event,
                uri,
                content=cleaned_content,
                disclosure=cleaned_disclosure,
                importance=importance,
                memory_scope=scope_value or None,
                domain=domain_value or None,
                owner_id=owner_id,
            )
            if err:
                return f"Error: {err}"
            return f"Memory updated: {uri} -> {updated_uri}"

        if action == "restore":
            if (
                any(
                    (
                        content,
                        scope,
                        owner_id,
                        domain,
                        memory_type,
                        disclosure,
                        confirm,
                    )
                )
                or importance is not None
            ):
                return "Error: restore only accepts uri"
            uri = strings["uri"]
            if not uri:
                return "Error: uri is required"
            try:
                MemoryURI.parse(uri)
            except ValueError as exc:
                return f"Error: invalid memory URI '{uri}': {exc}"
            ok, err = await self.memory_mgr.restore_memory(event, uri)
            return f"Error: {err}" if err else f"Memory restored: {uri}"

        # delete: 精确 URI + scope + 归属，确认码绑定含版本号的记录指纹
        if any((content, domain, memory_type, disclosure)) or importance is not None:
            return "Error: delete only accepts uri, scope, owner_id and confirm"
        if not uri or not scope_value:
            return "Error: delete requires uri and scope"
        try:
            MemoryURI.parse(uri)
        except ValueError as exc:
            return f"Error: invalid memory URI '{uri}': {exc}"
        try:
            owner_value = self._canonical_admin_owner_id(event, scope_value, owner_id)
        except ValueError as exc:
            return f"Error: {exc}"
        if self.memory_mgr.is_rebuilding:
            return "Error: 记忆重建进行中，请稍后重试"
        preview = await self.memory_mgr.preview_admin_memory_removal(
            uri, scope_value, owner_value
        )
        if preview["count"] == 0:
            return "Error: active memory not found for the exact URI, scope, and owner"
        expected_code = _confirmation_code("remove-admin", preview["fingerprint"])
        require_confirm = self.config.get("admin_delete_require_confirm") is not False
        if require_confirm and confirm != expected_code:
            owner_field = ADMIN_SCOPE_OWNER_FIELDS.get(scope_value, "")
            return _format_admin_removal_preview(
                uri,
                scope_value,
                owner_value,
                preview,
                expected_code,
                owner_field,
            )
        try:
            outcome = await self.memory_mgr.forget_admin_memory_by_target(
                uri, scope_value, owner_value, preview["fingerprint"]
            )
        except MemoryRebuildingError:
            return "Error: 记忆重建进行中，请稍后重试"
        if outcome["status"] == "changed":
            current = outcome["preview"]
            current_code = _confirmation_code("remove-admin", current["fingerprint"])
            return (
                "Error: memory changed since preview; no deletion occurred.\n"
                + _format_admin_removal_preview(
                    uri,
                    scope_value,
                    owner_value,
                    current,
                    current_code,
                    ADMIN_SCOPE_OWNER_FIELDS.get(scope_value, ""),
                )
            )
        if outcome["status"] == "not_found":
            return "Error: active memory not found for the exact URI, scope, and owner"
        if outcome["status"] != "deleted" or outcome["deleted"] <= 0:
            return "Error: active memory not found or already deleted"
        return f"Memory deleted: {uri} ({outcome['deleted']} record(s))"

    async def tool_admin_ops(
        self,
        event: AstrMessageEvent,
        action: str = "",
        review_id: int = 0,
        stage: str = "",
    ) -> str:
        if access_err := self._check_admin_tool_access(event):
            return access_err
        action = action.strip().lower() if isinstance(action, str) else ""
        if action not in {"review_approve", "review_reject", "run_stage"}:
            return "Error: invalid action. Valid actions: review_approve, review_reject, run_stage"
        stage_value, stage_err = _strict_str(stage, "stage")
        if stage_err:
            return stage_err
        assert stage_value is not None
        if action == "run_stage":
            if review_id:
                return "Error: run_stage does not accept review_id"
            stage = stage_value.lower()
            if stage not in VALID_RUN_STAGES:
                valid = ", ".join(sorted(VALID_RUN_STAGES))
                return f"Error: invalid stage '{stage_value}'. Valid stages: {valid}"
            return await self._run_maintenance_stage(event, stage)
        if stage:
            return f"Error: {action} does not accept stage"
        if (
            isinstance(review_id, bool)
            or not isinstance(review_id, int)
            or review_id < 1
        ):
            return f"Error: review_id must be an integer >= 1, got '{review_id}'"
        feedback, *_ = await self._decide_review_item(
            "approve" if action == "review_approve" else "reject", review_id
        )
        return feedback

    async def tool_forget(self, event: AstrMessageEvent, uri: str) -> str:
        if not self.memory_mgr:
            return "Memory plugin not initialized"

        uri = (uri or "").strip() if isinstance(uri, str) else ""
        if not uri:
            return f"Memory not found or not permitted: {uri}"
        try:
            deleted = await self.memory_mgr.forget_owned_memory(event, uri)
        except MemoryRebuildingError:
            return "Error: 记忆重建进行中，请稍后重试"
        if deleted == 0:
            return f"Memory not found or not permitted: {uri}"
        return f"Memory deleted: {uri} ({deleted} record(s))"
