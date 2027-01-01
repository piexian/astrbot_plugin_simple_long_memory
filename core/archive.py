from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

from astrbot.api.event import AstrMessageEvent
from sqlalchemy import delete, select, text
from sqlalchemy.exc import IntegrityError


from .protocol import UMOInfo
from .storage import DeletedSourceTurn, PluginStore, SourceMemoryLink, SourceTurn

SOURCE_ID_EXTRA = "slm_source_id"
CONVERSATION_ID_EXTRA = "slm_conversation_id"

_MEDIA_PLACEHOLDERS = {
    "image": "[图片]",
    "record": "[语音]",
    "audio": "[音频]",
    "video": "[视频]",
    "file": "[文件]",
    "face": "[表情]",
    "at": "[提及]",
    "atall": "[全体提及]",
    "forward": "[转发]",
    "node": "[转发]",
    "nodes": "[转发]",
    "location": "[位置]",
    "contact": "[联系人]",
    "music": "[音乐]",
    "share": "[分享]",
    "unknown": "[未知消息段]",
}
_VALID_STATUSES = frozenset(
    {"received", "generated", "sent", "cancelled", "error", "failed", "max_steps"}
)
_TERMINAL_STATUSES = frozenset({"sent", "cancelled", "error", "failed", "max_steps"})
_NO_ASSISTANT_STATUSES = frozenset({"cancelled", "error", "failed", "max_steps"})
_SUPPRESSED_WORDS = frozenset(
    {"system", "tool", "toolcall", "tool_call", "think", "thinking", "reasoning"}
)
_SUPPRESSION_FLAGS = ("_no_save", "no_save", "temporary", "is_temporary", "_temporary")


class ArchiveAuthorizationError(PermissionError):
    """当前身份没有访问指定来源会话的权限。"""


class MessageArchive:
    """把通过事件准入的消息保存为可追溯的原文证据。"""

    def __init__(
        self,
        store: PluginStore,
        source_cleanup: Callable[[list[int], list[str]], Awaitable[dict[str, int]]]
        | None = None,
    ) -> None:
        self.store = store
        self._source_cleanup = source_cleanup
        self._event_lock = asyncio.Lock()

    async def receive(self, event: AstrMessageEvent) -> int | None:
        """保存一条入站消息，并对同一平台消息重复投递保持幂等。"""
        async with self._event_lock:
            existing_id = _event_source_id(event)
            source = _trusted_source(event)
            if existing_id is not None:
                if source is None:
                    raise ValueError("Event identity is unavailable")
                async with self.store.write_lock:
                    async with self.store.get_session() as session:
                        row = await session.get(SourceTurn, existing_id)
                        if row is None:
                            raise ValueError("Archived source row does not exist")
                        _assert_same_source(row, source)
                return existing_id

            if source is None or _event_is_suppressed(event):
                return None
            user_text = _extract_visible_text(event)
            if not user_text:
                return None

            try:
                async with self.store.write_lock:
                    async with self.store.get_session() as session:
                        async with session.begin():
                            await session.execute(text("BEGIN IMMEDIATE"))
                            existing_id = await _find_existing_source(session, source)
                            if existing_id is not None:
                                row = await session.get(SourceTurn, existing_id)
                                if row is None:
                                    raise ValueError(
                                        "Archived source row does not exist"
                                    )
                                _assert_same_source(row, source)
                                row_id = existing_id
                            else:
                                row = SourceTurn(
                                    **source,
                                    user_text=user_text,
                                    status="received",
                                )
                                session.add(row)
                                await session.flush()
                                row_id = row.id
            except IntegrityError:
                async with self.store.write_lock:
                    async with self.store.get_session() as session:
                        row_id = await _find_existing_source(session, source)
                        if row_id is None:
                            raise
            event.set_extra(SOURCE_ID_EXTRA, row_id)
            return row_id

    async def bind(self, event: AstrMessageEvent, cid: str) -> None:
        """把当前事件绑定到一个非空且唯一的会话 ID。"""
        conversation_id = _require_nonempty_string(cid, "cid")
        source = _trusted_source(event)
        if source is None:
            raise ValueError("Event identity is unavailable")
        source_id = _event_source_id(event)
        if source_id is None:
            raise ValueError("Event has no archived source row")

        async with self.store.write_lock:
            async with self.store.get_session() as session:
                async with session.begin():
                    row = await session.get(SourceTurn, source_id)
                    if row is None:
                        raise ValueError("Archived source row does not exist")
                    _assert_same_source(row, source)
                    current = str(row.conversation_id or "").strip()
                    if current and current != conversation_id:
                        raise ValueError(
                            "Conversation ID conflicts with the archived row"
                        )
                    if not current:
                        row.conversation_id = conversation_id

    async def finish(
        self,
        event: AstrMessageEvent,
        status: str,
        assistant_text: str = "",
    ) -> None:
        """记录生成或发送状态，且保留已经结束的状态。"""
        normalized_status = _require_nonempty_string(status, "status").lower()
        if normalized_status not in _VALID_STATUSES:
            raise ValueError(f"Unsupported archive status: {normalized_status}")
        source_id = _event_source_id(event)
        if source_id is None:
            return
        source = _trusted_source(event)
        if source is None:
            return

        async with self.store.write_lock:
            async with self.store.get_session() as session:
                async with session.begin():
                    row = await session.get(SourceTurn, source_id)
                    if row is None:
                        return
                    _assert_same_source(row, source)
                    current_status = str(row.status or "").lower()
                    if current_status in _TERMINAL_STATUSES and not (
                        current_status == "max_steps" and normalized_status == "sent"
                    ):
                        return
                    row.status = normalized_status
                    if normalized_status in _NO_ASSISTANT_STATUSES:
                        row.assistant_text = ""
                    elif assistant_text:
                        row.assistant_text = str(assistant_text)

    async def query(
        self,
        event: AstrMessageEvent,
        source_id: int | None = None,
        umo: str = "",
        conversation_id: str = "",
        sender_id: str = "",
        limit: int = 20,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """按当前授权范围查询有界的来源摘要，不返回未授权会话的行。"""
        limit_value = _require_limit(limit)
        target = _merge_source_filters(
            source_id=source_id,
            umo=umo,
            conversation_id=conversation_id,
            sender_id=sender_id,
            filters=filters,
        )
        conditions, _ = _authorize_source_target(event, target, deleting=False)
        async with self.store.write_lock:
            async with self.store.get_session() as session:
                rows = (
                    await session.execute(
                        select(SourceTurn)
                        .where(*conditions)
                        .order_by(SourceTurn.id)
                        .limit(limit_value)
                    )
                ).scalars()
                return [_source_turn_summary(row) for row in rows]

    async def preview_delete(
        self,
        event: AstrMessageEvent,
        source_id: int | None = None,
        *,
        umo: str = "",
        conversation_id: str = "",
        sender_id: str = "",
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """返回精确来源删除的数量和指纹，不读取或输出正文。"""
        target = _merge_source_filters(
            source_id=source_id,
            umo=umo,
            conversation_id=conversation_id,
            sender_id=sender_id,
            filters=filters,
        )
        conditions, _ = _authorize_source_target(event, target, deleting=True)
        async with self.store.write_lock:
            async with self.store.get_session() as session:
                rows = await _source_turn_rows(session, conditions)
        return {
            "count": len(rows),
            "fingerprint": _source_turn_fingerprint(rows),
            "source_ids": [int(row.id) for row in rows],
        }

    async def delete(
        self,
        event: AstrMessageEvent,
        source_id: int | None = None,
        filters: dict[str, Any] | None = None,
        *,
        umo: str = "",
        conversation_id: str = "",
        sender_id: str = "",
        expected_fingerprint: str = "",
    ) -> dict[str, int | str]:
        """精确删除来源链接和原文行，并在配置的回调中清理下游证据。"""
        target = _merge_source_filters(
            source_id=source_id,
            umo=umo,
            conversation_id=conversation_id,
            sender_id=sender_id,
            filters=filters,
        )
        conditions, _ = _authorize_source_target(event, target, deleting=True)
        async with self._event_lock:
            async with self.store.write_lock:
                async with self.store.get_session() as session:
                    async with session.begin():
                        rows = await _source_turn_rows(session, conditions)
                        if not rows:
                            return {
                                "status": "not_found",
                                "source_turns": 0,
                                "source_memory_links": 0,
                                "memory_records": 0,
                                "inbox_rows": 0,
                            }
                        fingerprint = _source_turn_fingerprint(rows)
                        if expected_fingerprint and expected_fingerprint != fingerprint:
                            return {
                                "status": "changed",
                                "source_turns": 0,
                                "source_memory_links": 0,
                                "memory_records": 0,
                                "inbox_rows": 0,
                            }
                        source_ids = [int(row.id) for row in rows]
                        linked_uris = list(
                            dict.fromkeys(
                                str(uri)
                                for (uri,) in (
                                    await session.execute(
                                        select(SourceMemoryLink.memory_uri)
                                        .where(
                                            SourceMemoryLink.source_id.in_(source_ids)
                                        )
                                        .distinct()
                                    )
                                ).all()
                                if str(uri).strip()
                            )
                        )
                        link_result = await session.execute(
                            delete(SourceMemoryLink).where(
                                SourceMemoryLink.source_id.in_(source_ids)
                            )
                        )
                        cleanup = {"memory_records": 0, "inbox_rows": 0}
                        if self._source_cleanup is not None:
                            cleanup = await self._source_cleanup(
                                source_ids, linked_uris
                            )
                        source_result = await session.execute(
                            delete(SourceTurn).where(SourceTurn.id.in_(source_ids))
                        )
                        if int(getattr(source_result, "rowcount", 0) or 0) > 0:
                            session.add_all(
                                [
                                    DeletedSourceTurn(
                                        source_id=source_id,
                                        deleted_at=datetime.now(
                                            timezone.utc
                                        ).isoformat(),
                                    )
                                    for source_id in source_ids
                                ]
                            )
                        return {
                            "status": "deleted",
                            "source_turns": max(
                                0, int(getattr(source_result, "rowcount", 0) or 0)
                            ),
                            "source_memory_links": max(
                                0, int(getattr(link_result, "rowcount", 0) or 0)
                            ),
                            "memory_records": int(cleanup.get("memory_records", 0)),
                            "inbox_rows": int(cleanup.get("inbox_rows", 0)),
                        }

    async def purge_before(self, cutoff: datetime | str) -> int:
        """删除创建时间早于 cutoff 的归档行及其来源链接，时间未知的迁移行保留。"""
        cutoff_text = _iso_cutoff(cutoff)
        async with self.store.write_lock:
            async with self.store.get_session() as session:
                async with session.begin():
                    source_ids = [
                        int(row[0])
                        for row in (
                            await session.execute(
                                select(SourceTurn.id).where(
                                    SourceTurn.created_at != "",
                                    SourceTurn.created_at < cutoff_text
                                )
                            )
                        ).all()
                    ]
                    if not source_ids:
                        return 0
                    await session.execute(
                        delete(SourceMemoryLink).where(
                            SourceMemoryLink.source_id.in_(source_ids)
                        )
                    )
                    result = await session.execute(
                        delete(SourceTurn).where(SourceTurn.id.in_(source_ids))
                    )
                    rowcount = int(getattr(result, "rowcount", 0) or 0)
                    return max(rowcount, 0)



async def _find_existing_source(session: Any, source: dict[str, str]) -> int | None:
    """按平台消息身份查找已归档的同一入站消息。"""
    identity = [
        SourceTurn.platform_id == source["platform_id"],
        SourceTurn.bot_id == source["bot_id"],
        SourceTurn.umo == source["umo"],
        SourceTurn.sender_id == source["sender_id"],
    ]
    if not source["message_id"]:
        return None
    identity.append(SourceTurn.message_id == source["message_id"])
    result = await session.execute(select(SourceTurn.id).where(*identity).limit(1))
    return result.scalar_one_or_none()

def _source_turn_summary(row: SourceTurn) -> dict[str, Any]:
    """把已授权来源行转换为工具和命令可用的摘要。"""
    return {
        "source_id": int(row.id),
        "umo": str(row.umo),
        "conversation_id": str(row.conversation_id or ""),
        "sender_id": str(row.sender_id),
        "sender_name": str(row.sender_name or ""),
        "message_id": str(row.message_id or ""),
        "created_at": str(row.created_at),
        "status": str(row.status or ""),
        "user_text": str(row.user_text),
        "assistant_text": str(row.assistant_text or ""),
    }


def _source_turn_fingerprint(rows: list[SourceTurn]) -> str:
    payload = [
        {
            "id": int(row.id),
            "umo": str(row.umo),
            "conversation_id": str(row.conversation_id or ""),
            "sender_id": str(row.sender_id),
            "message_id": str(row.message_id or ""),
            "created_at": str(row.created_at),
        }
        for row in rows
    ]
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


async def _source_turn_rows(session: Any, conditions: list[Any]) -> list[SourceTurn]:
    return list(
        (
            await session.execute(
                select(SourceTurn).where(*conditions).order_by(SourceTurn.id)
            )
        ).scalars()
    )


def _merge_source_filters(
    *,
    source_id: int | None,
    umo: str,
    conversation_id: str,
    sender_id: str,
    filters: dict[str, Any] | None,
) -> dict[str, Any]:
    target = {
        "source_id": source_id,
        "umo": umo,
        "conversation_id": conversation_id,
        "sender_id": sender_id,
    }
    if filters is not None:
        if not isinstance(filters, dict):
            raise TypeError("filters must be a mapping")
        unknown = set(filters) - set(target)
        if unknown:
            raise ValueError(f"unsupported source filter: {sorted(unknown)}")
        for key, value in filters.items():
            if target[key] not in (None, "") and target[key] != value:
                raise ValueError(f"conflicting source filter: {key}")
            target[key] = value
    if target["source_id"] is not None:
        if (
            isinstance(target["source_id"], bool)
            or not isinstance(target["source_id"], int)
            or target["source_id"] <= 0
        ):
            raise ValueError("source_id must be a positive integer")
    for key in ("umo", "conversation_id", "sender_id"):
        value = target[key]
        if not isinstance(value, str):
            raise TypeError(f"{key} must be a string")
        target[key] = value.strip()
    return target


def _authorize_source_target(
    event: AstrMessageEvent,
    target: dict[str, Any],
    *,
    deleting: bool,
) -> tuple[list[Any], bool]:
    """建立来源查询或删除的 SQL 范围，并在查询前拒绝越权目标。"""
    is_admin = bool(event.is_admin())
    current_umo = _text_value(getattr(event, "unified_msg_origin", "")).strip()
    current_parsed = UMOInfo.parse(current_umo)
    target_umo = str(target["umo"] or "")

    if is_admin:
        if not target_umo or not UMOInfo.parse(target_umo).is_valid:
            raise ArchiveAuthorizationError("source target requires an exact umo")
        parsed = UMOInfo.parse(target_umo)
        if parsed.is_group and not target["conversation_id"]:
            raise ArchiveAuthorizationError(
                "group source target requires an exact conversation_id"
            )
        if deleting and (not target["conversation_id"] or not target["sender_id"]):
            raise ArchiveAuthorizationError(
                "source deletion requires exact umo, conversation_id, and sender_id"
            )
        if (
            not deleting
            and not target["source_id"]
            and not (target["conversation_id"] or target["sender_id"])
        ):
            raise ArchiveAuthorizationError(
                "source query requires an exact source target"
            )
    else:
        trusted = _trusted_source(event)
        if trusted is None or not current_parsed.is_valid:
            raise ArchiveAuthorizationError("trusted event identity is unavailable")
        target_umo = target_umo or current_umo
        if target_umo != current_umo:
            raise ArchiveAuthorizationError("source target is outside the current UMO")
        if deleting and target["source_id"] is None:
            raise ArchiveAuthorizationError(
                "ordinary source deletion requires an exact source_id"
            )
        if not deleting and current_parsed.is_group and not target["conversation_id"]:
            raise ArchiveAuthorizationError(
                "group source query requires the current conversation_id"
            )
        if deleting and target["sender_id"] not in ("", trusted["sender_id"]):
            raise ArchiveAuthorizationError(
                "ordinary users can delete only their own sources"
            )
        if not deleting and current_parsed.session_type == "private":
            trusted_senders = {trusted["sender_id"], current_parsed.session_id}
            if target["sender_id"] and target["sender_id"] not in trusted_senders:
                raise ArchiveAuthorizationError("private source sender is not trusted")

    conditions: list[Any] = [SourceTurn.umo == target_umo]
    if target["source_id"] is not None:
        conditions.append(SourceTurn.id == target["source_id"])
    if target["conversation_id"]:
        conditions.append(SourceTurn.conversation_id == target["conversation_id"])
    if target["sender_id"]:
        conditions.append(SourceTurn.sender_id == target["sender_id"])
    elif not is_admin:
        trusted = _trusted_source(event)
        assert trusted is not None
        if deleting:
            conditions.append(SourceTurn.sender_id == trusted["sender_id"])
        elif current_parsed.session_type == "private":
            conditions.append(
                SourceTurn.sender_id.in_(
                    {trusted["sender_id"], current_parsed.session_id}
                )
            )
    return conditions, is_admin


def _require_limit(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 50:
        raise ValueError("limit must be an integer between 1 and 50")
    return value



def _event_source_id(event: AstrMessageEvent) -> int | None:
    value = event.get_extra(SOURCE_ID_EXTRA, None)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _trusted_source(event: AstrMessageEvent) -> dict[str, str] | None:
    try:
        umo = _text_value(event.unified_msg_origin).strip()
        platform_id = _text_value(event.get_platform_id()).strip()
        bot_id = _text_value(event.get_self_id()).strip()
        sender_id = _text_value(event.get_sender_id()).strip()
        sender_name = _text_value(event.get_sender_name()).strip()
        group_id = _text_value(event.get_group_id()).strip()
        message_obj = event.message_obj
        raw_message = getattr(message_obj, "raw_message", None)
        raw_message_id = getattr(message_obj, "message_id", "")
        message_id = _text_value(raw_message_id).strip()
        created_at = _event_created_at(event)
        if not message_id:
            message_id = _raw_message_id(raw_message)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None

    if not umo or not platform_id or not sender_id or created_at is None:
        return None
    if not umo.startswith(f"{platform_id}:"):
        return None
    if bot_id and bot_id == sender_id:
        return None
    return {
        "umo": umo,
        "bot_id": bot_id,
        "platform_id": platform_id,
        "sender_id": sender_id,
        "sender_name": sender_name,
        "message_id": message_id,
        "group_id": group_id,
        "conversation_id": "",
        "created_at": created_at,
    }


def _raw_message_id(value: Any) -> str:
    """从可序列化的平台原始消息生成稳定的非可逆标识。"""
    if not isinstance(value, (dict, list)) or not value:
        return ""
    try:
        payload = json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError):
        return ""
    return f"raw:{hashlib.sha256(payload.encode()).hexdigest()}"


def _event_created_at(event: AstrMessageEvent) -> str | None:
    value = getattr(event, "created_at", None)
    if isinstance(value, bool) or value is None:
        return None
    timestamp = float(value)
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def _event_is_suppressed(event: AstrMessageEvent) -> bool:
    for value in (event, getattr(event, "message_obj", None)):
        if value is not None and _has_suppression_flag(value):
            return True
    for key in ("_no_save", "no_save", "temporary", "is_temporary"):
        if event.get_extra(key, False) is True:
            return True
    if _is_command_event(event):
        return True
    message_type = getattr(event, "get_message_type", lambda: None)()
    kind = _type_name(message_type)
    return kind in {"othermessage", "system", "systemmessage"}


def _is_command_event(event: AstrMessageEvent) -> bool:
    checker = getattr(event, "is_slash_command", None)
    if callable(checker) and checker():
        return True
    if checker is True:
        return True
    prefix = event.get_extra("_consumed_wake_prefix", "")
    if isinstance(prefix, str) and prefix.startswith("/"):
        return True
    return bool(event.get_extra("handlers_parsed_params", {}))


def _extract_visible_text(event: AstrMessageEvent) -> str:
    messages = event.get_messages()
    if not messages:
        return ""

    parts: list[str] = []
    for component in messages:
        if _has_suppression_flag(component) or _component_is_suppressed(component):
            continue
        component_type = _type_name(component)
        class_name = type(component).__name__.casefold()
        if component_type in {"plain", "text"} or class_name == "plain":
            text = getattr(component, "text", "")
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
            continue
        if component_type == "reply" or class_name == "reply":
            reply_id = _text_value(getattr(component, "id", "")).strip()
            parts.append(f"[引用消息:{reply_id}]" if reply_id else "[引用消息]")
            continue
        placeholder = _MEDIA_PLACEHOLDERS.get(component_type or class_name)
        if placeholder is not None:
            parts.append(placeholder)

        else:
            label = component_type or class_name or "unknown"
            parts.append(f"[消息段:{label}]")
    return " ".join(parts).strip()


def _component_is_suppressed(component: Any) -> bool:
    role = _text_value(getattr(component, "role", "")).casefold()
    if role in {"system", "tool"}:
        return True
    if getattr(component, "tool_calls", None):
        return True
    component_type = _type_name(component)
    return component_type in _SUPPRESSED_WORDS or any(
        word in component_type
        for word in ("temporary", "temp", "reasoning", "thinking")
    )


def _has_suppression_flag(value: Any) -> bool:
    return any(getattr(value, name, False) is True for name in _SUPPRESSION_FLAGS)


def _type_name(value: Any) -> str:
    raw_type = getattr(value, "type", value)
    raw_value = getattr(raw_type, "value", raw_type)
    return _text_value(raw_value).replace("_", "").replace("-", "").casefold()


def _text_value(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _require_nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _assert_same_source(row: SourceTurn, source: dict[str, str]) -> None:
    if (
        row.umo != source["umo"]
        or row.bot_id != source["bot_id"]
        or row.platform_id != source["platform_id"]
        or row.sender_id != source["sender_id"]
        or row.message_id != source["message_id"]
        or (not row.message_id and row.created_at != source["created_at"])
    ):
        raise ValueError("Event source does not match the archived row")


def _iso_cutoff(cutoff: datetime | str) -> str:
    if isinstance(cutoff, datetime):
        value = cutoff
    elif isinstance(cutoff, str):
        try:
            value = datetime.fromisoformat(cutoff)
        except ValueError as exc:
            raise ValueError("cutoff must be an ISO datetime") from exc
    else:
        raise TypeError("cutoff must be a datetime or ISO datetime")
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()
