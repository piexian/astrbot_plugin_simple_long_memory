"""记忆写入、更新、删除与统计。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Protocol, cast

from astrbot.api import logger

from ..maintenance.inbox import INBOX_RETENTION_DAYS
from .kb_readiness import KBNotReadyError
from .prompts import VALID_TOOL_DOMAINS
from .protocol import (
    MemoryMetadata,
    MemoryScope,
    MemoryType,
    MemoryURI,
    MemoryVisibility,
    UMOInfo,
    _current_platform_raw_id,
    _debug_content_summary,
    _debug_filter_summary,
    _debug_memory_summary,
    _safe_parse_metadata,
    build_session_id,
    build_user_id,
    format_memory_content,
    normalize_domain,
    normalize_memory_scope,
    normalize_memory_type,
    validate_owner_ids,
)

if TYPE_CHECKING:
    from weakref import WeakValueDictionary

    from astrbot.api.event import AstrMessageEvent
    from astrbot.core.db.vec_db.faiss_impl.vec_db import FaissVecDB
    from astrbot.core.knowledge_base.kb_helper import KBHelper

    from ..maintenance.inbox import MaintenanceInbox
    from ..maintenance.links import MemoryLinkManager
    from .contact_index import ContactIndex

    class _MemoryEvent(Protocol):
        @property
        def unified_msg_origin(self) -> str: ...

        def get_sender_id(self) -> str: ...


class MemoryRebuildingError(RuntimeError):
    """记忆重建进行中，拒绝需要立即一致性的管理写入。"""


_MANAGED_SCOPES = frozenset(
    {
        MemoryScope.GLOBAL,
        MemoryScope.PERSONAL,
        MemoryScope.GROUP,
        MemoryScope.CONVERSATION,
    }
)
_SCOPE_METADATA_FIELDS = frozenset(
    {
        "user_id",
        "platform_id",
        "sender_id",
        "speaker_id",
        "umo",
        "session_type",
        "session_id",
        "memory_scope",
        "owner_user_id",
        "owner_user_ids",
        "owner_session_id",
        "visibility",
        "subject",
    }
)
_REPLACE_META_WHITELIST = _SCOPE_METADATA_FIELDS | {
    "domain",
    "importance",
    "disclosure",
    "memory_type",
}
SIMILARITY_THRESHOLD = 0.85  # 相似度阈值，用于记忆合并


# TTL 过期标记的 SQL 片段（单一来源，测试直接复用验证边界）
TTL_EXPIRE_SET_CLAUSE = (
    "json_set(metadata, '$.deprecated', 1, '$.deprecated_at', :now_iso)"
)
TTL_EXPIRE_WHERE_CLAUSE = (
    "json_extract(metadata,'$.is_memory_record') = 1 "
    "AND json_extract(metadata,'$.deprecated') IS NOT 1 "
    "AND json_extract(metadata,'$.kb_id') = :kb_id "
    "AND COALESCE(NULLIF(json_extract(metadata,'$.last_recalled_at'), ''), "
    "json_extract(metadata,'$.created_at')) < :cutoff "
    "AND json_extract(metadata,'$.memory_type') != 'permanent' "
    "AND json_extract(metadata,'$.memory_scope') != 'global' "
    "AND NOT ("
    "CAST(COALESCE(json_extract(metadata,'$.recall_count'),0) AS INTEGER) >= 5 "
    "AND COALESCE(json_extract(metadata,'$.domain'), '') IN "
    "('fact','facts','preference','preferences')"
    ")"
)


def normalize_visibility(visibility: str, memory_scope: str) -> str:
    """标准化记忆可见性"""
    visibility = (visibility or "").lower().strip()
    if visibility in (MemoryVisibility.PRIVATE, MemoryVisibility.GROUP):
        return visibility
    return (
        MemoryVisibility.GROUP
        if memory_scope in (MemoryScope.GLOBAL, MemoryScope.GROUP)
        else MemoryVisibility.PRIVATE
    )


def _normalize_sender_ids(sender_ids: list[str] | None, fallback: str) -> list[str]:
    values = sender_ids or [fallback]
    result = []
    for sender_id in values:
        text = str(sender_id).strip()
        if text:
            result.append(text)
    return list(dict.fromkeys(result))


def _clamp_importance(importance: int) -> int:
    """限制重要性范围在 1-5"""
    try:
        return max(1, min(5, int(importance)))
    except (TypeError, ValueError):
        return 3


def _is_valid_expected_version(expected_version: int | None) -> bool:
    """校验可选的期望版本号：None 表示不校验，否则须为 >= 1 的整数。"""
    return expected_version is None or (
        type(expected_version) is int and expected_version >= 1
    )


@dataclass(frozen=True, slots=True)
class MemoryClearResult:
    """全量清空结果，区分记忆删除与接触记录清理失败。"""

    memory_count: int
    contact_cleanup_failed: bool = False


class MutationMixin:
    """记忆写入、更新、删除与统计。"""

    def set_source_store(self, source_store: Any | None) -> None:
        """注入可选的原文来源存储。"""
        self._source_store = source_store

    if TYPE_CHECKING:
        config: dict[str, Any]
        _kb_helper: KBHelper | None
        _link_manager: MemoryLinkManager | None
        _contact_index: ContactIndex | None
        inbox: MaintenanceInbox | None
        _uri_locks: WeakValueDictionary[str, asyncio.Lock]
        _purge_restore_lock: asyncio.Lock
        _rebuild_lock: asyncio.Lock
        _rebuild_finished: asyncio.Event
        _direct_writes_idle: asyncio.Event
        _source_store: Any
        _pending_writes: list[dict[str, Any]]
        _pending_writes_lock: asyncio.Lock
        _rebuilding: bool
        vec_db: FaissVecDB
        is_rebuilding: bool

        async def ensure_kb_ready(self) -> FaissVecDB: ...

        def _build_user_filter(self, event: AstrMessageEvent) -> dict[str, Any]: ...

        def _event_scope_ids(
            self, event: _MemoryEvent, owner_sender_id: str | None = None
        ) -> tuple[UMOInfo, str, str]: ...

        def _build_owner_user_ids(
            self, platform_id: str, owner_sender_ids: list[str]
        ) -> list[str]: ...

        def _current_owner_user_id(self, event: AstrMessageEvent) -> str: ...

        def _build_query_filter(
            self,
            event: AstrMessageEvent | None,
            *,
            all_users: bool,
            domain: str | None = None,
            include_deprecated: bool = False,
            respect_global: bool = False,
        ) -> dict[str, Any]: ...

        def _memory_content_from_text(
            self,
            text: str,
            metadata: MemoryMetadata | dict[str, Any] | None = None,
        ) -> str: ...

        async def find_scoped_duplicate(self, **kwargs: Any) -> str | None: ...

        async def recall_memories(
            self, *args: Any, **kwargs: Any
        ) -> list[dict[str, Any]]: ...

        async def get_memories_by_uris(
            self, *args: Any, **kwargs: Any
        ) -> dict[str, dict[str, Any]]: ...

        @staticmethod
        def _prepare_faiss_index(faiss_index: Any) -> dict[str, Any]: ...

        @staticmethod
        def _reconstruct_faiss_vector(
            faiss_index: Any, doc_int_id: int, prepared: dict[str, Any]
        ) -> tuple[list[float] | None, str, str]: ...

        async def _persist_pending_writes_locked(
            self, *, require_persist: bool = False
        ) -> None: ...

    async def purge_deprecated(
        self, after_days: int = 7, *, dry_run: bool = False
    ) -> dict[str, Any]:
        """物理清理废弃记忆，或返回不写入的候选统计。"""
        if not self._kb_helper:
            return {
                "purged": 0,
                "links_cleaned": 0,
                "candidates": 0,
                "dry_run": dry_run,
            }
        try:
            await self.ensure_kb_ready()
        except KBNotReadyError:
            return {
                "purged": 0,
                "links_cleaned": 0,
                "candidates": 0,
                "dry_run": dry_run,
            }
        from ..maintenance.purge import purge_deprecated_memories

        async with self._purge_restore_lock:
            result = await purge_deprecated_memories(
                vec_db=self.vec_db,
                kb_helper=self._kb_helper,
                link_manager=self._link_manager,
                after_days=after_days,
                dry_run=dry_run,
            )
        # 超期终态的缓冲行一并清理；pending 行不因超期删除
        if self.inbox is not None:
            result["inbox"] = await self.inbox.purge_terminal(
                INBOX_RETENTION_DAYS, dry_run=dry_run
            )
        return result

    async def _exec_metadata_update(
        self,
        set_clause: str,
        where_clause: str,
        params: dict[str, Any],
    ) -> int:
        """原地更新 documents.metadata（json_set），返回受影响行数。

        绕过 FaissVecDB 无 update_metadata API 的限制：只改 metadata JSON 列，
        不动 FAISS 向量、不动 FTS5 索引，廉价且安全。失败仅记录日志，不阻断检索。
        """
        if not self._kb_helper:
            return 0
        vec_db = await self.ensure_kb_ready()
        kb_id = self._kb_helper.kb.kb_id
        try:
            doc_storage = vec_db.document_storage
            async with doc_storage.get_session() as session, session.begin():
                from sqlalchemy import text as sa_text

                result = await session.execute(
                    sa_text(
                        f"UPDATE documents SET metadata = {set_clause} WHERE {where_clause}"
                    ),
                    {**params, "kb_id": kb_id},
                )
                return int(result.rowcount or 0)
        except Exception as e:
            logger.warning(
                "[简单长期记忆] metadata 原地更新失败（不影响检索）: %s",
                type(e).__name__,
            )
            return 0

    async def _bump_recall_stats(self, uris: list[str], trace_id: str = "") -> int:
        """递增给定 uri 记忆的 recall_count 并刷新 last_recalled_at（P0.1 召回反馈）。"""
        uris = [u for u in uris if u]
        if not uris:
            return 0
        now = datetime.now(timezone.utc).isoformat()
        set_clause = (
            "json_set(metadata, '$.recall_count', "
            "CAST(COALESCE(json_extract(metadata,'$.recall_count'),0) AS INTEGER) + 1, "
            "'$.last_recalled_at', :now)"
        )
        placeholders = ",".join(f":u{i}" for i in range(len(uris)))
        where_clause = (
            f"json_extract(metadata,'$.uri') IN ({placeholders}) "
            "AND json_extract(metadata,'$.is_memory_record') = 1 "
            "AND json_extract(metadata,'$.kb_id') = :kb_id"
        )
        params: dict[str, Any] = {"now": now}
        params.update({f"u{i}": u for i, u in enumerate(uris)})
        updated = await self._exec_metadata_update(set_clause, where_clause, params)
        logger.debug(
            "[简单长期记忆] 召回反馈更新: trace_id=%s, requested=%s, updated=%s",
            trace_id or "-",
            len(uris),
            updated,
        )
        return updated

    async def expire_stale_memories(self, ttl_days: int) -> int:
        """TTL 过期：把超过 ttl_days 未活跃且未废弃的记忆标记 deprecated=True。

        活跃时间取 last_recalled_at（为空回退 created_at），高频召回的
        fact/preference 类核心记忆豁免；permanent 与 global 维持既有豁免。
        召回 filter 已排除 deprecated，标记后即从召回移除。返回标记条数。
        """
        if ttl_days <= 0 or not self._kb_helper:
            return 0
        cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=ttl_days)).isoformat()
        set_clause = TTL_EXPIRE_SET_CLAUSE
        where_clause = TTL_EXPIRE_WHERE_CLAUSE
        params: dict[str, Any] = {
            "cutoff": cutoff_iso,
            "now_iso": datetime.now(timezone.utc).isoformat(),
        }
        return await self._exec_metadata_update(set_clause, where_clause, params)

    async def _register_kb_document(
        self,
        doc_id: str,
        doc_name: str,
        content_size: int,
        kb_helper: KBHelper | None = None,
    ) -> None:
        """将记忆注册为 KB 文档，使其在知识库界面可见"""
        from astrbot.core.knowledge_base.models import KBDocument

        kb = kb_helper or self._kb_helper
        if kb is None:
            raise KBNotReadyError("知识库未就绪")
        doc = KBDocument(
            doc_id=doc_id,
            kb_id=kb.kb.kb_id,
            doc_name=doc_name,
            file_type="memory",
            file_size=content_size,
            file_path="",
            chunk_count=1,
            media_count=0,
        )
        async with kb.kb_db.get_db() as session:
            async with session.begin():
                session.add(doc)
                await session.commit()

    async def _ensure_kb_document(
        self,
        doc_id: str,
        doc_name: str,
        content_size: int,
        kb_helper: KBHelper | None = None,
    ) -> bool:
        """确保向量文档对应的 KB 文档记录存在。"""
        if not doc_id:
            return False

        kb = kb_helper or self._kb_helper
        if not kb:
            return False

        try:
            existing = await kb.get_document(doc_id)
            if existing:
                return True
            await self._register_kb_document(
                doc_id,
                doc_name,
                content_size,
                kb_helper=kb,
            )
            return True
        except Exception as e:
            logger.warning(
                f"[简单长期记忆] KB 文档记录修复失败: {doc_id}, error_type=%s",
                type(e).__name__,
            )
            return False

    async def _find_memory_doc_by_uri(
        self,
        kb_helper: KBHelper,
        uri: str,
    ) -> dict[str, Any] | None:
        """按 URI 精确查找目标 KB 中已存在的记忆向量文档。"""
        if not uri:
            return None
        docs = await kb_helper.vec_db.document_storage.get_documents(
            metadata_filters={
                "uri": uri,
                "is_memory_record": True,
                "kb_id": kb_helper.kb.kb_id,
            },
            limit=1,
        )
        return docs[0] if docs else None

    def _uri_lock(self, uri: str) -> asyncio.Lock:
        return self._uri_locks.setdefault(uri, asyncio.Lock())

    async def _find_uri_doc(
        self, kb_helper: KBHelper, uri: str
    ) -> dict[str, Any] | None:
        if not uri:
            return None
        docs = await kb_helper.vec_db.document_storage.get_documents(
            metadata_filters={"uri": uri}, limit=1
        )
        return docs[0] if docs else None

    async def link_memory_sources(
        self,
        memory_uri: str,
        source_ids: list[int] | tuple[int, ...] | set[int] | None,
        *,
        memory_version: int | None = None,
        relation: str = "source_turn",
    ) -> bool:
        """幂等追加记忆版本的原文来源；未注入来源存储时保持旧调用兼容。"""
        source_store = getattr(self, "_source_store", None)
        if source_store is None:
            return True
        normalized_ids = list(
            dict.fromkeys(
                int(source_id)
                for source_id in (source_ids or [])
                if not isinstance(source_id, bool)
                and isinstance(source_id, int)
                and source_id > 0
            )
        )
        if not normalized_ids:
            return True
        if not normalized_ids:
            return True
        if memory_version is None:
            docs = await self.vec_db.document_storage.get_documents(
                metadata_filters={"uri": memory_uri, "is_memory_record": True},
                limit=1,
            )
            if not docs:
                raise RuntimeError("memory source target does not exist")
            metadata = _safe_parse_metadata(docs[0].get("metadata", {}))
            memory_version = int(metadata.get("version", 1))
        for source_id in normalized_ids:
            linked = await source_store.link(
                memory_uri,
                source_id,
                memory_version=memory_version,
                relation=relation,
            )
            if linked is False:
                raise RuntimeError("memory source link failed")
        return True

    async def copy_memory_source_links(
        self,
        source_uri: str,
        target_uri: str,
        *,
        source_version: int | None = None,
        target_version: int = 1,
        relation: str | None = None,
    ) -> bool:
        """复制来源关系到新记忆版本，保留原 URI 的历史版本关系。"""
        source_store = getattr(self, "_source_store", None)
        if source_store is None:
            return True
        copied = await source_store.copy_links(
            source_uri,
            target_uri,
            source_version=source_version,
            target_version=target_version,
            relation=relation,
        )
        if copied is False:
            raise RuntimeError("memory source link copy failed")
        return True

    async def delete_memory_source_links(
        self, memory_uri: str | list[str], memory_version: int | None = None
    ) -> int:
        """删除物理删除记忆后不再需要的来源关系。"""
        source_store = getattr(self, "_source_store", None)
        if source_store is None:
            return 0
        return await source_store.delete_links(
            memory_uri, memory_version=memory_version
        )

    async def delete_source_evidence(
        self,
        source_ids: list[int] | tuple[int, ...] | set[int],
        memory_uris: list[str] | tuple[str, ...] | set[str],
    ) -> dict[str, int]:
        """删除来源关联的 KB 记忆并清除 Inbox 原文，不再次触碰来源链接表。"""
        normalized_ids = list(
            dict.fromkeys(
                int(source_id)
                for source_id in source_ids
                if not isinstance(source_id, bool)
                and isinstance(source_id, int)
                and source_id > 0
            )
        )
        normalized_uris = list(
            dict.fromkeys(str(uri).strip() for uri in memory_uris if str(uri).strip())
        )
        memory_records = 0
        if normalized_uris:
            await self.ensure_kb_ready()
            for uri in normalized_uris:
                filters = {"uri": uri, "is_memory_record": True}
                doc_ids, _, count = await self._collect_kb_doc_ids_for_filters(filters)
                if count <= 0:
                    continue
                await self.vec_db.delete_documents(metadata_filters=filters)
                await self._unregister_kb_documents(doc_ids)
                if self._link_manager:
                    await self._link_manager.delete_links_for_uris([uri])
                memory_records += count
            await self._sync_kb_stats()

        inbox_rows = await self._redact_source_inbox_rows(normalized_ids)
        return {"memory_records": memory_records, "inbox_rows": inbox_rows}

    async def _redact_source_inbox_rows(self, source_ids: list[int]) -> int:
        """清除来源对应的 Inbox 原文并删除失效的会话轮转游标。"""
        inbox = getattr(self, "inbox", None)
        if not source_ids or inbox is None or not getattr(inbox, "ready", False):
            return 0
        vec_db = await inbox._ready_vec_db()
        doc_storage = vec_db.document_storage
        placeholders = ", ".join(f":source_{index}" for index in range(len(source_ids)))
        params = {
            f"source_{index}": source_id for index, source_id in enumerate(source_ids)
        }
        async with (
            inbox._write_lock,
            doc_storage.get_session() as session,
            session.begin(),
        ):
            from sqlalchemy import text as sa_text

            result = await session.execute(
                sa_text(
                    "UPDATE maintenance_inbox SET user_text = '', "
                    "assistant_brief = '', realtime_snapshot = NULL, "
                    "realtime_plan = NULL, realtime_batch = NULL, "
                    "status = 'upstream_refused' WHERE source_id IN ("
                    + placeholders
                    + ")"
                ),
                params,
            )
            await session.execute(
                sa_text(
                    "DELETE FROM maintenance_inbox_rotation "
                    "WHERE NOT EXISTS (SELECT 1 FROM maintenance_inbox current_row "
                    "WHERE current_row.umo = maintenance_inbox_rotation.umo "
                    "AND current_row.conversation_id = "
                    "maintenance_inbox_rotation.conversation_id)"
                )
            )
            return max(0, int(getattr(result, "rowcount", 0) or 0))

    @staticmethod
    def _owner_identity(metadata: dict[str, Any]) -> tuple[str, set[str]]:
        """返回主归属和完整归属者集合"""
        primary = str(
            metadata.get("owner_user_id") or metadata.get("user_id") or ""
        ).strip()
        owners = metadata.get("owner_user_ids")
        if not isinstance(owners, list) or not owners:
            owners = [primary]
        return primary, {str(owner).strip() for owner in owners if str(owner).strip()}

    def _matches_uri_doc(
        self,
        doc: dict[str, Any],
        incoming: dict[str, Any],
        content: str,
        kb_id: str,
    ) -> bool:
        """校验同 URI 记录是否可复用"""
        meta = _safe_parse_metadata(doc.get("metadata", {}))
        scope = str(incoming.get("memory_scope") or "")
        stored_kb_id = str(meta.get("kb_id") or "")
        if (
            meta.get("is_memory_record") is not True
            or meta.get("deprecated") is not False
            or (stored_kb_id and stored_kb_id != kb_id)
            or not scope
            or str(meta.get("memory_scope") or "") != scope
            or str(meta.get("domain") or "") != str(incoming.get("domain") or "")
        ):
            return False
        if scope == MemoryScope.PERSONAL:
            stored_owner, stored_owners = self._owner_identity(meta)
            incoming_owner, incoming_owners = self._owner_identity(incoming)
            if (
                not incoming_owner
                or stored_owner != incoming_owner
                or stored_owners != incoming_owners
            ):
                return False
            if not self.config.get("global_memory", True):
                if str(meta.get("umo") or "") != str(incoming.get("umo") or ""):
                    return False
        elif scope == MemoryScope.GROUP:
            session_id = str(incoming.get("owner_session_id") or "")
            if not session_id or str(meta.get("owner_session_id") or "") != session_id:
                return False
        elif scope == MemoryScope.CONVERSATION:
            umo = str(incoming.get("umo") or "")
            if not umo or str(meta.get("umo") or "") != umo:
                return False
        elif scope != MemoryScope.GLOBAL:
            return False
        old_content = str(meta.get("memory_content") or "").strip()
        if not old_content:
            old_content = self._memory_content_from_text(
                str(doc.get("text") or ""), meta
            )
        return old_content == content.strip()

    async def _repair_kb_document_for_vector_doc(
        self,
        kb_helper: KBHelper,
        doc: dict[str, Any],
        fallback_name: str,
    ) -> bool:
        """向量文档已存在时，补齐缺失的 KB 文档记录。"""
        metadata = _safe_parse_metadata(doc.get("metadata", {}))
        doc_id = metadata.get("kb_doc_id")
        if not doc_id:
            return False
        doc_name = metadata.get("uri") or fallback_name or doc_id
        content_size = len(doc.get("text", "") or "")
        return await self._ensure_kb_document(
            doc_id,
            doc_name,
            content_size,
            kb_helper=kb_helper,
        )

    async def _unregister_kb_documents(
        self,
        doc_ids: list[str],
        kb_helper: KBHelper | None = None,
    ) -> None:
        """批量移除 KB 文档记录"""
        if not doc_ids:
            return
        from astrbot.core.knowledge_base.models import KBDocument
        from sqlmodel import col, delete

        kb = kb_helper or self._kb_helper
        if kb is None:
            return
        async with kb.kb_db.get_db() as session:
            async with session.begin():
                stmt = delete(KBDocument).where(col(KBDocument.doc_id).in_(doc_ids))
                await session.execute(stmt)
                await session.commit()

    async def _sync_kb_stats(self, kb_helper: KBHelper | None = None) -> None:
        """同步知识库统计数据"""
        kb = kb_helper or self._kb_helper
        if kb is None:
            return
        await kb.kb_db.update_kb_stats(
            kb_id=kb.kb.kb_id,
            vec_db=kb.vec_db,
        )
        await kb.refresh_kb()

    def _build_memory_metadata(
        self,
        event: _MemoryEvent,
        **extra: Any,
    ) -> dict[str, Any]:
        """构建完整的记忆元数据

        Args:
            event: 消息事件
            **extra: 额外的元数据字段

        Returns:
            完整的元数据字典
        """
        umo = event.unified_msg_origin
        memory_scope = normalize_memory_scope(extra.pop("memory_scope", ""))
        visibility = normalize_visibility(extra.pop("visibility", ""), memory_scope)
        speaker_id = extra.pop("speaker_id", event.get_sender_id())
        owner_sender_id = extra.pop("owner_sender_id", None)
        owner_sender_ids = _normalize_sender_ids(
            extra.pop("owner_sender_ids", None),
            owner_sender_id or event.get_sender_id(),
        )
        parsed, owner_user_id, owner_session_id = self._event_scope_ids(
            event, owner_sender_ids[0]
        )
        owner_user_ids = self._build_owner_user_ids(
            parsed.platform_id, owner_sender_ids
        )

        return {
            "user_id": owner_user_id,
            "platform_id": parsed.platform_id,
            "sender_id": owner_sender_ids[0],
            "umo": umo,
            "session_type": parsed.session_type,
            "session_id": parsed.session_id,
            "memory_scope": memory_scope,
            "owner_user_id": owner_user_id,
            "owner_user_ids": owner_user_ids,
            "owner_session_id": owner_session_id,
            "visibility": visibility,
            "speaker_id": speaker_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "last_recalled_at": datetime.now(timezone.utc).isoformat(),
            "recall_count": 0,
            "compressed": False,
            **extra,
        }

    async def store_memory(
        self,
        event: _MemoryEvent,
        content: str,
        domain: str,
        uri: str | None = None,
        memory_type: str = MemoryType.NORMAL,
        disclosure: str = "",
        importance: int = 3,
        memory_scope: str = MemoryScope.PERSONAL,
        visibility: str = "",
        subject: str = "",
        entities: list[str] | None = None,
        topics: list[str] | None = None,
        owner_sender_id: str | None = None,
        owner_sender_ids: list[str] | None = None,
        extra_metadata: dict[str, Any] | None = None,
        allowed_sender_ids: list[str] | None = None,
        source_ids: list[int] | tuple[int, ...] | set[int] | None = None,
        *,
        deduplicate: bool = False,
    ) -> str:
        """存储记忆到知识库

        Args:
            event: 消息事件
            content: 记忆内容
            domain: 记忆域
            uri: 记忆 URI（可选，自动生成）
            memory_type: 记忆类型
            disclosure: 触发召回条件描述
            importance: 重要性等级 (1-5)
            deduplicate: 在恢复同一提取写入后，对新候选按作用域和归属查重

        Returns:
            存储的记忆 ID
        """
        # 标准化参数
        domain = normalize_domain(domain)
        memory_type = normalize_memory_type(memory_type)
        importance = _clamp_importance(importance)
        memory_scope = normalize_memory_scope(memory_scope)
        visibility = normalize_visibility(visibility, memory_scope)
        entities = entities or []
        topics = topics or []
        owner_sender_ids = _normalize_sender_ids(
            owner_sender_ids, owner_sender_id or event.get_sender_id()
        )
        parsed = UMOInfo.parse(event.unified_msg_origin)
        if not parsed.is_valid:
            raise ValueError("Invalid UMO: expected platform:message_type:session_id")
        extraction_metadata = extra_metadata or {}
        if (
            source_ids is not None
            and getattr(self, "_source_store", None) is not None
            and self.config.get("archive_enabled", True)
            and extraction_metadata.get("extraction_id")
            and extraction_metadata.get("source_conversation_id")
        ):
            valid_source_ids = [
                source_id
                for source_id in source_ids
                if isinstance(source_id, int)
                and not isinstance(source_id, bool)
                and source_id > 0
            ]
            deleted_sources = getattr(self._source_store, "deleted_source_ids", None)
            if valid_source_ids and callable(deleted_sources):
                deleted_sources = cast(
                    Callable[[list[int]], Awaitable[set[int]]], deleted_sources
                )
                if await deleted_sources(valid_source_ids):
                    raise RuntimeError("extraction source is no longer available")
        if memory_scope == MemoryScope.GROUP and not parsed.is_group:
            raise ValueError("group scope requires a group conversation")
        if memory_scope == MemoryScope.PERSONAL:
            owner_sender_ids = validate_owner_ids(
                owner_sender_ids,
                [event.get_sender_id()]
                if allowed_sender_ids is None
                else allowed_sender_ids,
            )
        protected = {
            "user_id",
            "platform_id",
            "sender_id",
            "umo",
            "session_type",
            "session_id",
            "memory_scope",
            "owner_user_id",
            "owner_user_ids",
            "owner_session_id",
            "visibility",
            "speaker_id",
        }
        if protected.intersection(extra_metadata or {}):
            raise ValueError("extra_metadata must not override scope or ownership")
        if memory_scope == MemoryScope.PERSONAL and len(owner_sender_ids) > 1:
            visibility = MemoryVisibility.GROUP

        if uri is None:
            uri = str(MemoryURI.generate(domain))

        skipped_ready = self._rebuilding
        if not skipped_ready:
            await self.ensure_kb_ready()

        extraction_id = (extra_metadata or {}).get("extraction_id")
        owner_user_ids = self._build_owner_user_ids(
            parsed.platform_id, owner_sender_ids
        )
        if extraction_id:
            recovered = await self._resume_extraction_write(
                extraction_id, event.unified_msg_origin, memory_scope, owner_user_ids
            )
            if recovered is not None:
                await self.link_memory_sources(recovered, source_ids)
                return recovered
        if deduplicate:
            duplicate = await self.find_scoped_duplicate(
                content=content,
                memory_scope=memory_scope,
                platform_id=parsed.platform_id,
                session_id=parsed.session_id,
                umo=event.unified_msg_origin,
                owner_user_ids=owner_user_ids
                if memory_scope == MemoryScope.PERSONAL
                else [],
            )
            if duplicate:
                await self.link_memory_sources(duplicate, source_ids)
                return duplicate

        logger.debug(
            "[简单长期记忆] 存储开始: uri=%s, domain=%s, memory_type=%s, "
            "scope=%s, visibility=%s, importance=%s, content=%s",
            uri,
            domain,
            memory_type,
            memory_scope,
            visibility,
            importance,
            _debug_content_summary(content),
        )

        # 队列锁内决定入缓冲还是直写；阶段 6 切回直写后需等阶段 7 校验结束
        while True:
            async with self._pending_writes_lock:
                if self._rebuilding:
                    umo = event.unified_msg_origin
                    parsed, owner_user_id, owner_session_id = self._event_scope_ids(
                        event, owner_sender_ids[0]
                    )
                    item = {
                        "content": content,
                        "domain": domain,
                        "uri": uri,
                        "memory_type": memory_type,
                        "disclosure": disclosure,
                        "importance": importance,
                        "user_id": owner_user_id,
                        "owner_user_ids": owner_user_ids,
                        "platform_id": parsed.platform_id,
                        "sender_id": owner_sender_ids[0],
                        "umo": umo,
                        "session_type": parsed.session_type,
                        "session_id": parsed.session_id,
                        "memory_scope": memory_scope,
                        "owner_user_id": owner_user_id,
                        "owner_session_id": owner_session_id,
                        "visibility": visibility,
                        "speaker_id": event.get_sender_id(),
                        "subject": subject,
                        "entities": entities,
                        "topics": topics,
                    }
                    if extra_metadata:
                        item.update(extra_metadata)
                    self._pending_writes.append(item)
                    # 持久化缓冲区到 KV，防进程重启丢失
                    await self._persist_pending_writes_locked(require_persist=True)
                    logger.debug(f"[简单长期记忆] 重建进行中，已缓冲记忆: {uri}")
                    return uri
                if not self._rebuild_lock.locked():
                    self._active_direct_writes += 1
                    self._direct_writes_idle.clear()
                    break
            await self._rebuild_finished.wait()
            skipped_ready = True

        try:
            # 入口跳过就绪检查或等待过重建时，重新确认当前活跃 KB
            if skipped_ready:
                await self.ensure_kb_ready()

            metadata = self._build_memory_metadata(
                event,
                domain=domain,
                uri=uri,
                version=1,
                deprecated=False,
                memory_type=memory_type,
                disclosure=disclosure,
                importance=importance,
                memory_scope=memory_scope,
                visibility=visibility,
                subject=subject,
                entities=entities,
                topics=topics,
                memory_content=content,
                owner_sender_ids=owner_sender_ids,
            )
            # 调用方附加的 provenance 字段（如 created_by）；系统字段以显式赋值为准
            if extra_metadata:
                metadata.update(extra_metadata)
            kb_helper = self._kb_helper
            if kb_helper is None:
                raise KBNotReadyError("知识库未就绪")

            async with self._uri_lock(uri):
                existing = await self._find_uri_doc(kb_helper, uri)
                if existing and self._matches_uri_doc(
                    existing, metadata, content, kb_helper.kb.kb_id
                ):
                    logger.debug(f"[简单长期记忆] 内容重复，跳过写入: {uri}")
                    existing_meta = _safe_parse_metadata(existing.get("metadata", {}))
                    await self.link_memory_sources(
                        uri,
                        source_ids,
                        memory_version=int(existing_meta.get("version", 1)),
                    )
                    return uri
                if existing:
                    uri = str(MemoryURI.generate(domain))
                    metadata["uri"] = uri
                    logger.debug(f"[简单长期记忆] URI 冲突，已重新生成: {uri}")

                # 生成 KB 文档 ID 并关联到向量条目
                doc_id = str(uuid.uuid4())
                metadata["kb_doc_id"] = doc_id
                metadata["kb_id"] = kb_helper.kb.kb_id
                metadata["chunk_index"] = 0
                metadata["is_memory_record"] = True

                # 格式化内容
                formatted_content = format_memory_content(content, metadata)

                # 存储到向量数据库
                await self.vec_db.insert(
                    content=formatted_content,
                    metadata=metadata,
                    id=doc_id,
                )
                await self.link_memory_sources(
                    uri, source_ids, memory_version=int(metadata["version"])
                )
                logger.debug(
                    "[简单长期记忆] 存储向量完成: uri=%s, doc_id=%s, kb_id=%s, "
                    "formatted_content_len=%s",
                    uri,
                    doc_id,
                    metadata["kb_id"],
                    len(formatted_content),
                )

                # 注册为 KB 文档（界面可见）
                kb_registered = False
                try:
                    await self._register_kb_document(
                        doc_id, uri, len(formatted_content)
                    )
                    await self._sync_kb_stats()
                    kb_registered = True
                    logger.debug(
                        "[简单长期记忆] 存储 KB 注册完成: uri=%s, doc_id=%s",
                        uri,
                        doc_id,
                    )
                except Exception as e:
                    logger.warning(
                        "[简单长期记忆] KB 文档注册失败（不影响记忆功能）: "
                        "error_type=%s",
                        type(e).__name__,
                    )
            logger.debug(
                "[简单长期记忆] 存储完成: uri=%s, doc_id=%s, kb_registered=%s",
                uri,
                doc_id,
                kb_registered,
            )
            return uri
        finally:
            self._active_direct_writes -= 1
            if self._active_direct_writes == 0:
                self._direct_writes_idle.set()

    async def _resume_extraction_write(
        self, extraction_id: str, umo: str, scope: str, owner_ids: list[str]
    ) -> str | None:
        """同一来源的提取记录在缓冲或向量索引持久化后才算写入成功。"""
        async with self._pending_writes_lock:
            metadata = next(
                (
                    item
                    for item in self._pending_writes
                    if item.get("extraction_id") == extraction_id
                ),
                None,
            )
        document = None
        if metadata is None:
            if not self._kb_helper:
                return None
            matches = await self.vec_db.document_storage.get_documents(
                metadata_filters={
                    "extraction_id": extraction_id,
                    "is_memory_record": True,
                },
                limit=1,
            )
            if not matches:
                return None
            document = matches[0]
            metadata = _safe_parse_metadata(document.get("metadata", {}))

        if metadata.get("umo") != umo or metadata.get("memory_scope") != scope:
            raise ValueError("extraction source mismatch")
        if scope == MemoryScope.PERSONAL:
            owners = metadata.get("owner_user_ids") or [metadata.get("owner_user_id")]
            if set(owners) != set(owner_ids):
                raise ValueError("extraction owner mismatch")
        if document is not None:
            await self._ensure_extraction_vector(document)
        else:
            async with self._pending_writes_lock:
                await self._persist_pending_writes_locked(require_persist=True)
        return str(metadata["uri"])

    async def _ensure_extraction_vector(self, document: dict[str, Any]) -> None:
        # AstrBot commits the document before its vector; a retry can see either
        # a missing vector or one that was added in memory but not saved to disk.
        storage = self.vec_db.embedding_storage
        doc_id = int(document["id"])
        prepared = self._prepare_faiss_index(storage.index)
        vector, status, detail = self._reconstruct_faiss_vector(
            storage.index, doc_id, prepared
        )
        if status in {"index_unavailable", "faiss_unavailable"}:
            raise RuntimeError(f"Cannot verify extraction vector: {detail}")
        if vector is None:
            import numpy as np

            embedding = await self.vec_db.embedding_provider.get_embedding(
                document["text"]
            )
            await storage.delete([doc_id])
            await storage.insert(np.asarray(embedding, dtype=np.float32), doc_id)
        else:
            await storage.save_index()

    async def replace_memory(
        self,
        old_metadata: dict[str, Any],
        new_content: str,
        new_disclosure: str | None = None,
        updated_by: str = "user",
        *,
        keep_uri: bool = False,
        metadata_updates: dict[str, Any] | None = None,
        source_ids: list[int] | tuple[int, ...] | set[int] | None = None,
    ) -> str:
        """替换记忆内容，在旧 URI 锁内校验快照后再执行；keep_uri 时保留原 URI 与关联边。"""
        old_uri = str(old_metadata.get("uri") or "")
        if not old_uri or not old_metadata.get("kb_doc_id"):
            raise RuntimeError("replace 失败：旧记忆缺少可定位的 URI 或 kb_doc_id")
        updates = dict(metadata_updates or {})
        unknown = set(updates) - _REPLACE_META_WHITELIST
        if unknown:
            raise ValueError(f"不支持的元数据更新字段: {sorted(unknown)}")
        async with self._direct_write_guard(), self._uri_lock(old_uri):
            return await self._replace_memory_locked(
                old_metadata,
                new_content,
                new_disclosure,
                updated_by,
                keep_uri=keep_uri,
                metadata_updates=updates,
                source_ids=source_ids,
            )

    @asynccontextmanager
    async def _direct_write_guard(self) -> AsyncIterator[None]:
        """登记直写计数并与重建互斥；重建进行中直接拒绝写入。"""
        async with self._pending_writes_lock:
            if self.is_rebuilding:
                raise MemoryRebuildingError("记忆重建进行中，请稍后重试")
            self._active_direct_writes += 1
            self._direct_writes_idle.clear()
        try:
            yield
        finally:
            self._active_direct_writes -= 1
            if self._active_direct_writes == 0:
                self._direct_writes_idle.set()

    async def _replace_memory_locked(
        self,
        old_metadata: dict[str, Any],
        new_content: str,
        new_disclosure: str | None = None,
        updated_by: str = "user",
        *,
        keep_uri: bool = False,
        metadata_updates: dict[str, Any] | None = None,
        source_ids: list[int] | tuple[int, ...] | set[int] | None = None,
    ) -> str:
        """替换记忆内容，完整保留原始租户/作用域/归属元数据。

        与 store_memory 不同，此方法不从 event 重建 owner/session/UMO，
        而是直接复制旧 metadata，仅更新白名单字段与 content/disclosure/version。
        先写入新记录，成功后再删除旧记录。
        """
        old_domain = (metadata_updates or {}).get("domain") or old_metadata.get(
            "domain", "facts"
        )
        old_uri = old_metadata.get("uri", "")
        await self.ensure_kb_ready()
        active_docs = await self.vec_db.document_storage.get_documents(
            metadata_filters={
                "uri": old_uri,
                "is_memory_record": True,
                "deprecated": False,
            },
            limit=2,
        )
        if len(active_docs) != 1:
            raise RuntimeError(
                "replace 失败：旧记忆不存在、不唯一或已失效，请重新读取后再更新"
            )
        current_meta = _safe_parse_metadata(active_docs[0].get("metadata", {}))
        if str(current_meta.get("kb_doc_id") or "") != str(
            old_metadata.get("kb_doc_id") or ""
        ):
            raise RuntimeError("replace 失败：旧记忆文档标识不匹配，请重新读取后再更新")
        if current_meta.get("version", 1) != old_metadata.get("version", 1):
            raise RuntimeError("replace 失败：旧记忆已变更，请重新读取后再更新")
        new_uri = old_uri if keep_uri else str(MemoryURI.generate(old_domain))
        new_doc_id = str(uuid.uuid4())
        existing_replacement = []
        if updated_by == "maintenance_curator" and old_metadata.get("extraction_id"):
            existing_replacement = await self.vec_db.document_storage.get_documents(
                metadata_filters={
                    "extraction_id": old_metadata["extraction_id"],
                    "is_memory_record": True,
                },
                limit=1,
            )
            if existing_replacement:
                await self._ensure_extraction_vector(existing_replacement[0])
                meta = _safe_parse_metadata(existing_replacement[0].get("metadata", {}))
                new_uri, new_doc_id = meta["uri"], meta["kb_doc_id"]

        logger.debug(
            "[简单长期记忆] 替换开始: old_uri=%s, old_doc_id=%s, new_uri=%s, "
            "new_doc_id=%s, content=%s, disclosure_changed=%s",
            old_uri,
            old_metadata.get("kb_doc_id", ""),
            new_uri,
            new_doc_id,
            _debug_content_summary(new_content),
            new_disclosure is not None,
        )
        # 构建新 metadata：复制全部旧字段，只更新内容相关字段
        new_metadata = {**old_metadata, **(metadata_updates or {})}
        if new_content != old_metadata.get("memory_content"):
            new_metadata.pop("source_conversation_id", None)
        new_metadata["uri"] = new_uri
        new_metadata["kb_doc_id"] = new_doc_id
        new_metadata["memory_content"] = new_content
        new_metadata["version"] = old_metadata.get("version", 1) + 1
        new_metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
        new_metadata["updated_by"] = updated_by
        new_metadata["deprecated"] = False
        if new_disclosure is not None:
            new_metadata["disclosure"] = new_disclosure
        # kb_id 保持当前连接的 KB
        if self._kb_helper:
            new_metadata["kb_id"] = self._kb_helper.kb.kb_id

        formatted_content = format_memory_content(new_content, new_metadata)

        # 先写入新记录
        if not existing_replacement:
            if keep_uri:
                await self.vec_db.insert_batch(
                    [formatted_content], [new_metadata], [new_doc_id]
                )
            else:
                await self.vec_db.insert(
                    content=formatted_content,
                    metadata=new_metadata,
                    id=new_doc_id,
                )
        await self.copy_memory_source_links(
            old_uri,
            new_uri,
            source_version=int(old_metadata.get("version", 1)),
            target_version=int(new_metadata["version"]),
        )
        await self.link_memory_sources(
            new_uri, source_ids, memory_version=int(new_metadata["version"])
        )
        logger.debug(
            "[简单长期记忆] 替换新向量写入完成: new_uri=%s, new_doc_id=%s",
            new_uri,
            new_doc_id,
        )

        # 注册 KB 文档
        try:
            if await self._ensure_kb_document(
                new_doc_id, new_uri, len(formatted_content)
            ):
                await self._sync_kb_stats()
                logger.debug(
                    "[简单长期记忆] 替换新 KB 注册完成: new_uri=%s, new_doc_id=%s",
                    new_uri,
                    new_doc_id,
                )
        except Exception as e:
            logger.warning(
                "[简单长期记忆] replace KB 文档注册失败: error_type=%s",
                type(e).__name__,
            )

        # 删除旧记录（向量 + KB 文档）
        # 删除旧向量失败时中止，避免数据不一致
        old_doc_id = old_metadata.get("kb_doc_id", "")
        if old_doc_id:
            vector_deleted = False
            try:
                await self.vec_db.delete_documents(
                    metadata_filters={"kb_doc_id": old_doc_id}
                )
                vector_deleted = True
                logger.debug(
                    "[简单长期记忆] 替换旧向量删除完成: old_uri=%s, old_doc_id=%s",
                    old_uri,
                    old_doc_id,
                )
            except Exception as e:
                logger.error(f"[简单长期记忆] replace 删除旧向量失败，中止操作: {e}")
                # 尝试回滚：删除刚写入的新记录（向量 + KB 文档）
                try:
                    await self.vec_db.delete_documents(
                        metadata_filters={"kb_doc_id": new_doc_id}
                    )
                    logger.info(
                        f"[简单长期记忆] replace 回滚成功，已删除新向量记录: {new_doc_id}"
                    )
                except Exception as rollback_err:
                    logger.error(f"[简单长期记忆] replace 回滚向量失败: {rollback_err}")

                # 同时注销 KB 文档，避免 dangling entry
                try:
                    await self._unregister_kb_documents([new_doc_id])
                    await self._sync_kb_stats()
                    logger.info(
                        f"[简单长期记忆] replace 回滚成功，已注销 KB 文档: {new_doc_id}"
                    )
                except Exception as kb_err:
                    logger.error(f"[简单长期记忆] replace 回滚 KB 文档失败: {kb_err}")

                raise RuntimeError(f"replace 失败：无法删除旧向量 {old_doc_id}: {e}")
            # 只有向量删除成功后才继续清理 KB 文档
            if vector_deleted:
                try:
                    await self._unregister_kb_documents([old_doc_id])
                    await self._sync_kb_stats()
                    logger.debug(
                        "[简单长期记忆] 替换旧 KB 注销完成: old_uri=%s, old_doc_id=%s",
                        old_uri,
                        old_doc_id,
                    )
                except Exception as e:
                    logger.warning(f"[简单长期记忆] replace 删除旧 KB 文档失败: {e}")
        # 迁移关联边
        if not keep_uri and self._link_manager and old_uri:
            try:
                out_links = await self._link_manager.get_links_for_uri(
                    old_uri, injectable_only=False, limit=0
                )
                in_links = await self._link_manager.get_links_to_uri(
                    old_uri, injectable_only=False, limit=0
                )
                for link in out_links:
                    await self._link_manager.add_link(
                        new_uri,
                        link["target_uri"],
                        link["relation_type"],
                        reason=link.get("reason", ""),
                        confidence=link.get("confidence", 1.0),
                        created_by="replace",
                    )
                for link in in_links:
                    await self._link_manager.add_link(
                        link["source_uri"],
                        new_uri,
                        link["relation_type"],
                        reason=link.get("reason", ""),
                        confidence=link.get("confidence", 1.0),
                        created_by="replace",
                    )
                await self._link_manager.delete_links_for_uris([old_uri])
                logger.debug(
                    "[简单长期记忆] 替换关联迁移完成: old_uri=%s, new_uri=%s, "
                    "outbound=%s, inbound=%s",
                    old_uri,
                    new_uri,
                    len(out_links),
                    len(in_links),
                )
            except Exception as e:
                logger.warning(f"[简单长期记忆] replace 关联迁移失败: {e}")

        logger.debug(
            "[简单长期记忆] 替换完成: old_uri=%s, old_doc_id=%s, new_uri=%s, "
            "new_doc_id=%s",
            old_uri,
            old_metadata.get("kb_doc_id", ""),
            new_uri,
            new_doc_id,
        )
        return new_uri

    def _can_user_mutate_owned(
        self, event: AstrMessageEvent, metadata: dict[str, Any]
    ) -> bool:
        """普通工具限本人主归属的 personal/group/conversation；global 与未知作用域拒绝。"""
        scope = metadata.get("memory_scope")
        if scope not in {
            MemoryScope.PERSONAL,
            MemoryScope.GROUP,
            MemoryScope.CONVERSATION,
        }:
            return False
        primary_owner = str(
            metadata.get("owner_user_id") or metadata.get("user_id") or ""
        )
        if not primary_owner or primary_owner != self._current_owner_user_id(event):
            return False
        parsed = UMOInfo.parse(event.unified_msg_origin)
        if scope == MemoryScope.GROUP:
            origin = UMOInfo.parse(str(metadata.get("umo") or ""))
            if (
                not parsed.is_group
                or not origin.is_group
                or origin.platform_id != parsed.platform_id
                or metadata.get("created_by") == "admin"
                or metadata.get("owner_session_id")
                != build_session_id(parsed.platform_id, parsed.session_id)
            ):
                return False
        elif scope == MemoryScope.CONVERSATION:
            if (
                metadata.get("created_by") == "admin"
                or metadata.get("umo") != event.unified_msg_origin
            ):
                return False
        elif not self.config.get("global_memory", True):
            return metadata.get("umo") == event.unified_msg_origin
        return True

    def _can_user_mutate_personal(
        self, event: AstrMessageEvent, metadata: dict[str, Any]
    ) -> bool:
        """普通编辑/恢复仅限本人主归属 personal，关闭跨会话共享时限定原 UMO。"""
        return metadata.get("memory_scope") == MemoryScope.PERSONAL and (
            self._can_user_mutate_owned(event, metadata)
        )

    def can_edit_managed_memory(
        self, event: AstrMessageEvent, metadata: dict[str, Any]
    ) -> bool:
        """判断当前用户是否可编辑或恢复该记忆：管理员或本人 personal 主归属。"""
        return event.is_admin() or self._can_user_mutate_personal(event, metadata)

    def _resolve_admin_write_event(
        self,
        event: AstrMessageEvent,
        memory_scope: str,
        owner_id: str = "",
        *,
        old_meta: dict[str, Any] | None = None,
    ) -> tuple[_MemoryEvent, str | None]:
        """解析管理员写入目标事件，不修改原事件；未指定归属时保持原会话与 UMO。"""
        from ..maintenance.runner import _MaintenanceEvent

        umo = event.unified_msg_origin
        parsed = UMOInfo.parse(umo)
        raw_kind = umo.split(":", 2)[1] if ":" in umo else "FriendMessage"
        owner_id = owner_id.strip()
        if (
            old_meta is not None
            and not owner_id
            and old_meta.get("memory_scope") != MemoryScope.GLOBAL
            and memory_scope != MemoryScope.GLOBAL
        ):
            old_umo = str(old_meta.get("umo") or "")
            old_parsed = UMOInfo.parse(old_umo)
            if not old_parsed.is_valid:
                return event, "原记忆会话归属缺失或无效，请显式指定目标归属"
            platform_id = old_parsed.platform_id
            old_platform_id = str(old_meta.get("platform_id") or "")
            if old_platform_id and old_platform_id != platform_id:
                return event, "原记忆平台归属不一致，请显式指定目标归属"
            if memory_scope == MemoryScope.GROUP and not old_parsed.is_group:
                if not parsed.is_group:
                    return event, "group 作用域需要当前处于群聊或指定群 ID"
                return event, None
            owner_user_id = str(
                old_meta.get("owner_user_id") or old_meta.get("user_id") or ""
            )
            sender_id = str(old_meta.get("sender_id") or "")
            prefix = f"{platform_id}_"
            if owner_user_id:
                if not owner_user_id.startswith(prefix):
                    return event, "原记忆用户归属不一致，请显式指定目标归属"
                target_sender = owner_user_id[len(prefix) :]
                if sender_id and sender_id != target_sender:
                    return event, "原记忆用户归属不一致，请显式指定目标归属"
            else:
                target_sender = sender_id
            if not target_sender:
                return event, "原记忆用户归属缺失或无效，请显式指定目标归属"
            old_session_id = str(old_meta.get("owner_session_id") or "")
            if old_session_id and old_session_id != build_session_id(
                platform_id, old_parsed.session_id
            ):
                return event, "原记忆会话归属不一致，请显式指定目标归属"
            return _MaintenanceEvent(old_umo, target_sender), None
        if memory_scope == MemoryScope.GLOBAL:
            if owner_id:
                return event, "global 作用域不能指定归属"
            return event, None
        if not owner_id:
            if memory_scope == MemoryScope.GROUP and not parsed.is_group:
                return event, "group 作用域需要当前处于群聊或指定群 ID"
            return event, None
        if memory_scope == MemoryScope.PERSONAL:
            try:
                target_sender = _current_platform_raw_id(
                    parsed.platform_id, owner_id, "个人归属 ID"
                )
            except ValueError as exc:
                return event, str(exc)
            target_umo = (
                umo
                if parsed.is_group
                else f"{parsed.platform_id}:{raw_kind}:{target_sender}"
            )
            return _MaintenanceEvent(target_umo, target_sender), None
        if memory_scope == MemoryScope.GROUP:
            try:
                session_id = _current_platform_raw_id(
                    parsed.platform_id, owner_id, "群归属 ID"
                )
            except ValueError as exc:
                return event, str(exc)
            kind = raw_kind if parsed.is_group else "GroupMessage"
            return (
                _MaintenanceEvent(
                    f"{parsed.platform_id}:{kind}:{session_id}", event.get_sender_id()
                ),
                None,
            )
        if memory_scope == MemoryScope.CONVERSATION:
            if not UMOInfo.parse(owner_id).is_valid:
                return event, "无效的会话 UMO"
            return _MaintenanceEvent(owner_id, event.get_sender_id()), None
        return event, f"无效作用域: {memory_scope}"

    def _scope_metadata_updates(
        self,
        target_event: _MemoryEvent,
        memory_scope: str,
        old_meta: dict[str, Any],
        *,
        preserve_owners: bool = False,
    ) -> tuple[dict[str, Any], str | None]:
        """用 _build_memory_metadata 生成切换作用域后的标准归属与会话字段。"""
        parsed = UMOInfo.parse(target_event.unified_msg_origin)
        if not parsed.is_valid:
            return {}, "无效的目标会话"
        if memory_scope == MemoryScope.GROUP and not parsed.is_group:
            return {}, "转为 group 作用域需要当前处于群聊或指定群目标"
        is_global = memory_scope == MemoryScope.GLOBAL
        raw_owner_ids = old_meta.get("owner_user_ids")
        keep_owners = (
            preserve_owners
            and not is_global
            and old_meta.get("memory_scope") != MemoryScope.GLOBAL
            and target_event.unified_msg_origin == old_meta.get("umo")
            and build_user_id(parsed.platform_id, target_event.get_sender_id())
            == str(old_meta.get("owner_user_id") or old_meta.get("user_id") or "")
            and isinstance(raw_owner_ids, list)
            and bool(raw_owner_ids)
        )
        old_owner_ids = (
            list(dict.fromkeys(str(uid) for uid in raw_owner_ids))
            if keep_owners and isinstance(raw_owner_ids, list)
            else []
        )
        speaker_id = (
            str(old_meta["speaker_id"])
            if keep_owners and old_meta.get("speaker_id")
            else None
        )
        built = self._build_memory_metadata(
            target_event,
            memory_scope=memory_scope,
            visibility=(
                MemoryVisibility.GROUP
                if is_global
                or memory_scope == MemoryScope.GROUP
                or (memory_scope == MemoryScope.PERSONAL and len(old_owner_ids) > 1)
                else ""
            ),
            subject="global" if is_global else "",
            **({"speaker_id": speaker_id} if speaker_id else {}),
        )
        updates = {key: built[key] for key in sorted(_SCOPE_METADATA_FIELDS)}
        if keep_owners:
            updates["owner_user_ids"] = old_owner_ids
        if is_global:
            updates.update(
                {
                    "memory_type": MemoryType.PERMANENT,
                    "importance": 5,
                }
            )
        elif old_meta.get("memory_scope") == MemoryScope.GLOBAL:
            updates["memory_type"] = MemoryType.NORMAL
        return updates, None

    async def add_managed_memory(
        self,
        event: AstrMessageEvent,
        *,
        content: str,
        memory_scope: str = MemoryScope.PERSONAL,
        domain: str = "facts",
        importance: int | None = None,
        disclosure: str = "",
        owner_id: str = "",
    ) -> tuple[str | None, str | None]:
        """新增记忆：普通用户仅本人 personal；管理员可按作用域与归属代写。"""
        if self.is_rebuilding:
            return None, "记忆重建进行中，请稍后重试"
        is_admin = event.is_admin()
        if memory_scope not in _MANAGED_SCOPES:
            return None, f"无效作用域: {memory_scope}"
        if not is_admin and (memory_scope != MemoryScope.PERSONAL or owner_id):
            return None, "普通用户只能新增本人 personal 记忆"
        if domain not in VALID_TOOL_DOMAINS:
            return None, f"无效域: {domain}"
        if importance is not None and not 1 <= importance <= 5:
            return None, f"重要度必须在 1 到 5 之间，收到 {importance}"
        target_event: _MemoryEvent = event
        if is_admin:
            target_event, err = self._resolve_admin_write_event(
                event, memory_scope, owner_id
            )
            if err:
                return None, err
        if (
            memory_scope == MemoryScope.GROUP
            and not UMOInfo.parse(target_event.unified_msg_origin).is_group
        ):
            return None, "group 作用域需要当前处于群聊或指定群 ID"
        is_global = memory_scope == MemoryScope.GLOBAL
        is_personal_admin = is_admin and memory_scope == MemoryScope.PERSONAL
        uri = str(MemoryURI.generate(domain))
        try:
            await self.store_memory(
                target_event,
                content,
                domain,
                uri=uri,
                memory_type=MemoryType.PERMANENT if is_global else MemoryType.NORMAL,
                disclosure=disclosure,
                importance=(5 if is_global else 3)
                if importance is None
                else importance,
                memory_scope=memory_scope,
                visibility=(
                    MemoryVisibility.GROUP
                    if is_global or memory_scope == MemoryScope.GROUP
                    else ""
                ),
                subject="global" if is_global else "",
                owner_sender_id=(
                    target_event.get_sender_id() if is_personal_admin else None
                ),
                allowed_sender_ids=(
                    [target_event.get_sender_id()] if is_personal_admin else None
                ),
                extra_metadata={"created_by": "admin"} if is_admin else None,
            )
        except Exception as exc:
            logger.warning(
                "[简单长期记忆] 管理新增失败: error_type=%s", type(exc).__name__
            )
            return None, f"新增记忆失败: {type(exc).__name__}"
        return uri, None

    async def edit_managed_memory(
        self,
        event: AstrMessageEvent,
        uri: str,
        *,
        content: str | None = None,
        disclosure: str | None = None,
        importance: int | None = None,
        memory_scope: str | None = None,
        domain: str | None = None,
        owner_id: str = "",
        gate: Callable[[str, str], Awaitable[str | None]] | None = None,
        expected_version: int | None = None,
    ) -> tuple[str | None, str | None]:
        """原地编辑记忆：普通用户仅本人 personal 且须先过 gate，管理员保持 URI 与关联。"""
        if self.is_rebuilding:
            return None, "记忆重建进行中，请稍后重试"
        if not _is_valid_expected_version(expected_version):
            return None, "无效的记忆版本"
        is_admin = event.is_admin()
        if not is_admin and (
            memory_scope is not None or domain is not None or owner_id
        ):
            return None, "普通用户编辑不能指定作用域、归属或域"
        if not is_admin and gate is None:
            return None, "普通用户编辑必须经过准入审核"
        if memory_scope is not None and memory_scope not in _MANAGED_SCOPES:
            return None, f"无效作用域: {memory_scope}"
        if domain is not None and domain not in VALID_TOOL_DOMAINS:
            return None, f"无效域: {domain}"
        if importance is not None and not 1 <= importance <= 5:
            return None, f"重要度必须在 1 到 5 之间，收到 {importance}"

        records = await self.get_memories_by_uris([uri], include_deprecated=True)
        old_memory = records.get(uri)
        if not is_admin:
            if (
                old_memory is None
                or old_memory["metadata"].get("deprecated")
                or not self._can_user_mutate_personal(event, old_memory["metadata"])
            ):
                return None, "未找到或无权限编辑记忆"
        elif old_memory is None:
            return None, f"未找到记忆: {uri}"
        old_meta = old_memory["metadata"]
        if old_meta.get("deprecated"):
            return None, "记忆已废弃，请先恢复"
        if (
            expected_version is not None
            and int(old_meta.get("version", 1)) != expected_version
        ):
            return None, "记忆已被修改，请刷新后重试"
        if not old_meta.get("kb_doc_id"):
            return None, "记忆缺少文档标识，无法编辑"

        updates: dict[str, Any] = {}
        if memory_scope is not None and (
            memory_scope != old_meta.get("memory_scope") or owner_id
        ):
            target_event, err = self._resolve_admin_write_event(
                event, memory_scope, owner_id, old_meta=old_meta
            )
            if err:
                return None, err
            scope_updates, err = self._scope_metadata_updates(
                target_event,
                memory_scope,
                old_meta,
                preserve_owners=not owner_id.strip(),
            )
            if err:
                return None, err
            updates.update(scope_updates)
        if domain is not None and domain != old_meta.get("domain"):
            updates["domain"] = domain
        if importance is not None and (
            memory_scope == MemoryScope.GLOBAL
            or importance != old_meta.get("importance", 3)
        ):
            updates["importance"] = importance
        if content is None and disclosure is None and not updates:
            return None, "没有需要修改的内容"

        new_content = content if content is not None else str(old_memory["content"])
        final_disclosure = (
            disclosure
            if disclosure is not None
            else str(old_meta.get("disclosure") or "")
        )
        if not is_admin and gate is not None:
            if gate_err := await gate(new_content, final_disclosure):
                return None, gate_err
        updated_by = "admin" if is_admin else "user"
        try:
            if content is not None or disclosure is not None or "domain" in updates:
                new_uri = await self.replace_memory(
                    old_meta,
                    new_content,
                    new_disclosure=disclosure,
                    updated_by=updated_by,
                    keep_uri=True,
                    metadata_updates=updates,
                )
                return new_uri, None
            ok = await self._update_memory_metadata_atomic(
                uri=uri,
                kb_doc_id=str(old_meta["kb_doc_id"]),
                expected_version=int(old_meta.get("version", 1)),
                updates=updates,
                updated_by=updated_by,
            )
        except Exception as exc:
            logger.warning(
                "[简单长期记忆] 编辑记忆失败: error_type=%s", type(exc).__name__
            )
            return None, "编辑记忆失败，请重试"
        if not ok:
            return None, "记忆状态或版本已变化，请重试"
        return uri, None

    async def restore_memory(
        self,
        event: AstrMessageEvent,
        uri: str,
        *,
        expected_version: int | None = None,
    ) -> tuple[bool, str | None]:
        """恢复尚未物理清理的废弃记忆：普通用户限本人 personal，不重嵌入。"""
        if self.is_rebuilding:
            return False, "记忆重建进行中，请稍后重试"
        if not _is_valid_expected_version(expected_version):
            return False, "无效的记忆版本"
        uri = str(uri or "").strip()
        if not uri:
            return False, "请提供记忆 URI"
        is_admin = event.is_admin()
        async with self._purge_restore_lock:
            records = await self.get_memories_by_uris([uri], include_deprecated=True)
            memory = records.get(uri)
            if not is_admin:
                if (
                    memory is None
                    or not memory["metadata"].get("deprecated")
                    or not self._can_user_mutate_personal(event, memory["metadata"])
                ):
                    return False, "未找到或无权限恢复记忆"
            elif memory is None:
                return False, f"未找到可恢复的废弃记忆: {uri}"
            meta = memory["metadata"]
            if not meta.get("deprecated"):
                return False, f"记忆未处于废弃状态: {uri}"
            if (
                expected_version is not None
                and int(meta.get("version", 1)) != expected_version
            ):
                return False, "记忆状态或版本已变化，请刷新后重试"
            if not meta.get("kb_doc_id"):
                return False, "记忆缺少文档标识，无法恢复"
            try:
                ok = await self._update_memory_metadata_atomic(
                    uri=uri,
                    kb_doc_id=str(meta["kb_doc_id"]),
                    expected_version=int(meta.get("version", 1)),
                    restore=True,
                    updated_by="admin" if is_admin else "user",
                )
            except Exception as exc:
                logger.warning(
                    "[简单长期记忆] 恢复记忆失败: error_type=%s", type(exc).__name__
                )
                return False, "恢复记忆失败，请重试"
            if not ok:
                return False, "记忆不存在、不唯一或状态已变化，请重试"
        return True, None

    async def set_managed_deprecated(
        self,
        event: AstrMessageEvent,
        uri: str,
        deprecated: bool,
        *,
        expected_version: int | None = None,
        reason: str = "",
    ) -> tuple[bool, str | None]:
        """废弃或恢复单条记忆：普通用户限本人 personal，锁内复核权限与版本。"""
        if not isinstance(deprecated, bool):
            return False, "deprecated 必须是布尔值"
        if not deprecated:
            return await self.restore_memory(
                event, uri, expected_version=expected_version
            )
        if self.is_rebuilding:
            return False, "记忆重建进行中，请稍后重试"
        if not _is_valid_expected_version(expected_version):
            return False, "无效的记忆版本"
        uri = str(uri or "").strip()
        if not uri:
            return False, "请提供记忆 URI"
        is_admin = event.is_admin()
        try:
            async with (
                self._purge_restore_lock,
                self._direct_write_guard(),
                self._uri_lock(uri),
            ):
                vec_db = await self.ensure_kb_ready()
                docs = await vec_db.document_storage.get_documents(
                    metadata_filters={"uri": uri, "is_memory_record": True},
                    limit=2,
                )
                if len(docs) != 1:
                    return False, "未找到记忆或记忆不唯一"
                meta = _safe_parse_metadata(docs[0].get("metadata", {}))
                if not is_admin and not self._can_user_mutate_personal(event, meta):
                    return False, "未找到或无权限废弃记忆"
                if meta.get("deprecated"):
                    return False, "记忆已处于废弃状态"
                if (
                    expected_version is not None
                    and int(meta.get("version", 1)) != expected_version
                ):
                    return False, "记忆状态或版本已变化，请刷新后重试"
                if not meta.get("kb_doc_id"):
                    return False, "记忆缺少文档标识，无法废弃"
                if not await self.deprecate_memory(uri, reason=reason or "手动废弃"):
                    return False, "废弃记忆失败，请重试"
        except MemoryRebuildingError:
            return False, "记忆重建进行中，请稍后重试"
        except Exception as exc:
            logger.warning(
                "[简单长期记忆] 废弃托管记忆失败: error_type=%s", type(exc).__name__
            )
            return False, "废弃记忆失败，请重试"
        return True, None

    async def delete_managed_memory(
        self,
        event: AstrMessageEvent,
        uri: str,
        *,
        expected_version: int | None = None,
    ) -> tuple[int, str | None]:
        """物理删除单条记忆：普通用户限本人 personal，锁内复核权限、版本与文档标识。"""
        if self.is_rebuilding:
            return 0, "记忆重建进行中，请稍后重试"
        if not _is_valid_expected_version(expected_version):
            return 0, "无效的记忆版本"
        uri = str(uri or "").strip()
        if not uri:
            return 0, "请提供记忆 URI"
        is_admin = event.is_admin()
        try:
            async with (
                self._purge_restore_lock,
                self._direct_write_guard(),
                self._uri_lock(uri),
            ):
                vec_db = await self.ensure_kb_ready()
                docs = await vec_db.document_storage.get_documents(
                    metadata_filters={"uri": uri, "is_memory_record": True},
                    limit=2,
                )
                if len(docs) != 1:
                    return 0, "未找到记忆或记忆不唯一，请刷新后重试"
                meta = _safe_parse_metadata(docs[0].get("metadata", {}))
                if not is_admin and not self._can_user_mutate_personal(event, meta):
                    return 0, "未找到或无权限删除记忆"
                if (
                    expected_version is not None
                    and int(meta.get("version", 1)) != expected_version
                ):
                    return 0, "记忆已被修改，请刷新后重试"
                doc_id = str(meta.get("kb_doc_id") or "")
                if not doc_id:
                    return 0, "记忆缺少文档标识，无法删除"
                deleted = await self._delete_by_filters(
                    {
                        "uri": uri,
                        "kb_doc_id": doc_id,
                        "is_memory_record": True,
                    },
                    uri,
                )
        except MemoryRebuildingError:
            return 0, "记忆重建进行中，请稍后重试"
        except Exception as exc:
            logger.warning(
                "[简单长期记忆] 删除托管记忆失败: error_type=%s", type(exc).__name__
            )
            return 0, "删除记忆失败，请重试"
        if deleted != 1:
            return 0, "记忆不存在或已被删除"
        return deleted, None

    async def _update_memory_metadata_atomic(
        self,
        *,
        uri: str,
        kb_doc_id: str,
        expected_version: int,
        updates: dict[str, Any] | None = None,
        restore: bool = False,
        updated_by: str = "user",
    ) -> bool:
        """原子更新白名单元数据或清除废弃标记并递增版本，不重新生成向量。"""
        updates = dict(updates or {})
        unknown = set(updates) - _REPLACE_META_WHITELIST
        if unknown:
            raise ValueError(f"不支持的元数据更新字段: {sorted(unknown)}")
        if not kb_doc_id:
            raise ValueError("缺少 kb_doc_id，无法定位记忆")
        patch = {
            **updates,
            "version": expected_version + 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "updated_by": updated_by,
        }
        if restore:
            patch.update(deprecated=False, deprecated_at=None, deprecated_reason=None)
        where_clause = (
            "json_extract(metadata,'$.is_memory_record') = 1 "
            "AND json_extract(metadata,'$.uri') = :uri "
            "AND json_extract(metadata,'$.kb_doc_id') = :doc_id "
            "AND CAST(COALESCE(json_extract(metadata,'$.version'), 1) AS INTEGER) = :version "
            "AND (SELECT COUNT(*) FROM documents d2 "
            "WHERE json_extract(d2.metadata,'$.uri') = :uri "
            "AND json_extract(d2.metadata,'$.is_memory_record') = 1) = 1"
        )
        if restore:
            where_clause += " AND json_extract(metadata,'$.deprecated') = 1"
        else:
            where_clause += (
                " AND COALESCE(json_extract(metadata,'$.deprecated'), 0) = 0"
            )
        from sqlalchemy import text as sa_text

        async with self._direct_write_guard(), self._uri_lock(uri):
            await self.copy_memory_source_links(
                uri,
                uri,
                source_version=expected_version,
                target_version=expected_version + 1,
            )
            async with (
                self.vec_db.document_storage.get_session() as session,
                session.begin(),
            ):
                result = await session.execute(
                    sa_text(
                        "UPDATE documents SET metadata = "
                        f"json_patch(metadata, :patch_json) WHERE {where_clause}"
                    ),
                    {
                        "uri": uri,
                        "doc_id": kb_doc_id,
                        "version": expected_version,
                        "patch_json": json.dumps(patch, ensure_ascii=False),
                    },
                )
                return result.rowcount == 1

    async def forget_owned_memory(self, event: AstrMessageEvent, uri: str) -> int:
        """普通工具删除本人合法记录：URI 锁内要求记录唯一并按精确 kb_doc_id 删除。"""
        uri = str(uri or "").strip()
        if not uri:
            return 0
        async with self._direct_write_guard(), self._uri_lock(uri):
            vec_db = await self.ensure_kb_ready()
            docs = await vec_db.document_storage.get_documents(
                metadata_filters={
                    "uri": uri,
                    "is_memory_record": True,
                    "deprecated": False,
                },
                limit=2,
            )
            if len(docs) != 1:
                return 0
            metadata = _safe_parse_metadata(docs[0].get("metadata", {}))
            if not metadata.get("kb_doc_id") or not self._can_user_mutate_owned(
                event, metadata
            ):
                return 0
            return await self._delete_by_filters(
                {
                    "uri": uri,
                    "kb_doc_id": str(metadata["kb_doc_id"]),
                    "is_memory_record": True,
                    "deprecated": False,
                },
                uri,
            )

    async def forget_memory(
        self, event: AstrMessageEvent, uri: str, *, all_users: bool = False
    ) -> int:
        """删除当前用户指定 URI 的记忆，管理员可按 URI 删除全部记录。

        Args:
            event: 消息事件
            uri: 记忆 URI

        Returns:
            删除数。无权限和不存在都返回 0，避免泄漏跨用户 URI 存在性。
        """
        if all_users:
            return await self.forget_memory_by_uri(uri)

        filters = self._build_user_filter(event)
        filters["uri"] = uri
        deleted = await self._delete_by_filters(filters, uri)
        if deleted > 0:
            return deleted

        shared_docs = await self.vec_db.document_storage.get_documents(
            metadata_filters={
                "uri": uri,
                "memory_scope": MemoryScope.PERSONAL,
                "visibility": MemoryVisibility.GROUP,
                "is_memory_record": True,
                "deprecated": False,
            },
            limit=20,
        )
        current_user = self._current_owner_user_id(event)
        for doc in shared_docs:
            metadata = _safe_parse_metadata(doc.get("metadata", {}))
            if metadata.get("owner_user_id") != current_user:
                continue
            return await self._delete_by_filters(
                {"uri": uri, "kb_doc_id": metadata.get("kb_doc_id", "")},
                uri,
            )
        return 0

    async def forget_memory_by_uri(self, uri: str) -> int:
        """管理员按 URI 删除所有匹配的记忆（不限用户）

        Args:
            uri: 记忆 URI

        Returns:
            实际删除的记录数
        """
        return await self._delete_by_filters({"uri": uri}, uri)

    async def preview_admin_memory_removal(
        self, uri: str, memory_scope: str, owner_id: str
    ) -> dict[str, Any]:
        """返回管理员精确删除目标的预览及当前记录指纹。"""
        await self.ensure_kb_ready()
        filters: dict[str, Any] = {
            "uri": uri,
            "memory_scope": memory_scope,
            "is_memory_record": True,
            "deprecated": False,
        }
        owner_field = {
            MemoryScope.PERSONAL: "owner_user_id",
            MemoryScope.GROUP: "owner_session_id",
            MemoryScope.CONVERSATION: "umo",
        }.get(memory_scope, "")
        if owner_field:
            filters[owner_field] = owner_id
        try:
            page_size = int(self.config.get("memory_delete_scan_page_size", 1000))
        except (TypeError, ValueError):
            page_size = 1000
        page_size = max(1, page_size)
        offset = 0
        records: list[dict[str, Any]] = []
        fingerprint_items: list[dict[str, str | int]] = []
        while True:
            docs = await self.vec_db.document_storage.get_documents(
                metadata_filters=filters, offset=offset, limit=page_size
            )
            if not docs:
                break
            offset += len(docs)
            for doc in docs:
                metadata = _safe_parse_metadata(doc.get("metadata", {}))
                summary = _debug_memory_summary(
                    {"text": doc.get("text", ""), "metadata": metadata}
                )
                body = str(metadata.get("memory_content") or doc.get("text") or "")
                compact = " ".join(body.replace("\x00", " ").split())
                summary["preview"] = compact[:80] + ("..." if len(compact) > 80 else "")
                records.append(summary)
                fingerprint_items.append(
                    {
                        "doc_id": str(metadata.get("kb_doc_id") or doc.get("id", "")),
                        "uri": str(metadata.get("uri", "")),
                        "scope": str(metadata.get("memory_scope", "")),
                        "owner": str(metadata.get(owner_field, "")),
                        "content_sha256": str(summary["content_sha256"]),
                        "version": int(metadata.get("version", 1)),
                    }
                )
            if len(docs) < page_size:
                break
        fingerprint_payload = json.dumps(
            sorted(
                fingerprint_items,
                key=lambda item: (
                    item["doc_id"],
                    item["uri"],
                    item["scope"],
                    item["owner"],
                    item["content_sha256"],
                    item["version"],
                ),
            ),
            ensure_ascii=True,
            separators=(",", ":"),
        )
        fingerprint = hashlib.sha256(fingerprint_payload.encode("utf-8")).hexdigest()
        logger.debug(
            "[简单长期记忆] 管理员记忆删除预览: uri=%s, scope=%s, owner=%s, "
            "records=%s, fingerprint=%s",
            uri,
            memory_scope,
            owner_id or "global",
            len(records),
            fingerprint[:12],
        )
        return {
            "count": len(records),
            "records": records,
            "fingerprint": fingerprint,
        }

    async def forget_admin_memory_by_target(
        self, uri: str, memory_scope: str, owner_id: str, expected_fingerprint: str
    ) -> dict[str, Any]:
        """按 URI、scope 和归属精确删除管理员选定的记忆，复核与删除共用 URI 锁。"""
        async with self._direct_write_guard(), self._uri_lock(uri):
            preview = await self.preview_admin_memory_removal(
                uri, memory_scope, owner_id
            )
            if preview["count"] == 0:
                return {"status": "not_found", "deleted": 0, "preview": preview}
            if preview["fingerprint"] != expected_fingerprint:
                logger.warning(
                    "[简单长期记忆] 管理员记忆删除确认失效: uri=%s, scope=%s, "
                    "owner=%s, expected=%s, actual=%s",
                    uri,
                    memory_scope,
                    owner_id or "global",
                    expected_fingerprint[:12],
                    preview["fingerprint"][:12],
                )
                return {"status": "changed", "deleted": 0, "preview": preview}
            filters: dict[str, Any] = {
                "uri": uri,
                "memory_scope": memory_scope,
                "is_memory_record": True,
                "deprecated": False,
            }
            owner_field = {
                MemoryScope.PERSONAL: "owner_user_id",
                MemoryScope.GROUP: "owner_session_id",
                MemoryScope.CONVERSATION: "umo",
            }.get(memory_scope, "")
            if owner_field:
                filters[owner_field] = owner_id
            deleted = await self._delete_by_filters(filters, uri)
            return {"status": "deleted", "deleted": deleted, "preview": preview}

    async def _delete_by_filters(self, filters: dict[str, Any], uri: str) -> int:
        """按 filters 删除记忆并同步清理 KB 文档记录

        Args:
            filters: metadata 过滤条件
            uri: 用于日志的记忆 URI

        Returns:
            实际删除的记录数
        """
        doc_ids: list[str] = []
        uris: list[str] = []
        deleted = 0
        collection_ok = False
        await self.ensure_kb_ready()
        logger.debug(
            "[简单长期记忆] 删除开始: uri=%s, filters=%s",
            uri,
            _debug_filter_summary(filters),
        )
        try:
            doc_ids, uris, deleted = await self._collect_kb_doc_ids_for_filters(filters)
            collection_ok = True
            logger.debug(
                "[简单长期记忆] 删除候选收集完成: uri=%s, records=%s, "
                "kb_doc_ids=%s, uris=%s",
                uri,
                deleted,
                len(doc_ids),
                len(uris),
            )
        except Exception as e:
            logger.warning(f"[简单长期记忆] 查询待删除文档失败: {e}")

        if not collection_ok:
            # 收集失败时禁止进入删除，防止无法跟踪删除结果
            logger.warning("[简单长期记忆] 候选收集失败，跳过删除")
            return 0

        await self.vec_db.delete_documents(metadata_filters=filters)
        logger.debug(
            "[简单长期记忆] 删除向量完成: uri=%s, records=%s",
            uri,
            deleted,
        )
        # 同步删除 KB 文档记录
        try:
            await self._unregister_kb_documents(doc_ids)
            await self._sync_kb_stats()
            logger.debug(
                "[简单长期记忆] 删除 KB 注销完成: uri=%s, kb_doc_ids=%s",
                uri,
                len(doc_ids),
            )
        except Exception as e:
            logger.warning(f"[简单长期记忆] KB 文档删除失败: {e}")

        # 级联清理关联边
        if self._link_manager and uris:
            await self._link_manager.delete_links_for_uris(uris)
            logger.debug(
                "[简单长期记忆] 删除关联清理完成: uri=%s, affected_uris=%s",
                uri,
                len(uris),
            )
        if uris:
            await self.delete_memory_source_links(uris)
        logger.info(f"[简单长期记忆] 删除记忆: {uri}, 实际删除 {deleted} 条")
        return deleted

    async def _collect_kb_doc_ids_for_filters(
        self,
        filters: dict[str, Any],
    ) -> tuple[list[str], list[str], int]:
        """分页收集匹配向量文档的 KB 文档 ID 和 URI，避免固定上限截断。"""
        try:
            page_size = int(self.config.get("memory_delete_scan_page_size", 1000))
        except (TypeError, ValueError):
            page_size = 1000
        page_size = max(1, page_size)

        doc_ids: list[str] = []
        uris: list[str] = []
        count = 0
        offset = 0
        while True:
            docs = await self.vec_db.document_storage.get_documents(
                metadata_filters=filters,
                offset=offset,
                limit=page_size,
            )
            if not docs:
                break
            count += len(docs)
            offset += len(docs)
            for doc in docs:
                md = _safe_parse_metadata(doc.get("metadata", {}))
                if md.get("kb_doc_id"):
                    doc_ids.append(md["kb_doc_id"])
                if md.get("uri"):
                    uris.append(md["uri"])
            if len(docs) < page_size:
                break

        return list(dict.fromkeys(doc_ids)), list(dict.fromkeys(uris)), count

    async def clear_memories(
        self,
        event: AstrMessageEvent,
        domain: str | None = None,
        all_users: bool = False,
    ) -> MemoryClearResult:
        """清空记忆

        Args:
            event: 消息事件
            domain: 仅清空指定域的记忆（可选）
            all_users: 为 True 时清空所有用户记忆

        Returns:
            记忆清空结果
        """
        filters = self._build_query_filter(
            event,
            all_users=all_users,
            domain=domain,
            include_deprecated=True,
        )
        scope = "全部" if all_users else filters.get("user_id", "unknown")
        count = await self._clear_by_filters(filters, scope_label=scope)
        contact_cleanup_failed = False
        if domain is None and self._contact_index:
            if all_users:
                contact_count = await self._contact_index.clear_all()
            else:
                contact_count = await self._contact_index.clear_user(
                    str(filters.get("user_id") or "")
                )
            contact_cleanup_failed = contact_count is None
        return MemoryClearResult(count, contact_cleanup_failed)

    async def count_clear_memories(
        self,
        event: AstrMessageEvent,
        domain: str | None = None,
        all_users: bool = False,
    ) -> int:
        """统计 clear_memories 将影响的记录数。"""
        await self.ensure_kb_ready()
        filters = self._build_query_filter(
            event,
            all_users=all_users,
            domain=domain,
            include_deprecated=True,
        )
        return await self.vec_db.count_documents(metadata_filter=filters)

    async def _clear_by_filters(
        self, filters: dict[str, Any], *, scope_label: str
    ) -> int:
        """底层清空逻辑：查询 doc_ids → 删除 → 反注册 → 同步统计"""
        await self.ensure_kb_ready()
        doc_ids: list[str] = []
        uris: list[str] = []
        count = 0
        try:
            doc_ids, uris, count = await self._collect_kb_doc_ids_for_filters(filters)
        except Exception as e:
            logger.warning(f"[简单长期记忆] 查询待清空文档失败: {e}")
            try:
                count = await self.vec_db.count_documents(metadata_filter=filters)
            except Exception as ce:
                logger.warning(f"[简单长期记忆] 统计待清空文档失败: {ce}")

        await self.vec_db.delete_documents(metadata_filters=filters)

        try:
            await self._unregister_kb_documents(doc_ids)
            await self._sync_kb_stats()
        except Exception as e:
            logger.warning(f"[简单长期记忆] KB 文档批量删除失败: {e}")

        # 级联清理关联边
        if self._link_manager and uris:
            await self._link_manager.delete_links_for_uris(uris)
        logger.info(f"[简单长期记忆] 清空 {count} 条记忆, 范围: {scope_label}")
        return count

    async def smart_update_memory(
        self,
        event: AstrMessageEvent,
        content: str,
        domain: str,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
    ) -> str:
        """智能更新记忆：相似则合并，否则新建

        Args:
            event: 消息事件
            content: 新的记忆内容
            domain: 记忆域
            similarity_threshold: 相似度阈值

        Returns:
            操作结果描述
        """
        # 检索相似记忆
        candidates = await self.recall_memories(
            event=event,
            query=content,
            domain=domain,
            top_k=5,
        )

        # 找到最相似的候选
        best_match = None
        best_score = 0.0

        for result in candidates:
            score = result.get("similarity", 0)
            if score > best_score and score >= similarity_threshold:
                best_score = score
                best_match = result

        if best_match:
            # 高相似度：创建新版本（简化处理，不自动合并）
            old_uri = best_match["metadata"].get("uri", "")
            logger.info(
                f"[简单长期记忆] 发现相似记忆: {old_uri}, 相似度: {best_score:.2f}"
            )
            # 返回提示，让调用方决定是否合并
            return f"found_similar:{old_uri}:{best_score:.2f}"
        else:
            # 低相似度：创建新记忆
            uri = await self.store_memory(
                event=event,
                content=content,
                domain=domain,
                uri=str(MemoryURI.generate(domain)),
                memory_type=MemoryType.NORMAL,
            )
            return f"created:{uri}"

    async def get_memory_stats(
        self,
        event: AstrMessageEvent,
        all_users: bool = False,
    ) -> dict[str, int]:
        """获取记忆统计

        Args:
            event: 消息事件
            all_users: 为 True 时统计全局数据

        Returns:
            统计信息字典
        """
        query_event = None if all_users else event
        await self.ensure_kb_ready()
        filters = self._build_query_filter(query_event, all_users=all_users)

        # 总数
        total = await self.vec_db.count_documents(metadata_filter=filters)

        # 永久记忆数
        permanent_filters = {**filters, "memory_type": MemoryType.PERMANENT}
        permanent = await self.vec_db.count_documents(metadata_filter=permanent_filters)

        # 普通记忆数
        normal_filters = {**filters, "memory_type": MemoryType.NORMAL}
        normal = await self.vec_db.count_documents(metadata_filter=normal_filters)

        # 已压缩数
        compressed_filters = self._build_query_filter(
            query_event,
            all_users=all_users,
            include_deprecated=True,
        )
        compressed_filters["compressed"] = True
        compressed = await self.vec_db.count_documents(
            metadata_filter=compressed_filters
        )

        return {
            "total": total,
            "permanent": permanent,
            "normal": normal,
            "compressed": compressed,
        }

    async def get_admin_memory_stats(self) -> dict[str, Any]:
        """返回全局附加统计：废弃记忆数、关联边数和提取缓冲概况。"""
        vec_db = await self.ensure_kb_ready()
        deprecated = await vec_db.count_documents(
            metadata_filter={"is_memory_record": True, "deprecated": True}
        )
        links = await self._link_manager.count_links() if self._link_manager else 0
        inbox_backlog, inbox_oldest_at = (0, None)
        inbox_status_counts: dict[str, int] = {}
        if self.inbox is not None and self.inbox.ready:
            inbox_backlog, inbox_oldest_at = await self.inbox.backlog()
            counts = await self.inbox.status_counts()
            inbox_status_counts = {
                status: counts.get(status, 0)
                for status in (
                    "pending",
                    "failed",
                    "processed",
                    "skipped",
                    "upstream_refused",
                    "realtime_only",
                )
            }
        return {
            "deprecated": deprecated,
            "links": links,
            "inbox_backlog": inbox_backlog,
            "inbox_oldest_at": inbox_oldest_at or "",
            "inbox_status_counts": inbox_status_counts,
        }

    async def deprecate_memory(self, uri: str, reason: str = "") -> bool:
        """标记单条记忆为 deprecated（delete + re-insert 保持 doc/vector 一致）。

        Args:
            uri: 记忆 URI
            reason: 废弃原因

        Returns:
            是否成功
        """
        await self.ensure_kb_ready()
        try:
            old_docs = await self.vec_db.document_storage.get_documents(
                metadata_filters={"uri": uri, "is_memory_record": True},
                limit=1,
            )
            if not old_docs:
                logger.warning(f"[简单长期记忆] deprecate 找不到记忆: {uri}")
                return False

            doc = old_docs[0]
            old_meta = _safe_parse_metadata(doc.get("metadata", {}))
            old_meta["deprecated"] = True
            old_meta["version"] = int(old_meta.get("version", 1)) + 1
            old_meta["deprecated_at"] = datetime.now(timezone.utc).isoformat()
            old_meta["deprecated_reason"] = reason or "deprecated"

            # 先插入新记录（原子性：插入失败时原记录不受影响）
            new_doc_id = str(uuid.uuid4())
            old_meta["kb_doc_id"] = new_doc_id
            text = doc.get("text", old_meta.get("memory_content", ""))
            await self.vec_db.insert(
                content=text,
                metadata=old_meta,
                id=new_doc_id,
            )
            await self.copy_memory_source_links(
                uri,
                uri,
                source_version=int(old_meta["version"]) - 1,
                target_version=int(old_meta["version"]),
            )

            # 插入成功后同步 KBDocument（注册新 ID，注销旧 ID）
            old_doc_id = doc.get("doc_id", "")
            try:
                await self._register_kb_document(new_doc_id, uri, len(text))
            except Exception:
                pass
            if old_doc_id:
                try:
                    await self._unregister_kb_documents([old_doc_id])
                except Exception:
                    pass
                try:
                    await self.vec_db.delete_documents(
                        metadata_filters={"kb_doc_id": old_doc_id}
                    )
                except Exception as del_err:
                    # 删除失败 → 原记录仍活跃，返回失败让调用方处理
                    logger.warning(
                        f"[简单长期记忆] deprecate 删除旧记录失败: {del_err}"
                    )
                    return False

            logger.debug(f"[简单长期记忆] 已标记 deprecated: {uri}")
            return True
        except Exception as e:
            logger.warning(f"[简单长期记忆] deprecate 失败: {uri}, {e}")
            return False

    async def merge_memories(
        self,
        source_uris: list[str],
        merged_content: str,
        reason: str = "",
        created_by: str = "organizer",
    ) -> dict[str, Any]:
        """合并多条记忆（supersede 语义，不物理删除）

        1. 新建一条合并后的记忆
        2. 旧记忆标 deprecated + deprecated_at
        3. memory_links 写入 supersedes 边
        4. 旧记忆由 purge 统一物理清除

        Args:
            source_uris: 待合并的旧记忆 URI 列表
            merged_content: 合并后的内容
            reason: 合并原因
            created_by: 创建者（默认 organizer）

        Returns:
            {"merged_uri": str, "deprecated_count": int, "success": bool}
        """
        if not source_uris or not merged_content:
            return {"merged_uri": "", "deprecated_count": 0, "success": False}

        await self.ensure_kb_ready()
        new_uri = ""
        try:
            # 0. 预验证：所有源必须存在且未 deprecated，否则不做任何修改
            source_metas: list[dict[str, Any]] = []
            for pre_uri in source_uris:
                pre_docs = await self.vec_db.document_storage.get_documents(
                    metadata_filters={
                        "uri": pre_uri,
                        "is_memory_record": True,
                        "deprecated": False,
                    },
                    limit=1,
                )
                if not pre_docs:
                    logger.warning(
                        f"[简单长期记忆] 合并预验证失败: {pre_uri} 不存在或已 deprecated"
                    )
                    return {"merged_uri": "", "deprecated_count": 0, "success": False}
                source_metas.append(
                    _safe_parse_metadata(pre_docs[0].get("metadata", {}))
                )

            # 1. 新建合并后的记忆（使用第一条旧记忆的 metadata 作为模板）
            first_doc = await self.vec_db.document_storage.get_documents(
                metadata_filters={"uri": source_uris[0], "is_memory_record": True},
                limit=1,
            )
            if not first_doc:
                logger.warning(
                    f"[简单长期记忆] 合并失败：找不到源记忆 {source_uris[0]}"
                )
                return {"merged_uri": "", "deprecated_count": 0, "success": False}

            first_meta = _safe_parse_metadata(first_doc[0].get("metadata", {}))
            new_uri = f"{first_meta.get('uri', '').split('://')[0]}://merged_{uuid.uuid4().hex[:12]}"

            # 构建新记忆的 metadata（继承旧记忆的域、作用域等）
            new_metadata = {
                **first_meta,
                "uri": new_uri,
                "memory_content": merged_content,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "curated_at": datetime.now(timezone.utc).isoformat(),
                "curated_by": created_by,
                "created_by": created_by,
                "version": 1,
                "deprecated": False,
                "merged_from": source_uris,
                "merged_reason": reason,
            }
            # 合并结果不能把首条记忆的分支当成共同来源。
            new_metadata.pop("source_conversation_id", None)
            source_umos = {
                str(meta.get("umo") or "")
                for meta in source_metas
                if str(meta.get("umo") or "")
            }
            if len(source_umos) > 1:
                new_metadata["umo"] = ""
                new_metadata["session_id"] = ""
                new_metadata["owner_session_id"] = ""

            # 写入新记忆（通过 vec_db.insert 自动生成 embedding）
            for source_uri in source_uris:
                await self.copy_memory_source_links(
                    source_uri, new_uri, target_version=1
                )
            new_doc_id = str(uuid.uuid4())
            new_metadata["kb_doc_id"] = new_doc_id
            new_metadata["is_memory_record"] = True
            new_metadata["chunk_index"] = 0
            formatted = format_memory_content(merged_content, new_metadata)
            await self.vec_db.insert(
                content=formatted,
                metadata=new_metadata,
                id=new_doc_id,
            )
            # 注册 KB 文档（与其他写入路径一致）
            try:
                await self._register_kb_document(new_doc_id, new_uri, len(formatted))
                await self._sync_kb_stats()
            except Exception:
                pass

            # 2. 旧记忆标 deprecated（全部成功才报成功，否则回滚新记录）
            deprecated_count = 0
            failed_uris: list[str] = []
            for old_uri in source_uris:
                try:
                    ok = await self.deprecate_memory(old_uri, reason="merged")
                    if ok:
                        deprecated_count += 1
                        # 3. 写 supersedes 边
                        if self._link_manager:
                            await self._link_manager.add_link(
                                source_uri=new_uri,
                                target_uri=old_uri,
                                relation_type="supersedes",
                                reason=reason,
                                confidence=1.0,
                                created_by=created_by,
                            )
                    else:
                        failed_uris.append(old_uri)
                except Exception as e:
                    logger.warning(
                        f"[简单长期记忆] 标记旧记忆 deprecated 失败: {old_uri}, {e}"
                    )
                    failed_uris.append(old_uri)

            if failed_uris:
                # 回滚：删除合并记录 + 恢复已 deprecate 的源
                logger.warning(
                    f"[简单长期记忆] 合并回滚: {len(failed_uris)} 条源未能 deprecated"
                )
                try:
                    await self.vec_db.delete_documents(
                        metadata_filters={"kb_doc_id": new_doc_id}
                    )
                except Exception:
                    pass
                # 恢复已成功 deprecate 的源（去掉 deprecated 标记）
                for ok_uri in source_uris:
                    if ok_uri not in failed_uris:
                        try:
                            dep_docs = await self.vec_db.document_storage.get_documents(
                                metadata_filters={
                                    "uri": ok_uri,
                                    "is_memory_record": True,
                                    "deprecated": True,
                                },
                                limit=1,
                            )
                            if dep_docs:
                                dep_meta = _safe_parse_metadata(
                                    dep_docs[0].get("metadata", {})
                                )
                                dep_meta["deprecated"] = False
                                dep_meta.pop("deprecated_at", None)
                                dep_meta.pop("deprecated_reason", None)
                                restore_id = str(uuid.uuid4())
                                dep_meta["kb_doc_id"] = restore_id
                                await self.vec_db.insert(
                                    content=dep_docs[0].get("text", ""),
                                    metadata=dep_meta,
                                    id=restore_id,
                                )
                                # 同步 KB：注册恢复的 ID，注销 deprecated 的 ID
                                try:
                                    await self._register_kb_document(
                                        restore_id,
                                        ok_uri,
                                        len(dep_docs[0].get("text", "")),
                                    )
                                except Exception:
                                    pass
                                old_id = dep_docs[0].get("doc_id", "")
                                if old_id:
                                    try:
                                        await self._unregister_kb_documents([old_id])
                                    except Exception:
                                        pass
                                    await self.vec_db.delete_documents(
                                        metadata_filters={"kb_doc_id": old_id}
                                    )
                        except Exception as restore_err:
                            logger.warning(
                                f"[简单长期记忆] 恢复源失败: {ok_uri}, {restore_err}"
                            )
                # 清理回滚产生的 supersedes 边
                if self._link_manager:
                    try:
                        await self._link_manager.delete_links_for_uris([new_uri])
                    except Exception:
                        pass
                try:
                    await self.delete_memory_source_links(new_uri)
                except Exception:
                    pass
                return {
                    "merged_uri": "",
                    "deprecated_count": 0,
                    "success": False,
                }

            logger.info(
                f"[简单长期记忆] 合并完成: {len(source_uris)} 条 → {new_uri}, "
                f"deprecated {deprecated_count} 条"
            )
            return {
                "merged_uri": new_uri,
                "deprecated_count": deprecated_count,
                "success": True,
            }

        except Exception as e:
            if new_uri:
                try:
                    await self.delete_memory_source_links(new_uri)
                except Exception:
                    pass
            logger.error(f"[简单长期记忆] 合并记忆失败: {e}")
            return {"merged_uri": "", "deprecated_count": 0, "success": False}

    async def forget_memory_by_user(
        self,
        event: AstrMessageEvent,
        uri: str,
        target_user_id: str,
    ) -> int:
        """按 user_id + uri 删除指定用户的记忆

        Args:
            event: 消息事件
            uri: 记忆 URI
            target_user_id: 目标用户 ID

        Returns:
            实际删除的记录数
        """
        filters: dict[str, Any] = {
            "user_id": target_user_id,
            "uri": uri,
            "is_memory_record": True,
        }
        return await self._delete_by_filters(filters, uri)

    async def clear_memories_by_user(
        self,
        event: AstrMessageEvent,
        target_user_id: str,
        domain: str | None = None,
    ) -> MemoryClearResult:
        """按 user_id 清空指定用户全部记忆

        Args:
            event: 消息事件
            target_user_id: 目标用户 ID
            domain: 仅清空指定域的记忆（可选）

        Returns:
            记忆清空结果
        """
        filters: dict[str, Any] = {
            "user_id": target_user_id,
            "is_memory_record": True,
        }
        if domain:
            filters["domain"] = domain
        count = await self._clear_by_filters(
            filters, scope_label=f"管理员清空用户 {target_user_id}"
        )
        contact_cleanup_failed = False
        if domain is None and self._contact_index:
            contact_count = await self._contact_index.clear_user(target_user_id)
            contact_cleanup_failed = contact_count is None
        return MemoryClearResult(count, contact_cleanup_failed)

    async def count_clear_memories_by_user(
        self,
        event: AstrMessageEvent,
        target_user_id: str,
        domain: str | None = None,
    ) -> int:
        """统计 clear_memories_by_user 将影响的记录数。"""
        await self.ensure_kb_ready()
        filters: dict[str, Any] = {
            "user_id": target_user_id,
            "is_memory_record": True,
        }
        if domain:
            filters["domain"] = domain
        return await self.vec_db.count_documents(metadata_filter=filters)
