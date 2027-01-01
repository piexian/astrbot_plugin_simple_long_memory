"""知识库重建、迁移、写入缓冲和中断恢复。"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from astrbot.api import logger

from ..maintenance.inbox import MaintenanceInbox
from ..maintenance.links import MemoryLinkManager
from .contact_index import ContactIndex
from .kb_readiness import KBNotReadyError, KBReadiness
from .mutations import SIMILARITY_THRESHOLD, normalize_visibility
from .protocol import (
    MemoryMetadata,
    MemoryScope,
    MemoryURI,
    MemoryVisibility,
    _safe_parse_metadata,
    format_memory_content,
    normalize_memory_scope,
)

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Awaitable, Callable

    from astrbot.core.db.vec_db.faiss_impl.vec_db import FaissVecDB
    from astrbot.core.knowledge_base.kb_helper import KBHelper
    from astrbot.core.knowledge_base.kb_mgr import KnowledgeBaseManager


PENDING_FLUSH_MAX_ROUNDS = 10  # drain 模式最多追加处理的缓冲轮次


MIGRATION_SOURCE_KEY = "migration_source"
"""迁移来源记录：两个清理命令据此核对，避免误删其它知识库。"""


class RebuildMixin:
    """知识库重建、迁移、写入缓冲和中断恢复。"""

    if TYPE_CHECKING:
        kb_mgr: KnowledgeBaseManager
        _kb_helper: KBHelper | None
        _kb_name: str
        _rebuild_lock: asyncio.Lock
        _rebuild_finished: asyncio.Event
        _pending_writes_lock: asyncio.Lock
        _direct_writes_idle: asyncio.Event
        _flush_lock: asyncio.Lock
        _kv_put: Callable[[str, Any], Awaitable[Any] | Any] | None
        _kv_get: Callable[[str, Any], Awaitable[Any] | Any] | None
        _kv_delete: Callable[[str], Awaitable[Any] | Any] | None
        is_kb_connected: bool
        vec_db: FaissVecDB

        async def ensure_kb_ready(self) -> FaissVecDB: ...

        async def _ensure_kb_document(self, *args: Any, **kwargs: Any) -> bool: ...

        async def _find_memory_doc_by_uri(
            self, *args: Any, **kwargs: Any
        ) -> dict[str, Any] | None: ...

        async def _find_uri_doc(
            self, *args: Any, **kwargs: Any
        ) -> dict[str, Any] | None: ...

        def _matches_uri_doc(self, *args: Any, **kwargs: Any) -> bool: ...

        async def _repair_kb_document_for_vector_doc(
            self, *args: Any, **kwargs: Any
        ) -> bool: ...

        async def _unregister_kb_documents(self, *args: Any, **kwargs: Any) -> None: ...

        async def _sync_kb_stats(self, *args: Any, **kwargs: Any) -> None: ...

        async def _persist_pending_writes_locked(
            self, *, require_persist: bool = False
        ) -> None: ...

    def load_pending_writes(self, records: list[dict[str, Any]]) -> None:
        """从外部恢复重建期间未落盘的写入缓冲（启动恢复用）"""
        self._pending_writes = list(records)

    async def _delete_rebuild_source_records(
        self,
        kb_helper: KBHelper,
        memory_records: list[dict[str, Any]],
    ) -> None:
        kb_id = kb_helper.kb.kb_id
        await kb_helper.vec_db.delete_documents(
            metadata_filters={"is_memory_record": True, "kb_id": kb_id}
        )
        legacy_uris: set[str] = set()
        for record in memory_records:
            metadata = _safe_parse_metadata(record.get("metadata", {}))
            if (
                not metadata.get("is_memory_record")
                and metadata.get("kb_id") == kb_id
                and metadata.get("uri")
            ):
                legacy_uris.add(metadata["uri"])
        for uri in legacy_uris:
            await kb_helper.vec_db.delete_documents(
                metadata_filters={"uri": uri, "kb_id": kb_id}
            )

    async def _resolve_rebuild_target_kb(
        self,
        rebuild_context: dict[str, Any] | None,
    ) -> KBHelper | None:
        """从重建上下文解析恢复目标，优先使用稳定 KB ID。"""
        if not rebuild_context:
            return self._kb_helper

        target_kb_id = rebuild_context.get("target_kb_id")
        if target_kb_id:
            resolved_by_id = await self.kb_mgr.get_kb(target_kb_id)
            if resolved_by_id:
                return resolved_by_id

        target_kb_name = rebuild_context.get("target_kb_name")
        if target_kb_name:
            return await self.kb_mgr.get_kb_by_name(target_kb_name)

        return self._kb_helper

    async def _resume_rebuild_from_snapshot(
        self,
        memory_records: list[dict[str, Any]],
        rebuild_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """从 KV 快照恢复中断的重建

        将快照中的记忆重新写入当前 KB（原地重建清空后或迁移目标已写入的场景）。
        写入失败的记录会保留，供下次启动继续恢复。

        Args:
            memory_records: 从 KV 恢复的记忆记录列表

        Returns:
            {"success": int, "failed": int, "remaining_records": list}
        """
        logger.debug(
            "[简单长期记忆] 重建恢复开始: records=%s, context_present=%s, "
            "current_kb=%s",
            len(memory_records),
            bool(rebuild_context),
            self._kb_name or "(unknown)",
        )
        if not memory_records:
            return {
                "success": 0,
                "failed": 0,
                "remaining_records": list(memory_records or []),
            }

        target_kb = await self._resolve_rebuild_target_kb(rebuild_context)
        if target_kb is None:
            target_label = (
                (rebuild_context or {}).get("target_kb_id")
                or (rebuild_context or {}).get("target_kb_name")
                or self._kb_name
                or "unknown"
            )
            logger.warning(f"[简单长期记忆] 快照恢复目标知识库不存在: {target_label}")
            return {
                "success": 0,
                "failed": len(memory_records),
                "remaining_records": list(memory_records),
                "error": f"目标知识库不存在: {target_label}",
            }

        expected_target_kb_id = (rebuild_context or {}).get("target_kb_id")
        if expected_target_kb_id and target_kb.kb.kb_id != expected_target_kb_id:
            logger.warning(
                "[简单长期记忆] 快照恢复目标知识库 ID 不匹配: "
                f"expected={expected_target_kb_id}, actual={target_kb.kb.kb_id}"
            )
            return {
                "success": 0,
                "failed": len(memory_records),
                "remaining_records": list(memory_records),
                "error": f"目标知识库 ID 不匹配: {target_kb.kb.kb_name}",
            }

        logger.debug(
            "[简单长期记忆] 重建恢复目标已确定: target_kb=%s, target_kb_id=%s, "
            "records=%s",
            target_kb.kb.kb_name,
            target_kb.kb.kb_id,
            len(memory_records),
        )
        success = 0
        failed = 0
        remaining_records: list[dict[str, Any]] = []

        for index, record in enumerate(memory_records, start=1):
            text = record.get("text", "")
            metadata = record.get("metadata", {})
            uri = metadata.get("uri", "")

            if not text:
                logger.warning(
                    "[简单长期记忆] 快照恢复跳过空内容记录: index=%s/%s",
                    index,
                    len(memory_records),
                )
                failed += 1
                continue

            try:
                if uri:
                    existing_doc = await self._find_memory_doc_by_uri(target_kb, uri)
                    if existing_doc:
                        if not await self._repair_kb_document_for_vector_doc(
                            target_kb,
                            existing_doc,
                            uri,
                        ):
                            failed += 1
                            remaining_records.append(record)
                            continue
                        success += 1
                        logger.debug(
                            "[简单长期记忆] 快照恢复复用已有记录: index=%s/%s, "
                            "success=%s, failed=%s",
                            index,
                            len(memory_records),
                            success,
                            failed,
                        )
                        continue

                new_doc_id = str(uuid.uuid4())
                updated_metadata = self._normalize_rebuild_record_metadata(
                    text,
                    metadata,
                    kb_id=target_kb.kb.kb_id,
                    doc_id=new_doc_id,
                )
                content = updated_metadata.get("memory_content", "")
                uri = updated_metadata.get("uri", uri)
                formatted_content = format_memory_content(content, updated_metadata)

                await target_kb.vec_db.insert(
                    content=formatted_content,
                    metadata=updated_metadata,
                    id=new_doc_id,
                )
                await self._ensure_kb_document(
                    new_doc_id,
                    uri,
                    len(formatted_content),
                    kb_helper=target_kb,
                )
                success += 1
                logger.debug(
                    "[简单长期记忆] 快照恢复写入成功: index=%s/%s, success=%s, failed=%s",
                    index,
                    len(memory_records),
                    success,
                    failed,
                )
            except Exception as e:
                logger.warning(
                    "[简单长期记忆] 快照恢复写入失败: index=%s/%s, "
                    "error_type=%s, error=%s",
                    index,
                    len(memory_records),
                    type(e).__name__,
                    e,
                )
                failed += 1
                remaining_records.append(record)

        if success > 0:
            try:
                await self._sync_kb_stats(kb_helper=target_kb)
            except Exception as e:
                logger.warning(f"[简单长期记忆] 快照恢复后统计同步失败: {e}")

        logger.info(f"[简单长期记忆] 快照恢复完成: 成功 {success}, 失败 {failed}")
        logger.debug(
            "[简单长期记忆] 重建恢复结束: total=%s, success=%s, failed=%s, "
            "remaining=%s",
            len(memory_records),
            success,
            failed,
            len(remaining_records),
        )
        return {
            "success": success,
            "failed": failed,
            "remaining_records": remaining_records,
        }

    def _normalize_rebuild_record_metadata(
        self,
        text: str,
        metadata: dict[str, Any],
        *,
        kb_id: str,
        doc_id: str,
    ) -> dict[str, Any]:
        """将重建缓存中的旧记录规范化为当前 metadata 结构。"""
        meta = MemoryMetadata.from_dict(metadata)
        content = meta.memory_content or self._memory_content_from_text(text, meta)
        now = datetime.now(timezone.utc).isoformat()
        created_at = meta.created_at or now
        owner_user_id = meta.owner_user_id or meta.user_id
        owner_user_ids = meta.owner_user_ids or (
            [owner_user_id] if owner_user_id else []
        )

        normalized = {
            **metadata,
            **meta.to_dict(),
            "memory_content": content,
            "created_at": created_at,
            "last_recalled_at": meta.last_recalled_at or created_at,
            "memory_scope": normalize_memory_scope(meta.memory_scope),
            "owner_user_id": owner_user_id,
            "owner_user_ids": owner_user_ids,
            "visibility": normalize_visibility(meta.visibility, meta.memory_scope),
            "speaker_id": meta.speaker_id or meta.sender_id,
            "kb_doc_id": doc_id,
            "kb_id": kb_id,
            "chunk_index": 0,
            "is_memory_record": True,
        }
        if normalized["memory_scope"] in (MemoryScope.GLOBAL, MemoryScope.GROUP):
            normalized["visibility"] = MemoryVisibility.GROUP
        return normalized

    def _memory_content_from_text(
        self,
        text: str,
        metadata: MemoryMetadata | dict[str, Any] | None = None,
    ) -> str:
        """按 format_memory_content 格式解析正文，保留多行与缩进。"""
        raw = str(text)
        lines = raw.splitlines()
        start = next(
            (index for index, line in enumerate(lines) if line.startswith("memory: ")),
            None,
        )
        if start is None:
            return raw.strip()
        body = [lines[start].removeprefix("memory: ")]
        rest = lines[start + 1 :]
        if metadata is not None:
            tail = format_memory_content("", metadata).splitlines()[2:]
            if tail and rest[-len(tail) :] == tail:
                rest = rest[: -len(tail)]
        else:
            end = len(rest)
            for prefix in ("topics: ", "entities: ", "recall_when: "):
                if end > 0 and rest[end - 1].startswith(prefix):
                    end -= 1
            rest = rest[:end]
        body.extend(rest)
        return "\n".join(body).strip()

    async def rebuild_memories(
        self,
        target_kb_name: str | None = None,
    ) -> dict[str, Any]:
        """重建或迁移所有记忆

        原地重建：拉取所有记忆到本地 → 持久化到 KV → 清空当前 KB → 从本地重新嵌入写入
        迁移模式：拉取所有记忆到本地 → 持久化到 KV → 写入目标 KB → 全部成功时切到目标库

        重建期间新的写入请求会被缓冲并持久化到 KV，完成后批量语义去重再写入。
        所有中间数据通过 KV 持久化，进程重启后可恢复。

        Args:
            target_kb_name: 目标知识库名称（为 None 时原地重建）

        Returns:
            {"total": int, "success": int, "failed": int,
             "target_kb": str, "is_migration": bool,
             "pending_flushed": int}

        Raises:
            ValueError: 目标知识库不存在
            RuntimeError: 已有重建或迁移正在执行
        """
        if self._rebuild_lock.locked():
            raise RuntimeError("重建/迁移正在进行中，请等待完成")
        async with self._rebuild_lock:
            self._rebuild_finished.clear()
            try:
                return await self._rebuild_memories_locked(
                    target_kb_name=target_kb_name
                )
            finally:
                self._rebuild_finished.set()

    async def _rebuild_memories_locked(
        self,
        target_kb_name: str | None = None,
    ) -> dict[str, Any]:
        """持有 _rebuild_lock 期间执行重建主体。"""
        await self.ensure_kb_ready()

        # 队列锁内切换写入路由，锁外等待在途直写完成后再做源 KB 快照
        async with self._pending_writes_lock:
            self._rebuilding = True
        try:
            await self._direct_writes_idle.wait()

            logger.debug(
                "[简单长期记忆] 重建开始: target_kb=%s, source_kb=%s, mode=%s, "
                "source_connected=%s, pending_before=%s",
                target_kb_name or "(current)",
                self._kb_name or "(unknown)",
                "migration"
                if target_kb_name and target_kb_name != self._kb_name
                else "rebuild",
                self.is_kb_connected,
                len(self._pending_writes),
            )
            if self._kv_delete:
                for key in (
                    "rebuild_memory_records",
                    "rebuild_context",
                    "rebuild_status",
                ):
                    try:
                        await self._kv_delete(key)
                    except Exception as e:
                        logger.warning(f"[简单长期记忆] 清理旧重建缓存失败: {key}, {e}")

            source_kb = self._kb_helper
            if source_kb is None:
                raise KBNotReadyError("知识库未就绪")
            source_kb_name = self._kb_name
            is_migration = (
                target_kb_name is not None and target_kb_name != source_kb_name
            )
            logger.debug(
                "[简单长期记忆] 重建目标解析: source_kb=%s, source_kb_id=%s, "
                "target_kb=%s, mode=%s",
                source_kb_name or "(unknown)",
                getattr(getattr(source_kb, "kb", None), "kb_id", "(unknown)"),
                target_kb_name or "(current)",
                "migration" if is_migration else "rebuild",
            )

            # 解析目标 KB
            if is_migration:
                if target_kb_name is None:
                    raise ValueError("迁移目标知识库未指定")
                target_kb = await self.kb_mgr.get_kb_by_name(target_kb_name)
                if target_kb is None:
                    all_kbs = await self._list_all_kb_names()
                    available = ", ".join(all_kbs) if all_kbs else "(无)"
                    logger.debug(
                        "[简单长期记忆] 重建目标不存在: target_kb=%s, available_count=%s",
                        target_kb_name,
                        len(all_kbs),
                    )
                    raise ValueError(
                        f"目标知识库 '{target_kb_name}' 不存在。"
                        f"当前可用知识库: {available}"
                    )
                target_existing = await target_kb.vec_db.count_documents(
                    metadata_filter={
                        "is_memory_record": True,
                        "kb_id": target_kb.kb.kb_id,
                    }
                )
                logger.debug(
                    "[简单长期记忆] 迁移目标检查: target_kb=%s, target_kb_id=%s, "
                    "existing_records=%s",
                    target_kb_name,
                    target_kb.kb.kb_id,
                    target_existing,
                )
                if target_existing > 0:
                    return await self._finalize_rebuild(
                        total=0,
                        success=0,
                        failed=0,
                        target_kb_name=target_kb_name,
                        is_migration=True,
                        error=(
                            f"目标知识库 '{target_kb_name}' 已存在 "
                            f"{target_existing} 条记忆记录，请先清空目标或更换知识库"
                        ),
                    )
            else:
                target_kb = source_kb
                target_kb_name = source_kb_name

            logger.debug(
                "[简单长期记忆] 重建目标已确定: target_kb=%s, target_kb_id=%s, mode=%s",
                target_kb_name or "(unknown)",
                getattr(getattr(target_kb, "kb", None), "kb_id", "(unknown)"),
                "migration" if is_migration else "rebuild",
            )
            if self._kv_put:
                await self._kv_put(
                    "rebuild_context",
                    {
                        "source_kb_name": source_kb_name,
                        "source_kb_id": source_kb.kb.kb_id,
                        "target_kb_name": target_kb_name,
                        "target_kb_id": target_kb.kb.kb_id,
                        "is_migration": is_migration,
                    },
                )

            # ── 阶段 1: 拉取所有记忆到本地 + 持久化到 KV ──
            source_doc_ids: list[str] = []
            memory_records: list[dict[str, Any]] = []

            page_size = 5000
            seen_records: set[str] = set()

            async def collect_memory_records(metadata_filters: dict[str, Any]) -> None:
                offset = 0
                while True:
                    page_docs = await source_kb.vec_db.document_storage.get_documents(
                        offset=offset,
                        limit=page_size,
                        metadata_filters=metadata_filters,
                    )
                    if not page_docs:
                        break
                    offset += len(page_docs)
                    logger.debug(
                        "[简单长期记忆] 重建收集分页: filters=%s, page_count=%s, "
                        "offset=%s, unique_records=%s, unique_doc_ids=%s",
                        metadata_filters,
                        len(page_docs),
                        offset,
                        len(memory_records),
                        len(source_doc_ids),
                    )
                    for doc in page_docs:
                        metadata = _safe_parse_metadata(doc.get("metadata", {}))
                        if not metadata.get("uri"):
                            continue
                        record_key = str(
                            metadata.get("kb_doc_id") or metadata.get("uri") or ""
                        )
                        if record_key in seen_records:
                            continue
                        seen_records.add(record_key)
                        old_doc_id = metadata.get("kb_doc_id", "")
                        if old_doc_id:
                            source_doc_ids.append(old_doc_id)
                        memory_records.append(
                            {
                                "text": doc.get("text", ""),
                                "metadata": metadata,
                            }
                        )

            source_kb_id = source_kb.kb.kb_id
            try:
                await collect_memory_records(
                    {"is_memory_record": True, "kb_id": source_kb_id}
                )
                await collect_memory_records(
                    {"deprecated": False, "kb_id": source_kb_id}
                )
            except Exception as e:
                logger.error(f"[简单长期记忆] 读取源知识库文档失败: {e}")
                return await self._finalize_rebuild(
                    total=0,
                    success=0,
                    failed=0,
                    target_kb_name=target_kb_name,
                    is_migration=is_migration,
                    error=f"读取源知识库失败: {e}",
                )

            total = len(memory_records)
            logger.info(
                f"[简单长期记忆] 已拉取 {total} 条记忆到本地, "
                f"模式: {'迁移' if is_migration else '重建'}"
            )
            logger.debug(
                "[简单长期记忆] 重建收集完成: total=%s, source_doc_ids=%s, "
                "deduplicated=%s, source_kb_id=%s",
                total,
                len(source_doc_ids),
                len(seen_records) - total,
                source_kb_id,
            )

            # 安全检查：拉取 0 条但源 KB 有记忆记录时中止，防止误删
            if total == 0:
                source_count = await source_kb.vec_db.count_documents(
                    metadata_filter={"is_memory_record": True, "kb_id": source_kb_id}
                )
                if source_count > 0:
                    return await self._finalize_rebuild(
                        total=0,
                        success=0,
                        failed=0,
                        target_kb_name=target_kb_name,
                        is_migration=is_migration,
                        error=(
                            f"拉取到 0 条记忆，但源知识库中存在 {source_count} 条"
                            "记忆记录，中止重建以防止数据丢失。"
                            "请检查知识库配置后重试"
                        ),
                    )

            # 持久化拉取的数据到 KV（防进程崩溃丢失）
            if self._kv_put:
                await self._kv_put("rebuild_memory_records", memory_records)
                await self._kv_put("rebuild_status", "in_progress")
                logger.debug(
                    "[简单长期记忆] 重建快照已持久化: records=%s, status=%s, "
                    "context=%s",
                    total,
                    "in_progress",
                    bool(self._kv_put),
                )

            # ── 阶段 2: 原地重建时清空源 KB；迁移模式不动源库 ──
            if not is_migration:
                logger.debug(
                    "[简单长期记忆] 重建阶段 2 开始: source_kb=%s, records=%s, "
                    "source_doc_ids=%s",
                    source_kb_name,
                    total,
                    len(source_doc_ids),
                )
                try:
                    await self._delete_rebuild_source_records(source_kb, memory_records)
                    if source_doc_ids:
                        await self._unregister_kb_documents(
                            source_doc_ids, kb_helper=source_kb
                        )
                    logger.info("[简单长期记忆] 已清空当前知识库旧记忆")
                    logger.debug(
                        "[简单长期记忆] 重建阶段 2 完成: deleted_memory_records=%s, "
                        "unregistered_doc_ids=%s",
                        total,
                        len(source_doc_ids),
                    )
                except Exception as e:
                    logger.error(f"[简单长期记忆] 清空当前知识库失败: {e}")
                    return await self._finalize_rebuild(
                        total=total,
                        success=0,
                        failed=0,
                        target_kb_name=target_kb_name,
                        is_migration=is_migration,
                        error=f"清空当前知识库失败: {e}",
                    )

            # ── 阶段 3: 从本地缓存写入目标 KB ──
            success = 0
            failed = 0
            logger.debug(
                "[简单长期记忆] 重建阶段 3 开始: target_kb=%s, target_kb_id=%s, "
                "records=%s",
                target_kb_name,
                target_kb.kb.kb_id,
                total,
            )

            for index, record in enumerate(memory_records, start=1):
                text = record["text"]
                metadata = record["metadata"]
                uri = metadata.get("uri", "")

                try:
                    new_doc_id = str(uuid.uuid4())
                    updated_metadata = self._normalize_rebuild_record_metadata(
                        text,
                        metadata,
                        kb_id=target_kb.kb.kb_id,
                        doc_id=new_doc_id,
                    )
                    content = updated_metadata.get("memory_content", "")
                    uri = updated_metadata.get("uri", uri)
                    formatted_content = format_memory_content(content, updated_metadata)

                    await target_kb.vec_db.insert(
                        content=formatted_content,
                        metadata=updated_metadata,
                        id=new_doc_id,
                    )
                    await self._ensure_kb_document(
                        new_doc_id,
                        uri,
                        len(formatted_content),
                        kb_helper=target_kb,
                    )

                    success += 1
                    logger.debug(
                        "[简单长期记忆] 重建写入成功: index=%s/%s, success=%s, failed=%s",
                        index,
                        total,
                        success,
                        failed,
                    )
                except Exception as e:
                    logger.warning(
                        "[简单长期记忆] 写入记忆失败: index=%s/%s, error_type=%s, error=%s",
                        index,
                        total,
                        type(e).__name__,
                        e,
                    )
                    failed += 1
                    logger.debug(
                        "[简单长期记忆] 重建写入失败统计: index=%s/%s, success=%s, failed=%s",
                        index,
                        total,
                        success,
                        failed,
                    )

            logger.debug(
                "[简单长期记忆] 重建阶段 3 完成: total=%s, success=%s, failed=%s",
                total,
                success,
                failed,
            )
            # ── 阶段 4: 迁移模式 — 仅当全部成功时清空源 KB 并切换 ──
            migration_committed = False
            migration_commit_error = ""
            if is_migration:
                logger.debug(
                    "[简单长期记忆] 重建阶段 4 开始: source_kb=%s, target_kb=%s, "
                    "success=%s, failed=%s, source_doc_ids=%s",
                    source_kb_name,
                    target_kb_name,
                    success,
                    failed,
                    len(source_doc_ids),
                )
                if failed == 0:
                    try:
                        # 迁移只复制：源库的记录、文件与统计都不动
                        exported_links = (
                            await self._link_manager.export_all()
                            if self._link_manager
                            else []
                        )
                        exported_contacts = (
                            await self._contact_index.export_all()
                            if self._contact_index
                            else []
                        )
                        exported_inbox = (
                            await self.inbox.export_all() if self.inbox else []
                        )
                        # 导出失败与“确实没有数据”必须区分，否则会带着缺失的表提交
                        if (
                            exported_links is None
                            or exported_contacts is None
                            or exported_inbox is None
                        ):
                            raise RuntimeError("导出关联/接触/缓冲表失败，已停止迁移")
                        logger.debug(
                            "[简单长期记忆] 迁移复制准备: links=%s, contacts=%s, "
                            "inbox=%s",
                            len(exported_links),
                            len(exported_contacts),
                            len(exported_inbox),
                        )
                        imported = await self._activate_migrated_kb(
                            target_kb,
                            target_kb_name,
                            exported_links,
                            exported_contacts,
                            exported_inbox,
                        )
                        await self._record_migration_source(
                            source_kb_name=source_kb_name,
                            source_kb_id=source_kb.kb.kb_id,
                            target_kb_name=target_kb_name,
                            target_kb_id=target_kb.kb.kb_id,
                            memory_count=success,
                            imported=imported,
                        )
                        migration_committed = True
                        logger.info(
                            f"[简单长期记忆] 已迁移到知识库: {target_kb_name}，"
                            "源知识库保持原样"
                        )
                        logger.debug(
                            "[简单长期记忆] 重建阶段 4 完成: committed=%s, imported=%s",
                            migration_committed,
                            imported,
                        )
                    except Exception as e:
                        migration_commit_error = f"迁移目标切换失败: {e}"
                        logger.error(f"[简单长期记忆] {migration_commit_error}")
                elif failed > 0:
                    logger.warning(
                        f"[简单长期记忆] 存在 {failed} 条写入失败，"
                        "不切换知识库，源库保持原样"
                    )

            # ── 阶段 5: 同步统计 ──
            logger.debug(
                "[简单长期记忆] 重建阶段 5 开始: source_sync=%s, target_sync=%s",
                is_migration,
                True,
            )
            try:
                if is_migration:
                    await self._sync_kb_stats(kb_helper=source_kb)
                await self._sync_kb_stats(kb_helper=target_kb)
                logger.debug(
                    "[简单长期记忆] 重建阶段 5 完成: source_sync=%s, target_sync=%s",
                    is_migration,
                    True,
                )
            except Exception as e:
                logger.warning(f"[简单长期记忆] 同步统计数据失败: {e}")
                logger.debug(
                    "[简单长期记忆] 重建阶段 5 异常: error_type=%s, error=%s",
                    type(e).__name__,
                    e,
                )

            # ── 阶段 6: 处理缓冲写入并解锁 ──
            # 迁移未提交时插件仍使用 source KB，缓冲写入必须落到当前活跃 KB
            flush_target = (
                source_kb if is_migration and not migration_committed else None
            )
            pending_flushed = await self._flush_pending_writes(
                target_kb=flush_target, drain=True
            )
            logger.debug(
                "[简单长期记忆] 重建阶段 6 完成: flush_target=%s, pending_flushed=%s, "
                "pending_remaining=%s",
                getattr(getattr(flush_target, "kb", None), "kb_name", None)
                if flush_target
                else "current",
                pending_flushed,
                len(self._pending_writes),
            )

            final_status = "completed" if failed == 0 else "partial"
            if migration_commit_error:
                final_status = "interrupted"
            if self._kv_put:
                await self._kv_put("rebuild_status", final_status)

            # ── 阶段 7: 完整性校验 ──
            verification_expected = success
            if not is_migration or migration_committed:
                verification_expected += pending_flushed
            logger.debug(
                "[简单长期记忆] 重建阶段 7 开始: expected_success=%s, "
                "expected_pending=%s, expected_total=%s",
                success,
                pending_flushed,
                verification_expected,
            )
            verification = await self._verify_rebuild_integrity(
                target_kb,
                total,
                verification_expected,
            )
            logger.debug(
                "[简单长期记忆] 重建阶段 7 完成: expected=%s, actual=%s, diff=%s, "
                "passed=%s",
                verification.get("expected"),
                verification.get("actual"),
                verification.get("diff"),
                verification.get("passed"),
            )

            logger.info(
                f"[简单长期记忆] 重建完成: 总计 {total}, 成功 {success}, "
                f"失败 {failed}, 目标: {target_kb_name}, "
                f"迁移: {is_migration}, 缓冲写入: {pending_flushed}, "
                f"校验: {'通过' if verification['passed'] else '不一致'}"
            )

            return {
                "status": final_status,
                "total": total,
                "success": success,
                "failed": failed,
                "target_kb": target_kb_name,
                "is_migration": is_migration,
                "pending_flushed": pending_flushed,
                "verification": verification,
                "migration_committed": migration_committed,
                "error": migration_commit_error,
            }
        finally:
            self._rebuilding = False

    async def _verify_rebuild_integrity(
        self,
        target_kb: KBHelper,
        expected_total: int,
        expected_count: int,
    ) -> dict[str, Any]:
        """校验目标 KB 中的记忆记录数是否与预期一致

        Args:
            target_kb: 目标 KBHelper
            expected_total: 拉取的记忆总数
            expected_count: 目标 KB 中预期存在的记忆数量

        Returns:
            {"passed": bool, "expected": int, "actual": int, "diff": int}
        """
        logger.debug(
            "[简单长期记忆] 完整性校验开始: target_kb=%s, target_kb_id=%s, "
            "source_total=%s, expected_count=%s",
            getattr(target_kb.kb, "kb_name", "(unknown)"),
            target_kb.kb.kb_id,
            expected_total,
            expected_count,
        )
        try:
            actual = await target_kb.vec_db.count_documents(
                metadata_filter={"is_memory_record": True, "kb_id": target_kb.kb.kb_id}
            )
        except Exception as e:
            logger.warning(f"[简单长期记忆] 完整性校验失败: {e}")
            logger.debug(
                "[简单长期记忆] 完整性校验异常: error_type=%s, error=%s",
                type(e).__name__,
                e,
            )
            return {
                "passed": False,
                "expected": expected_count,
                "actual": -1,
                "diff": -1,
                "error": str(e),
            }

        passed = actual == expected_count
        logger.debug(
            "[简单长期记忆] 完整性校验结果: expected=%s, actual=%s, diff=%s, passed=%s",
            expected_count,
            actual,
            actual - expected_count,
            passed,
        )
        return {
            "passed": passed,
            "expected": expected_count,
            "actual": actual,
            "diff": actual - expected_count,
        }

    async def _activate_migrated_kb(
        self,
        target_kb: KBHelper,
        target_kb_name: str,
        exported_links: list[dict[str, Any]],
        exported_contacts: list[dict[str, Any]],
        exported_inbox: list[dict[str, Any]],
    ) -> dict[str, int]:
        """切换活跃 KB，并把关联、接触与缓冲表复制到目标库。"""
        target_readiness = KBReadiness(self.kb_mgr, target_kb, target_kb_name)

        async def _target_vec_db():
            return await target_readiness.ensure()

        link_manager = MemoryLinkManager(_target_vec_db)
        await link_manager.ensure_table()
        contact_index = ContactIndex(_target_vec_db)
        await contact_index.ensure_table()
        inbox = MaintenanceInbox(_target_vec_db)
        await inbox.ensure_table()

        imported = {
            "关联": await link_manager.import_all(exported_links),
            "接触记录": await contact_index.import_all(exported_contacts),
            "缓冲行": await inbox.import_all(exported_inbox),
        }
        expected = {
            "关联": len(exported_links),
            "接触记录": len(exported_contacts),
            "缓冲行": len(exported_inbox),
        }
        for name, count in imported.items():
            if count is None or count != expected[name]:
                raise RuntimeError(
                    f"复制{name}失败: 需要 {expected[name]} 条, 实际 {count}"
                )
        imported = {
            name: count for name, count in imported.items() if count is not None
        }

        # 复制与计数校验全部成功后才切换活动 KB，失败时保持原 helper 与闭包
        self._kb_helper = target_kb
        self._kb_name = target_kb_name
        self._kb_health = target_readiness
        self._link_manager = link_manager
        self._contact_index = contact_index
        self.inbox = inbox
        logger.info(
            f"[简单长期记忆] 插件表已复制: 关联 {imported['关联']} 条, "
            f"接触 {imported['接触记录']} 条, 缓冲 {imported['缓冲行']} 条"
        )
        return {
            "links": imported["关联"],
            "contacts": imported["接触记录"],
            "inbox": imported["缓冲行"],
        }

    async def _record_migration_source(self, **fields: Any) -> bool:
        """记录迁移来源，供两个清理命令核对。"""
        if not self._kv_put:
            return False
        record = {
            **fields,
            "migrated_at": datetime.now(timezone.utc).isoformat(),
            "cleaned_at": "",
        }
        try:
            await self._kv_put(MIGRATION_SOURCE_KEY, record)
            return True
        except Exception as e:
            logger.warning(f"[简单长期记忆] 记录迁移来源失败: {e}")
            return False

    async def get_migration_record(self) -> dict[str, Any] | None:
        """读取最近一次迁移的来源记录。"""
        if not self._kv_get:
            return None
        record = await self._kv_get(MIGRATION_SOURCE_KEY, None)
        return record if isinstance(record, dict) else None

    async def _collect_kb_memory_docs(
        self, kb_helper: KBHelper
    ) -> list[dict[str, Any]]:
        """读取知识库中插件记忆文档，含未标记 is_memory_record 的历史记录。"""
        kb_id = kb_helper.kb.kb_id
        filters = (
            {"is_memory_record": True, "kb_id": kb_id},
            {"deprecated": False, "kb_id": kb_id},
        )
        docs: list[dict[str, Any]] = []
        seen: set[str] = set()
        for metadata_filters in filters:
            page = await kb_helper.vec_db.document_storage.get_documents(
                metadata_filters=metadata_filters,
                limit=None,
                offset=None,
            )
            for doc in page:
                metadata = _safe_parse_metadata(doc.get("metadata", {}))
                key = metadata.get("kb_doc_id") or metadata.get("uri")
                if not key or key in seen:
                    continue
                seen.add(key)
                docs.append(doc)
        return docs

    async def _collect_memory_uris(self, kb_helper: KBHelper) -> set[str]:
        """收集知识库中插件记忆的 URI 集合。"""
        uris: set[str] = set()
        for doc in await self._collect_kb_memory_docs(kb_helper):
            uri = _safe_parse_metadata(doc.get("metadata", {})).get("uri")
            if uri:
                uris.add(str(uri))
        return uris

    async def verify_migration_source(self, source_kb_name: str) -> dict[str, Any]:
        """核对目标库是否完整包含源库记忆，供清理前把关。"""
        await self.ensure_kb_ready()
        current_kb = self._kb_helper
        if current_kb is None:
            return {"ok": False, "reason": "知识库未就绪"}
        record = await self.get_migration_record()
        if not record:
            return {"ok": False, "reason": "没有迁移来源记录，请先完成一次迁移"}
        recorded_source = str(record.get("source_kb_name", ""))
        if recorded_source != source_kb_name:
            return {
                "ok": False,
                "reason": (
                    f"最近一次迁移的来源是 {recorded_source or '未知'}，"
                    f"不是 {source_kb_name}"
                ),
            }
        recorded_target = str(record.get("target_kb_name", ""))
        if recorded_target != self._kb_name:
            return {
                "ok": False,
                "reason": (
                    f"插件当前使用 {self._kb_name}，与迁移目标 {recorded_target} 不一致"
                ),
            }
        source_kb = await self.kb_mgr.get_kb_by_name(source_kb_name)
        if source_kb is None:
            return {"ok": False, "reason": f"源知识库 {source_kb_name} 不存在"}
        if source_kb.kb.kb_id == current_kb.kb.kb_id:
            return {"ok": False, "reason": "源知识库与当前知识库相同"}
        # 名称唯一只在创建时成立，删库后用同名重建会换 ID，按记录核对
        if str(record.get("source_kb_id", "")) != source_kb.kb.kb_id:
            return {
                "ok": False,
                "reason": (
                    f"源知识库 {source_kb_name} 与迁移记录中的 ID 不一致，"
                    "可能已删除后用同名重建，请重新迁移"
                ),
            }
        if str(record.get("target_kb_id", "")) != current_kb.kb.kb_id:
            return {
                "ok": False,
                "reason": (
                    f"当前知识库 {self._kb_name} 与迁移记录中的目标 ID 不一致，"
                    "请重新迁移"
                ),
            }
        source_uris = await self._collect_memory_uris(source_kb)
        target_uris = await self._collect_memory_uris(current_kb)
        missing = source_uris - target_uris
        if missing:
            return {
                "ok": False,
                "reason": (f"目标库缺少 {len(missing)} 条源库记忆，请重新迁移后再清理"),
                "source_count": len(source_uris),
                "target_count": len(target_uris),
            }
        return {
            "ok": True,
            "reason": "",
            "source_count": len(source_uris),
            "target_count": len(target_uris),
            "source_kb": source_kb,
            "record": record,
        }

    async def clean_migration_source(self, source_kb_name: str) -> dict[str, Any]:
        """清理源库中的插件记忆数据，知识库本体与文件保留。"""
        check = await self.verify_migration_source(source_kb_name)
        if not check["ok"]:
            return {"ok": False, "reason": check["reason"]}
        source_kb = check["source_kb"]
        try:
            docs = await self._collect_kb_memory_docs(source_kb)
            records = [
                {
                    "text": doc.get("text", ""),
                    "metadata": _safe_parse_metadata(doc.get("metadata", {})),
                }
                for doc in docs
            ]
            doc_ids = [
                str(record["metadata"].get("kb_doc_id", ""))
                for record in records
                if record["metadata"].get("kb_doc_id")
            ]
            # 复用重建的删除逻辑，连带清掉没有 is_memory_record 标记的历史记录
            await self._delete_rebuild_source_records(source_kb, records)
            if doc_ids:
                await self._unregister_kb_documents(doc_ids, kb_helper=source_kb)

            link_manager = MemoryLinkManager(source_kb.vec_db)
            await link_manager.ensure_table()
            contact_index = ContactIndex(source_kb.vec_db)
            await contact_index.ensure_table()
            inbox = MaintenanceInbox(source_kb.vec_db)
            await inbox.ensure_table()

            cleared = {
                "关联": await link_manager.clear_all(),
                "接触记录": await contact_index.clear_all(),
                "缓冲行": await inbox.clear_all(),
            }
            failed = [name for name, rows in cleared.items() if rows is None]
            if failed:
                return {
                    "ok": False,
                    "reason": f"清理{'、'.join(failed)}失败，请查看日志后重试",
                }
            remaining = {
                "关联": len(await link_manager.export_all() or []),
                "接触记录": len(await contact_index.export_all() or []),
                "缓冲行": len(await inbox.export_all() or []),
            }
            leftovers = [
                f"{name} {count} 条" for name, count in remaining.items() if count
            ]
            if leftovers:
                return {
                    "ok": False,
                    "reason": f"源库仍有残留: {'、'.join(leftovers)}",
                }

            await self._sync_kb_stats(kb_helper=source_kb)
        except Exception as e:
            logger.error(f"[简单长期记忆] 清理源知识库失败: {e}")
            return {"ok": False, "reason": f"清理源知识库失败: {e}"}

        record = check["record"]
        record["cleaned_at"] = datetime.now(timezone.utc).isoformat()
        if self._kv_put:
            try:
                await self._kv_put(MIGRATION_SOURCE_KEY, record)
            except Exception as e:
                logger.warning(f"[简单长期记忆] 记录清理时间失败: {e}")
        return {
            "ok": True,
            "reason": "",
            "kb_name": source_kb_name,
            "memory_count": len(docs),
            "links": cleared["关联"] or 0,
            "contacts": cleared["接触记录"] or 0,
            "inbox": cleared["缓冲行"] or 0,
        }

    async def drop_migration_source_kb(self, source_kb_name: str) -> dict[str, Any]:
        """删除源知识库本身，包含 doc.db 与 index.faiss。"""
        check = await self.verify_migration_source(source_kb_name)
        if not check["ok"]:
            return {"ok": False, "reason": check["reason"]}
        source_kb = check["source_kb"]
        kb_id = source_kb.kb.kb_id
        try:
            deleted = await self.kb_mgr.delete_kb(kb_id)
        except Exception as e:
            logger.error(f"[简单长期记忆] 删除源知识库失败: {e}")
            return {"ok": False, "reason": f"删除源知识库失败: {e}"}
        if not deleted:
            return {"ok": False, "reason": f"删除知识库 {source_kb_name} 失败"}
        return {
            "ok": True,
            "reason": "",
            "kb_name": source_kb_name,
            "kb_id": kb_id,
            "memory_count": check["source_count"],
        }

    async def _finalize_rebuild(
        self,
        total: int,
        success: int,
        failed: int,
        target_kb_name: str,
        is_migration: bool,
        error: str = "",
    ) -> dict[str, Any]:
        """重建失败时安全收尾：flush 缓冲写入，路由标志由外层 finally 复位

        KV 缓存数据保留不清理，等待用户确认后手动清理。

        Returns:
            包含 "status": "interrupted" 的结果字典
        """
        logger.debug(
            "[简单长期记忆] 重建异常收尾开始: total=%s, success=%s, failed=%s, "
            "target_kb=%s, mode=%s, error_type=%s",
            total,
            success,
            failed,
            target_kb_name,
            "migration" if is_migration else "rebuild",
            type(error).__name__ if error else "unknown",
        )
        pending_flushed = await self._flush_pending_writes(drain=True)

        if self._kv_put:
            await self._kv_put("rebuild_status", "interrupted")

        logger.warning(
            f"[简单长期记忆] 重建异常终止: 总计 {total}, 成功 {success}, "
            f"失败 {failed}, 已 flush 缓冲 {pending_flushed} 条"
        )
        logger.debug(
            "[简单长期记忆] 重建异常收尾完成: status=interrupted, "
            "pending_flushed=%s, cache_retained=%s",
            pending_flushed,
            True,
        )

        return {
            "status": "interrupted",
            "total": total,
            "success": success,
            "failed": failed,
            "target_kb": target_kb_name,
            "is_migration": is_migration,
            "pending_flushed": pending_flushed,
            "error": error,
        }

    async def _flush_pending_writes(
        self, target_kb: KBHelper | None = None, *, drain: bool = False
    ) -> int:
        """处理重建期间缓冲的写入请求，语义去重后写入 KB

        Args:
            target_kb: 指定写入目标 KB（迁移未提交时使用 source KB），
            drain: 为 True 时继续处理并发新增项（失败项留待下次恢复），收尾时在锁内切回 _rebuilding

        Returns:
            成功写入的缓冲条数
        """
        async with self._flush_lock:
            async with self._pending_writes_lock:
                pending_count = len(self._pending_writes)
                if not self._pending_writes:
                    if drain:
                        self._rebuilding = False
                    logger.debug("[简单长期记忆] 缓冲写入结束: pending=0, flushed=0")
                    return 0
            logger.debug(
                "[简单长期记忆] 缓冲写入开始: pending=%s, target_kb=%s, target_kb_id=%s",
                pending_count,
                getattr(
                    getattr(target_kb or self._kb_helper, "kb", None), "kb_name", None
                ),
                getattr(
                    getattr(target_kb or self._kb_helper, "kb", None), "kb_id", None
                ),
            )

            write_kb = target_kb or self._kb_helper
            if write_kb is None:
                if drain:
                    async with self._pending_writes_lock:
                        self._rebuilding = False
                logger.warning("[简单长期记忆] 缓冲写入结束: 当前没有可写入的知识库")
                return 0
            if target_kb is None:
                await self.ensure_kb_ready()
                write_kb = self._kb_helper
                if write_kb is None:
                    return 0

            flushed = 0
            failed: list[dict[str, Any]] = []
            rounds = 0
            async with self._pending_writes_lock:
                end = len(self._pending_writes)
                batch = list(self._pending_writes)
            while True:
                batch_flushed, batch_failed = await self._write_pending_batch(
                    write_kb, batch
                )
                flushed += batch_flushed
                failed.extend(batch_failed)
                rounds += 1
                async with self._pending_writes_lock:
                    new_end = len(self._pending_writes)
                    if drain and new_end > end and rounds < PENDING_FLUSH_MAX_ROUNDS:
                        batch = list(self._pending_writes[end:new_end])
                        end = new_end
                        continue
                    self._pending_writes[:] = failed + self._pending_writes[end:]
                    remaining = len(self._pending_writes)
                    await self._persist_pending_writes_locked()
                    if drain:
                        self._rebuilding = False
                    if drain and new_end > end:
                        logger.warning(
                            "[简单长期记忆] 缓冲写入达到最大轮次: "
                            "rounds=%s, remaining=%s",
                            rounds,
                            remaining,
                        )
                    break
            logger.info(
                f"[简单长期记忆] 缓冲写入处理完成: "
                f"共写入 {flushed} 条, 待重试 {remaining} 条"
            )
            return flushed

    async def _persist_pending_writes_locked(
        self, *, require_persist: bool = False
    ) -> None:
        """在持有队列锁时持久化缓冲队列；队列为空则删除对应 KV 键。"""
        if self._pending_writes:
            if self._kv_put:
                try:
                    await self._kv_put(
                        "rebuild_pending_writes", list(self._pending_writes)
                    )
                except Exception as e:
                    logger.warning(
                        "[简单长期记忆] 持久化缓冲 KV 失败: count=%s, error_type=%s",
                        len(self._pending_writes),
                        type(e).__name__,
                    )
                    if require_persist:
                        raise
        elif self._kv_delete:
            try:
                await self._kv_delete("rebuild_pending_writes")
            except Exception as e:
                logger.warning(
                    "[简单长期记忆] 清理缓冲 KV 失败: error_type=%s",
                    type(e).__name__,
                )

    async def _write_pending_batch(
        self, write_kb: KBHelper, pending: list[dict[str, Any]]
    ) -> tuple[int, list[dict[str, Any]]]:
        """写入一批缓冲记录（不持有队列锁），返回成功条数与待重试记录。"""
        flushed = 0
        retry_pending: list[dict[str, Any]] = []

        for item in pending:
            content = item["content"]
            uri = item.get("uri", "")
            try:
                existing_doc = await self._find_uri_doc(write_kb, uri)
                if existing_doc and self._matches_uri_doc(
                    existing_doc, item, content, write_kb.kb.kb_id
                ):
                    if await self._repair_kb_document_for_vector_doc(
                        write_kb,
                        existing_doc,
                        uri,
                    ):
                        flushed += 1
                        continue
                    retry_pending.append(item)
                    continue
                if existing_doc:
                    uri = str(MemoryURI.generate(str(item["domain"])))
                    item["uri"] = uri
                    item["uri_conflict"] = True
                    logger.debug(f"[简单长期记忆] URI 冲突，已重新生成: {uri}")

                # 语义去重：召回相似记忆，高相似度则跳过
                memory_scope = normalize_memory_scope(
                    item.get("memory_scope", MemoryScope.PERSONAL)
                )
                filters: dict[str, Any] = {
                    "memory_scope": memory_scope,
                    "domain": item["domain"],
                    "is_memory_record": True,
                    "deprecated": False,
                }
                if memory_scope == MemoryScope.GLOBAL:
                    pass
                elif memory_scope == MemoryScope.GROUP:
                    filters["owner_session_id"] = item.get("owner_session_id", "")
                elif memory_scope == MemoryScope.CONVERSATION:
                    filters["umo"] = item["umo"]
                else:
                    filters["owner_user_id"] = item.get(
                        "owner_user_id", item["user_id"]
                    )
                candidates = []
                if not item.get("uri_conflict", False):
                    candidates = await write_kb.vec_db.retrieve(
                        query=content,
                        k=1,
                        metadata_filters=filters,
                    )
                if candidates and candidates[0].similarity >= SIMILARITY_THRESHOLD:
                    logger.debug(
                        f"[简单长期记忆] 缓冲写入去重跳过: {item['uri']}, "
                        f"相似度: {candidates[0].similarity:.2f}"
                    )
                    continue

                # 构建完整 metadata 并写入
                now = datetime.now(timezone.utc).isoformat()
                metadata = {
                    "user_id": item["user_id"],
                    "platform_id": item["platform_id"],
                    "sender_id": item["sender_id"],
                    "umo": item["umo"],
                    "session_type": item["session_type"],
                    "session_id": item["session_id"],
                    "created_at": now,
                    "last_recalled_at": now,
                    "recall_count": 0,
                    "compressed": False,
                    "memory_scope": item.get("memory_scope", MemoryScope.PERSONAL),
                    "owner_user_id": item.get("owner_user_id", item["user_id"]),
                    "owner_user_ids": item.get("owner_user_ids", [item["user_id"]]),
                    "owner_session_id": item.get("owner_session_id", ""),
                    "visibility": item.get("visibility", MemoryVisibility.PRIVATE),
                    "speaker_id": item.get("speaker_id", item["sender_id"]),
                    "domain": item["domain"],
                    "uri": item["uri"],
                    "version": 1,
                    "deprecated": False,
                    "memory_type": item["memory_type"],
                    "disclosure": item["disclosure"],
                    "importance": item["importance"],
                    "subject": item.get("subject", ""),
                    "entities": item.get("entities", []),
                    "topics": item.get("topics", []),
                    "memory_content": content,
                }
                for key in ("created_by", "extraction_id", "source_conversation_id"):
                    if key in item:
                        metadata[key] = item[key]

                doc_id = str(uuid.uuid4())
                metadata["kb_doc_id"] = doc_id
                metadata["kb_id"] = write_kb.kb.kb_id
                metadata["chunk_index"] = 0
                metadata["is_memory_record"] = True

                formatted_content = format_memory_content(content, metadata)
                await write_kb.vec_db.insert(
                    content=formatted_content,
                    metadata=metadata,
                    id=doc_id,
                )

                if not await self._ensure_kb_document(
                    doc_id,
                    item["uri"],
                    len(formatted_content),
                    kb_helper=write_kb,
                ):
                    retry_pending.append(item)
                    continue

                flushed += 1
                logger.debug(f"[简单长期记忆] 缓冲写入已处理: {item['uri']}")
            except Exception as e:
                logger.warning(
                    "[简单长期记忆] 缓冲写入处理失败: uri=%s, error_type=%s",
                    uri,
                    type(e).__name__,
                )
                retry_pending.append(item)

        if flushed:
            try:
                await self._sync_kb_stats(kb_helper=write_kb)
            except Exception as e:
                logger.warning(
                    "[简单长期记忆] 缓冲写入后统计同步失败: error_type=%s",
                    type(e).__name__,
                )
        logger.debug(
            "[简单长期记忆] 缓冲写入批次完成: batch=%s, flushed=%s, retry=%s",
            len(pending),
            flushed,
            len(retry_pending),
        )
        return flushed, retry_pending

    async def _list_all_kb_names(self) -> list[str]:
        """获取所有知识库名称列表"""
        try:
            kbs = await self.kb_mgr.list_kbs()
            return [kb.kb_name for kb in kbs] if kbs else []
        except Exception:
            return []

    async def clear_rebuild_cache(self) -> dict[str, bool]:
        """清理重建/迁移过程中缓存的 KV 数据

        在确认重建结果无误后调用。

        Returns:
            各 KV 键的清理结果
        """
        result: dict[str, bool] = {}
        keys = [
            "rebuild_memory_records",
            "rebuild_pending_writes",
            "rebuild_status",
            "rebuild_context",
        ]
        logger.debug(
            "[简单长期记忆] 重建缓存清理开始: keys=%s, kv_delete_available=%s",
            keys,
            bool(self._kv_delete),
        )
        for key in keys:
            try:
                if self._kv_delete:
                    await self._kv_delete(key)
                result[key] = True
            except Exception:
                result[key] = False
        logger.info(f"[简单长期记忆] 已清理重建缓存: {result}")
        logger.debug(
            "[简单长期记忆] 重建缓存清理结束: succeeded=%s, failed=%s, result=%s",
            sum(1 for ok in result.values() if ok),
            sum(1 for ok in result.values() if not ok),
            result,
        )
        return result

    def _hash_rebuild_cache_parts(self, *parts: Any) -> str:
        payload = json.dumps(
            parts,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def rebuild_cache_fingerprint(self, status: dict[str, Any]) -> str:
        """生成重建缓存确认指纹。"""
        cached = status.get("fingerprint")
        if cached:
            return str(cached)
        return self._hash_rebuild_cache_parts(
            status.get("memory_records", 0),
            status.get("pending_writes", 0),
            status.get("status"),
            status.get("source_kb"),
            status.get("target_kb"),
            status.get("is_migration"),
        )

    async def get_rebuild_cache_status(self) -> dict[str, Any]:
        """查看重建缓存的当前状态

        Returns:
            缓存状态信息
        """
        status: dict[str, Any] = {}
        if self._kv_get:
            records = await self._kv_get("rebuild_memory_records", None)
            pending = await self._kv_get("rebuild_pending_writes", None)
            rebuild_status = await self._kv_get("rebuild_status", None)
            rebuild_context = await self._kv_get("rebuild_context", None)
            status["memory_records"] = len(records) if records else 0
            status["pending_writes"] = len(pending) if pending else 0
            status["status"] = rebuild_status
            if isinstance(rebuild_context, dict):
                status["source_kb"] = rebuild_context.get("source_kb_name", "")
                status["target_kb"] = rebuild_context.get("target_kb_name", "")
                status["is_migration"] = bool(rebuild_context.get("is_migration"))
            status["fingerprint"] = self._hash_rebuild_cache_parts(
                records or [],
                pending or [],
                rebuild_status,
                rebuild_context or {},
            )
        return status
