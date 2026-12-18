"""
记忆管理器 - 封装知识库操作，通过 metadata 实现用户隔离

核心功能:
- 记忆存储 (store_memory)
- 记忆召回 (recall_memories)
- 记忆删除 (forget_memory)
- 记忆列表 (list_memories)
- 智能更新 (smart_update_memory)
"""

from __future__ import annotations

import asyncio
import hashlib
import html
import json
import math
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any
from weakref import WeakValueDictionary

from astrbot.api import logger

from .contact_index import ContactIndex, ContactObservation
from .dense_recall import retrieve_with_vector
from .kb_readiness import KBNotReadyError, KBReadiness
from .maintenance.inbox import INBOX_RETENTION_DAYS, MaintenanceInbox
from .maintenance.links import MemoryLinkManager
from .memory_protocol import (
    MemoryMetadata,
    MemoryScope,
    MemoryType,
    MemoryURI,
    MemoryVisibility,
    UMOInfo,
    build_session_id,
    build_user_id,
    format_memory_content,
    normalize_memory_scope,
    validate_owner_ids,
)
from .prompts import VALID_TOOL_DOMAINS
from .recall_utils import (
    bound_query,
    is_query_length_error,
    query_max_chars,
    recall_timeout,
)

if TYPE_CHECKING:
    from astrbot.core.knowledge_base.kb_helper import KBHelper
    from astrbot.core.knowledge_base.kb_mgr import KnowledgeBaseManager
    from astrbot.core.platform import AstrMessageEvent

# KV 存储回调类型
KVPutFn = Callable[[str, Any], Any]
KVGetFn = Callable[[str, Any], Any]
KVDeleteFn = Callable[[str], Any]


class MemoryRebuildingError(RuntimeError):
    """记忆重建进行中，拒绝需要立即一致性的管理写入。"""


def _current_platform_raw_id(platform_id: str, raw_id: str, target_label: str) -> str:
    """仅接受当前平台原始 ID 或完整当前平台前缀，拒绝完整 UMO 与空主体。"""
    if not platform_id:
        raise ValueError("当前事件缺少平台实例，无法按当前平台解析")
    hint = f"仅支持当前平台实例（{platform_id}）的原始 ID 或 {platform_id}_<ID> 格式"
    if ":" in raw_id:
        raise ValueError(f"无效的{target_label}：{hint}，不能传完整 UMO")
    prefix = f"{platform_id}_"
    if raw_id.startswith(prefix):
        raw_id = raw_id[len(prefix) :]
    if not raw_id:
        raise ValueError(f"无效的{target_label}：{hint}，前缀后不能为空")
    return raw_id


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
SCOPED_DEDUP_SIMILARITY_THRESHOLD = (
    0.9  # 自动提取落库前同归属查重阈值（与合并预筛一致）
)
PENDING_FLUSH_MAX_ROUNDS = 10  # drain 模式最多追加处理的缓冲轮次


MIGRATION_SOURCE_KEY = "migration_source"
"""迁移来源记录：两个清理命令据此核对，避免误删其它知识库。"""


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
# 允许的记忆域
_ALLOWED_DOMAINS = frozenset(
    [
        "user_profile",
        "preferences",
        "facts",
        "events",
        "context",
        "fact",
        "preference",
        "event",  # 别名支持
    ]
)

# 域别名映射
_DOMAIN_ALIASES = {
    "fact": "facts",
    "preference": "preferences",
    "event": "events",
}

# 允许的记忆类型
_ALLOWED_MEMORY_TYPES = frozenset(
    [
        MemoryType.NORMAL,
        MemoryType.PERMANENT,
        "normal",
        "permanent",
    ]
)

# 记忆类型别名映射
_MEMORY_TYPE_ALIASES = {
    "normal": MemoryType.NORMAL,
    "permanent": MemoryType.PERMANENT,
}


def _safe_parse_metadata(metadata: Any) -> dict[str, Any]:
    """安全解析 metadata，确保返回字典"""
    if isinstance(metadata, dict):
        return metadata
    if isinstance(metadata, str):
        try:
            parsed = json.loads(metadata)
            return parsed if isinstance(parsed, dict) else {}
        except (json.JSONDecodeError, TypeError):
            return {}
    return {}


def normalize_domain(domain: str) -> str:
    """标准化记忆域名称"""
    domain = (domain or "").lower().strip()
    if domain in _DOMAIN_ALIASES:
        return _DOMAIN_ALIASES[domain]
    if domain in _ALLOWED_DOMAINS:
        return domain
    return "facts"  # 默认域


def normalize_memory_type(memory_type: str) -> str:
    """标准化记忆类型"""
    memory_type = (memory_type or "").lower().strip()
    if memory_type in _MEMORY_TYPE_ALIASES:
        return _MEMORY_TYPE_ALIASES[memory_type]
    if memory_type in _ALLOWED_MEMORY_TYPES:
        return memory_type
    return MemoryType.NORMAL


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


def _read_ratio(value: Any, default: float) -> float:
    """读取 [0, 1] 比例配置，转换失败或越界时回退默认值。"""
    try:
        ratio = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return ratio if 0.0 <= ratio <= 1.0 else default


def _debug_content_summary(value: Any) -> dict[str, Any]:
    """日志只记录正文字符数和短哈希。"""
    text = str(value or "").replace("\x00", " ")
    return {
        "content_len": len(text),
        "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:12],
    }


def _debug_filter_summary(filters: dict[str, Any]) -> dict[str, Any]:
    """返回不含用户和会话标识的过滤条件摘要。"""
    return {
        "keys": sorted(filters),
        "domain": filters.get("domain", ""),
        "scope": filters.get("memory_scope", ""),
        "visibility": filters.get("visibility", ""),
        "has_owner_filter": bool(
            filters.get("owner_user_id") or filters.get("owner_session_id")
        ),
        "deprecated": filters.get("deprecated"),
    }


def _debug_memory_summary(memory: dict[str, Any]) -> dict[str, Any]:
    """返回召回或注入记忆的元数据、正文字数和短哈希。"""
    metadata = _safe_parse_metadata(memory.get("metadata", {}))
    body = (
        metadata.get("memory_content")
        or memory.get("text")
        or memory.get("content", "")
    )
    return {
        "uri": metadata.get("uri", ""),
        "scope": metadata.get("memory_scope", ""),
        "linked": bool(metadata.get("_is_linked", False)),
        "created_at": metadata.get("created_at", ""),
        "updated_at": metadata.get("updated_at", ""),
        "curated_at": metadata.get("curated_at", ""),
        "merged_from_count": len(metadata.get("merged_from", []))
        if isinstance(metadata.get("merged_from"), list)
        else 0,
        "owner_user_ids": metadata.get("owner_user_ids", []),
        "relation_types": metadata.get("_linked_relation_types", []),
        **_debug_content_summary(body),
    }


@dataclass(frozen=True, slots=True)
class MemoryClearResult:
    """全量清空结果，区分记忆删除与接触记录清理失败。"""

    memory_count: int
    contact_cleanup_failed: bool = False


class MemoryManager:
    """记忆管理器 - 封装单知识库操作，通过 metadata 实现用户隔离"""

    def __init__(
        self,
        kb_mgr: KnowledgeBaseManager,
        config: dict,
        kv_put: KVPutFn | None = None,
        kv_get: KVGetFn | None = None,
        kv_delete: KVDeleteFn | None = None,
    ):
        self.kb_mgr = kb_mgr
        self.config = config
        self._kb_helper: KBHelper | None = None
        self._kb_name: str = ""
        self._kb_health: KBReadiness | None = None
        self._rebuild_lock = asyncio.Lock()
        self._rebuild_finished = asyncio.Event()
        self._rebuild_finished.set()
        self._rebuilding = False  # 仅路由重建期间的写入缓冲
        self._active_direct_writes = 0
        self._direct_writes_idle = asyncio.Event()
        self._direct_writes_idle.set()
        self._pending_writes: list[dict[str, Any]] = []  # 重建期间暂存的写入
        self._pending_writes_lock = asyncio.Lock()
        self._flush_lock = asyncio.Lock()
        self._uri_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._purge_restore_lock = asyncio.Lock()
        # KV 持久化回调（由 Star 插件注入）
        self._kv_put = kv_put
        self._kv_get = kv_get
        self._kv_delete = kv_delete
        # 关联表管理器（connect_kb 后初始化）
        self._link_manager: MemoryLinkManager | None = None
        self._contact_index: ContactIndex | None = None
        # 后台提取缓冲表（connect_kb 后初始化；插件与后台整理共用）
        self.inbox: MaintenanceInbox | None = None
        self._last_active_memory_stats: dict[str, Any] = {}

    # ---------- public state accessors ----------
    @property
    def is_kb_connected(self) -> bool:
        """KB 是否已连接"""
        return self._kb_helper is not None

    @property
    def current_kb_name(self) -> str:
        """当前绑定的 KB 名称"""
        return self._kb_name

    @property
    def is_rebuilding(self) -> bool:
        """当前是否正在执行重建/迁移。"""
        return self._rebuild_lock.locked() or self._rebuilding

    @property
    def link_manager(self) -> MemoryLinkManager | None:
        """关联表管理器（KB 连接后可用）"""
        return self._link_manager

    async def observe_contact(self, event: AstrMessageEvent) -> bool:
        """从当前消息事件写入一条结构化接触事实。"""
        if not self._contact_index:
            return False
        if getattr(event, "event_kind", "message") == "agent_wakeup":
            return False
        try:
            parsed = UMOInfo.parse(event.unified_msg_origin)
            sender_id = str(event.get_sender_id() or "").strip()
            platform_id = parsed.platform_id or str(event.get_platform_id() or "")
            bot_id = str(event.get_self_id() or "").strip()
            if not parsed.is_valid or not sender_id or not platform_id:
                return False
            if bot_id and sender_id == bot_id:
                return False
            group = getattr(getattr(event, "message_obj", None), "group", None)
            group_id = str(event.get_group_id() or "").strip()
            item = ContactObservation(
                platform_id=platform_id,
                bot_id=bot_id[:128],
                user_id=build_user_id(platform_id, sender_id),
                umo=event.unified_msg_origin,
                session_type=parsed.session_type,
                group_id=group_id[:128],
                group_name=" ".join(
                    str(getattr(group, "group_name", "") or "").split()
                )[:120],
                sender_name=" ".join(str(event.get_sender_name() or "").split())[:120],
            )
            return await self._contact_index.observe(item)
        except Exception as e:
            logger.debug(f"[简单长期记忆] 接触事件记录失败: {e}")
            return False

    async def get_contact_summary(self, event: AstrMessageEvent) -> str:
        """返回当前用户的简短已知接触摘要。"""
        if not self._contact_index or not self.config.get("global_memory", True):
            return ""
        try:
            parsed = UMOInfo.parse(event.unified_msg_origin)
            sender_id = str(event.get_sender_id() or "").strip()
            if not parsed.is_valid or not sender_id:
                return ""
            records = await self._contact_index.list_user_records(
                platform_id=parsed.platform_id,
                bot_id=str(event.get_self_id() or ""),
                user_id=build_user_id(parsed.platform_id, sender_id),
                include_other_bots=bool(
                    self.config.get("share_contacts_across_bots", False)
                ),
                limit=4,
            )
        except Exception as e:
            logger.debug(f"[简单长期记忆] 接触摘要查询失败: {e}")
            return ""
        labels = []
        for record in records:
            if record["session_type"] == "group":
                label = record["group_name"] or record["group_id"] or "群聊"
            elif record["session_type"] == "private":
                label = "私聊"
            else:
                label = record["session_type"] or "其他会话"
            labels.append(html.escape(str(label)[:32], quote=False))
        labels = list(dict.fromkeys(labels))[:3]
        if not labels:
            return ""
        return (
            "<contact_history_info>\n"
            f"[接触记录] 当前用户曾在 {'、'.join(labels)} 与 Bot 有过对话。"
            "仅表示历史接触，不代表完整群成员关系；仅在相关时参考，不要主动复述。\n"
            "</contact_history_info>"
        )

    async def list_contact_records(
        self,
        event: AstrMessageEvent,
        *,
        scope: str,
        user_id: str = "",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """按已授权范围读取接触记录。"""
        if not self._contact_index:
            return []
        parsed = UMOInfo.parse(event.unified_msg_origin)
        if not parsed.is_valid:
            return []
        include_other_bots = bool(self.config.get("share_contacts_across_bots", False))
        bot_id = str(event.get_self_id() or "")
        if scope == "current_group":
            if not parsed.is_group:
                return []
            return await self._contact_index.list_group_records(
                platform_id=parsed.platform_id,
                bot_id=bot_id,
                umo=event.unified_msg_origin,
                include_other_bots=include_other_bots,
                limit=limit,
            )
        if scope == "self":
            sender_id = str(event.get_sender_id() or "").strip()
            target_user_id = build_user_id(parsed.platform_id, sender_id)
            umo = (
                ""
                if self.config.get("global_memory", True)
                else event.unified_msg_origin
            )
        elif scope == "user":
            target_user_id = user_id.strip()
            umo = ""
        else:
            raise ValueError(f"未知联系人范围: {scope}")
        if not target_user_id:
            return []
        return await self._contact_index.list_user_records(
            platform_id=parsed.platform_id,
            bot_id=bot_id,
            user_id=target_user_id,
            include_other_bots=include_other_bots,
            umo=umo,
            limit=limit,
        )

    @property
    def last_active_memory_stats(self) -> dict[str, Any]:
        """返回最近一次活跃记忆分页的向量加载统计。"""
        return dict(self._last_active_memory_stats)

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
        from .maintenance.purge import purge_deprecated_memories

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

    def load_pending_writes(self, records: list[dict[str, Any]]) -> None:
        """从外部恢复重建期间未落盘的写入缓冲（启动恢复用）"""
        self._pending_writes = list(records)

    def initialize(self) -> None:
        """初始化记忆管理器（仅校验配置，不连接 KB）

        Raises:
            ValueError: 知识库未配置
        """
        kb_name_raw = self.config.get("kb_name", [])
        kb_name = (
            kb_name_raw[0]
            if isinstance(kb_name_raw, list) and kb_name_raw
            else kb_name_raw
        )
        if not kb_name:
            raise ValueError("记忆知识库未配置，请在插件设置中选择一个知识库")

        self._kb_name = kb_name

    async def connect_kb(self) -> None:
        """连接知识库（需在 KB 模块就绪后调用）

        Raises:
            ValueError: 知识库不存在
        """
        kb = await self.kb_mgr.get_kb_by_name(self._kb_name)
        if not kb:
            raise ValueError(f"知识库 '{self._kb_name}' 不存在，请先在知识库管理中创建")

        self._kb_helper = kb
        self._kb_health = KBReadiness(self.kb_mgr, kb, self._kb_name)
        try:
            await self._kb_health.ensure()
        except KBNotReadyError:
            logger.warning(
                "[简单长期记忆] 知识库尚未就绪: kb=%s, state=unusable",
                self._kb_name,
            )
        self._kb_helper = self._kb_health.helper
        logger.info(f"[简单长期记忆] 已连接知识库: {self._kb_name}")

        # 通过闭包动态读取当前 vec_db，核心替换 helper 或关闭连接后自动恢复
        async def _current_vec_db():
            return await self.ensure_kb_ready()

        self._link_manager = MemoryLinkManager(_current_vec_db)
        await self._link_manager.ensure_table()

        self._contact_index = ContactIndex(_current_vec_db)
        await self._contact_index.ensure_table()

        # 后台提取缓冲表：插件采集与 Scheduler/Runner 共用同一实例
        self.inbox = MaintenanceInbox(_current_vec_db)
        await self.inbox.ensure_table()

    async def cleanup_orphan_links(self) -> int:
        """在中断重建恢复完成后清理真正缺失端点的关联。"""
        if not self._link_manager:
            return 0
        removed = await self._link_manager.cleanup_orphan_links()
        if removed:
            logger.info(f"[简单长期记忆] 已清理 {removed} 条孤儿关联")
        return removed

    @property
    def vec_db(self):
        """获取向量数据库实例；连接失效时抛出 KBNotReadyError。"""
        if not self._kb_helper or not self._kb_health:
            raise RuntimeError("记忆管理器未初始化")
        vec_db = self._kb_health.current_vec_db()
        self._kb_helper = self._kb_health.helper
        return vec_db

    async def ensure_kb_ready(self) -> Any:
        """返回可用 vec_db；核心替换 helper 或连接失效时自动恢复。"""
        if not self._kb_helper or not self._kb_health:
            raise KBNotReadyError("记忆管理器未初始化")
        vec_db = await self._kb_health.ensure()
        self._kb_helper = self._kb_health.helper
        return vec_db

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

    def _rerank_by_signal(
        self, memories: list[dict[str, Any]], query: str = ""
    ) -> list[dict[str, Any]]:
        """融合相关性（rerank_score > rrf_score > 同源 similarity）与重要性/频次/新近度/disclosure 排序。"""
        if len(memories) <= 1:
            return memories
        now = time.time()
        half_life = max(self.config.get("recall_recency_halflife_days", 14), 1) * 86400
        w_importance = self.config.get("recall_weight_importance", 0.4)
        w_frequency = self.config.get("recall_weight_frequency", 0.3)
        w_recency = self.config.get("recall_weight_recency", 0.3)
        disclosure_bonus = self.config.get("recall_disclosure_bonus", 0.25)
        relevance = self._normalized_relevance(memories)

        # 预计算 query tokens 用于 disclosure 匹配
        query_tokens: set[str] = set()
        if query and disclosure_bonus > 0:
            tokens = self._tokenize_query(query)
            if not tokens:
                tokens = [t for t in query.lower().split() if len(t) >= 2]
            query_tokens = set(tokens)

        def _score(item: tuple[int, dict[str, Any]]) -> float:
            index, mem = item
            meta = mem.get("metadata", {})
            try:
                _imp = meta.get("importance")
                _imp = 3 if _imp is None or _imp == "" else _imp
                importance = (int(float(_imp)) - 1) / 4.0
            except (ValueError, TypeError):
                importance = 0.5
            try:
                _rc = meta.get("recall_count")
                _rc = 0 if _rc is None or _rc == "" else _rc
                frequency = min(math.log1p(max(0, int(float(_rc)))) / 3.0, 1.0)
            except (ValueError, TypeError):
                frequency = 0.0
            ts_str = meta.get("last_recalled_at") or meta.get("created_at")
            recency = 0.5
            if ts_str:
                try:
                    ts = datetime.fromisoformat(
                        str(ts_str).replace("Z", "+00:00")
                    ).timestamp()
                    recency = math.exp(-max(0.0, now - ts) / half_life)
                except (ValueError, TypeError):
                    recency = 0.5
            score = (
                relevance[index]
                + w_importance * importance
                + w_frequency * frequency
                + w_recency * recency
            )
            # disclosure 匹配加成：query 关键词与 disclosure 文本有交集时加分
            if query_tokens:
                disclosure = str(meta.get("disclosure", "")).lower()
                if disclosure:
                    disc_tokens = self._tokenize_query(disclosure)
                    if not disc_tokens:
                        disc_tokens = [t for t in disclosure.split() if len(t) >= 2]
                    if query_tokens & set(disc_tokens):
                        score += disclosure_bonus
            return score

        return [mem for _, mem in sorted(enumerate(memories), key=_score, reverse=True)]

    @staticmethod
    def _normalized_relevance(memories: list[dict[str, Any]]) -> list[float]:
        """归一化候选池相关性：仅对有 rerank_score 的项 min-max，缺分项为 0.0；全部无分时回退 RRF/similarity。"""

        def _min_max(values: list[float]) -> list[float]:
            low, high = min(values), max(values)
            if high <= low:
                return [1.0] * len(values)
            return [(value - low) / (high - low) for value in values]

        reranked = [
            i for i, mem in enumerate(memories) if mem.get("rerank_score") is not None
        ]
        if not reranked:
            return (
                _min_max([float(mem.get("rrf_score") or 0.0) for mem in memories])
                if any(mem.get("rrf_score") is not None for mem in memories)
                else _min_max([float(mem.get("similarity") or 0.0) for mem in memories])
            )
        scores = _min_max([float(memories[i]["rerank_score"]) for i in reranked])
        relevance = [0.0] * len(memories)
        for i, score in zip(reranked, scores, strict=True):
            relevance[i] = score
        return relevance

    # ==================== KB 文档注册 ====================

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
        async with kb.kb_db.get_db() as session:
            async with session.begin():
                stmt = delete(KBDocument).where(col(KBDocument.doc_id).in_(doc_ids))
                await session.execute(stmt)
                await session.commit()

    async def _sync_kb_stats(self, kb_helper: KBHelper | None = None) -> None:
        """同步知识库统计数据"""
        kb = kb_helper or self._kb_helper
        await kb.kb_db.update_kb_stats(
            kb_id=kb.kb.kb_id,
            vec_db=kb.vec_db,
        )
        await kb.refresh_kb()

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

    def _build_user_filter(self, event: AstrMessageEvent) -> dict[str, Any]:
        """构建用户隔离的 metadata 过滤器

        Args:
            event: 消息事件

        Returns:
            metadata 过滤器字典
        """
        return {
            "user_id": build_user_id(event.get_platform_id(), event.get_sender_id()),
        }

    def _event_scope_ids(
        self, event: AstrMessageEvent, owner_sender_id: str | None = None
    ) -> tuple[UMOInfo, str, str]:
        parsed = UMOInfo.parse(event.unified_msg_origin)
        sender_id = owner_sender_id or event.get_sender_id()
        owner_user_id = build_user_id(parsed.platform_id, sender_id)
        owner_session_id = build_session_id(parsed.platform_id, parsed.session_id)
        return parsed, owner_user_id, owner_session_id

    def _build_owner_user_ids(
        self, platform_id: str, owner_sender_ids: list[str]
    ) -> list[str]:
        return [build_user_id(platform_id, sender_id) for sender_id in owner_sender_ids]

    def _current_owner_user_id(self, event: AstrMessageEvent) -> str:
        parsed = UMOInfo.parse(event.unified_msg_origin)
        return build_user_id(parsed.platform_id, event.get_sender_id())

    def _is_visible_shared_personal(
        self, event: AstrMessageEvent, metadata: dict[str, Any]
    ) -> bool:
        """所有读取通道使用相同的归属与共享规则。"""
        return self._is_memory_visible(event, {"metadata": metadata})

    def _filter_visible_shared_personal(
        self, event: AstrMessageEvent, memories: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        visible = []
        for memory in memories:
            metadata = _safe_parse_metadata(memory.get("metadata", {}))
            if self._is_visible_shared_personal(event, metadata):
                visible.append(memory)
        return visible

    async def _shared_personal_documents(
        self,
        event: AstrMessageEvent,
        domain: str | None = None,
        *,
        limit: int = 200,
        trace_id: str = "",
        vec_db: Any | None = None,
    ) -> list[dict[str, Any]]:
        """先按数组成员限定候选，避免其他人的记忆挤占共享检索窗口。"""
        parsed = UMOInfo.parse(event.unified_msg_origin)
        if not parsed.is_valid or not event.get_sender_id():
            return []
        if vec_db is None:
            vec_db = await self.ensure_kb_ready()
        filters = {
            "memory_scope": MemoryScope.PERSONAL,
            "visibility": MemoryVisibility.GROUP,
            "platform_id": parsed.platform_id,
            "is_memory_record": True,
            "deprecated": False,
        }
        if not self.config.get("global_memory", True):
            filters["umo"] = event.unified_msg_origin
        if domain:
            filters["domain"] = domain
        where, params = self._filters_to_sql(filters)
        params.update(owner=self._current_owner_user_id(event), limit=limit)
        try:
            from sqlalchemy import text as sa_text

            async with vec_db.document_storage.get_session() as session:
                rows = (
                    await session.execute(
                        sa_text(
                            "SELECT id, text, metadata FROM documents WHERE "
                            + where
                            + " AND json_type(metadata,'$.owner_user_ids') = 'array'"
                            + " AND EXISTS (SELECT 1 FROM json_each(metadata,'$.owner_user_ids')"
                            + " WHERE value = :owner) ORDER BY id DESC LIMIT :limit"
                        ),
                        params,
                    )
                ).all()
            logger.debug(
                "[简单长期记忆] 共享成员候选: trace_id=%s, count=%s, limit=%s",
                trace_id or "-",
                len(rows),
                limit,
            )
            return [
                {
                    "id": row.id,
                    "text": row.text,
                    "metadata": _safe_parse_metadata(row.metadata),
                }
                for row in rows
            ]
        except Exception as e:
            logger.debug(
                "[简单长期记忆] 共享成员查询失败: trace_id=%s, error_type=%s",
                trace_id or "-",
                type(e).__name__,
            )
            return []

    async def _retrieve_shared_personal(
        self,
        event: AstrMessageEvent,
        query: str,
        top_k: int,
        domain: str | None,
        trace_id: str = "",
        vec_db: Any | None = None,
    ) -> list[dict[str, Any]]:
        docs = await self._shared_personal_documents(
            event,
            domain,
            limit=self._memory_list_scan_limit(1, 200),
            trace_id=trace_id,
            vec_db=vec_db,
        )
        tokens = self._tokenize_query(query) or query.lower().split()
        for doc in docs:
            text = doc.get("text", "").lower()
            doc["similarity"] = sum(token.lower() in text for token in tokens) / max(
                len(tokens), 1
            )
        docs = [doc for doc in docs if self._is_memory_visible(event, doc)]
        ranked = sorted(
            (doc for doc in docs if doc["similarity"] > 0),
            key=lambda doc: doc["similarity"],
            reverse=True,
        )
        return self._rrf_fuse(ranked, limit=top_k)

    def _scope_filter(
        self,
        event: AstrMessageEvent,
        memory_scope: str,
        global_memory: bool | None = None,
    ) -> dict[str, Any]:
        parsed, owner_user_id, owner_session_id = self._event_scope_ids(event)
        if global_memory is None:
            global_memory = self.config.get("global_memory", True)
        scope = normalize_memory_scope(memory_scope)

        if scope == MemoryScope.GLOBAL:
            filters = {
                "memory_scope": MemoryScope.GLOBAL,
            }
        elif scope == MemoryScope.GROUP:
            filters = {
                "memory_scope": MemoryScope.GROUP,
                "owner_session_id": owner_session_id,
            }
        elif scope == MemoryScope.CONVERSATION:
            filters = {
                "memory_scope": MemoryScope.CONVERSATION,
                "umo": event.unified_msg_origin,
            }
        else:
            filters = {
                "memory_scope": MemoryScope.PERSONAL,
                "owner_user_id": owner_user_id,
            }
            if not global_memory:
                filters["umo"] = event.unified_msg_origin

        filters["is_memory_record"] = True
        filters["deprecated"] = False
        return filters

    def _build_query_filter(
        self,
        event: AstrMessageEvent | None,
        *,
        all_users: bool,
        domain: str | None = None,
        include_deprecated: bool = False,
        respect_global: bool = False,
    ) -> dict[str, Any]:
        """统一构建查询/列表/清空使用的 metadata 过滤器。

        Args:
            event: 消息事件（all_users 为 True 时可为 None）
            all_users: True 时跳过用户隔离，使用 is_memory_record 标记
            domain: 可选记忆域过滤
            include_deprecated: 为 False 时排除 deprecated=True 的记忆
            respect_global: True 时按 self.config['global_memory'] 决定是否限定 umo
        """
        if all_users:
            filters: dict[str, Any] = {"is_memory_record": True}
        else:
            if event is None:
                raise ValueError("非 all_users 模式需要传入 event")
            if respect_global:
                global_memory = self.config.get("global_memory", True)
                filters = self._scope_filter(event, MemoryScope.PERSONAL, global_memory)
            else:
                filters = self._build_user_filter(event)
        if not include_deprecated:
            filters["deprecated"] = False
        if domain:
            filters["domain"] = domain
        return filters

    def _build_memory_metadata(
        self,
        event: AstrMessageEvent,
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
        event: AstrMessageEvent,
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

            async with self._uri_lock(uri):
                existing = await self._find_uri_doc(self._kb_helper, uri)
                if existing and self._matches_uri_doc(
                    existing, metadata, content, self._kb_helper.kb.kb_id
                ):
                    logger.debug(f"[简单长期记忆] 内容重复，跳过写入: {uri}")
                    return uri
                if existing:
                    uri = str(MemoryURI.generate(domain))
                    metadata["uri"] = uri
                    logger.debug(f"[简单长期记忆] URI 冲突，已重新生成: {uri}")

                # 生成 KB 文档 ID 并关联到向量条目
                doc_id = str(uuid.uuid4())
                metadata["kb_doc_id"] = doc_id
                metadata["kb_id"] = self._kb_helper.kb.kb_id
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
    ) -> tuple[AstrMessageEvent, str | None]:
        """解析管理员写入目标事件，不修改原事件；未指定归属时保持原会话与 UMO。"""
        from .maintenance.runner import _MaintenanceEvent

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
        target_event: AstrMessageEvent,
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
            if keep_owners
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
        target_event = event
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

    async def has_any_active_memory(self, vec_db: Any | None = None) -> bool:
        """知识库中是否仍有活跃（未废弃）记忆。"""
        if vec_db is None:
            if not self._kb_helper:
                return False
            vec_db = await self.ensure_kb_ready()
        docs = await vec_db.document_storage.get_documents(
            metadata_filters={"is_memory_record": True, "deprecated": False},
            limit=1,
        )
        return bool(docs)

    async def find_scoped_duplicate(
        self,
        *,
        content: str,
        memory_scope: str,
        platform_id: str,
        session_id: str,
        umo: str,
        owner_user_id: str = "",
        owner_user_ids: list[str] | None = None,
        threshold: float = SCOPED_DEDUP_SIMILARITY_THRESHOLD,
        vec_db: Any | None = None,
    ) -> str | None:
        """按作用域和完整归属者集合查找高相似度记忆。"""
        if vec_db is None:
            if not self._kb_helper:
                return None
            vec_db = await self.ensure_kb_ready()

        required_owners = {
            str(owner).strip() for owner in (owner_user_ids or []) if str(owner).strip()
        }
        if owner_user_id:
            required_owners.add(str(owner_user_id).strip())

        filters: dict[str, Any] = {
            "is_memory_record": True,
            "deprecated": False,
            "memory_scope": memory_scope,
        }
        owner_filters: list[str | None] = [None]
        if memory_scope == MemoryScope.PERSONAL:
            if not required_owners:
                return None
            owner_filters = sorted(required_owners)
            if not self.config.get("global_memory", True):
                filters["umo"] = umo
        elif memory_scope == MemoryScope.GROUP:
            filters["owner_session_id"] = build_session_id(platform_id, session_id)
        elif memory_scope == MemoryScope.CONVERSATION:
            filters["umo"] = umo
        else:
            return None

        best_uri = None
        best_similarity = 0.0
        query_succeeded = False
        for owner in owner_filters:
            query_filters = dict(filters)
            if owner is not None:
                query_filters["owner_user_id"] = owner
            try:
                results = await vec_db.retrieve(
                    query=content,
                    k=3,
                    rerank=False,
                    metadata_filters=query_filters,
                )
                query_succeeded = True
            except Exception as e:
                logger.debug(
                    "[简单长期记忆] 提取查重检索失败（按无重复继续）: %s",
                    type(e).__name__,
                )
                continue

            for item in results or []:
                similarity = float(getattr(item, "similarity", 0) or 0)
                if similarity < threshold or similarity <= best_similarity:
                    continue
                data = getattr(item, "data", None) or {}
                metadata = _safe_parse_metadata(data.get("metadata", {}))
                uri = metadata.get("uri")
                if not uri:
                    continue

                if required_owners:
                    stored_owners = metadata.get("owner_user_ids")
                    if not isinstance(stored_owners, list):
                        stored_owners = [metadata.get("owner_user_id", "")]
                    stored_owner_set = {
                        str(owner_id).strip()
                        for owner_id in stored_owners
                        if str(owner_id).strip()
                    }
                    if not required_owners.issubset(stored_owner_set):
                        continue
                    if (
                        len(required_owners) > 1
                        and metadata.get("visibility") != MemoryVisibility.GROUP
                    ):
                        continue

                best_uri = uri
                best_similarity = similarity

        if not query_succeeded:
            return None
        return best_uri

    async def _run_recall_channel(
        self, call: Any, deadline: float, trace_id: str
    ) -> Any:
        """隔离单通道故障；同一召回共享截止时间，不重启整轮请求。"""
        try:
            return await asyncio.wait_for(
                call, timeout=max(0.001, deadline - time.monotonic())
            )
        except Exception as e:
            logger.warning(
                "[简单长期记忆] 召回通道降级: trace_id=%s, error_type=%s",
                trace_id,
                type(e).__name__,
            )
            return []

    async def _embed_recall_query(
        self,
        query: str,
        deadline: float,
        trace_id: str,
        retry_budget: list[int],
        vec_db: Any,
    ) -> Any | None:
        """整轮召回只请求一次 Embedding；失败或超时返回 None，交给本地通道兜底。"""
        try:
            provider = vec_db.embedding_provider
        except Exception as e:
            logger.warning(
                "[简单长期记忆] Embedding 不可用: trace_id=%s, error_type=%s",
                trace_id,
                type(e).__name__,
            )
            return None
        dense_query = query
        for attempt in range(2):
            try:
                vector = await asyncio.wait_for(
                    provider.get_embedding(dense_query),
                    timeout=max(0.001, (deadline - time.monotonic()) * 0.65),
                )
            except Exception as e:
                if (
                    attempt == 0
                    and retry_budget[0]
                    and len(dense_query) > 128
                    and is_query_length_error(e)
                ):
                    retry_budget[0] -= 1
                    dense_query = bound_query(
                        dense_query, max(128, len(dense_query) // 2)
                    )
                    logger.debug(
                        "[简单长期记忆] 长度超限缩短重试: trace_id=%s, chars=%s",
                        trace_id,
                        len(dense_query),
                    )
                    continue
                logger.warning(
                    "[简单长期记忆] Embedding 降级至本地检索: trace_id=%s, "
                    "error_type=%s",
                    trace_id,
                    type(e).__name__,
                )
                return None
            logger.debug(
                "[简单长期记忆] 整轮 Embedding 完成: trace_id=%s, chars=%s",
                trace_id,
                len(dense_query),
            )
            return vector
        return None

    async def recall_memories(
        self,
        event: AstrMessageEvent,
        query: str,
        domain: str | None = None,
        top_k: int | None = None,
        all_users: bool = False,
        memory_scope: str | None = None,
        bump: bool = False,
        source: str = "unspecified",
        deadline: float | None = None,
    ) -> list[dict[str, Any]]:
        """召回相关记忆（自动按用户隔离）

        Args:
            event: 消息事件
            query: 查询文本
            domain: 记忆域过滤（可选）
            top_k: 返回数量（可选，使用配置值）
            all_users: 为 True 时跳过用户过滤

        Returns:
            记忆列表，每项包含 'text' 和 'metadata'
        """
        trace_id = uuid.uuid4().hex[:8]
        started_at = time.monotonic()
        deadline = min(
            deadline or float("inf"), started_at + recall_timeout(self.config)
        )
        original_length = len(query)
        query = bound_query(query, query_max_chars(self.config))
        retry_budget = [1]
        if len(query) != original_length:
            logger.debug(
                "[简单长期记忆] 查询限长: trace_id=%s, before=%s, after=%s",
                trace_id,
                original_length,
                len(query),
            )
        if not query:
            return []
        logger.debug(
            "[简单长期记忆] 召回开始: trace_id=%s, source=%s, query=%s, "
            "domain=%s, requested_top_k=%s, all_users=%s, scope=%s, bump=%s",
            trace_id,
            source,
            _debug_content_summary(query),
            domain or "",
            top_k,
            all_users,
            memory_scope or "",
            bump,
        )
        # 池空短路：无活跃记忆时跳过全部检索通道，避免空库白烧 embedding
        try:
            vec_db = await self.ensure_kb_ready()
        except KBNotReadyError:
            vec_db = None
        if vec_db is not None and not await self._run_recall_channel(
            self.has_any_active_memory(vec_db), deadline, trace_id
        ):
            logger.debug(
                "[简单长期记忆] 召回短路: 无活跃记忆, trace_id=%s, source=%s",
                trace_id,
                source,
            )
            return []

        if top_k is None:
            top_k = self.config.get("max_memories_per_inject", 5)
        fetch_k = max(top_k, min(top_k * 3, 20))

        if all_users:
            filters = {"is_memory_record": True, "deprecated": False}
            if domain:
                filters["domain"] = domain
            if memory_scope:
                filters["memory_scope"] = memory_scope
            query_vector = await self._embed_recall_query(
                query, deadline, trace_id, retry_budget, vec_db
            )
            raw = await self._run_recall_channel(
                self._retrieve_with_filter(
                    query,
                    fetch_k,
                    filters,
                    query_vector,
                    trace_id=trace_id,
                    deadline=deadline,
                    vec_db=vec_db,
                ),
                deadline,
                trace_id,
            )
            deduped = self._dedupe_memories(raw)
            logger.debug(
                "[简单长期记忆] 召回全局过滤完成: trace_id=%s, filter=%s, "
                "raw=%s, deduped=%s, selected=%s",
                trace_id,
                _debug_filter_summary(filters),
                len(raw),
                len(deduped),
                min(len(deduped), top_k),
            )
        else:
            global_memory = self.config.get("global_memory", True)
            filters_list = self._build_recall_filters(
                event,
                global_memory=global_memory,
                domain=domain,
                memory_scope=memory_scope,
            )

            logger.debug(
                "[简单长期记忆] 召回过滤器已构建: trace_id=%s, count=%s, filters=%s",
                trace_id,
                len(filters_list),
                [_debug_filter_summary(filters) for filters in filters_list],
            )

            # 整轮共用一个查询向量：每个作用域过滤器只做 FAISS 检索，不再各自 Embedding
            query_vector = None
            if filters_list:
                query_vector = await self._embed_recall_query(
                    query, deadline, trace_id, retry_budget, vec_db
                )

            tasks = [
                self._retrieve_with_filter(
                    query,
                    fetch_k,
                    filters,
                    query_vector,
                    trace_id=trace_id,
                    event=event,
                    deadline=deadline,
                    vec_db=vec_db,
                )
                for filters in filters_list
            ]
            if memory_scope in (None, MemoryScope.PERSONAL):
                tasks.append(
                    self._retrieve_shared_personal(
                        event, query, fetch_k, domain, trace_id, vec_db=vec_db
                    )
                )
            results_list = await asyncio.gather(
                *(self._run_recall_channel(call, deadline, trace_id) for call in tasks)
            )
            channel_counts = [len(items) for items in results_list]
            combined = [item for sublist in results_list for item in sublist]
            visible = self._filter_visible_shared_personal(event, combined)
            deduped = self._dedupe_memories(visible)
            logger.debug(
                "[简单长期记忆] 召回过滤完成: trace_id=%s, per_filter=%s, "
                "combined=%s, visible=%s, visibility_dropped=%s, deduped=%s, selected=%s",
                trace_id,
                channel_counts,
                len(combined),
                len(visible),
                len(combined) - len(visible),
                len(deduped),
                min(len(deduped), top_k),
            )

        # 去重后的候选池先统一 rerank，再对整个候选池做信号加权，最后截断 top_k
        if deduped and len(deduped) > top_k and self.config.get("use_reranker", True):
            deduped = await self._apply_reranker(
                query, deduped, deadline=deadline, trace_id=trace_id
            )
        before_rerank = [
            memory.get("metadata", {}).get("uri", "") for memory in deduped[:top_k]
        ]
        memories = self._rerank_by_signal(deduped, query=query)[:top_k]
        after_rerank = [
            memory.get("metadata", {}).get("uri", "") for memory in memories
        ]
        logger.debug(
            "[简单长期记忆] 召回信号重排完成: trace_id=%s, count=%s, order_changed=%s",
            trace_id,
            len(memories),
            before_rerank != after_rerank,
        )
        # P0.1 召回反馈：仅注入路径递增 recall_count（避免 search/selftest/工具调用污染频次信号）
        if bump:
            recalled_uris = [
                m.get("metadata", {}).get("uri")
                for m in memories
                if m.get("metadata", {}).get("uri")
            ]
            await self._run_recall_channel(
                self._bump_recall_stats(recalled_uris, trace_id=trace_id),
                deadline,
                trace_id,
            )

        try:
            linked_limit = int(self.config.get("linked_memories_max", 2))
        except (TypeError, ValueError, OverflowError):
            linked_limit = 2
        if self._link_manager and not memory_scope and memories and linked_limit > 0:
            linked_domain = (
                domain if source in ("tool_recall", "tool_admin_query") else None
            )
            linked_memories = await self._run_recall_channel(
                self._inject_linked_memories(
                    memories,
                    event,
                    all_users=all_users,
                    trace_id=trace_id,
                    limit=linked_limit,
                    min_confidence=_read_ratio(
                        self.config.get("linked_min_confidence"), 0.5
                    ),
                    domain=linked_domain,
                ),
                deadline,
                trace_id,
            )
            memories.extend(linked_memories)
        if not all_users:
            memories = [m for m in memories if self._is_memory_visible(event, m)]
        logger.debug(
            "[简单长期记忆] 召回完成: trace_id=%s, source=%s, count=%s, "
            "elapsed_ms=%s, memories=%s",
            trace_id,
            source,
            len(memories),
            round((time.monotonic() - started_at) * 1000),
            [_debug_memory_summary(memory) for memory in memories],
        )
        return memories

    async def _inject_linked_memories(
        self,
        memories: list[dict[str, Any]],
        event: AstrMessageEvent,
        all_users: bool = False,
        trace_id: str = "",
        *,
        limit: int = 3,
        min_confidence: float = 0.5,
        domain: str | None = None,
    ) -> list[dict[str, Any]]:
        """从前五条主命中扩展一跳，按置信度过滤后最多补入 limit 条可见记忆，可选按域过滤。"""
        primary_uris = [m.get("metadata", {}).get("uri") or "" for m in memories]
        seed_uris = [uri for uri in primary_uris[:5] if uri]
        if not self._link_manager or not seed_uris or limit <= 0:
            return []

        limit = min(3, limit)
        linked: dict[str, dict[str, Any]] = {}
        candidates = self._link_manager.iter_recall_neighbors(
            seed_uris, primary_uris, min_confidence=min_confidence
        )
        async with aclosing(candidates):
            async for memory in candidates:
                uri = memory["metadata"]["uri"]
                if uri in linked:
                    continue
                if domain and memory["metadata"].get("domain") != domain:
                    continue
                if not all_users and not self._is_memory_visible(event, memory):
                    continue
                linked[uri] = memory
                if len(linked) == limit:
                    break

        logger.debug(
            "[简单长期记忆] 关联注入完成: trace_id=%s, primary_count=%s, injected=%s",
            trace_id or "-",
            len(primary_uris),
            len(linked),
        )
        return list(linked.values())

    async def _get_memory_by_uri(self, uri: str) -> dict[str, Any] | None:
        """通过 URI 查询单条记忆。

        使用 document_storage.get_documents() 直接查询，
        避免语义搜索的不确定性。
        """
        try:
            vec_db = await self.ensure_kb_ready()
            if not hasattr(vec_db, "document_storage"):
                logger.warning("[简单长期记忆] document_storage 不可用")
                return None

            doc_storage = vec_db.document_storage
            async with doc_storage.get_session() as session:
                from sqlalchemy import text as sa_text

                result = await session.execute(
                    sa_text(
                        "SELECT doc_id, text, metadata FROM documents "
                        "WHERE json_extract(metadata, '$.uri') = :uri "
                        "AND json_extract(metadata, '$.is_memory_record') = 1 "
                        "AND json_extract(metadata, '$.deprecated') = 0 "
                        "LIMIT 1"
                    ),
                    {"uri": uri},
                )
                row = result.first()
                if row:
                    import json

                    meta = (
                        json.loads(row.metadata)
                        if isinstance(row.metadata, str)
                        else row.metadata
                    )
                    return {
                        "doc_id": row.doc_id,
                        "content": row.text,
                        "metadata": meta,
                    }
                return None
        except Exception as e:
            logger.debug(f"[简单长期记忆] 查询记忆失败: {uri}, {e}")
            return None

    def _is_memory_visible(
        self, event: AstrMessageEvent, memory: dict[str, Any]
    ) -> bool:
        """检查记忆对当前事件是否可见。

        确保关联记忆注入时验证可见性，避免跨 scope 泄露。
        """
        meta = _safe_parse_metadata(memory.get("metadata", {}))
        parsed = UMOInfo.parse(event.unified_msg_origin)
        if not parsed.is_valid or meta.get("deprecated", False):
            return False
        scope = meta.get("memory_scope", MemoryScope.PERSONAL)
        if scope == MemoryScope.GLOBAL:
            return True
        if scope == MemoryScope.PERSONAL:
            current_user = self._current_owner_user_id(event)
            owners = meta.get("owner_user_ids", [])
            is_owner = meta.get("owner_user_id") == current_user
            if meta.get("visibility") == MemoryVisibility.GROUP:
                is_owner = is_owner or (
                    isinstance(owners, list) and current_user in owners
                )
            return is_owner and (
                self.config.get("global_memory", True)
                or meta.get("umo") == event.unified_msg_origin
            )
        if scope == MemoryScope.GROUP:
            origin = UMOInfo.parse(str(meta.get("umo") or ""))
            if not parsed.is_group or not origin.is_group:
                return False
            if origin.platform_id != parsed.platform_id:
                return False
            if meta.get("owner_session_id") == build_session_id(
                parsed.platform_id, parsed.session_id
            ):
                return True
            # 跨群共享只放行 facts 域群记忆，单数 fact 旧别名与群内偏好/事件/上下文不跨群
            if not self.config.get("share_group_across_groups", False):
                return False
            return str(meta.get("domain") or "").strip().lower() == "facts"
        if scope == MemoryScope.CONVERSATION:
            return meta.get("umo") == event.unified_msg_origin
        return False

    def _build_recall_filters(
        self,
        event: AstrMessageEvent,
        global_memory: bool,
        domain: str | None = None,
        memory_scope: str | None = None,
    ) -> list[dict[str, Any]]:
        parsed = UMOInfo.parse(event.unified_msg_origin)
        if not parsed.is_valid or (
            memory_scope == MemoryScope.GROUP and not parsed.is_group
        ):
            return []
        scopes = (
            [normalize_memory_scope(memory_scope)]
            if memory_scope
            else [MemoryScope.GLOBAL, MemoryScope.PERSONAL]
        )
        if not memory_scope:
            if parsed.session_type == "group":
                scopes.extend([MemoryScope.GROUP, MemoryScope.CONVERSATION])
            else:
                scopes.append(MemoryScope.CONVERSATION)

        filters_list = []
        for scope in scopes:
            filters = self._scope_filter(event, scope, global_memory)
            if domain:
                filters["domain"] = domain
            filters_list.append(filters)
            if (
                scope == MemoryScope.GROUP
                and parsed.is_group
                and self.config.get("share_group_across_groups", False)
            ):
                # 跨群共享预过滤与 _is_memory_visible 同边界：仅 facts 域群记忆，
                # 显式 domain 参数保持精确匹配语义
                requested_domain = str(domain).lower().strip() if domain else "facts"
                if requested_domain == "facts":
                    filters_list.append(
                        {
                            "memory_scope": MemoryScope.GROUP,
                            "platform_id": parsed.platform_id,
                            "domain": "facts",
                            "is_memory_record": True,
                            "deprecated": False,
                        }
                    )
        return filters_list

    async def _retrieve_with_filter(
        self,
        query: str,
        top_k: int,
        filters: dict[str, Any],
        query_vector: Any,
        trace_id: str = "",
        event: AstrMessageEvent | None = None,
        deadline: float | None = None,
        vec_db: Any | None = None,
    ) -> list[dict[str, Any]]:
        """单路检索：共享查询向量做稠密检索，再融合稀疏与 Disclosure 通道。"""
        started_at = time.monotonic()
        vec_db = vec_db if vec_db is not None else self.vec_db
        logger.debug(
            "[简单长期记忆] 检索通道开始: trace_id=%s, top_k=%s, filter=%s",
            trace_id or "-",
            top_k,
            _debug_filter_summary(filters),
        )
        # 稠密检索复用整轮共享向量（本阶段不 rerank，融合后再统一 rerank）
        deadline = deadline or time.monotonic() + recall_timeout(self.config)
        dense_results = []
        if query_vector is not None:
            try:
                dense_results = await asyncio.wait_for(
                    retrieve_with_vector(vec_db, query_vector, top_k, filters),
                    timeout=max(0.001, (deadline - time.monotonic()) * 0.65),
                )
            except Exception as e:
                logger.warning(
                    "[简单长期记忆] dense 降级至本地检索: trace_id=%s, error_type=%s",
                    trace_id,
                    type(e).__name__,
                )
        dense_memories: list[dict[str, Any]] = []
        for result in dense_results:
            data = result.data
            dense_memories.append(
                {
                    "text": data.get("text", ""),
                    "metadata": _safe_parse_metadata(data.get("metadata", {})),
                    "similarity": result.similarity,
                }
            )

        # P0.3 稀疏检索（FTS5）
        sparse_enabled = bool(self.config.get("recall_sparse_fusion", True))
        dense_weight = (
            _read_ratio(self.config.get("recall_dense_weight"), 0.9)
            if sparse_enabled
            else 1.0
        )
        sparse_memories: list[dict[str, Any]] = []
        if sparse_enabled and dense_weight < 1.0:
            sparse_memories = await self._sparse_retrieve(
                query, top_k, filters, trace_id=trace_id, vec_db=vec_db
            )

        # Disclosure 精确匹配通道
        disclosure_memories = await self._disclosure_retrieve(
            query, top_k, filters, trace_id=trace_id, vec_db=vec_db
        )

        # 固定 dense/sparse/disclosure 三路，空通道不偏移权重；关闭稀疏时忽略隐藏权重
        memories = self._rrf_fuse(
            dense_memories,
            sparse_memories,
            disclosure_memories,
            limit=top_k,
            weights=(dense_weight, 1.0 - dense_weight, 1.0),
        )
        if event is not None:
            memories = [m for m in memories if self._is_memory_visible(event, m)]
        logger.debug(
            "[简单长期记忆] 检索通道完成: trace_id=%s, dense=%s, sparse=%s, "
            "disclosure=%s, output=%s, elapsed_ms=%s",
            trace_id or "-",
            len(dense_memories),
            len(sparse_memories),
            len(disclosure_memories),
            len(memories),
            round((time.monotonic() - started_at) * 1000),
        )
        return memories

    async def _resolve_rerank_provider(self) -> Any:
        """每次检索实时解析 Rerank Provider，避免重载后继续调用已关闭的旧实例。"""
        kb_helper = self._kb_helper
        get_rp = getattr(kb_helper, "get_rp", None)
        if callable(get_rp):
            try:
                return await get_rp()
            except Exception as e:
                logger.debug(
                    "[简单长期记忆] 解析 rerank provider 失败，跳过重排序: error_type=%s",
                    type(e).__name__,
                )
                return None
        return getattr(self.vec_db, "rerank_provider", None)

    async def _apply_reranker(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        deadline: float,
        trace_id: str,
    ) -> list[dict[str, Any]]:
        """对去重后的候选池统一调用一次 rerank，全部结果校验通过后才原子回写 rerank_score。"""
        try:
            rerank_provider = await asyncio.wait_for(
                self._resolve_rerank_provider(),
                timeout=max(0.001, deadline - time.monotonic()),
            )
            if rerank_provider is None:
                return candidates
            docs = [m.get("text", "") for m in candidates]
            results = await asyncio.wait_for(
                rerank_provider.rerank(query, docs),
                timeout=max(0.001, (deadline - time.monotonic()) * 0.8),
            )
            scored: dict[int, float] = {}
            for result in results:
                index = result.index
                if (
                    not isinstance(index, int)
                    or isinstance(index, bool)
                    or not 0 <= index < len(candidates)
                ):
                    raise ValueError("invalid rerank index")
                score = float(result.relevance_score)
                if not math.isfinite(score):
                    raise ValueError("non-finite rerank score")
                scored[index] = score
            for index, score in scored.items():
                candidates[index]["rerank_score"] = score
        except Exception as e:
            logger.debug(
                "[简单长期记忆] rerank 降级，保留候选池: trace_id=%s, error_type=%s",
                trace_id or "-",
                type(e).__name__,
            )
            return candidates
        logger.debug(
            "[简单长期记忆] rerank 完成: trace_id=%s, candidates=%s, scored=%s",
            trace_id or "-",
            len(candidates),
            len(results),
        )
        return candidates

    async def _sparse_retrieve(
        self,
        query: str,
        top_k: int,
        filters: dict[str, Any],
        trace_id: str = "",
        vec_db: Any | None = None,
    ) -> list[dict[str, Any]]:
        """FTS5 稀疏检索（P0.3）。不可用或失败时返回空列表，调用方回退纯稠密。"""
        vec_db = vec_db if vec_db is not None else self.vec_db
        tokens = self._tokenize_query(query)
        if not tokens:
            logger.debug(
                "[简单长期记忆] 稀疏检索跳过: trace_id=%s, reason=no_tokens",
                trace_id or "-",
            )
            return []
        try:
            docs = await vec_db.document_storage.search_sparse(
                query_tokens=tokens, limit=max(top_k * 3, 20)
            )
        except Exception as e:
            logger.debug(f"[简单长期记忆] 稀疏检索失败，回退纯稠密: {e}")
            return []
        if not docs:
            return []
        out: list[dict[str, Any]] = []
        for doc in docs:
            meta = _safe_parse_metadata(doc.get("metadata", {}))
            if not self._matches_filters(meta, filters):
                continue
            out.append(
                {
                    "text": doc.get("text", ""),
                    "metadata": meta,
                    "similarity": -float(doc.get("score", 0) or 0),
                }
            )
        logger.debug(
            "[简单长期记忆] 稀疏检索完成: trace_id=%s, tokens=%s, scanned=%s, "
            "filtered_out=%s, matched=%s",
            trace_id or "-",
            len(tokens),
            len(docs),
            len(docs) - len(out),
            len(out),
        )
        return out

    def _tokenize_query(self, query: str) -> list[str]:
        """分词（依赖缓存）。AstrBot 检索依赖不可用时返回空列表。"""
        cache = getattr(self, "_sparse_tokenize", None)
        if cache is None:
            try:
                import os

                from astrbot.core.knowledge_base.retrieval import (
                    sparse_retriever as _sr,
                )
                from astrbot.core.knowledge_base.retrieval.tokenizer import (
                    load_stopwords,
                    tokenize_text,
                )

                stopwords = load_stopwords(
                    os.path.join(os.path.dirname(_sr.__file__), "hit_stopwords.txt")
                )
                self._sparse_tokenize = (tokenize_text, stopwords)
                cache = self._sparse_tokenize
            except Exception as e:
                logger.debug(f"[简单长期记忆] 稀疏检索分词依赖不可用: {e}")
                self._sparse_tokenize = False
                return []
        if cache is False:
            return []
        tokenize_text, stopwords = cache
        return tokenize_text(query, stopwords)

    @staticmethod
    def _matches_filters(metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
        """本地 metadata 过滤（稀疏检索结果不带 filter，需本地过滤）。"""
        for key, expected in filters.items():
            if key == "is_memory_record":
                if bool(metadata.get(key)) != bool(expected):
                    return False
            elif key == "deprecated":
                if bool(metadata.get(key, False)) != bool(expected):
                    return False
            elif metadata.get(key) != expected:
                return False
        return True

    @staticmethod
    def _filters_to_sql(filters: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """将 metadata_filters dict 转为参数化 SQL WHERE 子句。

        返回 (where_clause, params)，where_clause 不含 WHERE 关键字。
        """
        clauses: list[str] = []
        params: dict[str, Any] = {}
        for key, value in filters.items():
            if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_]+", key):
                raise ValueError(f"非法 metadata 过滤键: {key!r}")
            if key in ("is_memory_record", "deprecated"):
                operator = "= 1" if bool(value) else "IS NOT 1"
                clauses.append(f"json_extract(metadata,'$.{key}') {operator}")
            else:
                param_name = f"f_{key}"
                clauses.append(f"json_extract(metadata,'$.{key}') = :{param_name}")
                params[param_name] = value
        return " AND ".join(clauses) if clauses else "1=1", params

    async def _disclosure_retrieve(
        self,
        query: str,
        top_k: int,
        filters: dict[str, Any],
        trace_id: str = "",
        vec_db: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Disclosure 精确匹配检索通道。

        查找 disclosure 字段与查询关键词有交集的记忆，
        确保“当用户问 X 时”类型的触发条件不会被向量相似度漏掉。
        """
        if vec_db is None:
            if not self._kb_helper:
                return []
            vec_db = self.vec_db

        # 分词：优先用 AstrBot 分词器，不可用时 fallback 到空格分词
        query_tokens = self._tokenize_query(query)
        if not query_tokens:
            query_tokens = [t for t in query.lower().split() if len(t) >= 2]
        if not query_tokens:
            return []

        # 构建 SQL：在现有 filters 基础上追加 disclosure 非空条件
        where_clause, params = self._filters_to_sql(filters)
        where_clause += (
            " AND json_extract(metadata,'$.disclosure') IS NOT NULL"
            " AND json_extract(metadata,'$.disclosure') != ''"
        )
        # 分页扫描直到找到足够匹配或遍历完所有候选
        try:
            scan_limit = int(self.config.get("disclosure_scan_limit", 200))
        except (TypeError, ValueError):
            scan_limit = 200
        scan_limit = max(10, min(scan_limit, 5000))

        query_token_set = set(query_tokens)
        matched: list[dict[str, Any]] = []
        target_matches = min(top_k * 2, 10)
        page_size = min(scan_limit, 200)
        offset = 0

        try:
            doc_storage = vec_db.document_storage
            async with doc_storage.get_session() as session:
                from sqlalchemy import text as sa_text

                while offset < scan_limit and len(matched) < target_matches:
                    batch_limit = min(page_size, scan_limit - offset)
                    rows = (
                        await session.execute(
                            sa_text(
                                f"SELECT text, metadata FROM documents "
                                f"WHERE {where_clause} "
                                "ORDER BY json_extract(metadata,'$.created_at') DESC "
                                "LIMIT :batch_lim OFFSET :batch_off"
                            ),
                            {**params, "batch_lim": batch_limit, "batch_off": offset},
                        )
                    ).all()
                    if not rows:
                        break
                    offset += len(rows)

                    for row in rows:
                        meta = _safe_parse_metadata(getattr(row, "metadata", {}) or {})
                        disclosure = str(meta.get("disclosure", "")).lower()
                        if not disclosure:
                            continue
                        disc_tokens = self._tokenize_query(disclosure)
                        if not disc_tokens:
                            disc_tokens = [t for t in disclosure.split() if len(t) >= 2]
                        if query_token_set & set(disc_tokens):
                            matched.append(
                                {
                                    "text": getattr(row, "text", "") or "",
                                    "metadata": meta,
                                    "similarity": 0.0,
                                }
                            )
                            if len(matched) >= target_matches:
                                break
        except Exception as e:
            logger.debug(f"[简单长期记忆] disclosure 检索失败: {e}")
            return []

        logger.debug(
            "[简单长期记忆] disclosure 检索完成: trace_id=%s, tokens=%s, "
            "scanned=%s, scan_limit=%s, target=%s, matched=%s",
            trace_id or "-",
            len(query_tokens),
            offset,
            scan_limit,
            target_matches,
            len(matched),
        )
        return matched

    def _rrf_fuse(
        self,
        *channels: list[dict[str, Any]],
        k: int = 60,
        limit: int = 20,
        weights: Sequence[float] | None = None,
    ) -> list[dict[str, Any]]:
        """按权重融合多路检索结果：score(doc) = sum(weight_i / (k + rank_i))，rank 从 1 开始。

        保留原始 similarity，融合分独立写入 rrf_score。
        """
        if weights is None:
            channel_weights = (1.0,) * len(channels)
        else:
            channel_weights = weights

        scores: dict[str, float] = {}
        mem_by_uri: dict[str, dict[str, Any]] = {}

        for channel, weight in zip(channels, channel_weights, strict=True):
            if weight <= 0:
                continue
            for rank, mem in enumerate(channel, start=1):
                uri = mem.get("metadata", {}).get("uri") or mem.get("text", "")
                if not uri:
                    continue
                scores[uri] = scores.get(uri, 0.0) + weight / (k + rank)
                mem_by_uri.setdefault(uri, mem)
        ordered = sorted(scores, key=lambda u: scores[u], reverse=True)[:limit]
        fused: list[dict[str, Any]] = []
        for uri in ordered:
            mem = mem_by_uri.get(uri)
            if mem:
                # 保留原始 similarity（dense cosine / sparse 负分），RRF 分独立存放；
                # 勿覆盖 similarity，否则 smart_update_memory 的 0.85 阈值失效
                fused.append({**mem, "rrf_score": scores[uri]})
        return fused

    def _dedupe_memories(self, memories: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """按 URI 去重并累加各路 rrf_score，同分保持首次出现的稳定顺序。"""
        merged: dict[str, dict[str, Any]] = {}
        for mem in memories:
            metadata = mem.get("metadata", {})
            key = metadata.get("uri") or mem.get("text", "")
            if not key:
                continue
            if key in merged:
                existing = merged[key]
                if "rrf_score" in mem or "rrf_score" in existing:
                    existing["rrf_score"] = existing.get("rrf_score", 0.0) + mem.get(
                        "rrf_score", 0.0
                    )
                continue
            merged[key] = dict(mem)
        return sorted(
            merged.values(),
            key=lambda m: m.get("rrf_score", 0.0),
            reverse=True,
        )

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
        fingerprint_items: list[dict[str, str]] = []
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

    async def list_memories(
        self,
        event: AstrMessageEvent,
        domain: str | None = None,
        page: int = 1,
        page_size: int = 10,
        all_users: bool = False,
    ) -> tuple[list[dict[str, Any]], int, bool]:
        """列出用户的记忆（分页）

        Args:
            event: 消息事件
            domain: 记忆域过滤（可选）
            page: 页码（从 1 开始）
            page_size: 每页数量
            all_users: 为 True 时跳过用户过滤

        Returns:
            (记忆列表, 总数, 总数是否被扫描上限截断)
        """
        truncated = False
        vec_db = await self.ensure_kb_ready()
        if all_users:
            filters: dict[str, Any] = {
                "is_memory_record": True,
                "deprecated": False,
            }
            if domain:
                filters["domain"] = domain
            total = await vec_db.count_documents(metadata_filter=filters)
            offset = (page - 1) * page_size
            docs = await vec_db.document_storage.get_documents(
                metadata_filters=filters,
                offset=offset,
                limit=page_size,
            )
        else:
            docs, total, truncated = await self._list_visible_user_documents(
                event, domain, page=page, page_size=page_size
            )

        memories = []
        for doc in docs:
            metadata = _safe_parse_metadata(doc.get("metadata", {}))

            memories.append(
                {
                    "text": doc.get("text", ""),
                    "metadata": metadata,
                }
            )

        return memories, total, truncated

    async def _list_visible_user_documents(
        self,
        event: AstrMessageEvent,
        domain: str | None = None,
        *,
        page: int = 1,
        page_size: int = 10,
    ) -> tuple[list[dict[str, Any]], int, bool]:
        scan_limit = self._memory_list_scan_limit(page, page_size)
        await self.ensure_kb_ready()
        source_filters = self._build_recall_filters(
            event, self.config.get("global_memory", True), domain=domain
        )

        docs_by_source = await asyncio.gather(
            *(
                self.vec_db.document_storage.get_documents(
                    metadata_filters=filters,
                    limit=scan_limit + 1,
                )
                for filters in source_filters
            )
        )

        docs_by_source.append(
            await self._shared_personal_documents(event, domain, limit=scan_limit + 1)
        )
        visible = []
        seen = set()
        scanned_all_sources = True
        for docs in docs_by_source:
            if len(docs) > scan_limit:
                scanned_all_sources = False
            for doc in docs[:scan_limit]:
                metadata = _safe_parse_metadata(doc.get("metadata", {}))
                if not self._is_visible_shared_personal(event, metadata):
                    continue
                uri = metadata.get("uri") or doc.get("text", "")
                if uri in seen:
                    continue
                visible.append(doc)
                seen.add(uri)

        truncated = not scanned_all_sources
        total = len(visible) if not truncated else max(len(visible), scan_limit + 1)
        offset = (page - 1) * page_size
        return visible[offset : offset + page_size], total, truncated

    def _memory_list_scan_limit(self, page: int, page_size: int) -> int:
        try:
            configured = int(self.config.get("max_memory_list_scan", 200))
        except (TypeError, ValueError):
            configured = 200
        configured = max(1, configured)
        needed = max(1, page) * max(1, page_size)
        return min(configured, needed)

    _ADMIN_QUERY_FILTERS = frozenset(
        {"memory_scope", "domain", "owner_user_id", "deprecated"}
    )

    async def query_memories_admin(
        self,
        event: AstrMessageEvent,
        *,
        filters: dict[str, Any] | None = None,
        page: int = 1,
        page_size: int = 10,
        keyword: str = "",
    ) -> tuple[list[dict[str, Any]], int]:
        """管理员全库分页查询，支持归属/作用域/域/废弃状态与正文字面包含。"""
        if not event.is_admin():
            raise PermissionError("administrator permission required")
        if (
            isinstance(page, bool)
            or isinstance(page_size, bool)
            or not isinstance(page, int)
            or not isinstance(page_size, int)
            or page < 1
            or not 1 <= page_size <= 100
        ):
            raise ValueError(
                "page must be an integer >= 1 and page_size must be between 1 and 100"
            )
        filters = dict(filters or {})
        unknown = set(filters) - self._ADMIN_QUERY_FILTERS
        if unknown:
            raise ValueError(f"unsupported admin query filters: {sorted(unknown)}")
        scope = filters.get("memory_scope")
        if scope is not None and scope not in {
            MemoryScope.GLOBAL,
            MemoryScope.PERSONAL,
            MemoryScope.GROUP,
            MemoryScope.CONVERSATION,
        }:
            raise ValueError(f"invalid memory_scope: {scope}")
        domain = filters.get("domain")
        if domain is not None and (not isinstance(domain, str) or not domain.strip()):
            raise ValueError("domain must be a non-empty string")
        owner = filters.get("owner_user_id")
        if owner is not None and (not isinstance(owner, str) or not owner.strip()):
            raise ValueError("owner_user_id must be a non-empty string")

        await self.ensure_kb_ready()
        sql_filters: dict[str, Any] = {
            "is_memory_record": True,
            "deprecated": bool(filters.get("deprecated", False)),
        }
        for key in ("memory_scope", "domain"):
            if filters.get(key) is not None:
                sql_filters[key] = filters[key]
        where, params = self._filters_to_sql(sql_filters)
        if owner is not None:
            where += (
                " AND (json_extract(metadata,'$.owner_user_id') = :owner_user_id"
                " OR (COALESCE(json_extract(metadata,'$.owner_user_id'), '') = ''"
                " AND json_extract(metadata,'$.user_id') = :owner_user_id)"
                " OR (json_type(metadata,'$.owner_user_ids') = 'array'"
                " AND EXISTS (SELECT 1 FROM json_each(metadata,'$.owner_user_ids')"
                " WHERE value = :owner_user_id)))"
            )
            params["owner_user_id"] = owner.strip()
        keyword = str(keyword or "").strip()
        if keyword:
            escaped = (
                keyword.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            )
            where += (
                " AND COALESCE(NULLIF(json_extract(metadata,'$.memory_content'), ''),"
                " text) LIKE :keyword ESCAPE '\\'"
            )
            params["keyword"] = f"%{escaped}%"

        from sqlalchemy import text as sa_text

        offset = (page - 1) * page_size
        doc_storage = self.vec_db.document_storage
        async with doc_storage.get_session() as session:
            total = int(
                (
                    await session.execute(
                        sa_text(f"SELECT COUNT(*) FROM documents WHERE {where}"),
                        params,
                    )
                ).scalar_one()
            )
            if total == 0 or offset >= total:
                return [], total
            rows = (
                await session.execute(
                    sa_text(
                        f"SELECT text, metadata FROM documents WHERE {where} "
                        "ORDER BY id DESC LIMIT :limit OFFSET :offset"
                    ),
                    {**params, "limit": page_size, "offset": offset},
                )
            ).all()
        memories = [
            {
                "text": row.text or "",
                "metadata": _safe_parse_metadata(row.metadata),
            }
            for row in rows
        ]
        return memories, total

    async def get_memory_by_uri(
        self,
        event: AstrMessageEvent,
        uri: str,
        *,
        all_users: bool = False,
    ) -> dict[str, Any] | None:
        """通过 URI 查询当前用户或管理员可见的活跃记忆。"""
        await self.ensure_kb_ready()
        if all_users:
            filters: dict[str, Any] = {
                "uri": uri,
                "is_memory_record": True,
                "deprecated": False,
            }
        else:
            filters = self._build_user_filter(event)
            filters["uri"] = uri

        docs = await self.vec_db.document_storage.get_documents(
            metadata_filters=filters,
            limit=1,
        )
        if not docs:
            return None

        doc = docs[0]
        metadata = _safe_parse_metadata(doc.get("metadata", {}))
        return {
            "text": doc.get("text", ""),
            "metadata": metadata,
        }

    async def get_memories_by_uris(
        self,
        uris: Sequence[str],
        *,
        include_deprecated: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """按 URI 批量读取记忆记录（供审核详情与关联预览展示完整内容）。"""
        if not self._kb_helper:
            return {}
        await self.ensure_kb_ready()
        ordered_uris: list[str] = []
        seen: set[str] = set()
        for raw_uri in uris:
            uri = str(raw_uri or "").strip()
            if uri and uri not in seen:
                seen.add(uri)
                ordered_uris.append(uri)
        if not ordered_uris:
            return {}

        rows: list[tuple[str, Any]] = []
        doc_storage = self.vec_db.document_storage
        if (
            hasattr(doc_storage, "get_session")
            and getattr(doc_storage, "engine", None) is not None
        ):
            from sqlalchemy import text as sa_text

            chunk_size = 100
            async with doc_storage.get_session() as session:
                for start in range(0, len(ordered_uris), chunk_size):
                    batch = ordered_uris[start : start + chunk_size]
                    placeholders = ", ".join(f":u{i}" for i in range(len(batch)))
                    params = {f"u{i}": value for i, value in enumerate(batch)}
                    sql = sa_text(
                        "SELECT text, metadata FROM documents "
                        "WHERE json_extract(metadata, '$.is_memory_record') = 1 "
                        f"AND json_extract(metadata, '$.uri') IN ({placeholders})"
                    )
                    result = await session.execute(sql, params)
                    rows.extend((row[0], row[1]) for row in result.fetchall())
        else:
            for uri in ordered_uris:
                docs = await doc_storage.get_documents(
                    metadata_filters={"uri": uri, "is_memory_record": True},
                    limit=5,
                )
                rows.extend(
                    (doc.get("text", ""), doc.get("metadata", {})) for doc in docs
                )

        resolved: dict[str, dict[str, Any]] = {}
        for text, raw_metadata in rows:
            metadata = _safe_parse_metadata(raw_metadata)
            uri = str(metadata.get("uri") or "").strip()
            if not uri:
                continue
            is_deprecated = bool(metadata.get("deprecated", False))
            if not include_deprecated and is_deprecated:
                continue
            existing = resolved.get(uri)
            if existing is not None:
                # 同 URI 同时存在新旧记录时，优先展示活跃记忆
                existing_deprecated = bool(
                    existing["metadata"].get("deprecated", False)
                )
                if not existing_deprecated or is_deprecated:
                    continue
            content = str(metadata.get("memory_content") or "").strip()
            if not content:
                content = self._memory_content_from_text(str(text or ""), metadata)
            resolved[uri] = {
                "uri": uri,
                "content": content,
                "text": str(text or ""),
                "metadata": metadata,
            }
        return resolved

    async def _visible_detail_edges(
        self,
        event: AstrMessageEvent,
        edges: list[dict[str, Any]],
        *,
        peer_key: str,
        is_admin: bool,
    ) -> list[dict[str, Any]]:
        """按调用者可见性过滤一跳关联，不可见端点不返回任何信息。"""
        peers = await self.get_memories_by_uris(
            [edge[peer_key] for edge in edges], include_deprecated=is_admin
        )
        visible: list[dict[str, Any]] = []
        for edge in edges:
            peer_uri = edge[peer_key]
            peer = peers.get(peer_uri)
            if peer is None or (
                not is_admin and not self._is_memory_visible(event, peer)
            ):
                continue
            visible.append(
                {
                    "peer_uri": peer_uri,
                    "relation_type": edge["relation_type"],
                    "confidence": float(edge.get("confidence") or 0.0),
                    "reason": edge.get("reason") or "",
                    "peer_deprecated": bool(peer["metadata"].get("deprecated", False)),
                }
            )
        return visible

    async def get_memory_detail(
        self, event: AstrMessageEvent, uri: str
    ) -> dict[str, Any] | None:
        """读取单条记忆详情与双向一跳关联；普通用户可查看本人已废弃 personal 以便恢复。"""
        uri = str(uri or "").strip()
        if not uri:
            return None
        is_admin = event.is_admin()
        records = await self.get_memories_by_uris([uri], include_deprecated=True)
        memory = records.get(uri)
        if memory is None:
            return None
        if not is_admin and not self._is_memory_visible(event, memory):
            meta = memory["metadata"]
            if not (
                meta.get("deprecated") and self._can_user_mutate_personal(event, meta)
            ):
                return None

        outgoing: list[dict[str, Any]] = []
        incoming: list[dict[str, Any]] = []
        if self._link_manager is not None:
            raw_outgoing, raw_incoming = await asyncio.gather(
                self._link_manager.get_links_for_uri(
                    uri, injectable_only=False, limit=0
                ),
                self._link_manager.get_links_to_uri(
                    uri, injectable_only=False, limit=0
                ),
            )
            outgoing, incoming = await asyncio.gather(
                self._visible_detail_edges(
                    event, raw_outgoing, peer_key="target_uri", is_admin=is_admin
                ),
                self._visible_detail_edges(
                    event, raw_incoming, peer_key="source_uri", is_admin=is_admin
                ),
            )
        return {"memory": memory, "outgoing": outgoing, "incoming": incoming}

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
        if self.inbox is not None:
            inbox_backlog, inbox_oldest_at = await self.inbox.backlog()
        return {
            "deprecated": deprecated,
            "links": links,
            "inbox_backlog": inbox_backlog,
            "inbox_oldest_at": inbox_oldest_at or "",
        }

    @staticmethod
    def _prepare_faiss_index(faiss_index: Any) -> dict[str, Any]:
        """准备 FAISS 索引及外部 doc ID 到内部 position 的映射。"""
        if faiss_index is None:
            return {"mode": "index_unavailable", "error": "index is None"}
        try:
            import faiss
        except Exception as exc:
            return {
                "mode": "faiss_unavailable",
                "error": f"{type(exc).__name__}: {exc}",
            }

        index_type = type(faiss_index).__name__
        common = {
            "faiss": faiss,
            "index_type": index_type,
            "ntotal": int(getattr(faiss_index, "ntotal", 0) or 0),
        }
        if not (hasattr(faiss_index, "id_map") and hasattr(faiss_index, "index")):
            return {**common, "mode": "direct"}

        try:
            external_ids = faiss.vector_to_array(faiss_index.id_map)
            positions: dict[int, int] = {}
            duplicate_ids = 0
            for position, external_id in enumerate(external_ids.tolist()):
                key = int(external_id)
                if key in positions:
                    duplicate_ids += 1
                    continue
                positions[key] = position
            return {
                **common,
                "mode": "id_map",
                "positions": positions,
                "duplicate_ids": duplicate_ids,
            }
        except Exception as exc:
            return {
                **common,
                "mode": "index_unavailable",
                "error": f"{type(exc).__name__}: {exc}",
            }

    @staticmethod
    def _reconstruct_faiss_vector(
        faiss_index: Any,
        doc_int_id: int,
        prepared: dict[str, Any],
    ) -> tuple[list[float] | None, str, str]:
        """按 FAISS 索引类型重建单条向量并返回诊断状态。"""
        mode = prepared.get("mode")
        if mode in {"index_unavailable", "faiss_unavailable"}:
            return None, mode, str(prepared.get("error", ""))
        try:
            if mode == "id_map":
                position = prepared.get("positions", {}).get(int(doc_int_id))
                if position is None:
                    return None, "id_not_found", f"doc_id={doc_int_id}"
                base_index = prepared["faiss"].downcast_index(faiss_index.index)
                vector = base_index.reconstruct(int(position))
            else:
                vector = faiss_index.reconstruct(int(doc_int_id))
            import numpy as np

            values = np.asarray(vector, dtype=np.float32).reshape(-1)
            if values.size == 0:
                return None, "invalid_vector", "empty vector"
            if not np.all(np.isfinite(values)):
                return None, "invalid_vector", "non-finite value"
            return values.tolist(), "ok", ""
        except Exception as exc:
            return None, "reconstruct_error", f"{type(exc).__name__}: {exc}"

    async def get_all_active_memories(
        self,
        owner_filter: dict[str, Any] | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """拉取活跃记忆（后台整理用，无 event 场景，支持分页）

        Args:
            owner_filter: 限定用户范围（如 {"user_id": "xxx"}），None 表示全部
            limit: 每页条数
            offset: 分页偏移

        Returns:
            记忆列表，每条包含 uri / content / metadata
        """
        filters: dict[str, Any] = {
            "is_memory_record": True,
            "deprecated": False,
        }
        if owner_filter:
            filters.update(owner_filter)

        await self.ensure_kb_ready()
        stats: dict[str, Any] = {
            "offset": offset,
            "limit": limit,
            "documents": 0,
            "vectors_loaded": 0,
            "vectors_missing": 0,
            "missing_by_reason": {},
        }
        try:
            docs = await self.vec_db.document_storage.get_documents(
                metadata_filters=filters,
                limit=limit,
                offset=offset,
            )
            stats["documents"] = len(docs)
            embedding_storage = getattr(self.vec_db, "embedding_storage", None)
            faiss_index = (
                getattr(embedding_storage, "index", None)
                if embedding_storage is not None
                else None
            )
            prepared = self._prepare_faiss_index(faiss_index)
            stats.update(
                {
                    "index_type": prepared.get("index_type", ""),
                    "index_mode": prepared.get("mode", "index_unavailable"),
                    "index_ntotal": prepared.get("ntotal", 0),
                    "index_duplicate_ids": prepared.get("duplicate_ids", 0),
                }
            )

            memories = []
            for doc in docs:
                metadata = _safe_parse_metadata(doc.get("metadata", {}))
                vector = None
                doc_int_id = doc.get("id")
                if doc_int_id is None:
                    status, detail = "document_id_missing", "document id is None"
                else:
                    vector, status, detail = self._reconstruct_faiss_vector(
                        faiss_index, int(doc_int_id), prepared
                    )
                if vector is None:
                    stats["vectors_missing"] += 1
                    missing = stats["missing_by_reason"]
                    missing[status] = missing.get(status, 0) + 1
                    logger.debug(
                        "[简单长期记忆] 活跃记忆向量不可用: doc_id=%s, status=%s, detail=%s",
                        doc_int_id,
                        status,
                        detail,
                    )
                else:
                    stats["vectors_loaded"] += 1
                memories.append(
                    {
                        "uri": metadata.get("uri", ""),
                        "content": doc.get("text", ""),
                        "metadata": metadata,
                        "vector": vector,
                    }
                )
            self._last_active_memory_stats = stats
            logger.debug(
                "[简单长期记忆] 活跃记忆分页完成: filters=%s, stats=%s",
                filters,
                stats,
            )
            return memories
        except Exception as exc:
            stats["error"] = f"{type(exc).__name__}: {exc}"
            self._last_active_memory_stats = stats
            logger.exception(
                "[简单长期记忆] 拉取活跃记忆失败: filters=%s, stats=%s",
                filters,
                stats,
            )
            return []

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
        try:
            # 0. 预验证：所有源必须存在且未 deprecated，否则不做任何修改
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
                "deprecated": False,
                "merged_from": source_uris,
                "merged_reason": reason,
            }

            # 写入新记忆（通过 vec_db.insert 自动生成 embedding）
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

    async def count_kb_memory_records_by_name(self, kb_name: str) -> int:
        """统计指定知识库中的插件记忆记录数。"""
        kb = await self.kb_mgr.get_kb_by_name(kb_name)
        if not kb:
            return 0
        return await kb.vec_db.count_documents(
            metadata_filter={"is_memory_record": True, "kb_id": kb.kb.kb_id}
        )

    async def kb_exists(self, kb_name: str) -> bool:
        """检查知识库是否存在。"""
        return bool(await self.kb_mgr.get_kb_by_name(kb_name))

    async def get_kb_id_by_name(self, kb_name: str | None) -> str:
        """按知识库名称获取稳定 KB ID。"""
        if not kb_name:
            return ""
        kb = await self.kb_mgr.get_kb_by_name(kb_name)
        return kb.kb.kb_id if kb else ""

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
        if not target_kb:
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
                target_kb = await self.kb_mgr.get_kb_by_name(target_kb_name)
                if not target_kb:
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
                        record_key = metadata.get("kb_doc_id") or metadata.get("uri")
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
            if count != expected[name]:
                raise RuntimeError(
                    f"复制{name}失败: 需要 {expected[name]} 条, 实际 {count}"
                )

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
        if not source_kb:
            return {"ok": False, "reason": f"源知识库 {source_kb_name} 不存在"}
        if source_kb.kb.kb_id == self._kb_helper.kb.kb_id:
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
        if str(record.get("target_kb_id", "")) != self._kb_helper.kb.kb_id:
            return {
                "ok": False,
                "reason": (
                    f"当前知识库 {self._kb_name} 与迁移记录中的目标 ID 不一致，"
                    "请重新迁移"
                ),
            }
        source_uris = await self._collect_memory_uris(source_kb)
        target_uris = await self._collect_memory_uris(self._kb_helper)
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
            if not write_kb:
                if drain:
                    async with self._pending_writes_lock:
                        self._rebuilding = False
                logger.warning("[简单长期记忆] 缓冲写入结束: 当前没有可写入的知识库")
                return 0
            if target_kb is None:
                await self.ensure_kb_ready()
                write_kb = self._kb_helper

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
                for key in ("created_by", "extraction_id"):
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
