"""召回检索、权限过滤与多路排序。"""

from __future__ import annotations

import asyncio
import math
import re
import time
import uuid
from collections.abc import Sequence
from contextlib import aclosing
from datetime import datetime
from typing import TYPE_CHECKING, Any

from astrbot.api import logger
from astrbot.core.db.vec_db.base import Result

from .kb_readiness import KBNotReadyError
from .protocol import (
    MemoryMetadata,
    MemoryScope,
    MemoryVisibility,
    UMOInfo,
    _debug_content_summary,
    _debug_filter_summary,
    _debug_memory_summary,
    _safe_parse_metadata,
    build_session_id,
    normalize_memory_scope,
)

if TYPE_CHECKING:
    from astrbot.api.event import AstrMessageEvent
    from astrbot.core.db.vec_db.faiss_impl.vec_db import FaissVecDB
    from astrbot.core.knowledge_base.kb_helper import KBHelper

    from ..maintenance.links import MemoryLinkManager
    from .contact_index import ContactIndex


DEFAULT_QUERY_MAX_CHARS = 1200
DEFAULT_RECALL_TIMEOUT = 12


def query_max_chars(config: dict[str, Any]) -> int:
    try:
        value = int(config.get("recall_query_max_chars", DEFAULT_QUERY_MAX_CHARS))
    except (TypeError, ValueError):
        value = DEFAULT_QUERY_MAX_CHARS
    return max(128, min(value, 2048))


def recall_timeout(config: dict[str, Any]) -> int:
    try:
        value = int(config.get("recall_timeout_seconds", DEFAULT_RECALL_TIMEOUT))
    except (TypeError, ValueError):
        value = DEFAULT_RECALL_TIMEOUT
    return max(2, min(value, 30))


def bound_query(query: str, limit: int = DEFAULT_QUERY_MAX_CHARS) -> str:
    return query[:limit].strip()


def is_query_length_error(error: Exception) -> bool:
    """只识别明确的输入长度超限，认证/限流/连接失败均不重试。"""
    status = getattr(error, "status_code", None)
    if status not in (None, 400, 413, 422):
        return False
    text = str(error).lower()
    return bool(
        "context_length_exceeded" in text
        or re.search(r"input.{0,80}tokens.{0,40}exceed", text)
        or re.search(r"maximum context length.{0,100}(tokens|exceed)", text)
        or re.search(r"(query|input).{0,30}(too long|max_length)", text)
    )


DEFAULT_FETCH_K = 20
"""与 FaissVecDB.retrieve 的 fetch_k 默认值一致：带 metadata 过滤时先取这么多候选。"""


async def retrieve_with_vector(
    vec_db: Any,
    vector: Any,
    k: int,
    metadata_filters: dict[str, Any] | None = None,
) -> list[Result]:
    """复用查询向量检索，FAISS 搜索、元数据过滤、排序与截断与 core 保持一致。"""
    scores, indices = await vec_db.embedding_storage.search(
        vector=vector,
        k=DEFAULT_FETCH_K if metadata_filters else k,
    )
    if len(indices[0]) == 0 or indices[0][0] == -1:
        return []
    similarities = 1.0 - (scores[0] / 2.0)
    fetched_docs = await vec_db.document_storage.get_documents(
        metadata_filters=metadata_filters or {},
        ids=indices[0],
        limit=None,
    )
    if not fetched_docs:
        return []
    positions = {doc["id"]: index for index, doc in enumerate(fetched_docs)}
    results: list[Result] = []
    for rank, doc_id in enumerate(indices[0]):
        position = positions.get(doc_id)
        if position is None:
            continue
        results.append(
            Result(similarity=float(similarities[rank]), data=fetched_docs[position])
        )
    return results[:k]


SCOPED_DEDUP_SIMILARITY_THRESHOLD = (
    0.9  # 自动提取落库前同归属查重阈值（与合并预筛一致）
)


def _read_ratio(value: Any, default: float) -> float:
    """读取 [0, 1] 比例配置，转换失败或越界时回退默认值。"""
    try:
        ratio = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return ratio if 0.0 <= ratio <= 1.0 else default


class RecallMixin:
    """召回检索、权限过滤与多路排序。"""

    if TYPE_CHECKING:
        config: dict[str, Any]
        _kb_helper: KBHelper | None
        _link_manager: MemoryLinkManager | None
        _contact_index: ContactIndex | None
        vec_db: FaissVecDB

        async def ensure_kb_ready(self) -> FaissVecDB: ...

        def _build_user_filter(self, event: AstrMessageEvent) -> dict[str, Any]: ...

        def _event_scope_ids(
            self, event: AstrMessageEvent, owner_sender_id: str | None = None
        ) -> tuple[UMOInfo, str, str]: ...

        def _current_owner_user_id(self, event: AstrMessageEvent) -> str: ...

        async def _bump_recall_stats(
            self, uris: list[str], trace_id: str = ""
        ) -> int: ...

        def _memory_content_from_text(
            self,
            text: str,
            metadata: MemoryMetadata | dict[str, Any] | None = None,
        ) -> str: ...

        def _can_user_mutate_personal(
            self, event: AstrMessageEvent, metadata: dict[str, Any]
        ) -> bool: ...

    def _rerank_by_signal(
        self,
        memories: list[dict[str, Any]],
        query: str = "",
        tokens: list[str] | None = None,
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
            if tokens is None:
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
        filters: dict[str, Any] = {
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
        tokens: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        docs = await self._shared_personal_documents(
            event,
            domain,
            limit=self._memory_list_scan_limit(1, 200),
            trace_id=trace_id,
            vec_db=vec_db,
        )
        if tokens is None:
            tokens = self._tokenize_query(query, vec_db=vec_db)
        tokens = tokens or query.lower().split()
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
            filters: dict[str, Any] = {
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

    async def has_any_active_memory(self, vec_db: Any | None = None) -> bool:
        """知识库中是否仍有活跃（未废弃）记忆。"""
        from sqlalchemy import text

        if vec_db is None:
            if not self._kb_helper:
                return False
            vec_db = await self.ensure_kb_ready()

        # 旧库的坏行不能让召回在空库检查时提前退出。
        where, params = self._filters_to_sql(
            {"is_memory_record": True, "deprecated": False}
        )
        statement = text(
            f"SELECT 1 FROM documents WHERE json_valid(metadata) AND {where} LIMIT 1"
        )
        async with vec_db.document_storage.get_session() as session:
            return await session.scalar(statement, params) is not None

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
        owner_filters: Sequence[str | None] = [None]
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
            configured_top_k = self.config.get("max_memories_per_inject", 5)
            top_k = configured_top_k if isinstance(configured_top_k, int) else 5
        fetch_k = max(top_k, min(top_k * 3, 20))
        tokens = self._tokenize_query(query, vec_db=vec_db)

        if all_users:
            filters: dict[str, Any] = {"is_memory_record": True, "deprecated": False}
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
                    tokens=tokens,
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

            scopes = self._retrieve_scopes(
                query,
                fetch_k,
                filters_list,
                query_vector,
                tokens,
                vec_db,
                deadline,
                trace_id,
                event,
            )
            if memory_scope in (None, MemoryScope.PERSONAL):
                results_list, shared = await asyncio.gather(
                    scopes,
                    self._run_recall_channel(
                        self._retrieve_shared_personal(
                            event,
                            query,
                            fetch_k,
                            domain,
                            trace_id,
                            vec_db=vec_db,
                            tokens=tokens,
                        ),
                        deadline,
                        trace_id,
                    ),
                )
                results_list.append(shared)
            else:
                results_list = await scopes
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
        memories = self._rerank_by_signal(deduped, query=query, tokens=tokens)[:top_k]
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
        tokens: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """单路检索沿用传入的完整过滤条件。"""
        results = await self._retrieve_scopes(
            query,
            top_k,
            [filters],
            query_vector,
            tokens
            if tokens is not None
            else self._tokenize_query(query, vec_db=vec_db),
            vec_db if vec_db is not None else self.vec_db,
            deadline or time.monotonic() + recall_timeout(self.config),
            trace_id,
            event,
        )
        return results[0]

    async def _retrieve_scopes(
        self,
        query: str,
        top_k: int,
        filters_list: list[dict[str, Any]],
        query_vector: Any,
        tokens: list[str],
        vec_db: Any,
        deadline: float,
        trace_id: str,
        event: AstrMessageEvent | None,
    ) -> list[list[dict[str, Any]]]:
        """各作用域独立执行向量检索，共享稀疏和触发条件扫描。"""
        if not filters_list or vec_db is None:
            return [[] for _ in filters_list]
        dense_weight = (
            _read_ratio(self.config.get("recall_dense_weight"), 0.9)
            if self.config.get("recall_sparse_fusion", True)
            else 1.0
        )
        dense_calls = [
            self._dense_retrieve(
                vec_db, query_vector, top_k, filters, deadline, trace_id
            )
            for filters in filters_list
        ]
        sparse_tokens = tokens if dense_weight < 1.0 else []
        disclosure_tokens = tokens or [t for t in query.lower().split() if len(t) >= 2]
        sparse, disclosure, *results = await asyncio.gather(
            self._run_recall_channel(
                self._sparse_retrieve(vec_db, sparse_tokens, top_k, filters_list),
                deadline,
                trace_id,
            ),
            self._run_recall_channel(
                self._disclosure_retrieve(
                    vec_db, disclosure_tokens, top_k, filters_list
                ),
                deadline,
                trace_id,
            ),
            *(
                self._run_recall_channel(call, deadline, trace_id)
                for call in dense_calls
            ),
        )
        buckets = []
        for index, dense in enumerate(results):
            memories = self._rrf_fuse(
                dense,
                sparse[index] if sparse else [],
                disclosure[index] if disclosure else [],
                limit=top_k,
                weights=(dense_weight, 1.0 - dense_weight, 1.0),
            )
            if event is not None:
                memories = [m for m in memories if self._is_memory_visible(event, m)]
            buckets.append(memories)
        return buckets

    async def _dense_retrieve(
        self,
        vec_db: Any,
        query_vector: Any,
        top_k: int,
        filters: dict[str, Any],
        deadline: float,
        trace_id: str,
    ) -> list[dict[str, Any]]:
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
        return dense_memories

    async def _resolve_rerank_provider(self) -> Any:
        """每次检索实时解析 Rerank Provider，避免重载后继续调用已关闭的旧实例。"""
        kb_helper = self._kb_helper
        if kb_helper is not None:
            try:
                return await kb_helper.get_rp()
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
        vec_db: Any,
        tokens: list[str],
        top_k: int,
        filters_list: list[dict[str, Any]],
    ) -> list[list[dict[str, Any]]]:
        """FTS5 只查询一次，各桶按原始命中顺序独立排名。"""
        if not tokens:
            return []
        limit = max(top_k * 3, 20)
        docs = await vec_db.document_storage.search_sparse(
            query_tokens=tokens, limit=limit * len(filters_list)
        )
        buckets: list[list[dict[str, Any]]] = [[] for _ in filters_list]
        for doc in docs or []:
            meta = _safe_parse_metadata(doc.get("metadata", {}))
            for filters, bucket in zip(filters_list, buckets, strict=True):
                if len(bucket) < limit and self._matches_filters(meta, filters):
                    bucket.append(
                        {
                            "text": doc.get("text", ""),
                            "metadata": meta,
                            "similarity": -float(doc.get("score", 0) or 0),
                        }
                    )
        return buckets

    def _tokenize_query(self, query: str, vec_db: Any | None = None) -> list[str]:
        """复用当前向量库的停用词分词；向量库不可用时回退内置停用词文件。"""
        cache = getattr(self, "_sparse_tokenize", None)
        if cache is None:
            try:
                from astrbot.core.knowledge_base.retrieval.tokenizer import (
                    tokenize_text,
                )

                stopwords: set[str] | None = None
                if vec_db is None:
                    try:
                        vec_db = self.vec_db
                    except (AttributeError, RuntimeError):
                        vec_db = None
                if vec_db is not None:
                    storage = getattr(vec_db, "document_storage", None)
                    try:
                        cached_stopwords = getattr(storage, "stopwords", None)
                    except Exception:
                        cached_stopwords = None
                    if isinstance(cached_stopwords, (set, frozenset)):
                        stopwords = {str(word) for word in cached_stopwords}
                if stopwords is None:
                    import os

                    from astrbot.core.knowledge_base.retrieval import (
                        sparse_retriever as _sr,
                    )
                    from astrbot.core.knowledge_base.retrieval.tokenizer import (
                        load_stopwords,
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
        if cache is None:
            return []
        tokenize_text, stopwords = cache
        if stopwords is None:
            return []
        stopwords = {str(word) for word in stopwords}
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
    def _filters_to_sql(
        filters: dict[str, Any], *, prefix: str = "f"
    ) -> tuple[str, dict[str, Any]]:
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
                param_name = f"{prefix}_{key}"
                clauses.append(f"json_extract(metadata,'$.{key}') = :{param_name}")
                params[param_name] = value
        return " AND ".join(clauses) if clauses else "1=1", params

    async def _disclosure_retrieve(
        self,
        vec_db: Any,
        tokens: list[str],
        top_k: int,
        filters_list: list[dict[str, Any]],
    ) -> list[list[dict[str, Any]]]:
        """一次按时间倒序读取触发条件，每个作用域单独计算扫描和命中配额。"""
        from sqlalchemy import text

        if not tokens or not filters_list:
            return []
        scopes = []
        params = {}
        for i, filters in enumerate(filters_list):
            clause, values = self._filters_to_sql(filters, prefix=f"f{i}")
            scopes.append(f"({clause})")
            params.update(values)

        where = f"({' OR '.join(scopes)})"
        if self._kb_helper is not None:
            where += " AND json_extract(metadata,'$.kb_id') = :kb_id"
            params["kb_id"] = self._kb_helper.kb.kb_id
        statement = text(
            "SELECT text, metadata FROM documents WHERE json_valid(metadata) "
            f"AND {where} AND json_extract(metadata,'$.disclosure') != '' "
            "ORDER BY json_extract(metadata,'$.created_at') DESC"
        )
        try:
            scan_limit = int(self.config.get("disclosure_scan_limit", 200))
        except (TypeError, ValueError):
            scan_limit = 200
        scan_limit = max(10, min(scan_limit, 5000))
        target = min(top_k * 2, 10)
        query_tokens = set(tokens)
        buckets: list[list[dict[str, Any]]] = [[] for _ in filters_list]
        remaining = [scan_limit] * len(filters_list)
        async with vec_db.document_storage.get_session() as session:
            rows = await session.stream(statement, params)
            try:
                async for row in rows:
                    meta = _safe_parse_metadata(row.metadata)
                    indexes = [
                        i
                        for i, scope in enumerate(filters_list)
                        if remaining[i] and self._matches_filters(meta, scope)
                    ]
                    if not indexes:
                        continue
                    disclosure = str(meta.get("disclosure") or "").lower()
                    if not disclosure:
                        continue
                    words = self._tokenize_query(disclosure, vec_db=vec_db) or [
                        t for t in disclosure.split() if len(t) >= 2
                    ]
                    matched = not query_tokens.isdisjoint(words)
                    for i in indexes:
                        remaining[i] -= 1
                        if matched:
                            buckets[i].append(
                                {
                                    "text": row.text or "",
                                    "metadata": meta,
                                    "similarity": 0.0,
                                }
                            )
                            if len(buckets[i]) >= target:
                                remaining[i] = 0
                    if not any(remaining):
                        break
            finally:
                await rows.close()
        return buckets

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
