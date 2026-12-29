"""召回预算、空池短路、rerank 短路与召回韧性（真实 AstrBot 栈）。

全部基于真实 AstrBot 组件：MemoryPlugin、MemoryManager、真实 KB/FaissVecDB、
真实 VLLMRerankProvider 与 AstrMessageEvent，Embedding/Chat/Rerank 请求由
real_stack 的本地 HTTP 测试服务应答。
"""

from __future__ import annotations

import asyncio
import json
import time
import unittest
from unittest.mock import patch

from astrbot.api.provider import ProviderRequest
from astrbot_plugin_simple_long_memory.core.recall import (
    is_query_length_error,
    query_max_chars,
    recall_timeout,
    retrieve_with_vector,
)
from real_stack import (
    CHAT_PROVIDER_ID,
    EMBED_DIM,
    RERANK_PROVIDER_ID,
    RealStackTestCase,
    make_memory_meta,
    plugin_main,
    real_message_event,
)
from sqlalchemy import event as sql_event
from sqlalchemy import text

RECENT_CREATED_AT = "2026-11-27T00:00:00+00:00"
OWNER_USER_ID = "qq_u1"
GROUP_UMO = "qq:GroupMessage:g1"
OTHER_GROUP_UMO = "qq:GroupMessage:g2"


def _own_meta(uri: str, **extra) -> dict:
    return make_memory_meta(
        uri,
        owner=OWNER_USER_ID,
        umo="qq:private:u1",
        created_at=RECENT_CREATED_AT,
        **extra,
    )


def _private_event(**kwargs):
    return real_message_event(
        umo=kwargs.pop("umo", "qq:FriendMessage:u1"),
        sender_id=kwargs.pop("sender_id", "u1"),
        sender_name=kwargs.pop("sender_name", "小明"),
        **kwargs,
    )


def _group_event(**kwargs):
    umo = kwargs.pop("umo", GROUP_UMO)
    return real_message_event(
        umo=umo,
        sender_id=kwargs.pop("sender_id", "u1"),
        sender_name=kwargs.pop("sender_name", "小明"),
        group_id=umo.split(":", 2)[2],
        **kwargs,
    )


def _group_meta(uri: str, umo: str = GROUP_UMO, **extra) -> dict:
    """按运行期写入形状构造群聊记忆元数据。"""
    parsed = plugin_main.UMOInfo.parse(umo)
    return make_memory_meta(
        uri,
        scope=extra.pop("scope", "group"),
        owner=OWNER_USER_ID,
        umo=umo,
        platform_id=parsed.platform_id,
        owner_session_id=f"{parsed.platform_id}_{parsed.session_id}",
        created_at=RECENT_CREATED_AT,
        **extra,
    )


class QueryBudgetTests(unittest.TestCase):
    def test_current_question_has_priority_over_history_and_tools(self):
        contexts = [
            {"role": "tool", "content": "TOOL" * 5000},
            {"role": "user", "content": "OLD" * 5000},
            {"role": "assistant", "content": "RECENT" * 5000},
        ]
        query = plugin_main._build_recall_query("CURRENT QUESTION", contexts, 128)
        self.assertTrue(query.startswith("CURRENT QUESTION"))
        self.assertLessEqual(len(query), 128)
        self.assertNotIn("TOOL", query)
        self.assertIn("RECENT", query)
        self.assertEqual(
            plugin_main._build_recall_query("a" * 1000, contexts, 128), "a" * 128
        )

    def test_invalid_settings_are_bounded(self):
        for value in (None, "invalid", -100, 0, 10**9):
            self.assertGreaterEqual(
                query_max_chars({"recall_query_max_chars": value}), 128
            )
            self.assertLessEqual(
                query_max_chars({"recall_query_max_chars": value}), 2048
            )
            self.assertGreaterEqual(
                recall_timeout({"recall_timeout_seconds": value}), 2
            )
            self.assertLessEqual(recall_timeout({"recall_timeout_seconds": value}), 30)

    def test_only_explicit_length_errors_are_retryable(self):
        self.assertTrue(
            is_query_length_error(
                RuntimeError("Input id 0 has 13170 tokens, exceeding max 8192 tokens")
            )
        )
        for message in (
            "Connection error",
            "Request timed out",
            "401 Unauthorized",
            "invalid Gemini function call history name does not match",
            "429 rate limited",
        ):
            self.assertFalse(is_query_length_error(RuntimeError(message)))
        error = RuntimeError("context_length_exceeded")
        error.status_code = 401
        self.assertFalse(is_query_length_error(error))


class EmptyPoolShortCircuitTests(RealStackTestCase):
    async def asyncSetUp(self):
        await self.start_stack(with_decision=False, with_plugin=True)

    def _requests(self, kind):
        return [entry for entry in self.server.request_log if entry["kind"] == kind]

    async def test_empty_pool_skips_embedding_and_chat_but_keeps_contact_summary(self):
        event = _private_event()
        self.assertTrue(await self.mgr.observe_contact(event))

        self.assertEqual(await self.mgr.recall_memories(event, "咖啡"), [])

        request = ProviderRequest(prompt="还记得我吗", contexts=[])
        await self.plugin.inject_memories(event, request)
        await asyncio.gather(*list(self.plugin._background_tasks))

        self.assertEqual(self._requests("embeddings"), [])
        self.assertEqual(self._requests("chat"), [])
        injected = "".join(
            str(getattr(part, "text", "")) for part in request.extra_user_content_parts
        )
        self.assertIn("<contact_history_info>", injected)


class NonEmptyPoolTests(RealStackTestCase):
    async def asyncSetUp(self):
        await self.start_stack(
            with_decision=False,
            with_plugin=True,
            config={
                "extraction_provider_id": CHAT_PROVIDER_ID,
                "recall": {
                    "optimize_recall_query": True,
                    "recall_sparse_fusion": False,
                    "max_memories_per_inject": 3,
                },
            },
        )
        self.mgr.config = self.plugin.config
        await self.mgr.vec_db.insert(
            "用户喜欢喝手冲咖啡", _own_meta("facts://coffee"), "doc-coffee"
        )
        self.server.queue_chat_error(503)

    async def test_query_optimization_failure_falls_back_to_raw_query(self):
        from astrbot.core.provider.sources import request_retry

        retry_attempts = request_retry.REQUEST_RETRY_ATTEMPTS
        request_retry.REQUEST_RETRY_ATTEMPTS = 5
        self.addCleanup(
            setattr, request_retry, "REQUEST_RETRY_ATTEMPTS", retry_attempts
        )
        event = _private_event()
        request = ProviderRequest(prompt="我平时喝什么", contexts=[])

        await self.plugin.inject_memories(event, request)
        await asyncio.gather(*list(self.plugin._background_tasks))

        chats = [entry for entry in self.server.request_log if entry["kind"] == "chat"]
        self.assertEqual(len(chats), 1)
        embeddings = [
            entry for entry in self.server.request_log if entry["kind"] == "embeddings"
        ]
        self.assertTrue(embeddings)
        # 失败后继续使用原始查询完成真实召回
        self.assertIn("我平时喝什么", str(embeddings[-1]["input"]))
        injected = "".join(
            str(getattr(part, "text", "")) for part in request.extra_user_content_parts
        )
        self.assertIn("手冲咖啡", injected)


class RerankShortCircuitTests(RealStackTestCase):
    async def _start(self, memories):
        await self.start_stack(
            with_decision=False,
            with_rerank=True,
            config={
                "use_reranker": True,
                "max_memories_per_inject": 2,
                "recall_sparse_fusion": False,
            },
        )
        unit = [0.0] * (EMBED_DIM - 2)
        pairs = {"高相似": [1, 0], "次高": [0.8, 0.6], "低相似": [0, 1], "咖啡": [1, 0]}
        self.server.set_embedding_vectors({k: v + unit for k, v in pairs.items()})
        for doc_id, content, meta in memories:
            meta["kb_id"] = self.mgr._kb_helper.kb.kb_id
            await self.mgr.vec_db.insert(content, meta, doc_id)

    async def asyncTearDown(self):
        provider = self.context.provider_manager.inst_map.get(RERANK_PROVIDER_ID)
        if provider is not None:
            await provider.terminate()

    def _rerank_requests(self):
        return [entry for entry in self.server.request_log if entry["kind"] == "rerank"]

    async def test_candidates_within_top_k_skip_rerank(self):
        await self._start(
            [
                ("doc-1", "用户喜欢喝手冲咖啡", _own_meta("facts://m1")),
                ("doc-2", "用户常驻杭州", _own_meta("facts://m2")),
            ]
        )

        memories = await self.mgr.recall_memories(_private_event(), "咖啡", top_k=2)

        self.assertEqual(len(memories), 2)
        self.assertEqual(self._rerank_requests(), [])

    async def test_rerank_orders_candidates_and_excludes_foreign_private_memory(self):
        await self._start(
            [
                ("doc-1", "记忆一 咖啡", _own_meta("facts://m1")),
                (
                    "doc-2",
                    "记忆二 咖啡",
                    {**_own_meta("facts://m2"), "memory_scope": "global"},
                ),
                ("doc-3", "记忆三 咖啡", _own_meta("facts://m3")),
                ("doc-4", "记忆四 咖啡", _own_meta("facts://m4")),
                (
                    "doc-x",
                    "外人的私密咖啡记忆",
                    make_memory_meta(
                        "facts://foreign",
                        owner="qq_u2",
                        umo="qq:private:u2",
                        created_at=RECENT_CREATED_AT,
                    ),
                ),
            ]
        )
        scores = {"记忆三": 0.9, "记忆二": 0.6, "记忆一": 0.2, "记忆四": 0.1}

        def handler(request):
            results = []
            for index, document in enumerate(request["documents"]):
                score = next(value for key, value in scores.items() if key in document)
                results.append({"index": index, "relevance_score": score})
            return results

        self.server.set_rerank_handler(handler)

        memories = await self.mgr.recall_memories(_private_event(), "咖啡", top_k=2)

        requests = self._rerank_requests()
        self.assertEqual(len(requests), 1)
        documents = requests[0]["documents"]
        self.assertEqual(len(documents), 4)
        self.assertFalse(any("外人" in str(document) for document in documents))
        self.assertEqual(
            [(m["metadata"]["uri"], m["rerank_score"]) for m in memories],
            [("facts://m3", 0.9), ("facts://m2", 0.6)],
        )

    async def test_signal_fusion_overtakes_dense_before_top_k(self):
        await self._start(
            [
                ("doc-1", "记忆一 高相似", _own_meta("facts://m1")),
                (
                    "doc-2",
                    "记忆二 次高",
                    _own_meta("facts://m2", disclosure="咖啡", importance=1),
                ),
                ("doc-3", "记忆三 低相似", _own_meta("facts://m3", importance=5)),
            ]
        )
        self.mgr.config["use_reranker"] = False

        memories = await self.mgr.recall_memories(_private_event(), "咖啡", top_k=2)

        self.assertEqual(
            [m["metadata"]["uri"] for m in memories], ["facts://m2", "facts://m3"]
        )
        self.assertEqual(self._rerank_requests(), [])

    async def test_rerank_atomic_scores_and_partial_relevance(self):
        await self._start([])
        candidates = [
            {"text": str(i), "rrf_score": 1 / (61 + i), "similarity": 0.9 - i * 0.3}
            for i in range(3)
        ]
        self.server.set_rerank_handler(
            lambda request: [
                {"index": 0, "relevance_score": 0.9},
                {"index": 1, "relevance_score": "invalid"},
            ]
        )
        await self.mgr._apply_reranker(
            "coffee", candidates, deadline=time.monotonic() + 3, trace_id="test"
        )
        self.assertFalse(any("rerank_score" in item for item in candidates))

        self.server.set_rerank_handler(
            lambda request: [{"index": 2, "relevance_score": 0.8}]
        )
        await self.mgr._apply_reranker(
            "coffee", candidates, deadline=time.monotonic() + 3, trace_id="test"
        )
        self.assertEqual(self.mgr._normalized_relevance(candidates), [0.0, 0.0, 1.0])
        self.assertEqual(len(self._rerank_requests()), 2)


class RecallResilienceTests(RealStackTestCase):
    async def asyncSetUp(self):
        await self.start_stack(
            with_decision=False,
            config={"recall_sparse_fusion": False, "use_reranker": False},
        )

    async def _seed(self, content="用户喜欢喝咖啡", **extra):
        await self.mgr.vec_db.insert(
            content, _own_meta("facts://coffee", **extra), "doc-coffee"
        )

    def _embedding_requests(self):
        return [
            entry for entry in self.server.request_log if entry["kind"] == "embeddings"
        ]

    async def test_sql_filters_match_boolean_metadata(self):
        await self._seed(deprecated=None)
        matches = []
        async with self.mgr.vec_db.document_storage.get_session() as session:
            for key in ("is_memory_record", "deprecated"):
                for value in (True, False):
                    where, params = self.mgr._filters_to_sql({key: value})
                    query = text(f"SELECT COUNT(*) FROM documents WHERE {where}")
                    matches.append(await session.scalar(query, params))
        self.assertEqual(matches, [1, 0, 0, 1])
        with self.assertRaises(ValueError):
            self.mgr._filters_to_sql({"bad-key": "x"})

    async def test_scope_channels_share_one_length_retry(self):
        await self._seed()
        before = len(self._embedding_requests())
        self.server.queue_embedding_error(400, "maximum context length exceeded")
        query = "咖啡" * 200

        memories = await self.mgr.recall_memories(_private_event(), query, top_k=3)

        self.assertEqual(
            [memory["metadata"]["uri"] for memory in memories], ["facts://coffee"]
        )
        lengths = [
            len(str(entry["input"])) for entry in self._embedding_requests()[before:]
        ]
        self.assertEqual(lengths, [400, 200])

    async def test_server_error_keeps_disclosure_hit_without_network_retry(self):
        kb_id = self.mgr._kb_helper.kb.kb_id
        await self._seed(disclosure="咖啡 饮品", kb_id=kb_id)
        await self.mgr.vec_db.insert(
            "用户喜欢喝咖啡",
            make_memory_meta(
                "facts://global-hit",
                kb_id=kb_id,
                scope="global",
                created_at=RECENT_CREATED_AT,
                disclosure="咖啡 饮品",
            ),
            "doc-global-hit",
        )
        before = len(self._embedding_requests())
        self.server.queue_embedding_error(500, "server down")

        memories = await self.mgr.recall_memories(_private_event(), "咖啡", top_k=3)

        self.assertEqual(len(self._embedding_requests()) - before, 1)
        self.assertEqual(
            sorted(memory["metadata"]["uri"] for memory in memories),
            ["facts://coffee", "facts://global-hit"],
        )

    async def test_query_tokens_reuse_cached_stopwords_with_fallback(self):
        mgr = self.mgr
        storage = mgr.vec_db.document_storage
        with (
            patch(
                "astrbot.core.knowledge_base.retrieval.tokenizer.load_stopwords"
            ) as loader,
            patch.object(storage, "_stopwords", frozenset({"tea"})),
        ):
            self.assertEqual(mgr._tokenize_query("tea coffee"), ["coffee"])
            self.assertEqual(mgr._tokenize_query("tea coffee"), ["coffee"])
            loader.assert_not_called()
        with patch.object(storage, "_stopwords", object()):
            mgr._sparse_tokenize = None
            with patch(
                "astrbot.core.knowledge_base.retrieval.tokenizer.load_stopwords",
                return_value={"coffee"},
            ) as loader:
                self.assertEqual(mgr._tokenize_query("tea coffee"), ["tea"])
                loader.assert_called_once()
        mgr._sparse_tokenize = None
        with (
            patch.object(type(mgr), "vec_db", property(lambda _: None)),
            patch(
                "astrbot.core.knowledge_base.retrieval.tokenizer.load_stopwords",
                return_value={"coffee"},
            ) as loader,
        ):
            self.assertEqual(mgr._tokenize_query("tea coffee"), ["tea"])
            loader.assert_called_once()

    async def test_shared_personal_ranks_token_overlap_before_signal(self):
        self.mgr.config["recall_weight_importance"] = 2.0
        shared = {
            "visibility": "group",
            "platform_id": "qq",
            "owner_user_ids": [OWNER_USER_ID, "qq_u2"],
        }
        for doc_id, content, importance in (
            ("strong", "I like coffee tea", 1),
            ("mid", "I like coffee", 5),
            ("weak", "I like cola", 5),
        ):
            await self.mgr.vec_db.insert(
                content,
                _own_meta(f"facts://{doc_id}", **shared, importance=importance),
                f"doc-{doc_id}",
            )

        shared_docs = await self.mgr._retrieve_shared_personal(
            _group_event(), "coffee tea", 3, None
        )

        self.assertEqual(
            [(m["metadata"]["uri"], m["similarity"]) for m in shared_docs],
            [("facts://strong", 1.0), ("facts://mid", 0.5)],
        )
        self.assertEqual(shared_docs[0]["rrf_score"], 1 / 61)

    async def test_weighted_rrf_flips_between_dense_and_sparse_first_hits(self):
        self.mgr.config["recall_sparse_fusion"] = True
        self.server.set_embedding_vectors(
            {
                "semantic": [1.0, 0.0] + [0.0] * (EMBED_DIM - 2),
                "literal": [0.0, 1.0] + [0.0] * (EMBED_DIM - 2),
                "coffee": [1.0, 0.0] + [0.0] * (EMBED_DIM - 2),
            }
        )
        await self.mgr.vec_db.insert(
            "semantic", _own_meta("facts://semantic"), "doc-semantic"
        )
        await self.mgr.vec_db.insert(
            "literal coffee", _own_meta("facts://literal"), "doc-literal"
        )
        vector = await self.mgr.vec_db.embedding_provider.get_embedding("coffee")

        dense_first = await self.mgr._retrieve_with_filter(
            "coffee", 1, {"domain": "facts"}, vector
        )
        self.mgr.config["recall_dense_weight"] = 0.1
        sparse_first = await self.mgr._retrieve_with_filter(
            "coffee", 1, {"domain": "facts"}, vector
        )

        self.assertEqual(
            (dense_first[0]["metadata"]["uri"], sparse_first[0]["metadata"]["uri"]),
            ("facts://semantic", "facts://literal"),
        )

    async def test_linked_memories_respect_limit_and_min_confidence(self):
        await self._seed()
        for doc_id, confidence in (("equal", 0.75), ("below", 0.749)):
            uri = f"context://{doc_id}"
            await self.mgr.vec_db.insert(
                "咖啡的上下文", _own_meta(uri, domain="context"), doc_id
            )
            self.assertTrue(
                await self.mgr.link_manager.add_link(
                    "facts://coffee", uri, "context", confidence=confidence
                )
            )

        event = _private_event()
        self.mgr.config["linked_memories_max"] = 0
        with patch.object(
            self.mgr,
            "_inject_linked_memories",
            wraps=self.mgr._inject_linked_memories,
        ) as inject_spy:
            disabled = await self.mgr.recall_memories(
                event, "咖啡", domain="facts", top_k=1
            )
        inject_spy.assert_not_called()
        self.assertEqual([m["metadata"]["uri"] for m in disabled], ["facts://coffee"])

        self.mgr.config["linked_memories_max"] = 2
        self.mgr.config["linked_min_confidence"] = 0.75
        recalled = await self.mgr.recall_memories(
            event, "咖啡", domain="facts", top_k=1
        )
        self.assertEqual(
            [m["metadata"]["uri"] for m in recalled],
            ["facts://coffee", "context://equal"],
        )


class SharedVectorDenseTests(RealStackTestCase):
    async def test_vector_adapter_matches_core_retrieve_result_order(self):
        await self.start_stack(
            with_decision=False,
            config={"recall_sparse_fusion": False, "use_reranker": False},
        )
        # 先写入不匹配过滤器的记录，使它们在 FAISS 原始排名中靠前；core 先取 20 条再过滤
        for index in range(4):
            await self.mgr.vec_db.insert(
                f"foreign-{index}",
                make_memory_meta(
                    f"facts://foreign-{index}",
                    owner="qq_u2",
                    umo="qq:private:u2",
                    created_at=RECENT_CREATED_AT,
                ),
                f"doc-foreign-{index}",
            )
        for index in range(4):
            await self.mgr.vec_db.insert(
                f"own-{index}", _own_meta(f"facts://own-{index}"), f"doc-own-{index}"
            )
        filters = {
            "memory_scope": "personal",
            "owner_user_id": OWNER_USER_ID,
            "is_memory_record": True,
            "deprecated": False,
        }
        vector = await self.mgr.vec_db.embedding_provider.get_embedding("咖啡")

        expected = await self.mgr.vec_db.retrieve(
            "咖啡", k=3, rerank=False, metadata_filters=filters
        )
        actual = await retrieve_with_vector(self.mgr.vec_db, vector, 3, filters)

        self.assertEqual(
            [(item.similarity, item.data["id"]) for item in actual],
            [(item.similarity, item.data["id"]) for item in expected],
        )
        self.assertEqual(len(actual), 3)
        owners = {json.loads(item.data["metadata"])["owner_user_id"] for item in actual}
        self.assertEqual(owners, {OWNER_USER_ID})


class ScopeFanOutTests(RealStackTestCase):
    async def asyncSetUp(self):
        await self.start_stack(
            with_decision=False,
            config={
                "global_memory": True,
                "share_group_across_groups": True,
                "recall_sparse_fusion": False,
                "use_reranker": False,
                "max_memories_per_inject": 10,
            },
            memories=[
                (
                    "doc-global",
                    "群组约定：周五复盘",
                    make_memory_meta(
                        "facts://global",
                        scope="global",
                        created_at=RECENT_CREATED_AT,
                    ),
                ),
                (
                    "doc-personal",
                    "我常喝手冲咖啡",
                    _group_meta("facts://personal", umo=GROUP_UMO, scope="personal"),
                ),
                (
                    "doc-group-own",
                    "本群偏好：周五晚开会",
                    _group_meta("facts://group-own", domain="preferences"),
                ),
                (
                    "doc-conversation",
                    "本次会话提到咖啡",
                    _group_meta("facts://conversation", scope="conversation"),
                ),
                (
                    "doc-cross-fact",
                    "跨群事实：咖啡机在二楼",
                    _group_meta(
                        "facts://cross-fact", umo=OTHER_GROUP_UMO, domain="fact"
                    ),
                ),
                (
                    "doc-cross-facts",
                    "跨群事实：周五有咖啡",
                    _group_meta(
                        "facts://cross-facts", umo=OTHER_GROUP_UMO, domain="facts"
                    ),
                ),
                (
                    "doc-cross-preference",
                    "跨群偏好：周六团建",
                    _group_meta(
                        "facts://cross-preference",
                        umo=OTHER_GROUP_UMO,
                        domain="preferences",
                    ),
                ),
                (
                    "doc-foreign",
                    "别人的私密咖啡记忆",
                    make_memory_meta(
                        "facts://foreign",
                        owner="qq_u2",
                        umo=GROUP_UMO,
                        created_at=RECENT_CREATED_AT,
                    ),
                ),
            ],
        )

    def _embedding_requests(self):
        return [
            entry for entry in self.server.request_log if entry["kind"] == "embeddings"
        ]

    async def test_scope_channels_share_one_embedding_and_keep_isolation(self):
        before = len(self._embedding_requests())

        memories = await self.mgr.recall_memories(_group_event(), "咖啡", top_k=10)

        requests = self._embedding_requests()[before:]
        self.assertEqual(len(requests), 1)
        self.assertIn("咖啡", str(requests[0]["input"]))
        self.assertEqual(
            sorted(memory["metadata"]["uri"] for memory in memories),
            [
                "facts://conversation",
                "facts://cross-facts",
                "facts://global",
                "facts://group-own",
                "facts://personal",
            ],
        )

    async def test_sparse_and_disclosure_scan_once_across_scopes(self):
        self.mgr.config.update(recall_sparse_fusion=True, recall_dense_weight=0.0)
        kb_id = self.mgr._kb_helper.kb.kb_id
        db = self.mgr.vec_db
        await db.insert("coffee", _group_meta("facts://sparse", kb_id=kb_id), "sparse")
        for name, extra in (
            ("own", {}),
            ("other-kb", {"kb_id": "another-kb"}),
            ("other-user", {"owner": "qq_u2"}),
            ("other-domain", {"domain": "preferences"}),
            ("other-chat", {"scope": "conversation", "umo": OTHER_GROUP_UMO}),
        ):
            meta = make_memory_meta(f"facts://{name}", disclosure="coffee", **extra)
            meta.setdefault("kb_id", kb_id)
            await db.insert(name, meta, name)
        engine = db.document_storage.engine.sync_engine
        scans = []
        disclosure_queries = []

        def observe(conn, cursor, statement, params, context, many):
            if " MATCH " in statement:
                scans.append("fts")
            if "$.disclosure" in statement:
                scans.append("disclosure")
                disclosure_queries.append((statement, params))

        sql_event.listen(engine, "before_cursor_execute", observe)
        try:
            hits = await self.mgr.recall_memories(
                _group_event(), "coffee", domain="facts"
            )
        finally:
            sql_event.remove(engine, "before_cursor_execute", observe)
        self.assertCountEqual(scans, ["fts", "disclosure"])
        # 重放捕获的 SQL，核对 Python 分桶前 SQLite 实际返回的行。
        async with db.document_storage.engine.connect() as conn:
            rows = await conn.exec_driver_sql(*disclosure_queries[0])
            self.assertEqual(rows.scalars().all(), ["own"])
        self.assertCountEqual(
            [m["metadata"]["uri"] for m in hits], ["facts://own", "facts://sparse"]
        )

    async def test_invalid_metadata_does_not_hide_disclosure_hits(self):
        db = self.mgr.vec_db
        meta = _group_meta(
            "facts://valid", kb_id=self.mgr._kb_helper.kb.kb_id, disclosure="coffee"
        )
        await db.insert("饮品偏好", meta, "valid")
        # 旧库没有 JSON 生成列，可以存入损坏的 metadata。
        async with db.document_storage.engine.begin() as conn:
            execute = conn.exec_driver_sql
            await execute("ALTER TABLE documents RENAME TO old_docs")
            await execute("CREATE TABLE documents AS SELECT * FROM old_docs")
            await execute(
                "INSERT INTO documents(rowid, doc_id, text, metadata) VALUES (-1, 'bad', 'bad', '{')"
            )
        self.server.queue_embedding_error(500, "server down")
        hits = await self.mgr.recall_memories(_group_event(), "coffee")
        self.assertEqual([m["metadata"]["uri"] for m in hits], ["facts://valid"])

    async def test_length_retry_is_not_multiplied_by_scope_filters(self):
        before = len(self._embedding_requests())
        self.server.queue_embedding_error(400, "maximum context length exceeded")
        query = "咖啡" * 200

        memories = await self.mgr.recall_memories(_group_event(), query, top_k=10)

        lengths = [
            len(str(entry["input"])) for entry in self._embedding_requests()[before:]
        ]
        self.assertEqual(lengths, [400, 200])
        self.assertIn("facts://personal", {m["metadata"]["uri"] for m in memories})
