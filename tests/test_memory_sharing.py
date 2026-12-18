"""共享开关、关联权限和多主体候选查询回归：真实 AstrBot 栈底座。

MemoryManager、SQLite/FAISS 知识库与 AstrMessageEvent 全部使用真实实现，
LLM/Embedding 请求由标准库本地 HTTP 服务应答。
"""

from __future__ import annotations

import json
from pathlib import Path

from astrbot_plugin_simple_long_memory.core.config import build_flat_config_view
from real_stack import (
    EMBED_DIM,
    MemoryManager,
    RealStackTestCase,
    make_memory_meta,
    plugin_main,
    real_message_event,
)
from sqlalchemy import event

UMOInfo = plugin_main.UMOInfo

GROUP_UMO = "qq:GroupMessage:g1"
OTHER_GROUP_UMO = "qq:GroupMessage:g2"
PRIVATE_UMO = "qq:FriendMessage:bob"


def _meta(
    uri="facts://coffee", scope="personal", owner="qq_bob", umo=GROUP_UMO, **extra
):
    """按运行期写入形状构造记忆元数据。"""
    parsed = UMOInfo.parse(umo)
    return make_memory_meta(
        uri,
        scope=scope,
        owner=owner,
        umo=umo,
        platform_id=parsed.platform_id,
        owner_session_id=f"{parsed.platform_id}_{parsed.session_id}",
        owner_user_ids=extra.pop("owner_user_ids", [owner]),
        visibility=extra.pop("visibility", "private"),
        **extra,
    )


def _memory(**kwargs):
    return {"text": "喜欢咖啡 coffee", "metadata": _meta(**kwargs)}


def _group_event(umo=GROUP_UMO, sender="bob"):
    return real_message_event(umo=umo, sender_id=sender, group_id=umo.split(":", 2)[2])


class SharingConfigTests(RealStackTestCase):
    async def test_sharing_schema_defaults_and_nested_global_memory(self):
        root = Path(__file__).resolve().parents[1]
        schema = json.loads((root / "_conf_schema.json").read_text(encoding="utf-8"))
        sharing = schema["sharing"]
        self.assertEqual(sharing["type"], "object")
        self.assertTrue(sharing["collapsed"])
        items = sharing["items"]
        self.assertEqual(items["global_memory"]["type"], "bool")
        self.assertNotIn("share_personal_across_sessions", schema)
        self.assertNotIn("share_personal_across_sessions", items)
        self.assertIs(items["global_memory"]["default"], True)
        self.assertIs(items["share_group_across_groups"]["default"], False)

        await self.start_stack(
            with_decision=False,
            config=build_flat_config_view({"sharing": {"global_memory": False}}),
        )

        group_event = _group_event()
        uri = await self.mgr.store_memory(
            group_event, "喜欢咖啡", "facts", memory_scope="personal"
        )
        docs = await self.active_docs()
        self.assertEqual(len(docs), 1)

        same_group = await self.mgr.recall_memories(group_event, "咖啡", top_k=5)
        self.assertEqual([m["metadata"]["uri"] for m in same_group], [uri])
        self.assertTrue(self.mgr._is_memory_visible(group_event, docs[0]))

        other_group = await self.mgr.recall_memories(
            _group_event(OTHER_GROUP_UMO), "咖啡", top_k=5
        )
        self.assertEqual(other_group, [])

        stranger = real_message_event(umo="qq:private:u9", sender_id="u9")
        self.assertFalse(self.mgr._is_memory_visible(stranger, docs[0]))

        for locale in ("zh-CN", "en-US"):
            translations = json.loads(
                (root / ".astrbot-plugin" / "i18n" / f"{locale}.json").read_text(
                    encoding="utf-8"
                )
            )["config"]
            for key in ("global_memory", "share_group_across_groups"):
                self.assertTrue(translations["sharing"][key]["description"])
                self.assertTrue(translations["sharing"][key]["hint"])
            recall = translations["recall"]
            for key in ("recall_query_max_chars", "recall_timeout_seconds"):
                self.assertTrue(recall[key]["description"], f"{locale}:{key}")
                self.assertTrue(recall[key]["hint"], f"{locale}:{key}")


class SharingPolicyTests(RealStackTestCase):
    async def asyncSetUp(self):
        await self.start_stack(with_decision=False)

    def manager(self, **config):
        mgr = MemoryManager(
            self.context.kb_manager, {"kb_name": self.kb_name, **config}
        )
        mgr.initialize()
        return mgr

    def test_umo_normalizes_without_rewriting_origin(self):
        for raw, expected in (
            ("GroupMessage", "group"),
            ("FriendMessage", "private"),
            ("OtherMessage", "other"),
            ("group", "group"),
        ):
            parsed = UMOInfo.parse(f"qq:{raw}:id:with:colons")
            self.assertEqual(parsed.session_type, expected)
            self.assertEqual(parsed.session_id, "id:with:colons")
            self.assertTrue(parsed.is_valid)
        for raw in ("HEX", "qq::id", "qq:unknown:id", ":group:id", "qq:private:"):
            self.assertFalse(UMOInfo.parse(raw).is_valid)

        event = _group_event()
        self.assertEqual(event.unified_msg_origin, GROUP_UMO)
        self.assertEqual(UMOInfo.parse(event.unified_msg_origin).session_type, "group")

    def test_independent_switch_matrix(self):
        destinations = (GROUP_UMO, OTHER_GROUP_UMO, PRIVATE_UMO)
        for personal in (False, True):
            for group in (False, True):
                mgr = self.manager(
                    global_memory=personal, share_group_across_groups=group
                )
                for destination in destinations:
                    event = real_message_event(
                        umo=destination,
                        sender_id="bob",
                        group_id=destination.split(":", 2)[2]
                        if ":GroupMessage:" in destination
                        else "",
                    )
                    same = destination == GROUP_UMO
                    is_group_destination = ":GroupMessage:" in destination
                    with self.subTest(
                        personal=personal, group=group, destination=destination
                    ):
                        self.assertEqual(
                            mgr._is_memory_visible(event, _memory()),
                            personal or same,
                        )
                        self.assertFalse(
                            mgr._is_memory_visible(event, _memory(owner="qq_alice"))
                        )
                        multi = _memory(
                            owner="qq_alice",
                            visibility="group",
                            owner_user_ids=["qq_alice", "qq_bob"],
                        )
                        self.assertEqual(
                            mgr._is_memory_visible(event, multi), personal or same
                        )
                        self.assertEqual(
                            mgr._is_memory_visible(
                                event, _memory(scope="group", domain="")
                            ),
                            same,
                        )
                        self.assertEqual(
                            mgr._is_memory_visible(
                                event, _memory(scope="group", domain="facts")
                            ),
                            same or (group and is_group_destination),
                        )
                        self.assertEqual(
                            mgr._is_memory_visible(
                                event, _memory(scope="group", domain="preferences")
                            ),
                            same,
                        )
                        self.assertEqual(
                            mgr._is_memory_visible(
                                event, _memory(scope="group", domain="events")
                            ),
                            same,
                        )
                        self.assertEqual(
                            mgr._is_memory_visible(
                                event, _memory(scope="conversation")
                            ),
                            same,
                        )
                        self.assertTrue(
                            mgr._is_memory_visible(event, _memory(scope="global"))
                        )
                        self.assertFalse(
                            mgr._is_memory_visible(event, _memory(deprecated=True))
                        )
                        self.assertFalse(
                            mgr._is_memory_visible(
                                event,
                                _memory(umo="tg:GroupMessage:g1", owner="tg_other_bob"),
                            )
                        )
                        self.assertFalse(
                            mgr._is_memory_visible(
                                event, _memory(scope="group", umo="tg:GroupMessage:g1")
                            )
                        )

    def test_explicit_group_search_in_private_has_no_filters(self):
        mgr = self.manager(share_group_across_groups=True)
        private_event = real_message_event(umo=PRIVATE_UMO, sender_id="bob")
        self.assertEqual(
            mgr._build_recall_filters(private_event, True, memory_scope="group"), []
        )
        broken = real_message_event(umo=":GroupMessage:g1", sender_id="bob")
        self.assertEqual(mgr._build_recall_filters(broken, True), [])
        self.assertFalse(
            mgr._is_memory_visible(
                real_message_event(umo="qq:private:g1", sender_id="g1"),
                _memory(scope="group"),
            )
        )

    def test_group_filter_never_relaxes_personal_scope(self):
        mgr = self.manager(global_memory=False, share_group_across_groups=True)
        event = _group_event(OTHER_GROUP_UMO)
        personal_filter = mgr._scope_filter(event, "personal")
        self.assertEqual(personal_filter["umo"], event.unified_msg_origin)
        self.assertEqual(personal_filter["owner_user_id"], "qq_bob")
        group_filter = mgr._scope_filter(event, "group")
        self.assertEqual(group_filter["owner_session_id"], "qq_g2")
        self.assertNotIn("platform_id", group_filter)

        recall_filters = mgr._build_recall_filters(event, True)
        cross = [f for f in recall_filters if f.get("platform_id") == "qq"]
        self.assertEqual({f["domain"] for f in cross}, {"facts"})
        self.assertTrue(all("owner_session_id" not in f for f in cross))

        # 显式 domain 参数保持精确语义：单数 fact 不跨群，facts 只查 facts
        fact_filters = mgr._build_recall_filters(event, True, domain="fact")
        self.assertEqual([f for f in fact_filters if f.get("platform_id") == "qq"], [])
        facts_filters = mgr._build_recall_filters(event, True, domain="facts")
        self.assertEqual(
            {f["domain"] for f in facts_filters if f.get("platform_id") == "qq"},
            {"facts"},
        )
        pref_filters = mgr._build_recall_filters(event, True, domain="preferences")
        self.assertEqual([f for f in pref_filters if f.get("platform_id") == "qq"], [])
        self.assertEqual(mgr._build_user_filter(event), {"user_id": "qq_bob"})


class SharingReadTests(RealStackTestCase):
    async def restart(self, **kwargs):
        server = getattr(self, "server", None)
        if server is not None:
            server.shutdown()
            server.server_close()
        await self.start_stack(with_decision=False, **kwargs)

    def stack_config(self, **overrides):
        return {
            "use_reranker": False,
            "recall_sparse_fusion": False,
            "max_memories_per_inject": 5,
            **overrides,
        }

    async def test_list_does_not_bypass_sharing_or_owner_checks(self):
        seeded = [
            ("foreign", "喜欢咖啡 coffee", _meta("facts://foreign", owner="qq_alice")),
            ("own", "喜欢咖啡 coffee", _meta("facts://own")),
            ("group", "喜欢咖啡 coffee", _meta("facts://group", scope="group")),
            ("global", "喜欢咖啡 coffee", _meta("facts://global", scope="global")),
        ]
        for personal in (False, True):
            await self.restart(
                config=self.stack_config(global_memory=personal),
                memories=seeded,
            )
            event = real_message_event(umo=PRIVATE_UMO, sender_id="bob")
            visible, total, truncated = await self.mgr.list_memories(event)
            expected = {"facts://global"} | ({"facts://own"} if personal else set())
            self.assertEqual({d["metadata"]["uri"] for d in visible}, expected)
            self.assertEqual(total, len(expected))
            self.assertFalse(truncated)

    async def test_linked_foreign_private_memory_is_not_injected(self):
        await self.start_stack(
            with_decision=False,
            config=self.stack_config(global_memory=False),
            memories=[
                ("global", "喜欢咖啡 coffee", _meta("facts://global", scope="global")),
                (
                    "foreign",
                    "喜欢咖啡 coffee",
                    _meta("facts://foreign", owner="qq_alice"),
                ),
                ("own", "喜欢咖啡 coffee", _meta("facts://own", umo=PRIVATE_UMO)),
            ],
        )
        await self.mgr._link_manager.add_link(
            "facts://global", "facts://foreign", "related"
        )
        await self.mgr._link_manager.add_link(
            "facts://global", "facts://own", "related"
        )
        event = real_message_event(umo=PRIVATE_UMO, sender_id="bob")
        main_memory = {
            "text": "喜欢咖啡 coffee",
            "metadata": await self.doc_meta("facts://global"),
        }

        linked = await self.mgr._inject_linked_memories([main_memory], event)

        self.assertEqual({m["metadata"]["uri"] for m in linked}, {"facts://own"})
        recalled = await self.mgr.recall_memories(event, "coffee", top_k=5)
        self.assertNotIn("facts://foreign", {m["metadata"]["uri"] for m in recalled})

    async def test_shared_personal_forget_requires_primary_owner(self):
        await self.start_stack(
            with_decision=False, config=self.stack_config(global_memory=True)
        )
        await self.mgr.store_memory(
            _group_event(sender="alice"),
            "喜欢咖啡",
            "facts",
            uri="facts://coffee",
            owner_sender_ids=["alice", "bob"],
            allowed_sender_ids=["alice", "bob"],
        )
        shared = await self.doc_meta("facts://coffee")
        self.assertEqual(shared["owner_user_id"], "qq_alice")
        self.assertEqual(shared["owner_user_ids"], ["qq_alice", "qq_bob"])
        self.assertEqual(shared["visibility"], "group")

        secondary = _group_event(sender="bob")
        self.assertEqual(await self.mgr.forget_memory(secondary, "facts://coffee"), 0)
        self.assertEqual(
            (await self.doc_meta("facts://coffee"))["uri"], "facts://coffee"
        )

        primary = _group_event(sender="alice")
        self.assertEqual(await self.mgr.forget_memory(primary, "facts://coffee"), 1)
        self.assertFalse(
            await self.mgr.vec_db.document_storage.get_documents(
                metadata_filters={"uri": "facts://coffee"}, limit=1
            )
        )

    async def test_membership_query_filters_before_limit_and_rechecks_switches(self):
        own = (
            "own",
            "喜欢咖啡 coffee",
            _meta(
                "facts://own",
                owner="qq_alice",
                visibility="group",
                owner_user_ids=["qq_alice", "qq_bob"],
            ),
        )
        foreign = [
            (
                f"foreign-{index}",
                "喜欢咖啡 coffee",
                _meta(
                    uri=f"facts://foreign-{index}",
                    owner="qq_carol",
                    visibility="group",
                    owner_user_ids=["qq_carol", "qq_dan"],
                ),
            )
            for index in range(13)
        ]
        await self.start_stack(
            with_decision=False,
            config=self.stack_config(global_memory=True),
            memories=[own, *foreign],
        )
        # 本群之外的候选不得挤占 limit 窗口：成员过滤发生在 limit 之前
        found = await self.mgr._shared_personal_documents(_group_event(), limit=1)
        self.assertEqual([d["metadata"]["uri"] for d in found], ["facts://own"])

        shared = await self.mgr._retrieve_shared_personal(
            _group_event(), "coffee", 5, None
        )
        self.assertEqual([d["metadata"]["uri"] for d in shared], ["facts://own"])

        self.mgr.config["global_memory"] = False
        friend_event = real_message_event(umo=PRIVATE_UMO, sender_id="bob")
        self.assertEqual(
            await self.mgr._shared_personal_documents(friend_event, limit=1), []
        )
        self.assertEqual(
            len(await self.mgr._shared_personal_documents(_group_event(), limit=1)),
            1,
        )

        recalled = await self.mgr.recall_memories(_group_event(), "coffee")
        self.assertIn("facts://own", {m["metadata"]["uri"] for m in recalled})
        self.assertFalse(
            any(m["metadata"]["uri"].startswith("facts://foreign") for m in recalled)
        )

    async def test_final_read_guard_applies_even_after_candidate_selection(self):
        await self.start_stack(
            with_decision=False,
            config=self.stack_config(global_memory=False),
            memories=[
                ("global", "喜欢咖啡 coffee", _meta("facts://global", scope="global")),
                (
                    "foreign",
                    "喜欢咖啡 coffee",
                    _meta("facts://foreign", owner="qq_alice"),
                ),
                (
                    "shared-other-umo",
                    "喜欢咖啡 coffee",
                    _meta(
                        "facts://shared-other-umo",
                        owner="qq_alice",
                        umo="qq:GroupMessage:g9",
                        visibility="group",
                        owner_user_ids=["qq_alice", "qq_bob"],
                    ),
                ),
            ],
        )
        event = real_message_event(umo=PRIVATE_UMO, sender_id="bob")

        recalled = await self.mgr.recall_memories(event, "coffee", top_k=5)
        self.assertTrue(recalled)
        self.assertEqual(
            {item["metadata"]["memory_scope"] for item in recalled}, {"global"}
        )

        candidates = [
            {"text": "喜欢咖啡 coffee", "metadata": await self.doc_meta(uri)}
            for uri in ("facts://global", "facts://foreign", "facts://shared-other-umo")
        ]
        visible = self.mgr._filter_visible_shared_personal(event, candidates)
        self.assertEqual([d["metadata"]["uri"] for d in visible], ["facts://global"])

        sharing_mgr = MemoryManager(
            self.context.kb_manager,
            {"kb_name": self.kb_name, "global_memory": True},
        )
        sharing_mgr.initialize()
        self.assertTrue(
            sharing_mgr._is_memory_visible(
                event, {"metadata": candidates[2]["metadata"]}
            )
        )

    async def test_cross_group_prefilter_sql_only_matches_facts(self):
        rows = [
            (
                "own-pref",
                "喜欢咖啡 coffee",
                _meta(
                    "facts://own-pref",
                    scope="group",
                    domain="preferences",
                    umo=OTHER_GROUP_UMO,
                ),
            ),
            (
                "own-fact",
                "喜欢咖啡 coffee",
                _meta(
                    "facts://own-fact",
                    scope="group",
                    domain="facts",
                    umo=OTHER_GROUP_UMO,
                ),
            ),
            (
                "other-fact",
                "喜欢咖啡 coffee",
                _meta(
                    "facts://other-fact", scope="group", domain="facts", umo=GROUP_UMO
                ),
            ),
            (
                "other-fact-legacy",
                "喜欢咖啡 coffee",
                _meta(
                    "facts://other-fact-legacy",
                    scope="group",
                    domain="fact",
                    umo=GROUP_UMO,
                ),
            ),
            (
                "other-pref",
                "喜欢咖啡 coffee",
                _meta(
                    "facts://other-pref",
                    scope="group",
                    domain="preferences",
                    umo=GROUP_UMO,
                ),
            ),
            (
                "other-event",
                "喜欢咖啡 coffee",
                _meta(
                    "facts://other-event", scope="group", domain="events", umo=GROUP_UMO
                ),
            ),
            (
                "other-nodomain",
                "喜欢咖啡 coffee",
                _meta(
                    "facts://other-nodomain", scope="group", domain="", umo=GROUP_UMO
                ),
            ),
        ]
        await self.start_stack(
            with_decision=False,
            config=self.stack_config(share_group_across_groups=True),
            memories=rows,
        )

        async def run_filters(filters):
            hits = {}
            for item in filters:
                docs = await self.mgr.vec_db.document_storage.get_documents(
                    metadata_filters=item, limit=100
                )
                for doc in docs:
                    metadata = doc.get("metadata", {})
                    if isinstance(metadata, str):
                        metadata = json.loads(metadata)
                    uri = metadata["uri"]
                    hits[uri] = hits.get(uri, 0) + 1
            return hits

        event = _group_event(OTHER_GROUP_UMO)
        filters_list = self.mgr._build_recall_filters(event, True)
        hits = await run_filters(filters_list)
        # 本群记忆不受限，跨群仅 facts 域可召回，单数 fact 旧别名不跨群
        self.assertEqual(
            set(hits),
            {
                "facts://own-pref",
                "facts://own-fact",
                "facts://other-fact",
            },
        )
        self.assertEqual(
            await run_filters(
                self.mgr._build_recall_filters(event, True, domain="fact")
            ),
            {},
        )
        self.assertEqual(
            set(
                await run_filters(
                    self.mgr._build_recall_filters(event, True, domain="facts")
                )
            ),
            {"facts://own-fact", "facts://other-fact"},
        )
        self.assertEqual(
            await run_filters(
                self.mgr._build_recall_filters(event, True, domain="preferences")
            ),
            {"facts://own-pref": 1},
        )
        # 本群 facts 被本群与跨群过滤器重复命中，按 uri 去重后分页不受影响
        self.assertGreater(hits["facts://own-fact"], 1)

        # 稀疏通道本地过滤与 SQL 预过滤一致
        for _, _, metadata in rows:
            local_hit = any(
                MemoryManager._matches_filters(metadata, filters)
                for filters in filters_list
            )
            self.assertEqual(metadata["uri"] in hits, local_hit, metadata["uri"])


class LinkedRecallTests(RealStackTestCase):
    async def asyncSetUp(self):
        await self.start_stack(
            with_decision=False,
            config={"use_reranker": False, "recall_sparse_fusion": False},
        )
        self.event = real_message_event(umo=PRIVATE_UMO, sender_id="bob")
        self.server.set_embedding_vectors(
            {
                "coffee": [1.0, 0.0] + [0.0] * (EMBED_DIM - 2),
                "neighbor": [0.0, 1.0] + [0.0] * (EMBED_DIM - 2),
            }
        )

    async def add_doc(self, name, *, primary=False, doc_id=None, **metadata):
        domain = "facts" if primary else "context"
        uri = f"{domain}://{name}"
        await self.mgr.vec_db.insert(
            f"coffee {name}" if primary else f"neighbor {name}",
            _meta(uri, domain=domain, umo=PRIVATE_UMO, **metadata),
            doc_id or name,
        )
        return uri

    async def add_edges(self, edges):
        for source, target, relation, score in edges:
            self.assertTrue(
                await self.mgr.link_manager.add_link(
                    source, target, relation, confidence=score
                )
            )

    async def recall(self, *, event=None, **options):
        return await self.mgr.recall_memories(
            event or self.event, "coffee", domain="facts", **options
        )

    @staticmethod
    def uris(memories):
        return [m["metadata"]["uri"] for m in memories]

    async def test_both_directions_fill_slots_after_endpoint_checks(self):
        root = await self.add_doc("root", primary=True)
        missing = "context://missing"
        stale = await self.add_doc("stale", deprecated=True)
        foreign = await self.add_doc("private", owner="qq_alice")
        ordinary = await self.add_doc("ordinary", is_memory_record=False)
        await self.add_doc("a", doc_id="old-a", deprecated=True)
        a = await self.add_doc("a")
        b = await self.add_doc("b", deprecated=None)
        c, d = [await self.add_doc(name) for name in "cd"]
        excluded = await self.add_doc("excluded")

        edges = []
        for uri, score in ((missing, 1.0), (stale, 0.99), (foreign, 0.98)):
            edges.extend([(root, uri, "related", score), (uri, root, "context", score)])
        edges.extend(
            [
                (root, ordinary, "related", 0.97),
                (root, b, "supports", 0.85),
                (a, root, "context", 0.85),
                (root, c, "related", 0.7),
                (d, root, "related", 0.6),
                (excluded, root, "contradicts", 1.0),
                (root, excluded, "supersedes", 1.0),
                (root, excluded, "related", 0.49),
            ]
        )
        await self.add_edges(edges)

        engine = self.mgr.vec_db.document_storage.engine.sync_engine
        ranked_streams = []

        def observe_ranked(conn, cursor, statement, parameters, context, executemany):
            if "FROM edges" in statement:
                ranked_streams.append(context.execution_options.get("stream_results"))

        event.listen(engine, "before_cursor_execute", observe_ranked)
        self.addCleanup(event.remove, engine, "before_cursor_execute", observe_ranked)

        recalled = await self.recall(top_k=10)
        self.assertEqual(self.uris(recalled), [root, a, b])
        self.assertEqual(recalled[1]["doc_id"], "a")
        self.assertEqual(recalled[1]["content"], "neighbor a")
        self.assertEqual(recalled[1]["text"], "neighbor a")
        admin = real_message_event(umo=PRIVATE_UMO, sender_id="bob", admin=True)
        self.assertEqual(
            self.uris(await self.recall(event=admin, all_users=True, top_k=10)),
            [root, foreign, a],
        )
        self.assertEqual(await self.mgr.link_manager.count_links(), 14)
        self.assertTrue(ranked_streams)
        self.assertFalse(any(ranked_streams))

    async def test_rank_and_provenance_merge_only_edges_from_first_five_hits(self):
        roots = [
            await self.add_doc(f"p{i}", primary=True, recall=6 - i) for i in range(6)
        ]
        shared, best, fifth, sixth, hop = [
            await self.add_doc(name)
            for name in ("shared", "best", "fifth", "sixth", "hop")
        ]
        await self.add_edges(
            [
                (roots[0], shared, "related", 0.55),
                (shared, roots[1], "supports", 0.95),
                (shared, roots[1], "related", 0.8),
                (roots[2], shared, "context", 0.49),
                (shared, roots[3], "supersedes", 1.0),
                (best, roots[2], "context", 0.98),
                (roots[4], shared, "supports", 0.85),
                (roots[4], fifth, "supports", 0.5),
                (roots[5], sixth, "supports", 1.0),
                (roots[0], roots[5], "related", 1.0),
                (shared, hop, "related", 1.0),
            ]
        )

        recalled = await self.recall(top_k=10)
        self.assertEqual(self.uris(recalled), [*roots, best, shared])
        self.assertFalse(any(m["metadata"].get("_is_linked") for m in recalled[:6]))
        for memory, sources, relations in zip(
            recalled[6:],
            ([roots[2]], roots[:2] + [roots[4]]),
            (["context"], ["related", "supports"]),
            strict=True,
        ):
            meta = memory["metadata"]
            self.assertTrue(meta["_is_linked"])
            self.assertCountEqual(meta["_linked_from_uris"], sources)
            self.assertEqual(meta["_linked_relation_types"], relations)
        self.assertEqual(self.uris(await self.recall(top_k=7)), [*roots, best, shared])
        self.assertEqual(self.uris(await self.recall(top_k=6)), [*roots, best, shared])

    async def test_threshold_scope_and_admin_visibility(self):
        root = await self.add_doc("root", primary=True, scope="global")
        visible = await self.add_doc("visible", scope="global")
        foreign = await self.add_doc("foreign", owner="qq_alice")
        excluded = await self.add_doc("excluded", scope="global")
        await self.add_edges(
            [
                (root, visible, "supports", 0.5),
                (foreign, root, "related", 0.8),
                (root, excluded, "context", 0.499),
                (root, excluded, "custom", 1.0),
                (excluded, root, "contradicts", 1.0),
                (root, excluded, "supersedes", 1.0),
            ]
        )

        self.assertEqual(self.uris(await self.recall()), [root, visible])
        admin = real_message_event(umo=PRIVATE_UMO, sender_id="bob", admin=True)
        for all_users in (False, True):
            scoped = await self.recall(
                event=admin, all_users=all_users, memory_scope="global"
            )
            self.assertEqual(self.uris(scoped), [root])

    async def test_long_private_prefix_does_not_exhaust_candidates(self):
        root = await self.add_doc("root", primary=True)
        private = [f"context://private-{i}" for i in range(72)]
        await self.mgr.vec_db.insert_batch(
            [f"neighbor {uri}" for uri in private],
            [
                _meta(uri, domain="context", umo=PRIVATE_UMO, owner="qq_alice")
                for uri in private
            ],
            private,
        )
        visible = [await self.add_doc(name) for name in ("a", "b", "c")]
        await self.add_edges([(uri, root, "context", 0.99) for uri in private])
        await self.add_edges([(uri, root, "context", 0.5) for uri in reversed(visible)])

        self.assertEqual(self.uris(await self.recall()), [root, *visible[:2]])

    async def test_tool_domain_filter_applies_to_linked_neighbors(self):
        root = await self.add_doc("root", primary=True)
        context_uris = [await self.add_doc(name) for name in ("c1", "c2")]
        facts_uris = ["facts://low-a", "facts://low-b"]
        await self.mgr.vec_db.insert_batch(
            ["neighbor low-a", "neighbor low-b"],
            [_meta(uri, domain="facts", umo=PRIVATE_UMO) for uri in facts_uris],
            ["low-a", "low-b"],
        )
        await self.add_edges(
            [
                (root, context_uris[0], "related", 0.99),
                (root, context_uris[1], "related", 0.98),
                (root, facts_uris[0], "related", 0.8),
                (root, facts_uris[1], "related", 0.7),
            ]
        )
        recalled = await self.mgr.recall_memories(
            self.event, "coffee", domain="facts", top_k=1, source="tool_recall"
        )
        self.assertEqual(self.uris(recalled), [root, *facts_uris])
        admin = real_message_event(umo=PRIVATE_UMO, sender_id="bob", admin=True)
        admin_recalled = await self.mgr.recall_memories(
            admin,
            "coffee",
            domain="facts",
            top_k=1,
            all_users=True,
            source="tool_admin_query",
        )
        self.assertEqual(self.uris(admin_recalled), [root, *facts_uris])
