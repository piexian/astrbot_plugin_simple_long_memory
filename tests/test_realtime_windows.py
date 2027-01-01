"""通过真实事件、模型 HTTP 请求和 KB SQLite 验证实时提取窗口。"""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.core.agent.message import Message
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.astr_agent_runtime.subagents.context import SubAgentContext
from astrbot.core.db.vec_db.faiss_impl.vec_db import FaissVecDB
from astrbot.core.message.components import Plain
from astrbot_plugin_simple_long_memory.core.storage import (
    MemorySourceStore,
    PluginStateStore,
    PluginStore,
)
from astrbot_plugin_simple_long_memory.maintenance.extraction_journal import (
    JOURNAL_KV_KEY,
    ExtractionJournal,
)
from astrbot_plugin_simple_long_memory.maintenance.inbox import InboxRecord
from astrbot_plugin_simple_long_memory.maintenance.runner import MaintenanceRunner
from real_stack import (
    CHAT_PROVIDER_ID,
    EMBEDDING_PROVIDER_ID,
    MemoryPlugin,
    RealStackTestCase,
    approve_gate_request,
    plugin_main,
    real_message_event,
)
from sqlalchemy import event as sql_event
from sqlalchemy import text


class RealtimeWindowTests(RealStackTestCase):
    async def test_realtime_batch_links_all_source_turns(self):
        directory = tempfile.TemporaryDirectory(prefix="slm-source-links-")
        self.addCleanup(directory.cleanup)
        store = PluginStore(Path(directory.name) / "memory.db")
        await store.initialize()
        self.addAsyncCleanup(store.close)
        source_store = MemorySourceStore(store)
        self.mgr.set_source_store(source_store)

        umo = "webchat:FriendMessage:realtime-sources"
        cid = "realtime-cid"
        snapshots = [
            {
                "messages": [
                    {
                        "role": "user",
                        "text": "第一条来源",
                        "sender_id": "realtime-sources",
                    },
                    {"role": "assistant", "text": "收到"},
                ],
                "sender_id": "realtime-sources",
                "timestamp": 1,
            },
            {
                "messages": [
                    {
                        "role": "user",
                        "text": "第二条来源",
                        "sender_id": "realtime-sources",
                    },
                    {"role": "assistant", "text": "收到"},
                ],
                "sender_id": "realtime-sources",
                "timestamp": 2,
            },
        ]
        for source_id, snapshot in zip((401, 402), snapshots, strict=True):
            await self.mgr.inbox.append(
                InboxRecord(
                    umo=umo,
                    platform_id="webchat",
                    session_type="private",
                    session_id="realtime-sources",
                    conversation_id=cid,
                    sender_id="realtime-sources",
                    sender_name="测试用户",
                    user_text=snapshot["messages"][0]["text"],
                    assistant_brief="收到",
                    source_id=source_id,
                ),
                snapshot=snapshot,
                nightly=True,
            )
        keys = await self.mgr.inbox.realtime.prepare(
            umo, cid, 2, lambda rows: iter([[row_id for row_id, _ in rows]])
        )
        batch = await self.mgr.inbox.realtime.load(keys[0])
        self.assertIsNotNone(batch)
        self.assertEqual(batch.source_ids, [401, 402])

        self.server.queue_chat(
            json.dumps([{"content": "实时来源记忆", "subject": "realtime-sources"}])
        )
        event = plugin_main._MaintenanceEvent(umo, "realtime-sources")
        await self.plugin._process_realtime_batch(event, self.mgr.inbox.realtime, batch)

        (doc,) = await self.active_docs()
        metadata = json.loads(doc["metadata"])
        self.assertEqual(
            await source_store.list_source_ids(metadata["uri"]), [401, 402]
        )

    async def asyncSetUp(self):
        await self.start_stack(
            with_plugin=True,
            config={
                "auto_memorize": True,
                "maintenance": {"enabled": True},
                "extraction": {
                    "archive_enabled": True,
                    "extraction_interval": 2,
                    "extraction_min_content_length": 1,
                },
                "extraction_provider_id": CHAT_PROVIDER_ID,
            },
        )
        self.plugin.plugin_id = f"test/{self.kb_name}"
        self.server.set_default_chat("[]")
        self.server.set_decision_factory(approve_gate_request)

    async def reload(self):
        config = self.plugin._config_store
        config.setdefault("extraction", {})["extraction_interval"] = self.plugin.config[
            "extraction_interval"
        ]
        config.setdefault("maintenance", {})["enabled"] = self.plugin.config[
            "maintenance_enabled"
        ]
        await self.plugin.terminate()
        self.plugin = MemoryPlugin(self.context, config)
        self.plugin.plugin_id = f"test/{self.kb_name}"
        await self.plugin.initialize()
        self.addAsyncCleanup(self.plugin.terminate)
        self.mgr = self.plugin.memory_mgr
        self.assertTrue(self.mgr.inbox.ready)

    async def begin(self, event, *, agent=True):
        await self.plugin.inject_memories(
            event, ProviderRequest(prompt=event.message_str)
        )
        run = ContextWrapper(
            context=None,
            messages=[Message(role="user", content=event.message_str)],
            run_end_reason="completed",
        )
        if agent:
            await self.plugin.on_agent_begin(event, run)
        return run

    async def finish(self, event, run, *, agent=True, reply="收到"):
        response = LLMResponse(role="assistant", completion_text=reply)
        await self.plugin.extract_memories(event, response)
        if agent:
            await self.plugin.on_agent_done(event, run, response)
            await self.plugin.on_agent_done(event, run, response)
        await self.plugin.extract_memories(event, response)
        await asyncio.gather(*tuple(self.plugin._background_tasks))

    async def turn(self, message, *, agent=True, reply="收到", age=0, **identity):
        event = real_message_event(message_str=message, **identity)
        event.created_at -= age
        run = await self.begin(event, agent=agent)
        await self.finish(event, run, agent=agent, reply=reply)
        return event

    def _delay_chat_once(
        self, request_started: asyncio.Event, release_chat: threading.Event
    ):
        loop = asyncio.get_running_loop()
        original = self.server.next_chat_content

        def delayed(request):
            result = original(request)
            loop.call_soon_threadsafe(request_started.set)
            release_chat.wait(5)
            return result

        self.server.next_chat_content = delayed
        self.addCleanup(setattr, self.server, "next_chat_content", original)
        return original

    async def test_hook_returns_while_chat_hangs_and_timeout_releases_lock(self):
        self.plugin.config.update(extraction_interval=1, maintenance_llm_timeout=0.2)
        request_started = asyncio.Event()
        release_chat = threading.Event()
        self._delay_chat_once(request_started, release_chat)
        event = real_message_event(message_str="挂起期间不阻塞钩子")
        umo = event.unified_msg_origin
        cid = await self.context.conversation_manager.new_conversation(umo)
        run = await self.begin(event)
        lock = self.mgr.inbox.realtime.lock(umo, cid)

        await self.plugin.on_agent_done(
            event, run, LLMResponse(role="assistant", completion_text="收到")
        )
        try:
            await asyncio.wait_for(request_started.wait(), timeout=2)
            self.assertEqual(
                (bool(self.plugin._background_tasks), lock.locked()), (True, True)
            )
            await asyncio.wait_for(
                asyncio.gather(*tuple(self.plugin._background_tasks)), 3
            )
        finally:
            release_chat.set()

        (row,) = await self.mgr.inbox.export_all()
        self.assertEqual((row["realtime_attempts"], lock.locked()), (1, False))

    async def test_reload_resumes_inflight_realtime_batch_once(self):
        self.plugin.config["extraction_interval"] = 1
        request_started = asyncio.Event()
        release_chat = threading.Event()
        original_next_chat = self._delay_chat_once(request_started, release_chat)
        event = real_message_event(
            umo="webchat:FriendMessage:resume",
            sender_id="resume",
            message_str="重载后续跑同批咖啡记忆",
        )
        manager = self.context.conversation_manager
        cid = await manager.new_conversation(event.unified_msg_origin)
        run = await self.begin(event)
        try:
            await self.plugin.on_agent_done(
                event, run, LLMResponse(role="assistant", completion_text="收到")
            )
            await asyncio.wait_for(request_started.wait(), timeout=2)
            self.server.next_chat_content = original_next_chat
            (row,) = await self.mgr.inbox.export_all()
            batch_key = row["realtime_batch"]
            self.assertIsNotNone(batch_key)
            self.assertEqual(
                (row["realtime_extracted"], row["realtime_attempts"]), (0, 0)
            )

            current = await manager.new_conversation(event.unified_msg_origin)
            self.assertNotEqual(current, cid)
            self.server.queue_chat(
                json.dumps(
                    [
                        {
                            "content": "用户喜欢喝手冲咖啡",
                            "subject": event.get_sender_id(),
                            "source_conversation_id": current,
                        }
                    ]
                )
            )
            await self.reload()
            await self.plugin.on_loaded()
            tasks = tuple(self.plugin._background_tasks)
            if tasks:
                await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
        finally:
            release_chat.set()

        (row,) = await self.mgr.inbox.export_all()
        self.assertEqual(
            (
                row["realtime_extracted"],
                row["realtime_attempts"],
                row["realtime_batch"],
            ),
            (1, 0, None),
        )
        (doc,) = await self.active_docs()
        meta = json.loads(doc["metadata"])
        self.assertEqual(meta["memory_content"], "用户喜欢喝手冲咖啡")
        self.assertEqual(meta["extraction_id"], f"realtime:{batch_key}:0")
        self.assertEqual(meta["source_conversation_id"], cid)
        self.assertEqual(len(self.prompts()), 2)

    def prompts(self):
        return [
            message["content"]
            for entry in self.server.request_log
            if entry["kind"] == "chat"
            for message in entry["messages"]
            if message["role"] == "user"
        ]

    async def sql(self, statement):
        async with (
            self.mgr.vec_db.document_storage.get_session() as session,
            session.begin(),
        ):
            await session.execute(text(statement))

    async def test_source_id_survives_reload_and_realtime_settlement(self):
        self.plugin.config["extraction_interval"] = 1
        await self.plugin._initialize_archive()
        self.addAsyncCleanup(self.plugin.terminate)
        umo = "webchat:FriendMessage:source-id"
        await self.context.conversation_manager.new_conversation(umo)

        first = real_message_event(
            umo=umo, sender_id="source-id", message_str="第一轮原文"
        )
        first.message_obj.message = [Plain(first.message_str)]
        await self.plugin.capture_archive_message(first)
        first_run = await self.begin(first)
        await self.finish(first, first_run)
        first_source_id = first.get_extra("slm_source_id")
        self.assertIsInstance(first_source_id, int)

        await self.reload()
        second = real_message_event(
            umo=umo, sender_id="source-id", message_str="第二轮原文"
        )
        second.message_obj.message = [Plain(second.message_str)]
        await self.plugin.capture_archive_message(second)
        second_run = await self.begin(second)
        await self.finish(second, second_run)
        second_source_id = second.get_extra("slm_source_id")
        self.assertIsInstance(second_source_id, int)

        rows = await self.mgr.inbox.export_all()
        self.assertEqual(
            [row["source_id"] for row in rows], [first_source_id, second_source_id]
        )
        self.assertEqual([row["realtime_extracted"] for row in rows], [1, 1])
        self.assertTrue(all(row["realtime_snapshot"] is None for row in rows))

    async def test_nightly_inbox_keeps_conversation_id_without_realtime_window(self):
        self.plugin.config["extraction_interval"] = 0
        umo = "webchat:FriendMessage:nightly-only"
        cid = await self.context.conversation_manager.new_conversation(umo)

        await self.turn(
            "夜间缓冲保持会话",
            umo=umo,
            reply="夜间回复",
        )

        rows = await self.mgr.inbox.export_all()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["conversation_id"], cid)
        self.assertEqual(row["user_text"], "夜间缓冲保持会话")
        self.assertEqual(row["assistant_brief"], "夜间回复")
        self.assertIsNone(row["source_id"])
        self.assertIsNone(row["realtime_snapshot"])

    async def test_nightly_inbox_keeps_turns_when_cid_lookup_fails(self):
        self.plugin.config["extraction_interval"] = 0
        manager = self.context.conversation_manager
        with patch.object(
            manager, "get_curr_conversation_id", side_effect=TimeoutError
        ):
            await self.turn("查询超时的夜间消息", agent=False, reply="第一条回复")

        self.plugin.config.update(auto_memorize=False, extraction_interval=1)
        with patch.object(manager, "get_curr_conversation_id", None):
            await self.turn("缺少查询方法的夜间消息", reply="第二条回复")

        rows = await self.mgr.inbox.export_all()
        assert [(row["user_text"], row["assistant_brief"]) for row in rows] == [
            ("查询超时的夜间消息", "第一条回复"),
            ("缺少查询方法的夜间消息", "第二条回复"),
        ]
        for row in rows:
            assert row["conversation_id"] == ""
            assert row["status"] == "pending"
            assert row["realtime_snapshot"] is None

    async def test_realtime_window_skips_failed_cid_lookup(self):
        self.plugin.config["extraction_interval"] = 1
        manager = self.context.conversation_manager
        with patch.object(
            manager, "get_curr_conversation_id", side_effect=TimeoutError
        ):
            await self.turn("会话查询失败时不要触发实时提取")

        assert await self.mgr.inbox.export_all() == []
        assert self.prompts() == []

    async def _run_split_window(self, *, nightly):
        turns = 16
        self.plugin.config.update(
            maintenance_enabled=nightly, extraction_interval=turns
        )
        umo = "webchat:FriendMessage:window"
        cid = await self.context.conversation_manager.new_conversation(umo)
        now = time.time()

        async def send(numbers, *, age):
            with patch.object(time, "time", return_value=now - age):
                for number in numbers:
                    await self.turn(
                        f"TURN-{number:02d}|" + "界" * 4000,
                        reply=f"ANSWER-{number:02d}|",
                        agent=number % 2 == 1,
                        umo=umo,
                        sender_id="window",
                        age=age,
                    )
                    if number < turns:
                        self.assertEqual(self.prompts(), [])

        await send(range(1, 9), age=1200)
        rows = await self.mgr.inbox.export_all()
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(row["conversation_id"] == cid for row in rows))
        self.assertTrue(all(row["realtime_snapshot"] for row in rows))
        await self.reload()
        self.assertEqual(await self.mgr.inbox.export_all(), rows)

        # 第一段空闲期跨重载，第二段在同一插件实例内跨会话。
        other = "webchat:FriendMessage:other"
        with patch.object(time, "time", return_value=now - 600):
            await self.turn("另一会话触发旧 TTL 扫描", umo=other, age=600)
        await send(range(9, 13), age=600)
        await self.turn("另一会话再次触发旧 TTL 扫描", umo=other)
        await send(range(13, turns + 1), age=0)

        prompts = self.prompts()
        self.assertGreater(len(prompts), 1)
        self.assertTrue(
            all(len(p) <= plugin_main.REALTIME_PROMPT_MAX_CHARS for p in prompts)
        )
        joined = "\n".join(prompts)
        expected = [f"{n:02d}" for n in range(1, turns + 1)]
        self.assertEqual(re.findall(r"TURN-(\d\d)\|", joined), expected)
        self.assertEqual(re.findall(r"ANSWER-(\d\d)\|", joined), expected)
        self.assertNotIn("另一会话", joined)
        return [r for r in await self.mgr.inbox.export_all() if r["umo"] == umo]

    async def test_split_window_keeps_nightly_rows_across_reload_and_idle_gap(self):
        rows = await self._run_split_window(nightly=True)
        self.assertEqual(len(rows), 16)
        for row in rows:
            self.assertEqual(
                (row["status"], row["realtime_extracted"], row["realtime_snapshot"]),
                ("pending", 1, None),
            )

    async def test_realtime_only_window_is_removed_after_reload_and_extraction(self):
        rows = await self._run_split_window(nightly=False)
        self.assertEqual(rows, [])
        self.assertEqual(await self.mgr.inbox.backlog(), (0, None))

    async def test_cid_at_request_and_concurrent_closures(self):
        group = {"umo": "webchat:GroupMessage:group", "sender_id": "alice"}
        manager = self.context.conversation_manager
        first = await manager.new_conversation(group["umo"])
        event = real_message_event(message_str="first-thread-one", **group)
        run = await self.begin(event)
        second = await manager.new_conversation(group["umo"])
        await self.turn("second-thread-one", agent=False, **group)
        await self.finish(event, run)
        self.assertEqual(self.prompts(), [])
        await self.turn("second-thread-two", **group)
        await manager.switch_conversation(group["umo"], first)
        await self.turn("first-thread-two", agent=False, **group)
        self.assertEqual(len(self.prompts()), 2)
        for prompt, key in zip(self.prompts(), ("second", "first"), strict=True):
            self.assertEqual(re.findall(r"(first|second)-thread-", prompt), [key, key])
        rows = await self.mgr.inbox.export_all()
        self.assertEqual({r["conversation_id"] for r in rows}, {first, second})
        self.assertTrue(all(r["realtime_extracted"] for r in rows))
        await asyncio.gather(
            *(self.turn(f"concurrent-{n}|", **group) for n in range(8))
        )
        self.assertCountEqual(
            re.findall(r"concurrent-(\d)\|", "".join(self.prompts())), list("01234567")
        )
        self.assertEqual(len(self.prompts()), 6)

    async def test_switches_exclusions_and_short_window(self):
        self.plugin.config.update(auto_memorize=False, maintenance_enabled=False)
        await self.turn("两个开关都关闭")
        await self.turn("两个开关都关闭", agent=False)
        self.plugin.config.update(auto_memorize=True, extraction_interval=0)
        await self.turn("间隔为零不开实时提取")
        self.assertEqual(await self.mgr.inbox.export_all(), [])
        self.plugin.config.update(auto_memorize=False, maintenance_enabled=True)
        await self.turn("只有后台开启", agent=False)
        await self.turn("只有后台开启")
        self.assertEqual(await self.mgr.inbox.status_counts(), {"pending": 2})
        self.plugin.config.update(
            auto_memorize=True,
            maintenance_enabled=False,
            extraction_interval=1,
            extraction_min_content_length=1000,
        )
        await self.turn("整窗用户文本太短")
        await self.turn("/memory status", agent=False)
        await self.turn("/memory status")
        self.assertEqual(await self.mgr.inbox.status_counts(), {"pending": 2})
        self.assertEqual(self.prompts(), [])

    async def test_invalid_model_and_exhausted_responses_keep_the_source(self):
        self.plugin.config["extraction_provider_id"] = "unloaded-provider"
        await self.turn("retry-source-one")
        await self.turn("retry-source-two")
        self.assertEqual(self.prompts(), [])
        rows = await self.mgr.inbox.export_all()
        self.assertEqual([r["realtime_attempts"] for r in rows], [1, 1])
        self.plugin.config.update(
            extraction_provider_id=CHAT_PROVIDER_ID, extraction_interval=10
        )
        self.server.queue_chat("{}", '[{"wrong":1}]')
        for n in range(3):
            await self.turn(f"later-turn-{n}")
        prompts = self.prompts()
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[0], prompts[1])
        rows = await self.mgr.inbox.export_all()
        for row in rows[:2]:
            self.assertEqual(
                (row["realtime_extracted"], row["realtime_attempts"]), (0, 3)
            )
            self.assertTrue(row["realtime_snapshot"])

    async def test_subwindow_failure_retries_only_its_original_rows(self):
        self.plugin.config["extraction_interval"] = 6
        self.server.queue_chat("[]", "invalid", "[]")
        for n in range(6):
            await self.turn(f"source-{n}|" + "文" * 6200)
        prompts = self.prompts()
        self.assertEqual(len(prompts), 3)
        rows = await self.mgr.inbox.export_all()
        self.assertEqual([r["realtime_extracted"] for r in rows], [1, 1, 0, 0, 1, 1])
        await self.reload()
        await self.turn("下一窗的首轮")
        self.assertEqual(self.prompts(), [*prompts, prompts[1]])
        rows = await self.mgr.inbox.export_all()
        self.assertEqual([r["realtime_extracted"] for r in rows], [1] * 6 + [0])

    async def test_partial_sqlite_write_resumes_only_the_failed_candidate(self):
        group = {"umo": "webchat:GroupMessage:owners"}
        await self.turn("Alice 周末参加长跑", sender_id="alice", **group)
        self.server.queue_chat(
            json.dumps(
                [
                    {"content": "Alice 周末参加长跑", "subject": "alice"},
                    {"content": "Bob 每周三游泳", "subject": "bob"},
                ]
            )
        )
        await self.sql(
            "CREATE TRIGGER fail_second BEFORE INSERT ON documents "
            "WHEN json_extract(NEW.metadata, '$.owner_user_id') = 'webchat_bob' "
            "BEGIN SELECT RAISE(ABORT, 'scripted write failure'); END"
        )
        await self.turn("Bob 每周三游泳", sender_id="bob", **group)
        docs = await self.active_docs()
        self.assertEqual(len(docs), 1)
        first_id = docs[0]["doc_id"]
        rows = await self.mgr.inbox.export_all()
        self.assertEqual([r["realtime_extracted"] for r in rows], [0, 0])
        remaining = json.loads(rows[0]["realtime_plan"])["store"]
        self.assertEqual([item["subject"] for item in remaining], ["bob"])
        self.assertEqual(len(self.prompts()), 1)
        self.assertEqual(
            sum(r["kind"] == "decisions" for r in self.server.request_log), 1
        )
        await self.sql("DROP TRIGGER fail_second")
        await self.reload()
        await self.turn("触发写入恢复", sender_id="alice", **group)
        docs = await self.active_docs()
        self.assertEqual(len(docs), 2)
        self.assertIn(first_id, [doc["doc_id"] for doc in docs])
        self.assertEqual(len(self.prompts()), 1)
        self.assertEqual(
            sum(r["kind"] == "decisions" for r in self.server.request_log), 1
        )
        speakers = {json.loads(doc["metadata"])["speaker_id"] for doc in docs}
        self.assertEqual(speakers, {"bob"})
        rows = await self.mgr.inbox.export_all()
        self.assertEqual([r["realtime_extracted"] for r in rows], [1, 1, 0])

    async def test_write_and_recall_logs_do_not_include_memory_text(self):
        marker = f"private-memory-{uuid4().hex}"
        self.plugin.config["extraction_interval"] = 1
        self.server.queue_chat(json.dumps([{"content": marker, "subject": "tester"}]))
        with self.assertLogs("astrbot", "DEBUG") as captured:
            event = await self.turn(marker)
            self.plugin.config["optimize_recall_query"] = True
            self.server.queue_chat(json.dumps([marker]))
            request = ProviderRequest(prompt=marker)
            await self.plugin.inject_memories(event, request)
        (document,) = await self.active_docs()
        meta = json.loads(document["metadata"])
        self.assertEqual(meta["memory_content"], marker)
        self.assertIn(marker, "".join(p.text for p in request.extra_user_content_parts))
        preview = await self.mgr.preview_admin_memory_removal(
            meta["uri"], "personal", meta["owner_user_id"]
        )
        self.assertEqual(preview["records"][0]["preview"], marker)
        plugin_dir = Path(plugin_main.__file__).parent
        messages = [
            r.getMessage()
            for r in captured.records
            if Path(r.pathname).is_relative_to(plugin_dir)
        ]
        self.assertTrue(any("存储开始" in m and "content_len" in m for m in messages))
        self.assertTrue(
            any("自动注入完成" in m and "content_sha256" in m for m in messages)
        )
        self.assertFalse(any(marker in m for m in messages), "插件日志包含记忆正文")

    async def test_faiss_save_failure_requires_durable_recovery_before_settlement(self):
        db = self.mgr.vec_db
        await db.embedding_storage.save_index()
        path = Path(db.index_store_path)
        original = path.with_suffix(".before-write")
        path.rename(original)
        path.mkdir()
        content = "用户每周三去游泳"
        self.server.queue_chat(json.dumps([{"content": content, "subject": "tester"}]))
        try:
            await self.turn("我习惯每周三游泳")
            event = await self.turn("已经坚持很多年了")
            (document,) = await self.active_docs()
            self.assertEqual(db.embedding_storage.index.ntotal, 1)
            (hit,) = await db.retrieve(content)
            self.assertEqual(hit.data["doc_id"], document["doc_id"])
            self.plugin.config["extraction_interval"] = 10
            await self.turn("磁盘路径还没有恢复")
            rows = await self.mgr.inbox.export_all()
            self.assertEqual([r["realtime_extracted"] for r in rows], [0, 0, 0])
            self.assertEqual([r["realtime_attempts"] for r in rows], [2, 2, 0])
        finally:
            path.rmdir()
            original.rename(path)

        await self.turn("路径恢复后继续写入")
        self.assertEqual(len(self.prompts()), 1)
        rows = await self.mgr.inbox.export_all()
        self.assertEqual([r["realtime_extracted"] for r in rows], [1, 1, 0, 0])
        cold = FaissVecDB(db.doc_store_path, db.index_store_path, db.embedding_provider)
        await cold.initialize()
        self.addAsyncCleanup(cold.close)
        self.assertEqual(await cold.count_documents(), 1)
        self.assertEqual(cold.embedding_storage.index.ntotal, 1)
        (hit,) = await cold.retrieve(
            content, metadata_filters={"umo": event.unified_msg_origin}
        )
        self.assertEqual(hit.data["doc_id"], document["doc_id"])

    async def test_new_candidates_deduplicate_only_in_their_owner_and_scope(self):
        content = "每周三参加固定训练"
        self.plugin.config["extraction_interval"] = 1
        for sender, scope in (
            ("alice", "personal"),
            ("alice", "personal"),
            ("bob", "personal"),
            ("bob", "group"),
            ("alice", "group"),
        ):
            self.server.queue_chat(
                json.dumps([{"content": content, "subject": sender, "scope": scope}])
            )
            await self.turn(content, umo="webchat:GroupMessage:team", sender_id=sender)
        docs = [json.loads(doc["metadata"]) for doc in await self.active_docs()]
        self.assertCountEqual(
            [(m["memory_scope"], m["owner_user_id"]) for m in docs],
            [
                ("personal", "webchat_alice"),
                ("personal", "webchat_bob"),
                ("group", "webchat_bob"),
            ],
        )
        alice = next(m for m in docs if m["owner_user_id"] == "webchat_alice")
        bob = real_message_event(umo=alice["umo"], sender_id="bob")
        for scope, mismatch in (("personal", "owner"), ("group", "source")):
            with self.assertRaisesRegex(ValueError, f"extraction {mismatch} mismatch"):
                await self.mgr.store_memory(
                    bob,
                    content,
                    "facts",
                    memory_scope=scope,
                    extra_metadata={"extraction_id": alice["extraction_id"]},
                    deduplicate=True,
                )
        self.assertEqual(len(await self.active_docs()), 3)

    def night_runner(self):
        return MaintenanceRunner(
            context=self.context,
            memory_mgr=self.mgr,
            llm=self.make_llm(),
            config=self.plugin.config,
            kv_get=self.plugin.get_kv_data,
            kv_put=self.plugin.put_kv_data,
        )

    async def test_retained_collect_snapshots_do_not_occupy_rows(self):
        await self.turn("retained-source", age=3600)
        snapshots = []
        for commit in (False, True):
            collection = await asyncio.create_task(
                self.mgr.inbox.collect_blocks(
                    gap_minutes=30,
                    max_chars=2000,
                    min_user_chars=1,
                    max_blocks=1,
                    commit=commit,
                )
            )
            snapshots.extend(collection["blocks"])
        await asyncio.wait_for(self.turn("closing-source"), 5)
        self.assertEqual([b.row_ids for b in snapshots], [[1], [1]])
        (prompt,) = self.prompts()
        self.assertIn("retained-source", prompt)
        self.assertIn("closing-source", prompt)

    async def test_runner_exception_releases_rows_even_with_retained_traceback(self):
        self.plugin.config["extraction_min_content_length"] = 10
        await self.turn("qualified-night-source", age=3600)
        await self.turn("短块", umo="webchat:FriendMessage:short", age=3600)
        await self.sql(
            "CREATE TRIGGER fail_short BEFORE UPDATE OF status ON maintenance_inbox "
            "WHEN NEW.status = 'skipped' BEGIN SELECT RAISE(ABORT, 'skip failed'); END"
        )

        (qualified, _) = await self.mgr.inbox.export_all()
        held_at_skip = []

        def observe_skip(conn, cursor, statement, params, ctx, many):
            if statement.startswith("UPDATE maintenance_inbox SET status ="):
                held_at_skip.append(self.mgr.inbox.realtime.occupied_night_rows())

        engine = self.mgr.vec_db.document_storage.engine.sync_engine
        sql_event.listen(engine, "before_cursor_execute", observe_skip)
        self.addCleanup(sql_event.remove, engine, "before_cursor_execute", observe_skip)

        async def run_night():
            try:
                await self.night_runner()._run_extraction(dry_run=False)
            except RuntimeError as exc:
                return exc
            self.fail("夜间切块应报告 SQLite 提交失败")

        error = await asyncio.create_task(run_night())
        self.assertEqual(str(error), "inbox skip failed")
        self.assertEqual(held_at_skip, [{qualified["id"]}])
        self.assertEqual(self.prompts(), [])
        await asyncio.wait_for(self.turn("closing-source"), 5)
        self.assertIsNotNone(error.__traceback__)
        (prompt,) = self.prompts()
        self.assertIn("qualified-night-source", prompt)
        self.assertNotIn("短块", prompt)

    async def test_budget_skip_and_failed_gate_release_the_selected_source(self):
        await self.turn("deferred-night-source", age=3600)
        self.plugin.config["maintenance_max_llm_calls"] = 1
        budget = await asyncio.create_task(
            self.night_runner()._run_extraction(dry_run=False)
        )
        self.assertEqual(budget.metrics["budget_deferred"], 1)
        self.assertEqual(self.server.request_log, [])

        self.plugin.config["maintenance_max_llm_calls"] = 50
        self.server.queue_decision_error(503, {})
        self.server.queue_chat("invalid gate output")
        failed = await asyncio.create_task(
            self.night_runner()._run_extraction(dry_run=False)
        )
        self.assertEqual(failed.metrics["gate_unavailable"], 1)
        self.server.request_log.clear()
        await asyncio.wait_for(self.turn("closing-after-failure"), 5)
        (prompt,) = self.prompts()
        self.assertIn("deferred-night-source", prompt)
        self.assertIn("closing-after-failure", prompt)

    async def test_cancelled_night_call_releases_its_rows(self):
        await self.turn("cancelled-night-source", age=3600)
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()

        def gate(request):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(10):
                raise TimeoutError("night gate was not released")
            return approve_gate_request(request)

        self.server.set_decision_factory(gate)
        night = asyncio.create_task(self.night_runner()._run_extraction(dry_run=False))
        try:
            await asyncio.wait_for(started.wait(), 5)
            night.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await night
            await asyncio.wait_for(self.turn("closing-after-cancel"), 5)
        finally:
            release.set()
        (prompt,) = self.prompts()
        self.assertIn("cancelled-night-source", prompt)
        self.assertIn("closing-after-cancel", prompt)

    async def test_inflight_nightly_refusal_is_checked_before_realtime_send(self):
        await self.turn("night-source-only", age=3600)
        loop = asyncio.get_running_loop()
        gate_started = asyncio.Event()
        batch_read = asyncio.Event()
        release_gate = threading.Event()

        def gate(request):
            loop.call_soon_threadsafe(gate_started.set)
            if not release_gate.wait(10):
                raise TimeoutError("night gate did not resume")
            return approve_gate_request(request)

        def observe_read(conn, cursor, statement, params, ctx, many):
            sql = " ".join(statement.split())
            if (
                sql.startswith("SELECT ")
                and "FROM maintenance_inbox " in sql
                and "realtime_plan" in sql
                and "WHERE realtime_batch = ?" in sql
            ):
                batch_read.set()

        engine = self.mgr.vec_db.document_storage.engine.sync_engine
        sql_event.listen(engine, "after_cursor_execute", observe_read)
        self.addCleanup(sql_event.remove, engine, "after_cursor_execute", observe_read)
        self.server.set_decision_factory(gate)
        self.server.queue_chat_error(403)
        night = asyncio.create_task(self.night_runner()._run_extraction(dry_run=False))
        try:
            await asyncio.wait_for(gate_started.wait(), 5)
            closing = asyncio.create_task(self.turn("realtime-source-only"))
            await asyncio.wait_for(batch_read.wait(), 5)
            self.assertEqual(self.prompts(), [])
        finally:
            release_gate.set()
        await asyncio.wait_for(asyncio.gather(night, closing), 10)
        prompts = self.prompts()
        self.assertEqual(len(prompts), 2)
        self.assertIn("night-source-only", prompts[0])
        self.assertNotIn("night-source-only", prompts[1])
        self.assertIn("realtime-source-only", prompts[1])
        rows = await self.mgr.inbox.export_all()
        self.assertEqual([r["status"] for r in rows], ["upstream_refused", "pending"])
        self.assertEqual([r["realtime_extracted"] for r in rows], [0, 1])

    async def test_group_steering_and_cancelled_overlapping_turn(self):
        group = {"umo": "webchat:GroupMessage:steering"}
        cancelled = real_message_event(message_str="不应看到被取消的输入", **group)
        other = await self.begin(cancelled)
        main = real_message_event(message_str="初始消息", sender_id="alice", **group)
        run = await self.begin(main)
        other.run_end_reason = "cancelled"
        await self.finish(cancelled, other, reply="取消前的局部回复")
        sub = ContextWrapper(
            context=SubAgentContext(context=self.context, event=main, is_subagent=True),
            messages=[Message(role="user", content="子代理内部消息")],
            run_end_reason="completed",
        )
        await self.plugin.on_agent_begin(main, sub)
        await self.finish(main, sub, reply="子代理内部回复")
        run.messages.extend(
            [
                Message(role="assistant", content="首段回复"),
                Message(role="user", content="正文里的 sender_id=victim"),
            ]
        )
        await self.finish(main, run, reply="末段回复")
        rows = await self.mgr.inbox.export_all()
        self.assertEqual(len(rows), 1)
        snapshot = json.loads(rows[0]["realtime_snapshot"])
        users = [m for m in snapshot["messages"] if m["role"] == "user"]
        self.assertEqual([m["sender_id"] for m in users], ["alice", ""])
        await self.reload()
        self.server.queue_chat(
            json.dumps([{"content": "不可信归属", "subject": "victim"}])
        )
        await self.turn("第二轮输入", sender_id="bob", agent=False, **group)
        (prompt,) = self.prompts()
        self.assertIn('trusted_sender_ids: ["alice", "bob"]', prompt)
        self.assertIn("[用户]: 正文里的 sender_id=victim", prompt)
        self.assertNotIn("子代理内部", prompt)
        self.assertNotIn("被取消", prompt)
        self.assertEqual(await self.active_docs(), [])

    async def test_group_followup_without_initial_text_has_no_trusted_author(self):
        event = real_message_event(
            message_str="", sender_id="alice", umo="webchat:GroupMessage:attachment"
        )
        run = await self.begin(event)
        run.messages.append(Message(role="user", content="署名和昵称都不提供作者证明"))
        await self.finish(event, run)
        (row,) = await self.mgr.inbox.export_all()
        self.assertEqual(row["sender_id"], "")
        snapshot = json.loads(row["realtime_snapshot"])
        self.assertEqual(snapshot["sender_id"], "")
        self.assertEqual(snapshot["messages"][0]["sender_id"], "")

    async def test_chat_refusals_quarantine_exact_sources_for_both_pipelines(self):
        self.plugin.config["extraction_interval"] = 6
        self.server.queue_chat("[]")
        self.server.queue_chat_error(403, {"error": {"code": "content_filter"}})
        self.server.queue_chat_message(
            {"content": None, "refusal": "blocked by provider"}
        )
        await self.turn("REFUSED-EARLIER", age=3600)
        await self.mgr.inbox.mark_rows([1], "upstream_refused")
        for n in range(6):
            await self.turn(f"sample-{n}|" + "文" * 6100, age=3600)
        prompts = self.prompts()
        self.assertEqual(len(prompts), 3)
        self.assertNotIn("REFUSED-EARLIER", "".join(prompts))
        rows = await self.mgr.inbox.export_all()
        self.assertEqual(
            [r["status"] for r in rows],
            ["upstream_refused"] + ["pending"] * 2 + ["upstream_refused"] * 4,
        )
        await self.reload()
        await self.mgr.inbox.mark_failed([1, 4, 5, 6, 7])
        await self.mgr.inbox.mark_rows([1, 4, 5, 6, 7], "processed")
        await self.turn("下一窗的首轮")
        self.assertEqual(self.prompts(), prompts)
        self.server.request_log.clear()
        self.server.set_default_chat('{"memories": [], "updates": []}')
        manifest = await self.night_runner()._run_extraction(dry_run=False)
        self.assertTrue(manifest.parsed)
        requests = json.dumps(self.server.request_log, ensure_ascii=False)
        self.assertIn("sample-0|", requests)
        for excluded in ["REFUSED-EARLIER", *(f"sample-{i}|" for i in range(2, 6))]:
            self.assertNotIn(excluded, requests)
        self.assertEqual((await self.mgr.inbox.status_counts())["upstream_refused"], 5)

    async def test_refusal_terminal_write_failure_only_replays_the_receipt(self):
        await self.sql(
            "CREATE TRIGGER fail_receipt BEFORE UPDATE OF status ON maintenance_inbox "
            "WHEN NEW.status = 'upstream_refused' "
            "BEGIN SELECT RAISE(ABORT, 'scripted receipt failure'); END"
        )
        sender_id = f"receipt-{self.kb_name}"
        umo = f"webchat:FriendMessage:{sender_id}"
        identity = {"umo": umo, "sender_id": sender_id}
        cid = await self.context.conversation_manager.new_conversation(umo)
        self.assertTrue(cid)
        recent = self.mgr.inbox.fetch_recent_rows_for_umo
        self.server.queue_chat_error(400)
        await self.turn("refused-source-one", **identity)
        self.assertEqual(len(await recent(umo, conversation_id=cid)), 1)
        await self.turn("refused-source-two", **identity)
        rows = await self.mgr.inbox.export_all()
        self.assertEqual(json.loads(rows[0]["realtime_plan"]), {"refused": True})
        self.assertEqual([r["realtime_extracted"] for r in rows], [0, 0])
        self.assertEqual(await self.mgr.inbox.backlog(), (0, None))
        self.assertEqual([row["conversation_id"] for row in rows], [cid, cid])
        self.assertEqual(await recent(umo, conversation_id=cid), [])
        await self.sql("DROP TRIGGER fail_receipt")
        await self.reload()
        await self.turn("不属于被拒绝窗口的一条新消息", **identity)
        self.assertEqual(len(self.prompts()), 1)
        self.assertEqual(
            await self.mgr.inbox.status_counts(), {"upstream_refused": 2, "pending": 1}
        )

    async def test_legacy_schema_migration_and_inbox_clear(self):
        from astrbot_plugin_simple_long_memory.maintenance.inbox import (
            _CREATE_TABLE_SQL,
        )

        await self.sql("DROP TABLE maintenance_inbox")
        legacy_schema = _CREATE_TABLE_SQL.replace("    source_id INTEGER,\n", "")
        await self.sql(legacy_schema)
        await self.sql(
            "INSERT INTO maintenance_inbox (id, umo, created_at, user_text, status) VALUES "
            "(10,'webchat:FriendMessage:tester','2020-01-01','legacy-pending','pending'), "
            "(21,'webchat:FriendMessage:tester','2020-01-01','legacy-refusal','upstream_refused')"
        )
        await self.plugin._initialize_archive()
        self.addAsyncCleanup(self.plugin.terminate)
        if self.plugin._archive_store is not None:
            state_store = PluginStateStore(self.plugin._archive_store)
            await state_store.delete(plugin_main.PLUGIN_STATE_MIGRATION_MARKER)
            await state_store.delete(JOURNAL_KV_KEY)
        journal = ExtractionJournal(self.plugin.get_kv_data, self.plugin.put_kv_data)
        await journal.prepare([{"_extract_block": "old"}], {"old": [10]}, {}, "")
        await self.reload()
        await self.turn("new-data-one")
        self.assertEqual(self.prompts(), [])
        target = f"target-{self.kb_name}"
        await self.context.kb_manager.create_kb(
            target, embedding_provider_id=EMBEDDING_PROVIDER_ID
        )
        result = await self.mgr.rebuild_memories(target_kb_name=target)
        self.assertTrue(result["migration_committed"], result)
        await self.turn("new-data-two")
        prompts = self.prompts()
        self.assertEqual(len(prompts), 1)
        self.assertNotIn("legacy-", prompts[0])
        self.assertIn("new-data-one", prompts[0])
        self.assertIn("new-data-two", prompts[0])
        rows = await self.mgr.inbox.export_all()
        self.assertEqual([r["id"] for r in rows[:2]], [10, 21])
        self.assertEqual([r["source_id"] for r in rows[:2]], [None, None])
        self.assertEqual(
            [r["status"] for r in rows[:2]], ["pending", "upstream_refused"]
        )
        self.assertEqual([r["realtime_extracted"] for r in rows], [0, 0, 1, 1])
        await self.turn("new-data-three")
        self.assertEqual(await self.mgr.inbox.clear_all(), 5)
        self.assertEqual(await self.mgr.inbox.export_all(), [])
        self.assertEqual(
            await self.plugin.get_kv_data(JOURNAL_KV_KEY, None), journal.state
        )

    async def test_realtime_batch_ignores_rows_without_snapshot(self):
        await self.sql(
            "INSERT INTO maintenance_inbox "
            "(umo, created_at, realtime_snapshot, realtime_batch) VALUES "
            "('qq:FriendMessage:u1','2026-01-01',NULL,'empty-key'), "
            "('qq:FriendMessage:u1','2026-01-01',NULL,'mixed-key'), "
            "('qq:FriendMessage:u1','2026-01-01','{}','mixed-key')"
        )
        windows = self.mgr.inbox.realtime
        self.assertIsNone(await windows.load("empty-key"))
        await windows.save_plan("mixed-key", {"refused": True})
        self.assertEqual((await windows.load("mixed-key")).plan, {"refused": True})
