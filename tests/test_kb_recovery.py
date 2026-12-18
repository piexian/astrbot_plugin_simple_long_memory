"""KBHelper / FaissVecDB 失效后的真实栈恢复回归。

全部使用真实 AstrBot 4.30 组件：KnowledgeBaseManager.update_kb 替换 helper、
真实 KBHelper.terminate/initialize、真实 FaissVecDB/DocumentStorage 与
MemoryManager/ContactIndex/MemoryLinkManager/MaintenanceInbox。
"""

from __future__ import annotations

import asyncio
import unittest

from astrbot_plugin_simple_long_memory.maintenance.inbox import InboxRecord
from astrbot_plugin_simple_long_memory.maintenance.runner import MaintenanceRunner
from real_stack import (
    RealStackTestCase,
    make_memory_meta,
    real_message_event,
)
from sqlalchemy import event

RECENT_CREATED_AT = "2026-11-27T00:00:00+00:00"
OWNER_USER_ID = "qq_u1"
UMO = "qq:FriendMessage:u1"


def _event():
    return real_message_event(umo=UMO, sender_id="u1", sender_name="小明")


def _meta(uri: str) -> dict:
    return make_memory_meta(
        uri,
        owner=OWNER_USER_ID,
        umo=UMO,
        created_at=RECENT_CREATED_AT,
    )


def _inbox_record(umo: str = UMO) -> InboxRecord:
    return InboxRecord(
        umo=umo,
        platform_id="qq",
        session_type="private",
        session_id="u1",
        conversation_id="c1",
        sender_id="u1",
        sender_name="小明",
        user_text="今天聊咖啡",
        assistant_brief="记住了",
    )


class KBRecoveryTests(RealStackTestCase):
    async def asyncSetUp(self):
        await self.start_stack(
            with_decision=False,
            with_plugin=True,
            config={"recall_sparse_fusion": False, "use_reranker": False},
        )
        await self.mgr.vec_db.insert(
            "用户喜欢喝手冲咖啡", _meta("facts://coffee"), "doc-coffee"
        )

    async def _recall_uris(self) -> list[str]:
        memories = await self.mgr.recall_memories(_event(), "咖啡", top_k=5)
        return [memory["metadata"]["uri"] for memory in memories]

    async def _inbox_rows(self, vec_db, umo: str = UMO) -> list:
        from sqlalchemy import text as sa_text

        async with vec_db.document_storage.get_session() as session:
            return (
                await session.execute(
                    sa_text("SELECT id, umo FROM maintenance_inbox WHERE umo = :umo"),
                    {"umo": umo},
                )
            ).all()

    async def test_update_kb_replacement_is_adopted_by_recall_and_append(self):
        old_helper = self.mgr._kb_helper
        kb_id = old_helper.kb.kb_id
        new_helper = await self.context.kb_manager.update_kb(kb_id, self.kb_name)

        self.assertIsNot(new_helper, old_helper)
        self.assertIs(self.context.kb_manager.kb_insts[kb_id], new_helper)
        self.assertFalse(hasattr(old_helper, "vec_db"))
        # 插件仍缓存旧 helper，恢复时必须改认管理器的现行 helper
        self.assertIs(self.mgr._kb_helper, old_helper)

        self.assertEqual(await self._recall_uris(), ["facts://coffee"])
        self.assertIs(self.mgr._kb_helper, new_helper)

        row_id = await self.mgr.inbox.append(_inbox_record())
        self.assertIsNotNone(row_id)
        rows = await self._inbox_rows(new_helper.vec_db)
        self.assertEqual([int(row.id) for row in rows], [row_id])

        uri = await self.mgr.store_memory(_event(), "用户常驻杭州", "facts")
        docs = await new_helper.vec_db.document_storage.get_documents(
            metadata_filters={"uri": uri}, limit=1
        )
        self.assertEqual(len(docs), 1)

    async def test_terminated_helper_rebuilds_vec_db_for_recall_and_append(self):
        helper = self.mgr._kb_helper
        await helper.terminate()
        self.assertFalse(hasattr(helper, "vec_db"))

        self.assertEqual(await self._recall_uris(), ["facts://coffee"])
        self.assertTrue(hasattr(helper, "vec_db"))
        self.assertIs(self.mgr.vec_db, helper.vec_db)

        row_id = await self.mgr.inbox.append(_inbox_record())
        self.assertIsNotNone(row_id)
        rows = await self._inbox_rows(helper.vec_db)
        self.assertEqual([int(row.id) for row in rows], [row_id])

    async def test_closed_vec_db_reconnects_storage_and_keeps_reads_non_empty(self):
        vec_db = self.mgr._kb_helper.vec_db
        await vec_db.close()
        self.assertIsNone(vec_db.document_storage.engine)

        recovered = await asyncio.gather(
            *(self.mgr.ensure_kb_ready() for _ in range(5))
        )
        self.assertTrue(all(item is vec_db for item in recovered))
        self.assertIsNotNone(vec_db.document_storage.engine)

        self.assertEqual(await self._recall_uris(), ["facts://coffee"])
        self.assertIs(self.mgr.vec_db, vec_db)

        row_id = await self.mgr.inbox.append(_inbox_record())
        self.assertIsNotNone(row_id)
        rows = await self._inbox_rows(vec_db)
        self.assertEqual([int(row.id) for row in rows], [row_id])

    async def test_background_stage_recovers_terminated_helper(self):
        helper = self.mgr._kb_helper
        await helper.terminate()
        self.assertFalse(hasattr(helper, "vec_db"))

        runner = MaintenanceRunner(
            context=self.context,
            memory_mgr=self.mgr,
            llm=self.make_llm(),
            config={},
        )
        result = await runner.run_test_stage("purge")

        self.assertEqual(result["stage"], "purge")
        self.assertTrue(hasattr(helper, "vec_db"))
        self.assertIs(self.mgr.vec_db, helper.vec_db)

    async def test_concurrent_store_during_flush_keeps_pending_in_kv(self):
        self.plugin.plugin_id = f"test/{self.kb_name}"
        self.mgr._kv_put = self.plugin.put_kv_data
        self.mgr._kv_delete = self.plugin.delete_kv_data
        flush_queried = asyncio.Event()
        engine = self.mgr.vec_db.document_storage.engine.sync_engine

        def on_cursor(conn, cursor, statement, parameters, context, executemany):
            if statement.lstrip().startswith("SELECT") and "documents" in statement:
                flush_queried.set()

        event.listen(engine, "before_cursor_execute", on_cursor)
        self.addCleanup(event.remove, engine, "before_cursor_execute", on_cursor)
        self.mgr._rebuilding = True
        await self.mgr.store_memory(
            _event(), "用户喜欢喝红茶", "preference", uri="facts://tea"
        )

        flush_task = asyncio.create_task(self.mgr._flush_pending_writes())
        await asyncio.wait_for(flush_queried.wait(), timeout=2)
        await self.mgr.store_memory(
            _event(), "用户常驻杭州", "preference", uri="facts://concurrent"
        )
        flushed = await flush_task
        pending_uris = [item["uri"] for item in self.mgr._pending_writes]
        persisted = await self.plugin.get_kv_data("rebuild_pending_writes", None)
        self.assertEqual(
            (flushed, pending_uris, self.mgr.is_rebuilding),
            (1, ["facts://concurrent"], True),
        )
        self.assertEqual([item["uri"] for item in persisted], ["facts://concurrent"])

    async def test_rebuild_waits_inflight_write_and_rejects_reentry(self):
        vec_db = self.mgr.vec_db
        real_insert = vec_db.insert
        real_verify = self.mgr._verify_rebuild_integrity
        real_idle_wait = self.mgr._direct_writes_idle.wait
        write_started, release_write = asyncio.Event(), asyncio.Event()
        verify_started, release_verify = asyncio.Event(), asyncio.Event()
        rebuild_draining = asyncio.Event()

        async def gated_insert(*args, **kwargs):
            if not release_write.is_set():
                write_started.set()
                await release_write.wait()
            return await real_insert(*args, **kwargs)

        async def gated_verify(*args, **kwargs):
            verify_started.set()
            await release_verify.wait()
            return await real_verify(*args, **kwargs)

        async def gated_idle_wait():
            rebuild_draining.set()
            return await real_idle_wait()

        vec_db.insert = gated_insert
        self.mgr._verify_rebuild_integrity = gated_verify
        self.mgr._direct_writes_idle.wait = gated_idle_wait
        self.addCleanup(setattr, vec_db, "insert", real_insert)
        self.addCleanup(setattr, self.mgr, "_verify_rebuild_integrity", real_verify)
        self.addCleanup(setattr, self.mgr._direct_writes_idle, "wait", real_idle_wait)
        self.addCleanup(release_write.set)
        self.addCleanup(release_verify.set)

        write_task = asyncio.create_task(
            self.mgr.store_memory(
                _event(), "用户喜欢喝绿茶", "preference", uri="facts://green-tea"
            )
        )
        await asyncio.wait_for(write_started.wait(), timeout=2)
        rebuild_task = asyncio.create_task(self.mgr.rebuild_memories())
        await asyncio.wait_for(rebuild_draining.wait(), timeout=2)
        with self.assertRaisesRegex(RuntimeError, "重建/迁移正在进行中"):
            await asyncio.wait_for(self.mgr.rebuild_memories(), timeout=2)
        self.assertFalse(rebuild_task.done())

        release_write.set()
        await asyncio.wait_for(verify_started.wait(), timeout=2)
        self.assertTrue(self.mgr.is_rebuilding)
        with self.assertRaisesRegex(RuntimeError, "重建/迁移正在进行中"):
            await asyncio.wait_for(self.mgr.rebuild_memories(), timeout=2)
        self.assertTrue(self.mgr.is_rebuilding)

        late_task = asyncio.create_task(
            self.mgr.store_memory(
                _event(), "用户常驻上海", "facts", uri="facts://shanghai"
            )
        )
        release_verify.set()
        result = await asyncio.wait_for(rebuild_task, timeout=5)
        await asyncio.wait_for(asyncio.gather(write_task, late_task), timeout=5)

        self.assertFalse(self.mgr.is_rebuilding)
        self.assertEqual((result["total"], result["verification"]["actual"]), (1, 1))
        for uri in ("facts://coffee", "facts://green-tea", "facts://shanghai"):
            self.assertTrue((await self.doc_meta(uri))["is_memory_record"])


if __name__ == "__main__":
    unittest.main()
