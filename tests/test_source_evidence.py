"""原文来源授权、精确删除和删除后后台任务行为的真实栈回归。"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from astrbot.core.message.components import Plain
from astrbot_plugin_simple_long_memory.core.archive import (
    ArchiveAuthorizationError,
    MessageArchive,
)
from astrbot_plugin_simple_long_memory.core.storage import (
    MemorySourceStore,
    PluginStore,
)
from astrbot_plugin_simple_long_memory.maintenance.inbox import (
    InboxRecord,
    MaintenanceInbox,
)
from astrbot_plugin_simple_long_memory.maintenance.runner import MaintenanceRunner
from real_stack import RealStackTestCase, real_message_event


class SourceEvidenceRealStackTests(RealStackTestCase):
    async def asyncSetUp(self):
        await self.start_stack(
            with_decision=False,
            config={
                "archive_enabled": True,
                "maintenance_enabled": True,
                "auto_memorize": False,
            },
        )
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.source_db = PluginStore(Path(self.directory.name) / "memory.db")
        await self.source_db.initialize()
        self.addAsyncCleanup(self.source_db.close)
        self.source_store = MemorySourceStore(self.source_db)
        self.mgr.set_source_store(self.source_store)
        self.inbox = MaintenanceInbox(self.mgr.vec_db)
        self.assertTrue(await self.inbox.ensure_table())
        self.mgr.inbox = self.inbox
        self.archive = MessageArchive(self.source_db, self.mgr.delete_source_evidence)

    @staticmethod
    def _event(umo: str, sender_id: str, *, admin: bool = False, text: str = "原文"):
        event = real_message_event(
            umo=umo,
            sender_id=sender_id,
            sender_name=sender_id,
            message_str=text,
            admin=admin,
            group_id=umo.rsplit(":", 1)[-1] if ":GroupMessage:" in umo else "",
        )
        event.created_at = datetime(2026, 11, 27, tzinfo=timezone.utc).timestamp()
        event.message_obj.message = [Plain(text)]
        return event

    async def _archive(self, event, cid: str):
        source_id = await self.archive.receive(event)
        self.assertIsNotNone(source_id)
        await self.archive.bind(event, cid)
        return source_id

    async def test_group_query_is_bound_to_current_umo_and_conversation(self):
        current = self._event("qq:GroupMessage:g1", "u1", text="群一原文")
        other = self._event("qq:GroupMessage:g2", "u1", text="群二原文")
        current_id = await self._archive(current, "c1")
        await self._archive(other, "c1")

        records = await self.archive.query(current, conversation_id="c1", limit=50)
        self.assertEqual([row["source_id"] for row in records], [current_id])
        self.assertEqual(records[0]["user_text"], "群一原文")
        with pytest.raises(ArchiveAuthorizationError):
            await self.archive.query(
                current,
                umo="qq:GroupMessage:g2",
                conversation_id="c1",
            )

    async def test_private_query_rejects_another_umo(self):
        current = self._event("qq:FriendMessage:u1", "u1", text="私聊原文")
        await self._archive(current, "c1")
        with pytest.raises(ArchiveAuthorizationError):
            await self.archive.query(
                current,
                umo="qq:FriendMessage:u2",
                sender_id="u2",
            )

    async def test_admin_exact_delete_cleans_links_inbox_and_kb(self):
        first = self._event("qq:GroupMessage:g1", "u1", text="删除一")
        second = self._event("qq:GroupMessage:g1", "u2", text="保留二")
        first_id = await self._archive(first, "c1")
        second_id = await self._archive(second, "c1")
        first_uri = await self.mgr.store_memory(
            first,
            "来源一记忆",
            "facts",
            memory_scope="group",
            source_ids=[first_id],
        )
        second_uri = await self.mgr.store_memory(
            second,
            "来源二记忆",
            "facts",
            memory_scope="group",
            source_ids=[second_id],
        )
        for source_id, sender_id in ((first_id, "u1"), (second_id, "u2")):
            await self.inbox.append(
                InboxRecord(
                    umo="qq:GroupMessage:g1",
                    platform_id="qq",
                    session_type="group",
                    session_id="g1",
                    conversation_id="c1",
                    sender_id=sender_id,
                    sender_name=sender_id,
                    user_text=f"Inbox-{sender_id}",
                    assistant_brief="brief",
                    source_id=source_id,
                )
            )

        admin = self._event("qq:FriendMessage:admin", "admin", admin=True)
        preview = await self.archive.preview_delete(
            admin,
            umo="qq:GroupMessage:g1",
            conversation_id="c1",
            sender_id="u1",
        )
        self.assertEqual(preview["count"], 1)
        result = await self.archive.delete(
            admin,
            umo="qq:GroupMessage:g1",
            conversation_id="c1",
            sender_id="u1",
            expected_fingerprint=preview["fingerprint"],
        )
        self.assertEqual(result["status"], "deleted")
        self.assertEqual(result["source_turns"], 1)
        self.assertEqual(result["source_memory_links"], 1)
        self.assertEqual(result["inbox_rows"], 1)
        self.assertEqual(await self.source_store.list_sources(first_uri), [])
        self.assertEqual(
            [
                row["source_id"]
                for row in await self.source_store.list_sources(second_uri)
            ],
            [second_id],
        )
        inbox_rows = await self.inbox.fetch_recent_rows_for_umo(
            "qq:GroupMessage:g1", conversation_id="c1"
        )
        self.assertEqual([row.source_id for row in inbox_rows], [second_id])
        exported = await self.inbox.export_all()
        deleted_inbox = next(row for row in exported if row["source_id"] == first_id)
        self.assertEqual(deleted_inbox["user_text"], "")
        records = await self.archive.query(second, conversation_id="c1")
        self.assertEqual([row["source_id"] for row in records], [second_id])
        self.assertEqual(
            await self.mgr.vec_db.document_storage.get_documents(
                metadata_filters={"uri": first_uri}, limit=10
            ),
            [],
        )

    async def test_old_extraction_operation_with_missing_source_is_skipped(self):
        event = self._event("qq:FriendMessage:u1", "u1", text="会被删除")
        source_id = await self._archive(event, "c1")
        row_id = await self.inbox.append(
            InboxRecord(
                umo="qq:FriendMessage:u1",
                platform_id="qq",
                session_type="private",
                session_id="u1",
                conversation_id="c1",
                sender_id="u1",
                sender_name="u1",
                user_text="会被删除",
                assistant_brief="brief",
                source_id=source_id,
            )
        )
        result = await self.archive.delete(event, source_id=source_id)
        self.assertEqual(result["status"], "deleted")
        runner = MaintenanceRunner(
            self.context,
            self.mgr,
            self.make_llm(max_calls=1),
            {"archive_enabled": True},
        )
        ok = await runner._execute_create(
            {
                "type": "create",
                "content": "删除后的提取不应重新写入",
                "domain": "facts",
                "scope": "personal",
                "umo": "qq:FriendMessage:u1",
                "subject": "u1",
                "subjects": ["u1"],
                "sender_ids": ["u1"],
                "_extract_row_ids": [row_id],
                "source_conversation_id": "c1",
                "_extract_id": "old-task",
            }
        )
        self.assertFalse(ok)
        self.assertEqual(
            await self.mgr.vec_db.document_storage.get_documents(
                metadata_filters={"extraction_id": "old-task"}, limit=10
            ),
            [],
        )
