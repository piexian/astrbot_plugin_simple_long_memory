"""原文证据采集与生命周期接入的真实 AstrBot 栈回归。"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from astrbot.api.event import ResultContentType
from astrbot.api.provider import LLMResponse
from astrbot.core.agent.message import Message
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.message.components import Plain
from astrbot_plugin_simple_long_memory import main as plugin_main
from astrbot_plugin_simple_long_memory.core.archive import CONVERSATION_ID_EXTRA
from astrbot_plugin_simple_long_memory.core.storage import SourceTurn
from astrbot_plugin_simple_long_memory.main import MemoryPlugin
from real_stack import RealStackTestCase, real_message_event
from sqlalchemy import select


class ArchiveCaptureRealStackTests(RealStackTestCase):
    async def asyncSetUp(self):
        await self.start_stack(
            with_decision=False,
            config={
                "auto_memorize": True,
                "extraction": {
                    "archive_enabled": True,
                    "archive_retention_days": 30,
                },
            },
        )
        self._archive_dir = TemporaryDirectory()
        self._archive_patch = patch.object(
            plugin_main.StarTools,
            "get_data_dir",
            return_value=Path(self._archive_dir.name),
        )
        self._archive_patch.start()
        self.addCleanup(self._archive_patch.stop)
        self.addCleanup(self._archive_dir.cleanup)
        self.plugin = MemoryPlugin(self.context, dict(self.config))
        await self.plugin.initialize()
        self.addAsyncCleanup(self.plugin.terminate)

    async def _rows(self) -> list[SourceTurn]:
        assert self.plugin._archive_store is not None
        async with self.plugin._archive_store.get_session() as session:
            result = await session.execute(select(SourceTurn).order_by(SourceTurn.id))
            return list(result.scalars())

    @staticmethod
    def _message(event, text: str) -> None:
        event.message_obj.message = [Plain(text)]

    async def test_archive_is_opt_in(self):
        self.plugin.config["archive_enabled"] = "false"
        event = real_message_event(message_str="默认不采集")
        self._message(event, "默认不采集")

        await self.plugin.capture_archive_message(event)

        self.assertEqual(await self._rows(), [])

    async def test_archive_cid_does_not_depend_on_memory_manager(self):
        event = real_message_event(message_str="无 KB 原文")
        self._message(event, "无 KB 原文")
        await self.plugin.capture_archive_message(event)

        cid = await self.context.conversation_manager.new_conversation(
            event.unified_msg_origin
        )
        conversation = await self.context.conversation_manager.get_conversation(
            event.unified_msg_origin, cid
        )
        self.assertIsNotNone(conversation)
        request = event.request_llm(prompt="无 KB 原文", conversation=conversation)
        self.plugin.memory_mgr = None
        await self.plugin.inject_memories(event, request)
        await self.plugin.on_agent_begin(
            event,
            ContextWrapper(context=None, messages=[]),
        )

        rows = await self._rows()
        self.assertEqual(rows[0].conversation_id, cid)

    async def test_private_message_is_archived_and_database_closes(self):
        event = real_message_event(message_str="私聊原文")
        self._message(event, "私聊原文")
        await self.plugin.capture_archive_message(event)

        cid = await self.context.conversation_manager.new_conversation(
            event.unified_msg_origin
        )
        await self.context.conversation_manager.new_conversation(
            event.unified_msg_origin
        )
        event.set_extra(CONVERSATION_ID_EXTRA, cid)
        await self.plugin.on_agent_begin(
            event,
            ContextWrapper(
                context=None,
                messages=[Message(role="user", content="私聊原文")],
            ),
        )
        await self.plugin.on_agent_done(
            event,
            ContextWrapper(
                context=None,
                messages=[],
                run_end_reason="completed",
            ),
            LLMResponse(role="assistant", completion_text="已记录"),
        )

        rows = await self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].user_text, "私聊原文")
        self.assertEqual(rows[0].conversation_id, cid)
        self.assertEqual(rows[0].status, "generated")
        self.assertEqual(rows[0].assistant_text, "已记录")

        store = self.plugin._archive_store
        self.assertIsNotNone(store)
        engine = store._engine
        assert engine is not None
        await self.plugin.terminate()
        self.assertIsNone(store._engine)
        self.assertIsNone(store._session_factory)
        self.assertEqual(engine.sync_engine.pool.checkedout(), 0)

    async def test_streaming_send_marks_archived_turn_sent(self):
        event = real_message_event(message_str="流式原文")
        self._message(event, "流式原文")
        await self.plugin.capture_archive_message(event)
        result = event.make_result().message("流式回复")
        result.set_result_content_type(ResultContentType.STREAMING_RESULT)
        event.set_result(result)

        await self.plugin.after_message_sent(event)

        rows = await self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].status, "sent")
        self.assertEqual(rows[0].assistant_text, "流式回复")

    async def test_unprompted_group_command_and_internal_event_are_skipped(self):
        group = real_message_event(
            umo="webchat:GroupMessage:group-1",
            sender_id="group-user",
            group_id="group-1",
            message_str="未唤醒群消息",
        )
        self._message(group, "未唤醒群消息")
        await self.plugin.capture_archive_message(group)
        self.assertEqual(await self._rows(), [])

        self.plugin.config["archive_unprompted_groups"] = True
        opted_in = real_message_event(
            umo="webchat:GroupMessage:group-2",
            sender_id="group-user",
            group_id="group-2",
            message_str="已选择采集",
        )
        self._message(opted_in, "已选择采集")
        await self.plugin.capture_archive_message(opted_in)
        self.plugin.config["archive_unprompted_groups"] = "false"
        malformed_opt_in = real_message_event(
            umo="webchat:GroupMessage:group-3",
            sender_id="group-user",
            group_id="group-3",
            message_str="错误类型不采集",
        )
        self._message(malformed_opt_in, "错误类型不采集")
        await self.plugin.capture_archive_message(malformed_opt_in)
        self.assertEqual([row.user_text for row in await self._rows()], ["已选择采集"])
        self.plugin.config["archive_unprompted_groups"] = True

        command = real_message_event(message_str="/memory list")
        self._message(command, "/memory list")
        command.set_extra("_consumed_wake_prefix", "/")
        await self.plugin.capture_archive_message(command)

        internal = real_message_event(message_str="维护内部内容")
        self._message(internal, "维护内部内容")
        internal._is_maintenance_internal = True
        await self.plugin.capture_archive_message(internal)

        rows = await self._rows()
        self.assertEqual([row.user_text for row in rows], ["已选择采集"])

    async def test_cancelled_and_error_turns_are_retained_without_sent(self):
        cancelled = real_message_event(message_str="取消前的原文")
        self._message(cancelled, "取消前的原文")
        await self.plugin.capture_archive_message(cancelled)
        await self.plugin.on_agent_done(
            cancelled,
            ContextWrapper(context=None, messages=[], run_end_reason="cancelled"),
            LLMResponse(role="assistant", completion_text="未发送"),
        )

        failed = real_message_event(message_str="错误前的原文")
        self._message(failed, "错误前的原文")
        await self.plugin.capture_archive_message(failed)
        await self.plugin.on_agent_done(
            failed,
            ContextWrapper(context=None, messages=[], run_end_reason="error"),
            None,
        )

        rows = await self._rows()
        self.assertEqual([row.status for row in rows], ["cancelled", "error"])
        self.assertTrue(all(row.status != "sent" for row in rows))
        self.assertTrue(all(row.assistant_text == "" for row in rows))
