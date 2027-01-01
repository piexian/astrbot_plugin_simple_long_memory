"""后台采集、缓冲表与准入闸门真实链路测试：真实 AstrBot 4.30 栈端到端。

不模拟任何 AstrBot 接口：Context、ConversationManager、AstrMessageEvent、
Message、LLMResponse、ProviderRequest、MemoryPlugin、MemoryManager、
MaintenanceInbox 全部为真实实例，LLM 响应由标准库本地 HTTP 服务脚本化应答。
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.core.agent.message import Message
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.astr_agent_runtime.subagents.context import SubAgentContext
from astrbot.core.message.components import Plain
from astrbot.core.star.filter.command import CommandFilter
from astrbot.core.star.star_handler import star_handlers_registry
from astrbot_plugin_simple_long_memory.core.storage import SourceTurn
from astrbot_plugin_simple_long_memory.maintenance.inbox import (
    INBOX_MAX_RETRIES,
    InboxRecord,
)
from real_stack import (
    CHAT_PROVIDER_ID,
    RealStackTestCase,
    real_message_event,
)
from sqlalchemy import text as sa_text


def _now() -> datetime:
    return datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)


def _gate_chat_payload(candidate_id, *, durable=0.95, risk=0.05):
    return json.dumps(
        {
            "results": [
                {
                    "id": candidate_id,
                    "has_durable_value": durable,
                    "persona_or_behavior_control": risk,
                    "emotion_or_grudge": risk,
                    "ephemeral_or_system_noise": risk,
                }
            ]
        },
        ensure_ascii=False,
    )


def _inbox_row(
    created_at,
    *,
    umo="qq:private:u1",
    cid="c1",
    sender_id="u1",
    sender_name="小明",
    text="聊" * 200,
    brief="",
    source_id=None,
):
    """按采集写入的形状构造缓冲行。"""
    return InboxRecord(
        umo=umo,
        platform_id=umo.split(":", 1)[0],
        session_type="private",
        session_id=umo.rsplit(":", 1)[-1],
        conversation_id=cid,
        sender_id=sender_id,
        sender_name=sender_name,
        user_text=text,
        assistant_brief=brief,
        created_at=created_at,
        source_id=source_id,
    )


class _RealChainCase(RealStackTestCase):
    """真实 Context + 真实事件 + 真实缓冲表的公共装配方。"""

    def _config(self):
        return {
            "maintenance": {"enabled": True},
            "auto_memorize": False,
            "extraction": {
                "archive_enabled": True,
                "extraction_interval": 1,
                "extraction_min_content_length": 1,
            },
            "extraction_provider_id": CHAT_PROVIDER_ID,
        }

    async def asyncSetUp(self):
        await self.start_stack(
            with_decision=False,
            config=self._config(),
            with_plugin=True,
        )
        self.inbox = self.mgr.inbox
        self.assertIsNotNone(self.inbox)
        self.assertTrue(self.inbox.ready)

    def _run_context(
        self, event, messages, *, end_reason="completed", is_subagent=False
    ):
        inner = (
            SubAgentContext(context=self.context, event=event, is_subagent=True)
            if is_subagent
            else None
        )
        return ContextWrapper(
            context=inner,
            messages=messages,
            run_end_reason=end_reason,
        )

    async def _finish_turn(
        self,
        event,
        messages,
        *,
        assistant_text="好的，记住了",
        end_reason="completed",
        role="assistant",
    ):
        response = LLMResponse(role=role, completion_text=assistant_text)
        await self.plugin.on_agent_done(
            event,
            self._run_context(event, messages, end_reason=end_reason),
            response,
        )

    async def _turn(self, event, messages, *, is_subagent=False, **finish):
        await self.plugin.on_agent_begin(
            event, self._run_context(event, messages, is_subagent=is_subagent)
        )
        await self._finish_turn(event, messages, **finish)

    async def _single_turn(
        self, message_str="我最近搬到杭州工作了，做后端开发", **finish
    ):
        event = real_message_event(message_str=message_str)
        messages = [Message(role="user", content=message_str)]
        await self._turn(event, messages, **finish)
        return event

    async def _rows(self):
        return await self.inbox._fetch_rows(3)


class InboxCollectionRealChainTests(_RealChainCase):
    async def test_normal_turn_appends_row_with_trusted_fields(self):
        sender_id = f"inbox-{self.kb_name}"
        event = real_message_event(
            umo=f"webchat:FriendMessage:{sender_id}",
            sender_id=sender_id,
            message_str="我最近搬到杭州工作了，做后端开发",
        )
        await self.plugin._initialize_archive()
        self.addAsyncCleanup(self.plugin.terminate)
        event.message_obj.message = [Plain(event.message_str)]
        await self.plugin.capture_archive_message(event)
        source_id = event.get_extra("slm_source_id")
        self.assertIsInstance(source_id, int)
        await self._turn(
            event,
            [Message(role="user", content=event.message_str)],
            assistant_text="好的，祝你工作顺利，杭州是个好城市",
        )
        rows = await self._rows()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row.umo, event.unified_msg_origin)
        self.assertEqual(row.platform_id, "webchat")
        self.assertEqual(row.session_type, "private")
        self.assertEqual(row.session_id, sender_id)
        self.assertEqual(row.sender_id, sender_id)
        self.assertEqual(row.sender_name, "测试用户")
        self.assertEqual(row.user_text, "我最近搬到杭州工作了，做后端开发")
        self.assertEqual(row.assistant_brief, "好的，祝你工作顺利，杭州是个好城市")
        self.assertEqual(row.source_id, source_id)
        async with self.plugin._archive_store.get_session() as session:
            source = await session.get(SourceTurn, source_id)
        self.assertIsNotNone(source)
        self.assertEqual(source.user_text, row.user_text)
        self.assertFalse(row.realtime_extracted)
        # 采集只读会话：不建 conversation，也不给行绑定会话 ID
        self.assertEqual(row.conversation_id, "")
        conversations = await self.context.conversation_manager.get_conversations(
            event.unified_msg_origin
        )
        self.assertEqual(conversations, [])

    async def test_wake_prefix_only_excludes_matched_commands(self):
        handlers = star_handlers_registry.get_handlers_by_module_name(
            type(self.plugin).__module__
        )
        handler = next(h for h in handlers if h.handler_name == "cmd_stats")
        command = CommandFilter("stats", handler_md=handler)
        for prefix, text in (("!", "正常提问"), ("小助手", "聊聊近况"), ("!", "stats")):
            event = real_message_event(message_str=text)
            event.is_at_or_wake_command = True
            event.set_extra("_consumed_wake_prefix", prefix)
            matched = command.filter(event, self.context.get_config())
            self.assertEqual(matched, text == "stats")
            params = {}
            if matched:
                params[handler.handler_full_name] = event.get_extra("parsed_params")
            event.set_extra("handlers_parsed_params", params)
            await self._turn(event, [Message(role="user", content=text)])

        self.assertEqual(
            [row.user_text for row in await self._rows()], ["正常提问", "聊聊近况"]
        )

    async def test_foreign_request_does_not_fall_back_to_the_selected_branch(self):
        manager = self.context.conversation_manager
        umo = "webchat:FriendMessage:local"
        cid = await manager.new_conversation(umo)
        other = "webchat:FriendMessage:elsewhere"
        foreign_id = await manager.new_conversation(other)
        foreign = await manager.get_conversation(other, foreign_id)
        self.assertIsNotNone(foreign)
        for conversation in (foreign, None):
            event = real_message_event(umo=umo, sender_id="local")
            request = ProviderRequest(
                prompt=event.message_str, conversation=conversation
            )
            await self.plugin.inject_memories(event, request)
            await self._turn(event, [Message(role="user", content=event.message_str)])

        (row,) = await self._rows()
        self.assertEqual((row.umo, row.conversation_id), (umo, cid))
        recent = self.inbox.fetch_recent_rows_for_umo
        self.assertEqual(await recent(umo), [])
        self.assertEqual(await recent(other, conversation_id=cid), [])
        visible = await recent(umo, conversation_id=cid)
        self.assertEqual([item.id for item in visible], [row.id])
        self.assertTrue(await self.inbox.mark_rows([row.id], "upstream_refused"))
        self.assertEqual(await recent(umo, conversation_id=cid), [])

    async def test_non_collectable_turns_are_dropped(self):
        # 命令轮次：斜杠命令与已识别命令名都不入缓冲
        await self._single_turn(message_str="/memory status")
        await self._single_turn(message_str="memory review 3")
        # 核心剥离 "/" 后 help 等其他命令靠已消费前缀标记识别
        prefixed = real_message_event(message_str="help")
        prefixed.set_extra("_consumed_wake_prefix", "/")
        await self._turn(prefixed, [Message(role="user", content="help")])
        # 用户文本过短且内容几乎全在助手输出：单向回显不入缓冲
        await self._single_turn(message_str="嗯", assistant_text="好的")
        await self._single_turn(
            message_str="好的",
            assistant_text="这是一段非常长的助手输出" + "内容" * 120,
        )
        # 未正常结束的轮次：取消、错误、非 assistant 角色
        await self._single_turn(end_reason="cancelled")
        await self._single_turn(end_reason="error")
        await self._single_turn(role="err", assistant_text="")
        # 排除的轮次种类：wakeup 事件、子代理、后台整理内部调用
        wakeup = real_message_event(message_str="定时任务输出")
        wakeup.event_kind = "agent_wakeup"
        await self._turn(wakeup, [Message(role="user", content="定时任务输出")])
        sub_event = real_message_event(message_str="子代理的中间过程")
        await self._turn(
            sub_event,
            [Message(role="user", content="子代理的中间过程")],
            is_subagent=True,
            assistant_text="子代理回复",
        )
        internal = real_message_event(message_str="后台整理内部轮次")
        internal._is_maintenance_internal = True
        await self._turn(internal, [Message(role="user", content="后台整理内部轮次")])
        self.assertEqual(await self._rows(), [])

        # 普通文本不带前缀标记：同一词也保留
        plain = real_message_event(message_str="help")
        await self._turn(plain, [Message(role="user", content="help")])
        rows = await self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].user_text, "help")

    async def test_steering_followup_keeps_user_text_order(self):
        event = real_message_event(message_str="帮我看看这个报错怎么解决")
        messages = [Message(role="user", content="帮我看看这个报错怎么解决")]
        await self.plugin.on_agent_begin(event, self._run_context(event, messages))
        messages.append(Message(role="assistant", content="看起来是配置问题"))
        messages.append(Message(role="user", content="对，我把超时时间改大到 30 秒了"))
        messages.append(Message(role="assistant", content="这样应该能缓解"))
        await self._finish_turn(event, messages, assistant_text="改完再观察一下")
        rows = await self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(
            rows[0].user_text,
            "帮我看看这个报错怎么解决\n对，我把超时时间改大到 30 秒了",
        )
        self.assertEqual(rows[0].assistant_brief, "改完再观察一下")

    async def test_assistant_brief_is_capped_and_falls_back(self):
        long_reply = "长回复" * 300
        await self._single_turn(assistant_text=long_reply)
        rows = await self._rows()
        self.assertEqual(len(rows), 1)
        self.assertGreater(len(long_reply), 300)
        self.assertEqual(len(rows[0].assistant_brief), 300)
        self.assertEqual(rows[0].assistant_brief, long_reply[:300])

        # response 为空但轮内已有助手回复：brief 回退到已收集内容，不为空
        event = real_message_event(message_str="帮我总结一下今天的安排")
        messages = [Message(role="user", content="帮我总结一下今天的安排")]
        await self.plugin.on_agent_begin(event, self._run_context(event, messages))
        messages.append(
            Message(role="assistant", content="上午有例会，下午两点和设计对齐")
        )
        await self.plugin.on_agent_done(
            event,
            self._run_context(event, messages),
            LLMResponse(role="assistant", completion_text=""),
        )
        rows = await self._rows()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1].assistant_brief, "上午有例会，下午两点和设计对齐")

    async def test_collection_without_auto_memorize_makes_no_llm_calls(self):
        # maintenance_enabled=true、auto_memorize=false：只采集，不触发实时提取
        await self._single_turn()
        rows = await self._rows()
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0].realtime_extracted)
        self.assertEqual(self.server.request_log, [])


class RealtimeExtractionMarkTests(_RealChainCase):
    def _config(self):
        config = super()._config()
        config["auto_memorize"] = True
        return config

    async def _turn_with_request(self, message_str):
        event = real_message_event(message_str=message_str)
        request = ProviderRequest(prompt=message_str)
        await self.plugin.inject_memories(event, request)
        messages = [Message(role="user", content=message_str)]
        await self._turn(event, messages)
        await asyncio.gather(*tuple(self.plugin._background_tasks))
        return event

    async def test_row_marking_follows_model_invocation(self):
        self.server.queue_chat("[]")  # 模型返回空数组也算完成一次提取
        await self._turn_with_request("我最近搬到杭州工作了，做后端开发")
        rows = await self._rows()
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0].realtime_extracted)
        chat_kinds = [r["kind"] for r in self.server.request_log]
        self.assertEqual(chat_kinds, ["chat"])
        self.server.request_log.clear()

        # 未达提取间隔：模型未被调用，行保持 realtime_extracted=0
        self.plugin.config["extraction_interval"] = 5
        await self._turn_with_request("我最近搬到杭州工作了，做后端开发")
        rows = await self._rows()
        self.assertEqual(len(rows), 2)
        self.assertFalse(rows[1].realtime_extracted)
        self.assertEqual(self.server.request_log, [])

    async def test_refused_realtime_turn_is_not_requeued_for_background(self):
        await self.load_plugin_decision_provider()
        self.server.queue_chat(
            json.dumps([{"content": "用户每周游泳", "subject": "tester"}])
        )
        self.server.queue_decision_error(400, {})
        await self._turn_with_request("我每周游泳")
        self.assertEqual(await self.inbox.status_counts(), {"upstream_refused": 1})
        self.assertEqual(await self._rows(), [])
        self.assertEqual(await self.active_docs(), [])
        kinds = [r["kind"] for r in self.server.request_log]
        self.assertEqual(kinds, ["chat", "systemone"])
        self.assertTrue((await self.inbox.export_all())[0]["realtime_extracted"])


class MemoryStoreToolGateRealChainTests(_RealChainCase):
    async def _gate(self, content="用户每周三都去打羽毛球"):
        event = real_message_event()
        return await self.plugin._gate_tool_content(event, content)

    async def test_gate_outcomes_cover_approval_rejection_and_failure(self):
        self.server.queue_chat(_gate_chat_payload("tool"))
        self.assertIsNone(await self._gate())
        self.assertEqual([r["kind"] for r in self.server.request_log], ["chat"])

        self.server.queue_chat(_gate_chat_payload("tool", durable=0.2))
        self.assertEqual(
            await self._gate(),
            "Error: memory rejected by admission gate (rejected:has_durable_value)",
        )
        self.server.queue_chat(_gate_chat_payload("tool", risk=0.9))
        rejected = await self._gate()
        self.assertIn("persona_or_behavior_control", rejected)
        self.assertTrue(rejected.startswith("Error: memory rejected"))

        self.server.queue_chat("这不是 JSON")
        self.assertEqual(
            await self._gate(),
            "Error: memory gate temporarily unavailable, please retry later",
        )


class InboxAggregationTests(_RealChainCase):
    async def _append(self, *, minutes_ago, realtime=False, brief="助手回复", **fields):
        created_at = (_now() - timedelta(minutes=minutes_ago)).isoformat()
        row_id = await self.inbox.append(_inbox_row(created_at, brief=brief, **fields))
        self.assertIsNotNone(row_id)
        if realtime:
            async with (
                self.mgr.vec_db.document_storage.get_session() as session,
                session.begin(),
            ):
                await session.execute(
                    sa_text(
                        "UPDATE maintenance_inbox SET realtime_extracted = 1 WHERE id = :id"
                    ),
                    {"id": row_id},
                )
        return row_id

    async def _collect(self, **overrides):
        params = {
            "gap_minutes": 30,
            "max_chars": 8000,
            "min_user_chars": 50,
            "max_blocks": 20,
            "commit": True,
            "now": _now(),
        }
        params.update(overrides)
        return await self.inbox.collect_blocks(**params)

    async def test_time_gap_and_char_cap_split_blocks(self):
        await self._append(minutes_ago=90)
        await self._append(minutes_ago=40)  # 与上行间隔 50 分钟，切新块
        await self._append(minutes_ago=35)  # 与上行同窗，并入
        result = await self._collect()
        blocks = result["blocks"]
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].row_ids, [1])
        self.assertEqual(blocks[1].row_ids, [2, 3])
        self.assertEqual(blocks[1].conv_key, "qq:private:u1:c1")
        self.assertEqual(result["stats"]["blocks_emitted"], 2)

        # 字符上限独立于时间窗：连续轮次超上限同样切块
        self.assertEqual(await self.inbox.clear_all(), 3)
        for _ in range(3):
            await self._append(minutes_ago=60, text="聊" * 300)
        result2 = await self._collect(max_chars=500)
        self.assertEqual(len(result2["blocks"]), 3)
        self.assertTrue(all(b.char_count <= 500 for b in result2["blocks"]))

    async def test_quiet_window_holds_recent_tail(self):
        await self._append(minutes_ago=90)
        await self._append(minutes_ago=5)  # 距当前不足 10 分钟静默阈值
        result = await self._collect()
        self.assertEqual(len(result["blocks"]), 1)
        self.assertEqual(result["stats"]["blocks_held_quiet"], 1)
        # 被保留的尾块与已产出块都保持 pending，前者等待下周期合并
        counts = await self.inbox.status_counts()
        self.assertEqual(counts.get("pending"), 2)

        # 尾块已达字符上限时不适用静默保留
        self.assertEqual(await self.inbox.clear_all(), 2)
        await self._append(minutes_ago=5, text="聊" * 600)
        result2 = await self._collect(max_chars=500)
        self.assertEqual(len(result2["blocks"]), 1)
        self.assertEqual(result2["stats"]["blocks_held_quiet"], 0)

    async def test_block_cap_leaves_remaining_rows_pending(self):
        for n in range(3):
            await self._append(minutes_ago=60, umo=f"qq:private:u{n}")
        result = await self._collect(max_blocks=2)
        self.assertEqual(len(result["blocks"]), 2)
        self.assertTrue(result["stats"]["block_cap_reached"])
        counts = await self.inbox.status_counts()
        # collect 只标 skipped 终态；已产出与未轮到的行都保持 pending，
        # 由 Runner 在操作完成后标记 processed
        self.assertEqual(counts.get("pending"), 3)

        # 交错插入两个会话时，SQL 排序须保证同组行连续
        self.assertEqual(await self.inbox.clear_all(), 3)
        await self._append(minutes_ago=60, umo="qq:private:u1", cid="c1")
        await self._append(minutes_ago=60, umo="qq:private:u2", cid="c9")
        await self._append(minutes_ago=60, umo="qq:private:u1", cid="c1")
        grouped = await self._collect()
        keys = [b.conv_key for b in grouped["blocks"]]
        self.assertEqual(keys, ["qq:private:u1:c1", "qq:private:u2:c9"])
        self.assertEqual(grouped["blocks"][0].message_count, 2)

    async def test_invalid_umo_rows_are_skipped(self):
        await self._append(minutes_ago=60, umo="not-a-valid-umo")
        await self._append(minutes_ago=60, umo="qq:private:u1")
        result = await self._collect()
        self.assertEqual(result["stats"]["invalid_umo_skipped"], 1)
        self.assertEqual(len(result["blocks"]), 1)
        counts = await self.inbox.status_counts()
        self.assertEqual(counts.get("skipped"), 1)
        self.assertEqual(counts.get("pending"), 1)

    async def test_short_block_filter_and_size_split_tail(self):
        await self._append(minutes_ago=60, text="嗯嗯")
        dry = await self._collect(commit=False)
        self.assertEqual(dry["stats"]["blocks_skipped_short"], 1)
        self.assertEqual(await self.inbox.status_counts(), {"pending": 1})

        result = await self._collect()
        self.assertEqual(result["stats"]["blocks_skipped_short"], 1)
        self.assertEqual(result["blocks"], [])
        self.assertEqual(await self.inbox.status_counts(), {"skipped": 1})

        # 超出字符上限切出的尾块不适用短块过滤
        head = await self._append(minutes_ago=60, text="聊" * 200)
        tail = await self._append(minutes_ago=59, text="尾" * 10)
        split = await self._collect(max_chars=300, min_user_chars=50)
        self.assertEqual([b.row_ids for b in split["blocks"]], [[head], [tail]])
        self.assertEqual(split["stats"]["blocks_skipped_short"], 0)

    async def test_source_id_survives_blocks_export_and_import(self):
        first = await self._append(minutes_ago=60, source_id=701)
        second = await self._append(minutes_ago=59, source_id=702)

        result = await self._collect()
        self.assertEqual(result["blocks"][0].source_ids, [701, 702])
        recent = await self.inbox.fetch_recent_rows_for_umo(
            "qq:private:u1", conversation_id="c1"
        )
        self.assertEqual([row.source_id for row in recent], [701, 702])
        exported = await self.inbox.export_all()
        self.assertEqual([row["source_id"] for row in exported], [701, 702])

        self.assertEqual(await self.inbox.clear_all(), 2)
        self.assertEqual(await self.inbox.import_all(exported), 2)
        imported = await self.inbox.export_all()
        self.assertEqual([row["source_id"] for row in imported], [701, 702])
        self.assertEqual([row["id"] for row in imported], [first, second])

    async def test_block_text_keeps_sender_labels_and_realtime_flag(self):
        text = "用户喜欢美式咖啡，每天早上都要喝两杯，周末还会去店里手冲单品豆，最近换了深烘的肯尼亚豆，还说以后想学着自己在家里烘豆子。"
        await self._append(
            minutes_ago=60,
            text=text,
            sender_id="10086",
            sender_name="小明",
            brief="好的，记住了",
            realtime=True,
        )
        result = await self._collect()
        block = result["blocks"][0]
        stamp = (_now() - timedelta(minutes=60)).strftime("%m-%d %H:%M")
        self.assertIn(f"[{stamp}] 用户(sender_id=10086, 小明): {text}", block.text)
        self.assertIn(f"[{stamp}] 助手: 好的，记住了", block.text)
        self.assertEqual(block.sender_ids, ["10086"])
        self.assertTrue(block.realtime_extracted)

    async def test_failed_rows_retry_until_cap_then_stay_out(self):
        row_id = await self._append(minutes_ago=60)
        await self.inbox.mark_failed([row_id])
        await self.inbox.mark_failed([row_id])
        # 重试额度内：failed 行继续参与提取
        fetched = await self._collect()
        self.assertEqual(fetched["stats"]["rows_fetched"], 1)
        counts = await self.inbox.status_counts()
        self.assertEqual(counts.get("failed"), 1)

        await self.inbox.mark_failed([row_id])  # 第 3 次失败，重试额度用尽
        exhausted = await self._collect()
        self.assertEqual(exhausted["stats"]["rows_fetched"], 0)
        self.assertEqual(exhausted["stats"]["blocks_emitted"], 0)


class InboxPurgeTests(_RealChainCase):
    async def _seed(self, *, days_ago, status=None, retries=0, text="聊" * 200):
        stamps = datetime.now(timezone.utc) - timedelta(days=days_ago)
        row_id = await self.inbox.append(_inbox_row(stamps.isoformat(), text=text))
        self.assertIsNotNone(row_id)
        for _ in range(retries):
            self.assertTrue(await self.inbox.mark_failed([row_id]))
        if status:
            self.assertTrue(await self.inbox.mark_rows([row_id], status))
        return row_id

    async def test_purge_keeps_pending_and_recent_terminal_rows(self):
        old_processed = await self._seed(days_ago=15, status="processed")
        old_skipped = await self._seed(days_ago=15, status="skipped")
        old_pending = await self._seed(days_ago=15)
        old_failed = await self._seed(days_ago=15, retries=INBOX_MAX_RETRIES)
        retrying_failed = await self._seed(days_ago=15, retries=1)
        fresh_processed = await self._seed(days_ago=1, status="processed")

        # dry-run 只统计候选，不删除任何行
        preview = await self.inbox.purge_terminal(dry_run=True)
        self.assertEqual(preview["candidates"], 3)
        self.assertEqual(preview["purged"], 0)
        self.assertEqual((await self.inbox.status_counts()).get("processed"), 2)

        result = await self.inbox.purge_terminal()
        self.assertEqual(result["candidates"], 3)
        self.assertEqual(result["purged"], 3)
        counts = await self.inbox.status_counts()
        # pending 与重试中的 failed 超期不删；新近终态保留
        self.assertEqual(counts.get("pending"), 1)
        self.assertEqual(counts.get("failed"), 1)
        self.assertEqual(counts.get("processed"), 1)
        kept = {old_pending, retrying_failed, fresh_processed}
        self.assertNotIn(old_processed, kept)
        self.assertNotIn(old_skipped, kept)
        self.assertNotIn(old_failed, kept)

        # purge_deprecated 连带清理超期终态缓冲行，pending 行保留
        await self._seed(days_ago=15, status="processed")
        await self._seed(days_ago=15)
        report = await self.mgr.purge_deprecated(after_days=7)
        self.assertEqual(report["inbox"]["purged"], 1)
        counts = await self.inbox.status_counts()
        self.assertEqual(counts.get("pending"), 2)
        self.assertEqual(counts.get("processed"), 1)
