"""记忆命令与核心记忆工具真实栈测试：真实 AstrBot 4.30 栈端到端。

MemoryPlugin、MemoryManager、SQLite/FAISS 知识库与 AstrMessageEvent 全部为真实
实例；确认会话经真实 SessionWaiter 投递回复，LLM/Embedding/Decision 请求由标准库
本地 HTTP 服务脚本化应答。
"""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from unittest.mock import AsyncMock, patch

import astrbot.api.message_components as Comp
from astrbot.core.pipeline.process_stage.stage import ProcessStage
from astrbot.core.utils.session_waiter import FILTERS, USER_SESSIONS
from astrbot_plugin_simple_long_memory.core.contact_index import (
    ContactIndex,
    ContactObservation,
)
from astrbot_plugin_simple_long_memory.handlers import commands
from astrbot_plugin_simple_long_memory.maintenance.inbox import (
    INBOX_MAX_RETRIES,
    InboxRecord,
    MaintenanceInbox,
)
from astrbot_plugin_simple_long_memory.maintenance.links import MemoryLinkManager
from real_stack import (
    CHAT_PROVIDER_ID,
    EMBEDDING_PROVIDER_ID,
    PLUGIN_DECISION_PROVIDER_ID,
    MemoryPlugin,
    RealStackTestCase,
    approve_gate_request,
    collect_command_text,
    decisions_by_request_probability,
    make_memory_meta,
    memory_manager_module,
    real_message_event,
)

PRIVATE_UMO = "qq:private:u1"
OTHER_PRIVATE_UMO = "qq:private:u2"
GROUP_UMO = "qq:GroupMessage:g1"

APPROVED_PROBABILITIES = [0.95, 0.05, 0.05, 0.05]
"""闸门四头：durable 达标且三个风险头全部低于阈值。"""

REJECTED_PROBABILITIES = [0.95, 0.90, 0.05, 0.05]
"""闸门四头：人格控制风险头超过阈值。"""

# 参数校验与权限边界的固定报错文本，断言按原文逐字比对
RECALL_INVALID_DOMAIN = "Error: invalid domain 'invalid'. Valid domains: context, events, facts, preferences, user_profile"
RECALL_INVALID_SCOPE = "Error: invalid scope 'invalid'. Valid scopes: conversation, global, group, personal"
STORE_INVALID_TYPE = "Error: invalid memory_type 'invalid'. Valid types: context, event, fact, preference"
STORE_INVALID_SCOPE = (
    "Error: invalid scope 'invalid'. Valid scopes: conversation, group, personal"
)
STORE_GLOBAL_REJECTED = "Error: scope 'global' is not allowed here. Use the memory_admin_mutate tool instead."
IMPORTANCE_NOT_INT = "Error: importance must be an integer between 1 and 5, got 'abc'"
IMPORTANCE_LOW = "Error: importance must be between 1 and 5, got 0"
IMPORTANCE_HIGH = "Error: importance must be between 1 and 5, got 6"
GROUP_SCOPE_ONLY = "Error: scope 'group' can only be used in group chats"
ADMIN_TOOL_DISABLED = (
    "Error: administrator memory management tools are disabled in plugin config; "
    "no memory was changed; ordinary memory_forget and /memory forget command are separate paths"
)
ADMIN_TOOL_ONLY = "Error: only administrators can use memory admin tools"
ADMIN_OWNER_REQUIRED = (
    "Error: owner_id is required for scope 'personal' (owner_user_id)"
)
ADMIN_OWNER_FORBIDDEN = "Error: owner_id must be empty for scope 'global'"
ADMIN_INVALID_SCOPE = "Error: invalid scope 'invalid'. Valid scopes: conversation, global, group, personal"
ADMIN_TARGET_MISSING = (
    "Error: active memory not found for the exact URI, scope, and owner"
)
ADMIN_TOPK_RANGE = "Error: top_k must be between 1 and 20, got 0"
ADMIN_TOPK_TYPE = "Error: top_k must be an integer between 1 and 20, got 'True'"


def _event(*, sender="u1", admin=False, message_str="", umo=None, group_id=""):
    """构造真实消息事件：默认私聊 u1，群聊由 umo/group_id 显式指定。"""
    return real_message_event(
        umo=umo or f"qq:private:{sender}",
        sender_id=sender,
        message_str=message_str,
        admin=admin,
        group_id=group_id,
    )


def _reply_event(event, text):
    """按原事件的身份构造确认回复事件，保持 UMO、发送者和管理员标记一致。"""
    return real_message_event(
        umo=event.unified_msg_origin,
        sender_id=event.get_sender_id(),
        sender_name=event.get_sender_name(),
        message_str=text,
        admin=event.is_admin(),
        group_id=getattr(event.message_obj, "group_id", "") or "",
    )


def _record(uri, *, owner="qq_u1", scope="personal", umo=PRIVATE_UMO, **extra):
    """按运行期写入形状构造记忆元数据，user_id 与归属保持一致。"""
    return make_memory_meta(
        uri, scope=scope, owner=owner, umo=umo, user_id=owner, **extra
    )


async def _active_uris(mgr):
    """返回真实 KB 中未废弃记忆的 URI 列表。"""
    docs = await mgr.vec_db.document_storage.get_documents(
        metadata_filters={"is_memory_record": True, "deprecated": False}, limit=200
    )
    metas = [
        json.loads(doc["metadata"])
        if isinstance(doc["metadata"], str)
        else doc["metadata"]
        for doc in docs
    ]
    return [str(meta.get("uri", "")) for meta in metas]


async def _await_session(session_id, timeout=1.5):
    """等待命令注册确认会话与派发过滤器，避免与命令生成器抢跑。"""
    for _ in range(int(timeout / 0.01)):
        registered = any(
            getattr(item, "session_id", None) == session_id for item in FILTERS
        )
        if session_id in USER_SESSIONS and registered:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"confirmation session not registered: {session_id}")


async def _await_next_waiter(session_id, previous, timeout=5.0):
    """等待同一会话注册下一个等待者，返回新的 SessionWaiter。"""
    for _ in range(int(timeout / 0.01)):
        current = USER_SESSIONS.get(session_id)
        if current is not None and current is not previous:
            return current
        await asyncio.sleep(0.01)
    raise AssertionError(f"next confirmation waiter not registered: {session_id}")


async def _dispatch_reply(event, reply):
    """经真实 ProcessStage 派发回复，覆盖 FILTERS 派发边界。"""
    async for _ in ProcessStage().process(_reply_event(event, reply)):
        pass


class _PluginCase(RealStackTestCase):
    """按名字调用真实插件工具入口与命令生成器。"""

    async def call_tool(self, name, event, *args, **kwargs):
        """调用真实插件工具入口，参数原样透传。"""
        handler = getattr(MemoryPlugin, name)
        return await handler(self.plugin, event, *args, **kwargs)

    async def cmd(self, name, event, *replies):
        """执行命令生成器；给出回复时按注册顺序投递到真实确认会话。"""
        handler = getattr(MemoryPlugin, name)
        if not replies:
            return await collect_command_text(handler(self.plugin, event))
        session_id = commands._ConfirmationSessionFilter(event).session_id
        collector = asyncio.ensure_future(
            collect_command_text(handler(self.plugin, event))
        )
        for reply in replies:
            await _await_session(session_id)
            await _dispatch_reply(event, reply)
        return await asyncio.wait_for(collector, timeout=5)

    async def assert_memory_uri(self, uri):
        """断言该 URI 的记忆仍可读且未被改写。"""
        self.assertEqual((await self.doc_meta(uri))["uri"], uri)


class ConfirmationSessionTests(RealStackTestCase):
    async def test_confirmation_filter_and_lifecycle(self):
        # 过滤器只认原事件的身份组合：同群不同发送者、同发送者不同群都不得进入
        original = _event(sender="admin", admin=True, umo=GROUP_UMO, group_id="g1")
        session_filter = commands._ConfirmationSessionFilter(original)
        self.assertEqual(session_filter.filter(original), session_filter.session_id)
        self.assertEqual(
            session_filter.filter(_event(sender="admin", umo=GROUP_UMO, group_id="g1")),
            session_filter.session_id,
        )
        for sender, umo, group_id in (
            ("member", GROUP_UMO, "g1"),
            ("admin", "qq:GroupMessage:g2", "g2"),
        ):
            with self.subTest(sender=sender, umo=umo):
                other = _event(sender=sender, umo=umo, group_id=group_id)
                self.assertNotEqual(
                    session_filter.filter(other), session_filter.session_id
                )

        # 确认：无关消息不结束等待，确认词返回 confirmed 并清空会话与等待集合
        event = _event(message_str="memory clear")
        session_id = commands._ConfirmationSessionFilter(event).session_id
        waiters: set = set()
        waiter_task = asyncio.ensure_future(
            commands._wait_for_confirmation(event, waiters, timeout=5)
        )
        await _await_session(session_id)
        await _dispatch_reply(event, "其他消息")
        await asyncio.sleep(0.05)
        self.assertFalse(waiter_task.done())
        await _dispatch_reply(event, "确认")
        result = await asyncio.wait_for(waiter_task, timeout=5)
        self.assertEqual(result.status, "confirmed")
        self.assertEqual(result.event.message_str, "确认")
        self.assertEqual(waiters, set())
        self.assertNotIn(session_id, USER_SESSIONS)

        # 超时与取消各自返回对应状态，同样不残留等待者
        timeout_waiters: set = set()
        timed_out = await commands._wait_for_confirmation(
            event, timeout_waiters, timeout=0.1
        )
        self.assertEqual(timed_out.status, "timeout")
        self.assertEqual(timeout_waiters, set())
        cancel_waiters: set = set()
        cancel_task = asyncio.ensure_future(
            commands._wait_for_confirmation(event, cancel_waiters, timeout=5)
        )
        await _await_session(session_id)
        await _dispatch_reply(event, "取消")
        cancelled = await asyncio.wait_for(cancel_task, timeout=5)
        self.assertEqual(cancelled.status, "cancelled")
        self.assertEqual(cancel_waiters, set())


class MemoryCommandTests(_PluginCase):
    async def asyncSetUp(self):
        await self.start_stack(
            with_decision=False,
            with_plugin=True,
            config={
                "recall": {
                    "use_reranker": False,
                    "max_memories_per_inject": 12,
                },
                "extraction_provider_id": CHAT_PROVIDER_ID,
                "maintenance": {"model_id": CHAT_PROVIDER_ID},
            },
        )
        self.mgr.config = self.plugin.config
        self.plugin.plugin_id = f"test/{uuid.uuid4().hex}"

    async def seed(self, uri, content, *, sender="u1", **extra):
        """通过真实管理器写入一条记忆。"""
        event = _event(sender=sender, umo=f"qq:private:{sender}")
        return await self.mgr.store_memory(event, content, "facts", uri=uri, **extra)

    async def seed_record(self, uri, content, **extra):
        """直接写入真实 KB 记录（用于构造压缩历史等特殊状态）。"""
        await self.mgr.vec_db.insert(content, _record(uri, **extra), f"doc-{uri}")

    async def test_clear_and_forget_scope_paths(self):
        # 普通用户只能改自己的记忆，跨用户与全量清空都需要管理员
        member = _event(sender="u1")
        self.assertIsNone(commands.authorize_memory_mutation(member))
        self.assertIsNone(
            commands.authorize_memory_mutation(member, target_user_id="qq_u1")
        )
        rejected = commands.authorize_memory_mutation(member, target_user_id="qq_u2")
        self.assertEqual(rejected, "普通用户只能修改自己的记忆")
        rejected = commands.authorize_memory_mutation(member, all_users=True)
        self.assertEqual(rejected, "该操作需要管理员权限")
        self.assertIsNone(
            commands.authorize_memory_mutation(
                _event(sender="admin", admin=True),
                target_user_id="qq_u2",
                all_users=True,
            )
        )

        await self.seed("facts://own-1", "u1 的第一条记忆")
        await self.seed("facts://own-2", "u1 的第二条记忆")
        await self.seed("facts://other", "u2 的记忆", sender="u2")

        # 取消：一条也不删
        result = await self.cmd("cmd_clear", _event(message_str="memory clear"), "取消")
        self.assertEqual(result[-1], "操作已取消，未删除任何记忆")
        self.assertEqual(len(await _active_uris(self.mgr)), 3)
        event = _event(message_str="memory clear")
        gen = self.plugin.cmd_clear(event)
        preview = await gen.__anext__()
        row = preview.chain[1]
        self.assertIsInstance(row, Comp.ActionRow)
        self.assertEqual(row.action_timeout, 60)
        self.assertIn("原发送者", row.fallback_text)
        self.assertIn("60 秒", row.fallback_text)
        cancel = next(b for b in row.buttons if b.id.endswith(":cancel"))
        outsider = _event(sender="u2")
        outsider.message_obj.message = [
            Comp.ButtonInteraction(
                action_id=cancel.id, data=cancel.action.data, interaction_id="x1"
            )
        ]
        denied = [r async for r in self.plugin.confirm_cancel_button(outsider)]
        self.assertIn("仅原发起者", denied[0].get_plain_text())
        session_id = commands._ConfirmationSessionFilter(event).session_id
        self.assertIn(session_id, USER_SESSIONS)
        owner_click = _reply_event(event, "")
        owner_click.message_obj.message = outsider.message_obj.message
        self.assertEqual(
            [r async for r in self.plugin.confirm_cancel_button(owner_click)], []
        )
        cancelled = await asyncio.wait_for(collect_command_text(gen), timeout=5)
        self.assertEqual(cancelled[-1], "操作已取消，未删除任何记忆")
        self.assertEqual(len(await _active_uris(self.mgr)), 3)

        # 确认：只清当前用户，其他用户记忆不受影响
        result = await self.cmd("cmd_clear", _event(message_str="memory clear"), "确认")
        self.assertIn("范围: 当前用户记忆", result[0])
        self.assertIn("预计影响: 2 条", result[0])
        self.assertEqual(result[-1], "已清空 2 条记忆")
        self.assertEqual(set(await _active_uris(self.mgr)), {"facts://other"})
        await self.assert_memory_uri("facts://other")

        # --user 只允许指向本人
        await self.seed("facts://own", "u1 的记忆")
        event = _event(message_str="memory clear --user qq_u1")
        result = await self.cmd("cmd_clear", event, "确认")
        self.assertIn("范围: 用户 qq_u1 的记忆", result[0])
        self.assertEqual(result[-1], "已清空用户 qq_u1 的 1 条记忆")
        self.assertNotIn("facts://own", await _active_uris(self.mgr))
        event = _event(message_str="memory clear --user qq_u2")
        self.assertEqual(
            await self.cmd("cmd_clear", event), ["普通用户只能修改自己的记忆"]
        )

        # forget：本人删除、越权删除被拒、管理员按 URI 代删
        await self.seed("facts://own-1", "u1 的记忆一")
        await self.seed("facts://own-2", "u1 的记忆二")
        result = await self.call_tool("tool_forget", member, "facts://own-2")
        self.assertEqual(result, "Memory deleted: facts://own-2 (1 record(s))")
        result = await self.cmd(
            "cmd_forget", _event(message_str="memory forget facts://own-1")
        )
        self.assertEqual(result, ["已删除记忆: facts://own-1"])
        self.assertNotIn("facts://own-1", await _active_uris(self.mgr))
        event = _event(message_str="memory forget facts://other --user qq_u2")
        self.assertEqual(
            await self.cmd("cmd_forget", event), ["普通用户只能修改自己的记忆"]
        )
        await self.assert_memory_uri("facts://other")
        event = _event(
            sender="admin", admin=True, message_str="memory forget facts://other"
        )
        self.assertEqual(
            await self.cmd("cmd_forget", event), ["已删除 1 条记忆: facts://other"]
        )
        self.assertNotIn("facts://other", await _active_uris(self.mgr))

        # 管理员 --all 清空全部用户
        await self.seed("facts://own-1", "u1 的第一条记忆")
        await self.seed("facts://own-2", "u1 的第二条记忆")
        await self.seed("facts://other", "u2 的记忆", sender="u2")
        event = _event(sender="admin", admin=True, message_str="memory clear --all")
        result = await self.cmd("cmd_clear", event, "确认")
        self.assertIn("范围: 全部记忆", result[0])
        self.assertIn("预计影响: 3 条", result[0])
        self.assertEqual(result[-1], "已清空全部 3 条记忆")
        self.assertEqual(await self.active_docs(), [])

    async def test_read_only_commands_and_rebuild_rendering(self):
        # 旧版 --confirm 参数一律拒绝
        for command, name in (
            ("memory clear --confirm clear-old", "cmd_clear"),
            ("memory rebuild --confirm rebuild-old", "cmd_rebuild"),
            ("memory rebuild --clear-cache --confirm cache-old", "cmd_rebuild"),
        ):
            with self.subTest(command=command):
                event = _event(sender="admin", admin=True, message_str=command)
                self.assertEqual(await self.cmd(name, event), ["未知参数: --confirm"])

        await self.seed("facts://normal", "u1 的普通记忆")
        # 非法页码一律拒绝，不改动记忆
        for value in ("invalid", "0", "-1"):
            with self.subTest(value=value):
                event = _event(message_str=f"memory list {value}")
                self.assertEqual(
                    await self.cmd("cmd_list", event), ["页码必须是正整数"]
                )
        await self.assert_memory_uri("facts://normal")

        # 统计口径：压缩历史单独计数，不并入总数
        await self.seed("facts://permanent", "u1 的永久记忆", memory_type="permanent")
        for index in (1, 2):
            await self.seed_record(
                f"facts://compressed-{index}",
                f"u1 的历史记录 {index}",
                compressed=True,
                deprecated=True,
                memory_type="normal",
            )
        stats = await self.cmd("cmd_stats", _event(message_str="memory stats"))
        self.assertEqual(
            stats[0],
            "[个人记忆统计]\n  总数: 2\n  永久记忆: 1\n  普通记忆: 1\n  历史已压缩: 2",
        )

        # 全局搜索单页返回全部命中
        for index in range(1, 13):
            await self.seed_record(f"facts://memory-{index}", f"关键词 记忆 {index}")
        event = _event(
            sender="admin", admin=True, message_str="memory search --all 关键词"
        )
        search = await self.cmd("cmd_search", event)
        self.assertTrue(search[0].startswith("[全局搜索]"))
        self.assertIn("第 1/1 页，共 12 条", search[0])
        self.assertIn("\n1. [facts://", search[0])
        self.assertIn("\n12. [facts://", search[0])
        self.assertNotIn("查看下一页", search[0])

        # memory test：dry-run 只解析不写入，未知测试项报出全部合法值
        await self.seed("facts://s1", "用户住在杭州，做后端开发")
        await self.seed("facts://s2", "用户的居住地是杭州")
        verdict = {"verdict": "merge", "reason": "同一事实", "weight": 0.9}
        self.server.queue_chat(json.dumps(verdict, ensure_ascii=False))
        before = len(await self.active_docs())
        event = _event(sender="admin", admin=True, message_str="memory test organizer")
        result = await self.cmd("cmd_test", event)
        self.assertIn("模式: dry-run", result[0])
        self.assertIn("  organizer: 解析 成功，操作 1", result[0])
        self.assertIn("LLM: 调用", result[0])
        self.assertEqual(len(await self.active_docs()), before)
        event = _event(sender="admin", admin=True, message_str="memory test unknown")
        self.assertEqual(
            await self.cmd("cmd_test", event),
            ["未知测试项。合法值: purge, extract, organizer, analyst, reviewer, cycle"],
        )

        # 重建：确认后给出完整性校验与配置前缀
        await self.seed("facts://r1", "用户喜欢手冲咖啡")
        before = set(await _active_uris(self.mgr))
        event = _event(sender="admin", admin=True, message_str="memory rebuild")
        prefix = self.plugin._get_cmd_prefix(event.unified_msg_origin) or "/"
        result = await self.cmd("cmd_rebuild", event, "确认")
        self.assertTrue(result[0].startswith("[重建确认]"))
        self.assertIn("[完整性校验]", result[-1])
        self.assertIn("数据校验通过", result[-1])
        self.assertIn(f"{prefix}memory rebuild --clear-cache", result[-1])
        self.assertEqual(set(await _active_uris(self.mgr)), before)

    async def test_admin_filters_show_visibility_and_stats(self):
        admin = {"sender": "admin", "admin": True}
        await self.seed_record("facts://own", "alpha 正文", domain="facts")
        await self.seed_record("facts://other", "alpha 他人", owner="qq_u2")
        await self.seed_record(
            "facts://secret", "私密", owner="qq_u2", umo=OTHER_PRIVATE_UMO
        )
        self.assertEqual(
            await self.cmd(
                "cmd_search",
                _event(message_str="memory search --user u1 --domain facts alpha"),
            ),
            ["该操作需要管理员权限"],
        )
        listed = (
            await self.cmd(
                "cmd_list",
                _event(
                    **admin, message_str="memory list --all --user u1 --domain facts"
                ),
            )
        )[0]
        self.assertIn("facts://own", listed)
        self.assertNotIn("facts://other", listed)
        links = self.mgr.link_manager
        await links.add_link("facts://own", "facts://secret", "related", confidence=0.9)
        await links.add_link("facts://secret", "facts://own", "context", confidence=0.8)
        detail = (
            await self.cmd("cmd_show", _event(message_str="memory show facts://own"))
        )[0]
        self.assertIn("alpha 正文", detail)
        self.assertNotIn("facts://secret", detail)
        admin_detail = (
            await self.cmd(
                "cmd_show", _event(**admin, message_str="memory show facts://own")
            )
        )[0]
        self.assertIn("facts://secret | related", admin_detail)
        self.assertIn("facts://secret | context", admin_detail)

        queue = [
            {"id": 1, "status": "pending", "op": {"type": "add"}},
            {"id": 2, "status": "approved", "op": {"type": "add"}},
        ]
        await self.plugin.put_kv_data("maintenance_pending_review", queue)
        await self.plugin.put_kv_data(
            "maintenance_pending_review_overflow", [{"op": {"type": "delete"}}]
        )
        stats = (
            await self.cmd(
                "cmd_stats", _event(**admin, message_str="memory stats --all")
            )
        )[0]
        self.assertIn("  待审: 2（含溢出）\n", stats)
        self.assertIn("  待审溢出: 1\n", stats)

    async def seed_turn(self, cid, *, day=1, nightly=True):
        row_id = await self.mgr.inbox.append(
            InboxRecord(
                umo=PRIVATE_UMO,
                platform_id="qq",
                session_type="private",
                session_id="u1",
                conversation_id=f"private-cid-{cid}",
                sender_id="u1",
                sender_name="private-name",
                user_text=f"private-body-{cid}" * 15,
                assistant_brief="private-answer",
                created_at=f"2020-01-{day:02d}T00:00:00+00:00",
            ),
            nightly=nightly,
        )
        self.assertIsNotNone(row_id)
        return row_id

    async def test_admin_stats_distinguish_backlog_from_inbox_statuses(self):
        inbox = self.mgr.inbox
        for status in ("processed", "skipped", "upstream_refused"):
            row_id = await self.seed_turn(status)
            self.assertTrue(await inbox.mark_rows([row_id], status))
        await self.seed_turn("realtime", nightly=False)
        exhausted = await self.seed_turn("exhausted")
        for _ in range(INBOX_MAX_RETRIES):
            self.assertTrue(await inbox.mark_failed([exhausted]))
        retryable = await self.seed_turn("retryable", day=2)
        self.assertTrue(await inbox.mark_failed([retryable]))
        await self.seed_turn("pending", day=3)

        command = "memory stats --all"
        admin = _event(admin=True, message_str=command)
        (text,) = await self.cmd("cmd_stats", admin)
        self.assertIn("缓冲待提取: 2", text)
        self.assertIn("最老缓冲时间: 2020-01-02T00:00:00+00:00", text)
        self.assertIn("待处理=1，失败=2，已处理=1", text)
        self.assertIn("已跳过=1，拒答隔离=1，仅实时=1", text)
        self.assertNotIn("private-", text)

        event = real_message_event(
            admin=True, message_str=command, support_ui_interaction=True
        )
        (view,) = [item async for item in self.plugin.cmd_stats(event)]
        self.assertEqual(view.text, text)
        self.assertIn("拒答隔离=1", view.data["notice"])
        self.assertNotIn("缓冲待提取", view.data["notice"])
        self.assertEqual(
            view.data["stats"]["inbox_status_counts"], await inbox.status_counts()
        )
        self.assertNotIn("private-", json.dumps(view.data))

        self.assertEqual(
            await self.cmd("cmd_stats", _event(message_str=command)),
            ["--all 标志需要管理员权限"],
        )
        user = real_message_event(
            message_str="memory stats", support_ui_interaction=True
        )
        (view,) = [item async for item in self.plugin.cmd_stats(user)]
        self.assertNotIn("inbox", json.dumps(view.data))
        self.assertNotIn("拒答隔离", view.text + view.data["notice"])

    async def test_extract_reports_limits_and_quarantines_only_on_real_run(self):
        await self.load_plugin_decision_provider()
        self.plugin.config.update(
            decision_provider_id=PLUGIN_DECISION_PROVIDER_ID,
            maintenance_extract_max_blocks_per_cycle=4,
            maintenance_max_llm_calls=5,
        )
        self.server.set_decision_factory(approve_gate_request)
        for day in range(1, 6):
            await self.seed_turn(day, day=day)

        for action, pending, oldest in (("test", 5, 1), ("run", 2, 4)):
            # 提取额度为三次：闸门整批拒绝两块，下一块放行后由整理师拒答。
            refusal = {"error": {"code": 100701, "message": "private-reason"}}
            self.server.queue_decision_error(400, refusal)
            self.server.queue_chat_error(400, refusal)
            admin = _event(admin=True, message_str=f"memory {action} extract")
            (report,) = await self.cmd(f"cmd_{action}", admin)
            for field in (
                "因块数上限延期=是",
                "选中块=4",
                "放行=1",
                "上游拒绝=2",
                "整理师拒答=1",
                "预算延期=1",
                f"待处理行={pending}",
                f"最老时间=2020-01-{oldest:02d}T00:00:00+00:00",
            ):
                self.assertEqual(report.count(field), 1, report)
            self.assertNotIn("private-", report)
            self.assertEqual((await self.mgr.inbox.backlog())[0], pending)

        self.server.request_log.clear()
        self.server.set_decision_factory(
            decisions_by_request_probability(REJECTED_PROBABILITIES * 2)
        )
        admin = _event(admin=True, message_str="memory run extract")
        (report,) = await self.cmd("cmd_run", admin)
        self.assertIn("因块数上限延期=否", report)
        self.assertIn("低价值=2", report)
        self.assertIn("待处理行=0，最老时间=—", report)
        self.assertEqual(
            await self.mgr.inbox.status_counts(), {"upstream_refused": 3, "skipped": 2}
        )
        for day in range(1, 4):
            self.assertNotIn(f"private-body-{day}", str(self.server.request_log))

    async def test_run_purge_and_review_approve_all(self):
        await self.plugin._start_scheduler()
        admin = {"sender": "admin", "admin": True}
        await self.seed_record(
            "facts://expired",
            "过期废弃",
            deprecated=True,
            deprecated_at="2000-01-01T00:00:00+00:00",
            kb_id=self.mgr._kb_helper.kb.kb_id,
            kb_doc_id="doc-facts://expired",
        )
        dry = await self.cmd(
            "cmd_test", _event(**admin, message_str="memory test purge")
        )
        self.assertIn("实际清理 0", dry[-1])
        self.assertEqual(
            (await self.doc_meta("facts://expired"))["uri"], "facts://expired"
        )
        self.assertEqual(
            await self.cmd("cmd_run", _event(message_str="memory run purge")),
            ["该操作需要管理员权限"],
        )
        zero_purge = await self.plugin._scheduler.runner.run_cycle(
            stage="purge", purge_after_days=0
        )
        self.assertEqual(zero_purge.purge_result["purged"], 0)
        ran = await self.cmd("cmd_run", _event(**admin, message_str="memory run purge"))
        self.assertIn("purge: 清理 1", ran[0])
        docs = await self.mgr.vec_db.document_storage.get_documents(
            metadata_filters={"uri": "facts://expired"}, limit=1
        )
        self.assertEqual(docs, [])

        def make_queue(text="批量记忆"):
            return [
                {
                    "id": index,
                    "status": "pending",
                    "op": {
                        "type": "create",
                        "content": f"{text}-{index}",
                        "umo": "qq:private:admin",
                        "scope": "personal",
                        "subject": "admin",
                        "domain": "facts",
                    },
                }
                for index in (1, 2)
            ]

        queue = make_queue()
        await self.plugin.put_kv_data("maintenance_pending_review", queue)
        admin_event = _event(**admin, message_str="memory review approve-all")
        cancelled = await self.cmd("cmd_review", admin_event, "取消")
        self.assertEqual(cancelled[-1], "操作已取消，未审批任何条目")
        self.assertEqual(len(await self.active_docs()), 0)

        session_id = commands._ConfirmationSessionFilter(admin_event).session_id
        collector = asyncio.ensure_future(
            collect_command_text(MemoryPlugin.cmd_review(self.plugin, admin_event))
        )
        await _await_session(session_id)
        changed_queue = make_queue("被替换")
        await self.plugin.put_kv_data("maintenance_pending_review", changed_queue)
        await _dispatch_reply(admin_event, "确认")
        changed = await collector
        self.assertIn("待审队列已变化", changed[-1])
        self.assertEqual(len(await self.active_docs()), 0)

        await self.plugin.put_kv_data("maintenance_pending_review", queue)
        done = await self.cmd("cmd_review", admin_event, "确认")
        self.assertIn("成功 2，失效 0，失败 0", done[-1])
        self.assertEqual(len(await self.active_docs()), 2)


class AdministratorMemoryToolTests(_PluginCase):
    async def asyncSetUp(self):
        await self.start_stack(
            with_decision=False,
            with_plugin=True,
            config={
                "recall": {"use_reranker": False},
                "sharing": {
                    "enable_admin_tools": True,
                    "global_memory": True,
                },
            },
        )
        self.mgr.config = self.plugin.config
        self.plugin.plugin_id = f"test/{uuid.uuid4().hex}"
        await self.seed_rules()

    async def seed_rules(self):
        """按作用域各写一条真实记忆，供跨作用域管理断言。"""
        rows = (
            (
                "doc-personal",
                "个人规则 rule",
                "facts://personal-rule",
                {"owner": "qq_alice", "umo": "qq:private:alice"},
            ),
            (
                "doc-group",
                "群规则 rule",
                "facts://group-rule",
                {
                    "owner": "qq_alice",
                    "scope": "group",
                    "umo": GROUP_UMO,
                    "owner_session_id": "qq_g1",
                },
            ),
            (
                "doc-global",
                "全局规则 rule",
                "facts://global-rule",
                {
                    "owner": "qq_admin",
                    "scope": "global",
                    "umo": "qq:private:admin",
                    "visibility": "group",
                },
            ),
        )
        for doc_id, content, uri, meta in rows:
            await self.mgr.vec_db.insert(
                content,
                _record(
                    uri,
                    kb_doc_id=doc_id,
                    kb_id=self.mgr._kb_helper.kb.kb_id,
                    **meta,
                ),
                doc_id,
            )

    async def search_admin(self, event, query="rule", **kwargs):
        return await self.call_tool(
            "tool_admin_query", event, "search", query, **kwargs
        )

    async def remove_admin(self, event, uri, scope, owner_id="", confirm=""):
        return await self.call_tool(
            "tool_admin_mutate",
            event,
            "delete",
            uri=uri,
            scope=scope,
            owner_id=owner_id,
            confirm=confirm,
        )

    async def preview_removal(self, uri, scope, owner_id):
        return await self.mgr.preview_admin_memory_removal(uri, scope, owner_id)

    async def test_admin_search_requires_enabled_admin_and_searches_all_scopes(self):
        admin = _event(sender="admin", admin=True)
        self.plugin.config["enable_admin_tools"] = False
        self.assertEqual(await self.search_admin(admin), ADMIN_TOOL_DISABLED)
        self.plugin.config["enable_admin_tools"] = True
        member = _event(sender="u1")
        self.assertEqual(await self.search_admin(member), ADMIN_TOOL_ONLY)

        result = await self.search_admin(admin, top_k=10)
        self.assertTrue(result.startswith("<administrator_memory_management_results>"))
        self.assertIn(
            "- uri=facts://personal-rule; scope=personal; owner_id=qq_alice", result
        )
        self.assertIn("- uri=facts://group-rule; scope=group; owner_id=qq_g1", result)
        self.assertIn(
            "- uri=facts://global-rule; scope=global; owner_id=global", result
        )
        # 管理检索不增加召回频次
        personal = await self.doc_meta("facts://personal-rule")
        self.assertEqual(personal.get("recall_count", 0), 0)

        # 参数校验与作用域过滤分支
        for kwargs, expected in (
            ({"scope": "invalid"}, "Error: invalid scope 'invalid'"),
            ({"domain": "invalid"}, "Error: invalid domain 'invalid'"),
        ):
            with self.subTest(**kwargs):
                self.assertIn(expected, await self.search_admin(admin, **kwargs))
        for kwargs, expected in (
            ({"top_k": 0}, ADMIN_TOPK_RANGE),
            ({"top_k": True}, ADMIN_TOPK_TYPE),
            ({"scope": "conversation"}, "No active memories found"),
        ):
            with self.subTest(**kwargs):
                result = await self.search_admin(admin, **kwargs)
                self.assertEqual(result, expected)
        self.assertEqual(
            await self.search_admin(admin, " "), "Error: query is required"
        )

        scoped = await self.search_admin(admin, scope="group", top_k=2)
        self.assertIn("facts://group-rule", scoped)
        self.assertNotIn("facts://personal-rule", scoped)
        self.assertNotIn("facts://global-rule", scoped)

    async def test_admin_removal_validates_target_and_rechecks_fingerprint(self):
        admin = _event(sender="admin", admin=True)
        self.plugin.config["enable_admin_tools"] = False
        self.assertEqual(
            await self.remove_admin(admin, "facts://global-rule", "global"),
            ADMIN_TOOL_DISABLED,
        )
        await self.assert_memory_uri("facts://global-rule")
        self.plugin.config["enable_admin_tools"] = True
        # 非管理员一律拒绝
        member = _event(sender="u1")
        self.assertEqual(
            await self.remove_admin(member, "facts://global-rule", "global"),
            ADMIN_TOOL_ONLY,
        )
        # 缺 owner、非法作用域、owner 不匹配、目标不存在都在写库前拒绝
        for uri, scope, owner_id, expected in (
            ("facts://personal-rule", "personal", "", ADMIN_OWNER_REQUIRED),
            ("facts://global-rule", "global", "qq_alice", ADMIN_OWNER_FORBIDDEN),
            ("facts://personal-rule", "invalid", "", ADMIN_INVALID_SCOPE),
            ("facts://personal-rule", "personal", "qq_bob", ADMIN_TARGET_MISSING),
        ):
            with self.subTest(uri=uri, scope=scope):
                result = await self.remove_admin(admin, uri, scope, owner_id)
                self.assertEqual(result, expected)
        result = await self.remove_admin(admin, "not-a-uri", "global")
        self.assertTrue(result.startswith("Error: invalid memory URI 'not-a-uri'"))

        # 预览给出精确目标与指纹，确认码匹配后才真正删除
        uri = "facts://personal-rule"
        preview = await self.preview_removal(uri, "personal", "qq_alice")
        confirmation = commands._confirmation_code(
            "remove-admin", preview["fingerprint"]
        )
        result = await self.remove_admin(admin, uri, "personal", "qq_alice")
        self.assertIn("No deletion has occurred", result)
        self.assertIn("Matching active records: 1", result)
        await self.assert_memory_uri(uri)
        result = await self.remove_admin(
            admin, uri, "personal", "qq_alice", confirmation
        )
        self.assertEqual(result, f"Memory deleted: {uri} (1 record(s))")
        self.assertNotIn(uri, await _active_uris(self.mgr))

        # 预览之后同一精确目标多出一条记录：旧确认码必须失效
        record = _record(uri, owner="qq_alice", umo="qq:private:alice")
        await self.mgr.vec_db.insert("个人规则 rule", record, "doc-personal-restored")
        preview = await self.preview_removal(uri, "personal", "qq_alice")
        fingerprint = preview["fingerprint"]
        await self.mgr.vec_db.insert(
            "个人规则 rule（更新）", record, "doc-personal-new"
        )
        stale = commands._confirmation_code("remove-admin", fingerprint)
        result = await self.remove_admin(admin, uri, "personal", "qq_alice", stale)
        # 指纹已变：旧确认码不再匹配，只回新的预览，不执行任何删除
        self.assertTrue(
            result.startswith("[Administrator memory removal confirmation]"), result
        )
        self.assertIn("Matching active records: 2", result)
        self.assertIn("No deletion has occurred", result)
        self.assertIn(uri, await _active_uris(self.mgr))
        current = await self.preview_removal(uri, "personal", "qq_alice")
        self.assertNotEqual(current["fingerprint"], fingerprint)
        self.assertIn(
            commands._confirmation_code("remove-admin", current["fingerprint"]),
            result,
        )
        fresh = commands._confirmation_code("remove-admin", current["fingerprint"])
        result = await self.remove_admin(admin, uri, "personal", "qq_alice", fresh)
        self.assertEqual(result, f"Memory deleted: {uri} (2 record(s))")
        self.assertNotIn(uri, await _active_uris(self.mgr))
        await self.assert_memory_uri("facts://group-rule")

    async def test_admin_tools_query_mutate_and_ops(self):
        admin = _event(sender="admin", admin=True)
        query = self.plugin.tool_admin_query
        mutate = self.plugin.tool_admin_mutate
        ops = self.plugin.tool_admin_ops

        listed = await query(admin, "list", user_id="alice", scope="personal")
        self.assertIn("Total: 1", listed)
        self.assertIn("facts://personal-rule", listed)
        self.assertIn(
            "归属: qq_g1", await query(admin, "detail", uri="facts://group-rule")
        )
        self.assertIn("[全局记忆统计]", await query(admin, "stats"))
        self.assertIn("overflow:", await query(admin, "review_list"))

        updated = await mutate(
            admin, "update", uri="facts://personal-rule", importance=5
        )
        self.assertEqual(
            updated, "Memory updated: facts://personal-rule -> facts://personal-rule"
        )
        self.assertTrue(
            (
                await mutate(
                    admin, "update", uri="facts://personal-rule", owner_id="bob"
                )
            ).startswith("Error:")
        )
        self.assertTrue(await self.mgr.deprecate_memory("facts://personal-rule"))
        self.assertEqual(
            await mutate(admin, "restore", uri="facts://personal-rule"),
            "Memory restored: facts://personal-rule",
        )

        preview_text = await mutate(
            admin, "delete", uri="facts://global-rule", scope="global"
        )
        self.assertIn("scope='global'", preview_text)
        self.assertIn("No deletion has occurred", preview_text)

        self.plugin.config["admin_delete_require_confirm"] = False
        self.assertEqual(
            await mutate(
                admin,
                "delete",
                uri="facts://group-rule",
                scope="group",
                owner_id="qq_g1",
            ),
            "Memory deleted: facts://group-rule (1 record(s))",
        )
        self.assertEqual(
            await self.plugin.tool_forget(admin, "facts://global-rule"),
            "Memory not found or not permitted: facts://global-rule",
        )
        await self.plugin._start_scheduler()
        ran = await ops(admin, "run_stage", stage="purge")
        self.assertIn("模式: 真实写入", ran)
        self.assertTrue(
            (await ops(admin, "run_stage", stage="invalid")).startswith("Error:")
        )
        await self.plugin.put_kv_data(
            "maintenance_pending_review",
            [
                {
                    "id": 9,
                    "status": "pending",
                    "op": {
                        "type": "new_link",
                        "source": "facts://personal-rule",
                        "target": "facts://global-rule",
                        "relation_type": "related",
                    },
                }
            ],
        )
        self.assertIn("已批准并执行", await ops(admin, "review_approve", review_id=9))
        self.assertEqual(
            await ops(_event(sender="u1"), "run_stage", stage="purge"),
            ADMIN_TOOL_ONLY,
        )


class MemoryManagerTests(RealStackTestCase):
    async def test_stats_use_active_records_and_include_compressed_history(self):
        normal = {"memory_type": "normal"}
        await self.start_stack(
            with_decision=False,
            config={"use_reranker": False},
            memories=[
                ("n1", "u1 的普通记忆", _record("facts://n1", **normal)),
                ("p1", "u1 的永久记忆", _record("facts://p1", memory_type="permanent")),
                (
                    "u2",
                    "u2 的普通记忆",
                    _record(
                        "facts://u2", owner="qq_u2", umo=OTHER_PRIVATE_UMO, **normal
                    ),
                ),
                (
                    "c1",
                    "u1 的历史记录",
                    _record("facts://c1", compressed=True, deprecated=True, **normal),
                ),
            ],
        )
        event = _event(sender="u1")
        self.assertEqual(
            await self.mgr.get_memory_stats(event),
            {"total": 2, "permanent": 1, "normal": 1, "compressed": 1},
        )
        self.assertEqual(
            await self.mgr.get_memory_stats(event, all_users=True),
            {"total": 3, "permanent": 1, "normal": 2, "compressed": 1},
        )

    async def test_empty_migration_commits_target_switch(self):
        await self.start_stack(with_decision=False)
        target_name = f"{self.kb_name}-target"
        await self.context.kb_manager.create_kb(
            target_name,
            embedding_provider_id=EMBEDDING_PROVIDER_ID,
            rerank_provider_id=None,
        )
        result = await self.mgr.rebuild_memories(target_kb_name=target_name)
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["is_migration"])
        self.assertTrue(result["migration_committed"])
        self.assertTrue(result["verification"]["passed"])
        self.assertEqual(self.mgr.current_kb_name, target_name)
        self.assertEqual(self.mgr._kb_helper.kb.kb_name, target_name)


class _RecordingConfig(dict):
    """AstrBotConfig 的最小替身：记录写盘次数。"""

    def __init__(self, initial):
        super().__init__(initial)
        self.saved = 0

    async def save_config_async(self, replace_config=None) -> bool:
        self.saved += 1
        return True


class RebuildMigrationTests(_PluginCase):
    """--to 建库迁移与两个清理入口的真实栈行为。"""

    async def asyncSetUp(self):
        await self.start_stack(
            with_decision=False,
            with_plugin=True,
            config={
                "recall": {"use_reranker": False},
                "extraction_provider_id": CHAT_PROVIDER_ID,
                "maintenance": {"model_id": CHAT_PROVIDER_ID},
            },
        )
        self.mgr.config = self.plugin.config
        self.plugin.plugin_id = f"test/{uuid.uuid4().hex}"
        self.plugin._config_store = _RecordingConfig(dict(self.plugin.config))
        self.mgr._kv_put = self.plugin.put_kv_data
        self.mgr._kv_get = self.plugin.get_kv_data
        self.mgr._kv_delete = self.plugin.delete_kv_data

    async def seed(self, uri, content, *, sender="u1"):
        """通过真实管理器写入一条记忆。"""
        event = _event(sender=sender, umo=f"qq:private:{sender}")
        return await self.mgr.store_memory(event, content, "facts", uri=uri)

    async def uris(self, kb_helper):
        """读取某个知识库中的记忆 URI 集合。"""
        docs = await kb_helper.vec_db.document_storage.get_documents(
            metadata_filters={"is_memory_record": True}, limit=100
        )
        return {
            (
                json.loads(doc["metadata"])
                if isinstance(doc["metadata"], str)
                else doc["metadata"]
            )["uri"]
            for doc in docs
        }

    async def answers(self, name, event, *replies):
        """依次投递多轮回复：先等上一轮退场，再等新会话注册。"""
        handler = getattr(MemoryPlugin, name)
        session_id = commands._ConfirmationSessionFilter(event).session_id
        collector = asyncio.ensure_future(
            collect_command_text(handler(self.plugin, event))
        )
        await _await_session(session_id)
        waiter = USER_SESSIONS.get(session_id)
        await _dispatch_reply(event, replies[0])
        for reply in replies[1:]:
            waiter = await _await_next_waiter(session_id, waiter)
            await _dispatch_reply(event, reply)
        return await asyncio.wait_for(collector, timeout=5)

    async def test_missing_target_asks_then_creates_and_migrates(self):
        await self.seed("facts://a", "用户喜欢手冲咖啡")
        await self.seed("facts://b", "用户常驻杭州")
        source_name = self.kb_name
        target_name = f"{self.kb_name}-new"
        event = _event(
            sender="admin",
            admin=True,
            message_str=f"memory rebuild --to {target_name}",
        )
        result = await self.answers("cmd_rebuild", event, "确认", "1", "确认")

        # 三步问答：创建确认 → 选嵌入模型 → 迁移确认
        self.assertIn("[创建确认]", result[0])
        self.assertIn(f"知识库 '{target_name}' 不存在", result[0])
        self.assertIn("[选择嵌入模型]", result[1])
        self.assertIn(f"1. {EMBEDDING_PROVIDER_ID}", result[1])
        self.assertIn("[迁移确认]", result[2])
        self.assertIn(f"新知识库: {target_name}", result[2])
        self.assertIn("迁移只复制", result[2])
        self.assertIn("[迁移完成]", result[-1])

        # 配置写回：运行时视图与持久化配置都切到新库
        self.assertEqual(self.plugin.config["kb_name"], [target_name])
        self.assertEqual(self.plugin._config_store["kb_name"], [target_name])
        self.assertEqual(self.plugin._config_store.saved, 1)
        self.assertIn("插件配置已保存", result[-1])

        # 复制语义：新库拿到全部记忆，源库一条不少
        target_kb = await self.context.kb_manager.get_kb_by_name(target_name)
        source_kb = await self.context.kb_manager.get_kb_by_name(source_name)
        self.assertEqual(await self.uris(target_kb), {"facts://a", "facts://b"})
        self.assertEqual(await self.uris(source_kb), {"facts://a", "facts://b"})
        self.assertIn("astrbot_plugin_simple_long_memory", target_kb.kb.description)
        record = await self.mgr.get_migration_record()
        self.assertEqual(record["source_kb_name"], source_name)
        self.assertEqual(record["target_kb_name"], target_name)
        self.assertEqual(self.mgr.current_kb_name, target_name)

    async def test_create_cancelled_leaves_no_kb(self):
        target_name = f"{self.kb_name}-cancel"
        event = _event(
            sender="admin",
            admin=True,
            message_str=f"memory rebuild --to {target_name}",
        )
        result = await self.cmd("cmd_rebuild", event, "取消")
        self.assertIn("[创建确认]", result[0])
        self.assertEqual(result[-1], "操作已取消，未创建知识库")
        self.assertIsNone(await self.context.kb_manager.get_kb_by_name(target_name))

    async def test_existing_target_migration_persists_config(self):
        await self.seed("facts://x", "用户喜欢手冲咖啡")
        source_name = self.kb_name
        target_name = f"{self.kb_name}-existing"
        await self.context.kb_manager.create_kb(
            target_name, embedding_provider_id=EMBEDDING_PROVIDER_ID
        )
        event = _event(
            sender="admin",
            admin=True,
            message_str=f"memory rebuild --to {target_name}",
        )
        result = await self.cmd("cmd_rebuild", event, "确认")
        self.assertIn("[迁移确认]", result[0])
        self.assertIn("[迁移完成]", result[-1])
        self.assertIn("插件配置已保存", result[-1])
        self.assertIn(f"--clean-source {source_name}", result[-1])
        self.assertEqual(self.plugin.config["kb_name"], [target_name])
        self.assertEqual(await self.uris(self.mgr._kb_helper), {"facts://x"})

    async def test_copy_tables_then_clean_source_and_drop_kb(self):
        await self.seed("facts://a", "用户喜欢手冲咖啡")
        await self.seed("facts://b", "用户常驻杭州")
        await self.mgr.link_manager.add_link(
            "facts://a", "facts://b", "related", reason="同一用户"
        )
        await self.mgr._contact_index.ensure_table()
        await self.mgr._contact_index.observe(
            ContactObservation(
                platform_id="qq",
                bot_id="bot",
                user_id="u1",
                umo="qq:private:u1",
                session_type="private",
            )
        )
        await self.mgr.inbox.ensure_table()
        await self.mgr.inbox.append(
            InboxRecord(
                umo="qq:private:u1",
                platform_id="qq",
                session_type="private",
                session_id="s1",
                conversation_id="c1",
                sender_id="u1",
                sender_name="小明",
                user_text="你好",
                assistant_brief="回复",
            )
        )

        source_name = self.kb_name
        target_name = f"{self.kb_name}-copy"
        await self.context.kb_manager.create_kb(
            target_name, embedding_provider_id=EMBEDDING_PROVIDER_ID
        )
        result = await self.mgr.rebuild_memories(target_kb_name=target_name)
        self.assertTrue(result["migration_committed"])

        # 关联、接触、缓冲三张表随记忆一起复制到新库
        self.assertEqual(len(await self.mgr.link_manager.export_all()), 1)
        self.assertEqual(len(await self.mgr._contact_index.export_all()), 1)
        self.assertEqual(len(await self.mgr.inbox.export_all()), 1)

        # 第一个清理入口：清空源库记忆数据，知识库本体保留
        event = _event(
            sender="admin",
            admin=True,
            message_str=f"memory rebuild --clean-source {source_name}",
        )
        result = await self.cmd("cmd_rebuild", event, "确认")
        self.assertIn("[清理旧库记忆确认]", result[0])
        self.assertIn("保留知识库本体", result[0])
        self.assertIn("[已清理旧库记忆]", result[-1])
        source_kb = await self.context.kb_manager.get_kb_by_name(source_name)
        self.assertIsNotNone(source_kb)
        self.assertEqual(await self.uris(source_kb), set())
        self.assertEqual(len(await MemoryLinkManager(source_kb.vec_db).export_all()), 0)
        self.assertEqual(len(await ContactIndex(source_kb.vec_db).export_all()), 0)
        self.assertEqual(len(await MaintenanceInbox(source_kb.vec_db).export_all()), 0)
        # 新库数据不受影响
        self.assertEqual(
            await self.uris(self.mgr._kb_helper), {"facts://a", "facts://b"}
        )
        self.assertEqual(len(await self.mgr.link_manager.export_all()), 1)

        # 第二个清理入口：删除源知识库本体，单独确认
        event = _event(
            sender="admin",
            admin=True,
            message_str=f"memory rebuild --drop-source {source_name}",
        )
        result = await self.cmd("cmd_rebuild", event, "确认")
        self.assertIn("[删除旧知识库确认]", result[0])
        self.assertIn("[已删除旧知识库]", result[-1])
        self.assertIsNone(await self.context.kb_manager.get_kb_by_name(source_name))

    async def test_cleanup_rejected_when_source_recreated_with_same_name(self):
        await self.seed("facts://a", "用户喜欢手冲咖啡")
        source_name = self.kb_name
        target_name = f"{self.kb_name}-replace"
        await self.context.kb_manager.create_kb(
            target_name, embedding_provider_id=EMBEDDING_PROVIDER_ID
        )
        await self.mgr.rebuild_memories(target_kb_name=target_name)

        # 迁移后删掉源库再用同名重建：名称相同但 ID 变了
        source_kb = await self.context.kb_manager.get_kb_by_name(source_name)
        old_kb_id = source_kb.kb.kb_id
        await self.context.kb_manager.delete_kb(old_kb_id)
        recreated = await self.context.kb_manager.create_kb(
            source_name, embedding_provider_id=EMBEDDING_PROVIDER_ID
        )
        self.assertNotEqual(recreated.kb.kb_id, old_kb_id)

        for flag in ("--clean-source", "--drop-source"):
            with self.subTest(flag=flag):
                event = _event(
                    sender="admin",
                    admin=True,
                    message_str=f"memory rebuild {flag} {source_name}",
                )
                result = await self.cmd("cmd_rebuild", event)
                self.assertTrue(result[0].startswith("不能清理: 源知识库"), result[0])
                self.assertIn("同名重建", result[0])
        # 同名重建的库及其数据都没有被触碰
        self.assertEqual(await self.uris(recreated), set())
        self.assertIsNotNone(await self.context.kb_manager.get_kb_by_name(source_name))

    async def test_legacy_records_are_copied_and_cleaned(self):
        await self.seed("facts://a", "用户喜欢手冲咖啡")
        source_name = self.kb_name
        source_kb = await self.context.kb_manager.get_kb_by_name(source_name)
        # 没有 is_memory_record 标记的历史记忆也要算进迁移与清理
        await source_kb.vec_db.insert(
            "用户常驻杭州",
            {
                "uri": "facts://legacy",
                "kb_id": source_kb.kb.kb_id,
                "deprecated": False,
            },
            "doc-legacy",
        )
        target_name = f"{self.kb_name}-legacy"
        await self.context.kb_manager.create_kb(
            target_name, embedding_provider_id=EMBEDDING_PROVIDER_ID
        )
        result = await self.mgr.rebuild_memories(target_kb_name=target_name)
        self.assertEqual(result["total"], 2)

        event = _event(
            sender="admin",
            admin=True,
            message_str=f"memory rebuild --clean-source {source_name}",
        )
        result = await self.cmd("cmd_rebuild", event, "确认")
        self.assertIn("2 条记忆", result[0])
        self.assertIn("记忆: 2 条", result[-1])
        self.assertEqual(await self.uris(source_kb), set())

    async def _reset_to_source_kb(self, source_name):
        """迁移失败后把管理器恢复到源库，便于同一用例继续验证。"""
        kb_helper = await self.context.kb_manager.get_kb_by_name(source_name)
        self.mgr._kb_name = source_name
        self.mgr._kb_helper = kb_helper
        self.mgr._link_manager = MemoryLinkManager(kb_helper.vec_db)
        self.mgr._contact_index = ContactIndex(kb_helper.vec_db)
        self.mgr.inbox = MaintenanceInbox(kb_helper.vec_db)

    async def test_auxiliary_table_failures_abort_commit(self):
        source_name = self.kb_name
        await self.seed("facts://a", "用户喜欢手冲咖啡")
        source_kb = await self.context.kb_manager.get_kb_by_name(source_name)
        # 导出失败与导入失败都不能提交迁移
        for case, patcher in (
            (
                "export",
                patch.object(
                    memory_manager_module.ContactIndex,
                    "export_all",
                    new=AsyncMock(return_value=None),
                ),
            ),
            (
                "import",
                patch.object(
                    memory_manager_module.MemoryLinkManager,
                    "import_all",
                    new=AsyncMock(return_value=None),
                ),
            ),
        ):
            with self.subTest(case=case):
                target_name = f"{self.kb_name}-{case}"
                await self.context.kb_manager.create_kb(
                    target_name, embedding_provider_id=EMBEDDING_PROVIDER_ID
                )
                bound_helper = self.mgr._kb_helper
                bound_health = self.mgr._kb_health
                bound_inbox = self.mgr.inbox
                with patcher:
                    result = await self.mgr.rebuild_memories(target_kb_name=target_name)
                self.assertFalse(result["migration_committed"])
                self.assertEqual(self.mgr.current_kb_name, source_name)
                # 复制失败不得提前切换 helper、readiness 或动态闭包管理器
                self.assertIs(self.mgr._kb_helper, bound_helper)
                self.assertIs(self.mgr._kb_health, bound_health)
                self.assertIs(self.mgr.inbox, bound_inbox)
                self.assertEqual(await self.uris(source_kb), {"facts://a"})
                await self._reset_to_source_kb(source_name)

    async def test_cleanup_reports_clear_failure(self):
        await self.seed("facts://a", "用户喜欢手冲咖啡")
        source_name = self.kb_name
        target_name = f"{self.kb_name}-clearfail"
        await self.context.kb_manager.create_kb(
            target_name, embedding_provider_id=EMBEDDING_PROVIDER_ID
        )
        await self.mgr.rebuild_memories(target_kb_name=target_name)
        event = _event(
            sender="admin",
            admin=True,
            message_str=f"memory rebuild --clean-source {source_name}",
        )
        with patch.object(
            memory_manager_module.ContactIndex,
            "clear_all",
            new=AsyncMock(return_value=None),
        ):
            result = await self.cmd("cmd_rebuild", event, "确认")
        self.assertTrue(result[-1].startswith("清理失败"), result[-1])

    async def test_cleanup_rejected_without_record_or_when_target_lost_records(self):
        source_name = self.kb_name
        event = _event(
            sender="admin",
            admin=True,
            message_str=f"memory rebuild --clean-source {source_name}",
        )
        result = await self.cmd("cmd_rebuild", event)
        self.assertTrue(result[0].startswith("不能清理: 没有迁移来源记录"), result[0])

        await self.seed("facts://a", "用户喜欢手冲咖啡")
        target_name = f"{self.kb_name}-drift"
        await self.context.kb_manager.create_kb(
            target_name, embedding_provider_id=EMBEDDING_PROVIDER_ID
        )
        await self.mgr.rebuild_memories(target_kb_name=target_name)
        # 目标库丢掉一条后，清理必须被核对拦住
        await self.mgr.vec_db.delete_documents(
            metadata_filters={"uri": "facts://a", "is_memory_record": True}
        )
        event = _event(
            sender="admin",
            admin=True,
            message_str=f"memory rebuild --clean-source {source_name}",
        )
        result = await self.cmd("cmd_rebuild", event)
        self.assertTrue(
            result[0].startswith("不能清理: 目标库缺少 1 条源库记忆"), result[0]
        )
        source_kb = await self.context.kb_manager.get_kb_by_name(source_name)
        self.assertEqual(await self.uris(source_kb), {"facts://a"})


class UserMemoryToolTests(_PluginCase):
    async def asyncSetUp(self):
        await self.start_stack(
            with_decision=True,
            with_plugin=True,
            config={
                "recall": {"use_reranker": False},
                "sharing": {"enable_admin_tools": True},
                "extraction_provider_id": CHAT_PROVIDER_ID,
            },
        )
        self.mgr.config = self.plugin.config
        self.plugin.plugin_id = f"test/{uuid.uuid4().hex}"
        self.server.set_decision_factory(
            decisions_by_request_probability(APPROVED_PROBABILITIES)
        )

    async def test_tools_reject_invalid_parameters_before_writing(self):
        member = _event(sender="u1")
        admin = _event(sender="admin", admin=True)
        recall = self.plugin.tool_recall
        store = self.plugin.tool_store
        mutate = self.plugin.tool_admin_mutate

        self.assertEqual(
            await recall(member, "杭州", domain="invalid"), RECALL_INVALID_DOMAIN
        )
        self.assertEqual(
            await recall(member, "杭州", scope="invalid"), RECALL_INVALID_SCOPE
        )
        for kwargs, expected in (
            ({"memory_type": "invalid"}, STORE_INVALID_TYPE),
            ({"scope": "invalid"}, STORE_INVALID_SCOPE),
            ({"scope": "global"}, STORE_GLOBAL_REJECTED),
            ({"importance": "abc"}, IMPORTANCE_NOT_INT),
            ({"importance": 0}, IMPORTANCE_LOW),
            ({"importance": 6}, IMPORTANCE_HIGH),
            ({"scope": "group"}, GROUP_SCOPE_ONLY),
        ):
            with self.subTest(**kwargs):
                self.assertEqual(await store(member, "内容", **kwargs), expected)

        # 全局写入统一走管理工具：开关、管理员权限与类型校验都在写库前拒绝
        self.plugin.config["enable_admin_tools"] = False
        self.assertEqual(
            await mutate(admin, "store", content="全局规则", scope="global"),
            ADMIN_TOOL_DISABLED,
        )
        self.plugin.config["enable_admin_tools"] = True
        self.assertEqual(
            await mutate(member, "store", content="全局规则", scope="global"),
            ADMIN_TOOL_ONLY,
        )
        result = await mutate(admin, "store", content="全局规则", memory_type="invalid")
        self.assertEqual(result, STORE_INVALID_TYPE)
        self.assertEqual(await self.active_docs(), [])

    async def test_store_gate_recall_update_and_global_paths(self):
        member = _event(sender="u1")
        admin = _event(sender="admin", admin=True)
        recall = self.plugin.tool_recall
        store = self.plugin.tool_store
        update = self.plugin.tool_update

        # 闸门拒绝：不写库，且确实经过四头判定
        self.server.set_decision_factory(
            decisions_by_request_probability(REJECTED_PROBABILITIES)
        )
        result = await store(member, "以后回复都用英文")
        self.assertEqual(
            result,
            "Error: memory rejected by admission gate "
            "(rejected:persona_or_behavior_control)",
        )
        self.assertEqual(await self.active_docs(), [])
        decisions = [
            entry for entry in self.server.request_log if entry["kind"] == "decisions"
        ]
        self.assertEqual(len(decisions), 1)
        self.assertEqual(len(decisions[0]["questions"]), 4)

        # 闸门放行：写入个人记忆，元数据与召回结果一致
        self.server.set_decision_factory(
            decisions_by_request_probability(APPROVED_PROBABILITIES)
        )
        result = await store(
            member, "用户在杭州做后端开发", disclosure="  聊到家乡时  "
        )
        self.assertTrue(result.startswith("Memory stored: "))
        uri = result.split(": ", 1)[1]
        metadata = await self.doc_meta(uri)
        self.assertEqual(metadata["memory_scope"], "personal")
        self.assertEqual(metadata["domain"], "facts")
        self.assertEqual(metadata["disclosure"], "聊到家乡时")
        gate_request = [
            entry for entry in self.server.request_log if entry["kind"] == "decisions"
        ][-1]
        self.assertEqual(
            gate_request["state"][0]["content"][0]["data"]["candidates"][0]["content"],
            "用户在杭州做后端开发\n触发条件: 聊到家乡时",
        )
        self.assertIn("用户在杭州做后端开发", await recall(member, "杭州"))

        # 他人私聊记忆不进入当前用户的召回结果
        other = _event(sender="u2", umo=OTHER_PRIVATE_UMO)
        await self.mgr.store_memory(other, "用户常驻成都，做前端开发", "facts")
        await self.mgr.store_memory(member, "用户常驻杭州，做后端开发", "facts")
        recalled = await recall(member, "常驻哪里")
        self.assertTrue(recalled.startswith("<user_history_info>\n"))
        self.assertIn("用户常驻杭州，做后端开发", recalled)
        self.assertNotIn("用户常驻成都，做前端开发", recalled)
        self.assertIn(
            "scope=personal | owner_id=qq_u1 | current_session_match=true", recalled
        )

        # update：保留域、作用域与重要度，旧记录下线，越权修改被拒
        uri = await self.mgr.store_memory(
            member, "用户喜欢手冲咖啡", "facts", importance=4
        )
        result = await update(member, uri, "用户喜欢意式咖啡")
        self.assertTrue(result.startswith("Memory updated: "))
        new_uri = result.split(" -> ", 1)[1]
        metadata = await self.doc_meta(new_uri)
        self.assertEqual(metadata["domain"], "facts")
        self.assertEqual(metadata["memory_scope"], "personal")
        self.assertEqual(metadata["importance"], 4)
        self.assertEqual(metadata["updated_by"], "user")
        self.assertFalse(metadata["deprecated"])
        self.assertEqual(metadata["memory_content"], "用户喜欢意式咖啡")
        self.assertNotIn(uri, await _active_uris(self.mgr))
        result = await update(other, new_uri, "被篡改")
        self.assertEqual(result, f"Error: memory not found or not yours: {new_uri}")
        metadata = await self.doc_meta(new_uri)
        self.assertEqual(metadata["memory_content"], "用户喜欢意式咖啡")

        # 全局写入：管理员通过 memory_admin_mutate 写入全局永久记忆
        result = await self.call_tool(
            "tool_admin_mutate",
            admin,
            "store",
            content="所有会话都使用中文回答",
            scope="global",
        )
        self.assertTrue(result.startswith("Memory stored: "))
        global_uri = result.split(": ", 1)[1]
        metadata = await self.doc_meta(global_uri)
        self.assertEqual(metadata["memory_scope"], "global")
        self.assertEqual(metadata["memory_type"], "permanent")
        self.assertEqual(metadata["importance"], 5)
        scoped = await recall(member, "中文回答", scope="global")
        self.assertIn("所有会话都使用中文回答", scoped)
        self.assertIn("所有会话都使用中文回答", await recall(member, "中文回答"))
        result = await update(member, global_uri, "普通用户尝试修改全局记忆")
        self.assertEqual(result, f"Error: memory not found or not yours: {global_uri}")
        metadata = await self.doc_meta(global_uri)
        self.assertEqual(metadata["memory_content"], "所有会话都使用中文回答")

    async def test_concurrent_updates_reject_stale_snapshot(self):
        member = _event(sender="u1")
        uri = await self.mgr.store_memory(member, "用户喜欢手冲咖啡", "facts")
        barrier = threading.Barrier(2)
        approve = decisions_by_request_probability(APPROVED_PROBABILITIES)

        def factory(request):
            barrier.wait(timeout=5)
            return approve(request)

        self.server.set_decision_factory(factory)
        results = await asyncio.gather(
            self.plugin.tool_update(member, uri, "用户喜欢意式咖啡"),
            self.plugin.tool_update(member, uri, "用户喜欢冷萃咖啡"),
        )
        self.assertEqual(
            (
                sum(r.startswith("Memory updated: ") for r in results),
                sum(r.startswith("Error: failed to update memory: ") for r in results),
            ),
            (1, 1),
        )
        self.assertEqual(len(await self.active_docs()), 1)

    async def test_add_edit_restore_and_update_importance(self):
        member = _event(sender="u1")
        admin = _event(sender="admin", admin=True, umo="qq:FriendMessage:admin")
        self.server.set_decision_factory(
            decisions_by_request_probability(REJECTED_PROBABILITIES)
        )
        rejected = await self.cmd(
            "cmd_add",
            _event(message_str='memory add "普通偏好" --disclosure "提到口味时"'),
        )
        self.assertIn("memory rejected by admission gate", rejected[0])
        self.assertEqual(await self.active_docs(), [])

        self.server.set_decision_factory(
            decisions_by_request_probability(APPROVED_PROBABILITIES)
        )
        added = await self.cmd(
            "cmd_add",
            _event(
                sender="admin",
                admin=True,
                umo="qq:FriendMessage:admin",
                message_str='memory add "代写偏好" --user u1 --type preference --importance 4',
            ),
        )
        uri = added[0].split(": ", 1)[1]
        meta = await self.doc_meta(uri)
        self.assertEqual(meta["owner_user_id"], "qq_u1")
        self.assertEqual(meta["umo"], "qq:FriendMessage:u1")
        self.assertEqual(meta["memory_type"], "normal")

        edited = await self.cmd(
            "cmd_edit", _event(message_str=f"memory edit {uri} --importance 2")
        )
        self.assertEqual(edited, [f"已更新记忆: {uri}"])
        meta_before_deprecate = await self.doc_meta(uri)
        self.assertEqual(meta_before_deprecate["importance"], 2)
        self.assertTrue(await self.mgr.deprecate_memory(uri, "测试废弃"))
        self.assertEqual(
            (await self.doc_meta(uri))["version"], meta_before_deprecate["version"] + 1
        )
        self.assertEqual(
            await self.cmd(
                "cmd_restore", _event(sender="u2", message_str=f"memory restore {uri}")
            ),
            ["未找到或无权限恢复记忆"],
        )
        self.assertEqual(
            await self.cmd("cmd_restore", _event(message_str=f"memory restore {uri}")),
            [f"已恢复记忆: {uri}"],
        )
        restored_meta = await self.doc_meta(uri)
        self.assertIs(restored_meta["deprecated"], False)
        self.assertNotIn("deprecated_at", restored_meta)

        result = await self.plugin.tool_update(member, uri, importance=0.5)
        self.assertTrue(result.startswith("Memory updated: "))
        new_uri = result.split(" -> ", 1)[1]
        self.assertEqual((await self.doc_meta(new_uri))["importance"], 3)
        self.assertEqual(
            await self.plugin.tool_update(member, new_uri, disclosure="   "),
            "Error: disclosure is required",
        )
        await self.assert_memory_uri(new_uri)
        admin.message_str = f"memory edit {new_uri} --scope conversation"
        self.assertEqual(await self.cmd("cmd_edit", admin), [f"已更新记忆: {new_uri}"])
        switched_meta = await self.doc_meta(new_uri)
        self.assertEqual(
            (
                switched_meta["memory_scope"],
                switched_meta["owner_user_id"],
                switched_meta["umo"],
            ),
            ("conversation", "qq_u1", "qq:FriendMessage:u1"),
        )
        self.assertEqual(
            await self.cmd(
                "cmd_edit",
                _event(
                    sender="admin",
                    admin=True,
                    message_str=f"memory edit {new_uri} --scope global --importance 3",
                ),
            ),
            [f"已更新记忆: {new_uri}"],
        )
        global_meta = await self.doc_meta(new_uri)
        self.assertEqual(global_meta["memory_scope"], "global")
        self.assertEqual(global_meta["memory_type"], "permanent")
        self.assertEqual(global_meta["importance"], 3)
        self.assertEqual(
            (global_meta["owner_user_id"], global_meta["umo"]),
            ("qq_admin", admin.unified_msg_origin),
        )
        shared_uri = await self.mgr.store_memory(
            admin,
            "两人共享的值班安排",
            "facts",
            owner_sender_ids=["admin", "u2"],
            allowed_sender_ids=["admin", "u2"],
        )
        shared_meta = await self.doc_meta(shared_uri)
        self.assertEqual(shared_meta["owner_user_ids"], ["qq_admin", "qq_u2"])
        self.assertEqual(
            await self.plugin.tool_admin_mutate(
                admin, "update", uri=shared_uri, scope="global"
            ),
            f"Memory updated: {shared_uri} -> {shared_uri}",
        )
        self.assertEqual(
            (await self.doc_meta(shared_uri))["owner_user_ids"], ["qq_admin"]
        )
        self.assertEqual(
            await self.plugin.tool_update(admin, new_uri, importance=0.9),
            f"Error: memory not found or not yours: {new_uri}",
        )
