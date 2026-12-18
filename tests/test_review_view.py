"""审核卡片视图契约与 ui_action 回调的真实 AstrBot 栈回归测试。"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import unittest
import uuid
from pathlib import Path

import yaml
from astrbot.api.interactive_ui import ViewSpec
from astrbot.core.star.filter.ui_action import UIActionFilter
from astrbot.core.star.star_handler import EventType, star_handlers_registry
from astrbot_plugin_simple_long_memory.handlers import chatui_views
from real_stack import RealStackTestCase, real_message_event

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CARD_ACTIONS = {"inspect", "approve", "reject", "approve_all", "refresh"}
DETAIL_ACTIONS = {
    "select",
    "approve",
    "reject",
    "approve_all",
    "deprecate_memory",
    "refresh",
}
BROWSER_ACTIONS = {"memory_list_query", "memory_detail", "memory_open_editor"}
EDITOR_ACTIONS = {
    "memory_detail",
    "memory_save",
    "memory_toggle_deprecated",
    "memory_delete",
}
CONSOLE_ACTIONS = {"memory_stats_refresh", "memory_run_stage", "memory_danger_op"}
ALL_VIEW_ACTIONS = (
    CARD_ACTIONS | DETAIL_ACTIONS | BROWSER_ACTIONS | EDITOR_ACTIONS | CONSOLE_ACTIONS
)

EXPECTED_VIEWS = {
    "memory_review": ("chat_message", CARD_ACTIONS),
    "memory_review_detail": ("chat_workbench", DETAIL_ACTIONS),
    "memory_browser": ("chat_message", BROWSER_ACTIONS),
    "memory_editor": ("chat_workbench", EDITOR_ACTIONS),
    "memory_console": ("chat_message", CONSOLE_ACTIONS),
}


def _registered_view_actions() -> set[str]:
    """收集本插件通过真实注册表登记的 ui_action 回调 ID。"""
    handlers = star_handlers_registry.get_handlers_by_event_type(
        EventType.AdapterMessageEvent, only_activated=False
    )
    actions = set()
    for handler in handlers:
        if not handler.handler_module_path.endswith("simple_long_memory.main"):
            continue
        for event_filter in handler.event_filters:
            if isinstance(event_filter, UIActionFilter):
                actions.add(event_filter.action_id)
    return actions


class ReviewViewContractTests(unittest.TestCase):
    """schema 折叠组、metadata 视图声明、注册回调与视图资源的静态契约。"""

    def test_schema_groups_and_collapsed_contract(self):
        schema = json.loads(
            (PROJECT_ROOT / "_conf_schema.json").read_text(encoding="utf-8")
        )
        all_keys = set()

        def walk(items):
            for key, item in items.items():
                all_keys.add(key)
                if item["type"] == "object":
                    self.assertTrue(item["collapsed"], key)
                    walk(item["items"])

        walk(schema)
        self.assertEqual(
            schema["decision_provider_id"]["_special"], "select_provider_decision"
        )
        self.assertEqual(schema["kb_name"]["_special"], "select_knowledgebase")
        items = schema["maintenance"]["items"]
        self.assertEqual(items["model_id"]["_special"], "select_provider")
        self.assertEqual(
            items["notify_and_persona"]["items"]["review_notify_umo"]["_special"], "umo"
        )
        organizer = items["organizer"]["items"]
        self.assertEqual(organizer["organizer_batch_size"]["default"], 30)
        self.assertEqual(organizer["organizer_merge_batch_size"]["default"], 200)
        for legacy in (
            "maintenance_segmenter_model_id",
            "maintenance_extract_conv2_enabled",
            "maintenance_extract_conv2_chunk_messages",
            "maintenance_segment_max_extensions",
            "maintenance_tasks",
            "maintenance_enabled",
            "maintenance_config_migrated",
            "show_advanced",
            "enable_admin_global_memory_tool",
        ):
            self.assertNotIn(legacy, all_keys)
        for removed in (
            "context_max_rounds",
            "context_max_chars",
            "context_max_age_days",
            "review_notify_schedule",
            "review_notify_time",
            "analyst_detect_contradiction",
        ):
            self.assertNotIn(removed, all_keys)
            self.assertNotIn(f"maintenance_{removed}", schema)

    def test_default_conditions_expose_groups_and_enabled_only(self):
        schema = json.loads(
            (PROJECT_ROOT / "_conf_schema.json").read_text(encoding="utf-8")
        )

        def defaults(scope):
            return {
                key: item.get("default")
                for key, item in scope.items()
                if isinstance(item, dict)
            }

        def shown(scope, values):
            return [
                key
                for key, item in scope.items()
                if isinstance(item, dict)
                and not item.get("invisible")
                and all(
                    values.get(path) == expected
                    for path, expected in (item.get("condition") or {}).items()
                )
            ]

        self.assertEqual(
            shown(schema, defaults(schema)),
            [
                "kb_name",
                "auto_memorize",
                "extraction_provider_id",
                "decision_provider_id",
                "sharing",
                "recall",
                "extraction",
                "maintenance",
            ],
        )
        group = schema["maintenance"]["items"]
        self.assertEqual(shown(group, defaults(group)), ["enabled"])

    def test_metadata_view_spec_matches_registered_actions(self):
        meta = yaml.safe_load(
            (PROJECT_ROOT / "metadata.yaml").read_text(encoding="utf-8")
        )
        specs = {
            spec.name: spec
            for spec in (ViewSpec.model_validate(view) for view in meta["views"])
        }
        self.assertEqual(set(specs), set(EXPECTED_VIEWS))
        for name, (target, actions) in EXPECTED_VIEWS.items():
            with self.subTest(view=name):
                spec = specs[name]
                self.assertEqual(spec.target, target)
                self.assertEqual(spec.version, 1)
                self.assertEqual(set(spec.actions), actions)
                self.assertTrue((PROJECT_ROOT / spec.entry).is_file())
        self.assertEqual(_registered_view_actions(), ALL_VIEW_ACTIONS)

    def test_view_js_uses_official_bridge_and_safe_dom(self):
        node = shutil.which("node")
        for view_name, (_, expected_actions) in EXPECTED_VIEWS.items():
            view_dir = PROJECT_ROOT / "views" / view_name
            script = (view_dir / "app.js").read_text(encoding="utf-8")
            self.assertIn("window.AstrBotPluginView", script, view_name)
            self.assertIn("bridge.ready()", script, view_name)
            self.assertIn("bridge.view.subscribe", script, view_name)
            self.assertIn("bridge.view.action", script, view_name)
            for action in expected_actions:
                self.assertIn(f'"{action}"', script, f"{view_name}:{action}")
            self.assertIn("textContent", script, view_name)
            self.assertIn("disabled", script, view_name)
            # 桥接初始化失败必须落到错误区域，不允许未处理的 Promise
            self.assertIn("start().catch", script, view_name)
            for banned in (
                "innerHTML",
                "insertAdjacentHTML",
                "document.write",
                "postMessage",
                "fetch(",
            ):
                self.assertNotIn(banned, script, f"{view_name}:{banned}")
            html = (view_dir / "index.html").read_text(encoding="utf-8")
            self.assertIn("./app.js", html, view_name)
            if node:
                result = subprocess.run(
                    [node, "--check", str(view_dir / "app.js")],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_i18n_covers_view_and_object_items(self):
        for locale in ("zh-CN", "en-US", "ja-JP", "ru-RU"):
            data = json.loads(
                (
                    PROJECT_ROOT / ".astrbot-plugin" / "i18n" / f"{locale}.json"
                ).read_text(encoding="utf-8")
            )
            for key in ("display_name", "short_desc", "desc"):
                self.assertTrue(
                    str(data["metadata"].get(key, "")).strip(), f"{locale}:{key}"
                )
            card_text = data["views"][chatui_views.REVIEW_VIEW_NAME]
            for key in (
                "title",
                "description",
                "count_label",
                "button_workbench",
                "button_refresh",
                "button_detail",
                "button_approve",
                "button_reject",
                "empty",
                "action_failed",
            ):
                self.assertTrue(str(card_text.get(key, "")).strip(), f"{locale}:{key}")
            detail_text = data["views"][chatui_views.REVIEW_DETAIL_VIEW_NAME]
            for key in (
                "title",
                "description",
                "button_refresh",
                "button_prev",
                "button_next",
                "button_approve",
                "button_reject",
                "button_deprecate_memory",
                "section_reasons",
                "section_memories",
                "role_source",
                "role_target",
                "empty",
                "action_failed",
            ):
                self.assertTrue(
                    str(detail_text.get(key, "")).strip(), f"{locale}:detail:{key}"
                )

    def test_review_op_stale_and_detail_rendering_contract(self):
        from astrbot_plugin_simple_long_memory.handlers.chatui_views import (
            build_review_detail_item,
            review_item_summary,
            review_op_has_active_memory,
            review_op_stale_reason,
        )

        active = {"content": "活跃记忆", "metadata": {"deprecated": False}}
        deprecated = {
            "content": "旧偏好：喜欢美式咖啡",
            "metadata": {"deprecated": True},
        }
        resolved = {"facts://a": active, "preferences://old": deprecated}

        # create 永远不因缺少已有 URI 失效
        self.assertEqual(
            review_op_stale_reason({"type": "create", "content": "新记忆"}, {}), ""
        )
        # 缺失与已废弃均判定为失效
        self.assertEqual(
            review_op_stale_reason(
                {"type": "new_link", "source": "facts://a", "target": "facts://gone"},
                resolved,
            ),
            "missing",
        )
        self.assertEqual(
            review_op_stale_reason(
                {
                    "type": "contradiction",
                    "old_uri": "preferences://old",
                    "new_uri": "facts://a",
                },
                resolved,
            ),
            "deprecated",
        )
        self.assertTrue(
            review_op_has_active_memory(
                {
                    "type": "new_link",
                    "source": "preferences://old",
                    "target": "facts://a",
                },
                resolved,
            )
        )
        self.assertFalse(
            review_op_has_active_memory(
                {
                    "type": "new_link",
                    "source": "preferences://old",
                    "target": "facts://gone",
                },
                resolved,
            )
        )

        # 未解析时的摘要回退与缺失/废弃详情投影
        link_op = {
            "type": "new_link",
            "source": "facts://a",
            "target": "facts://b",
            "relation": "supports",
            "reason": "相互印证",
        }
        fallback_summary = review_item_summary(link_op)
        self.assertIn("facts://a", fallback_summary)
        self.assertIn("facts://b", fallback_summary)
        self.assertIn("相互印证", fallback_summary)

        detail = build_review_detail_item(
            {
                "id": 11,
                "op_type": "contradiction",
                "op": {
                    "type": "contradiction",
                    "old_uri": "preferences://old",
                    "new_uri": "preferences://missing",
                    "reason": "偏好冲突",
                },
            },
            resolved,
        )
        self.assertTrue(detail["memories"][0]["found"])
        self.assertTrue(detail["memories"][0]["deprecated"])
        self.assertFalse(detail["memories"][1]["found"])


class ReviewViewRealStackTests(RealStackTestCase):
    """真实 Context + 真实 KB + 真实事件下的卡片与回调行为。"""

    def _queue_item(self, item_id: int, op: dict) -> dict:
        return {
            "id": item_id,
            "session_id": "test-session",
            "op_type": op.get("type", ""),
            "op": op,
            "op_signature": f"sig-{item_id}",
            "verdict_reason": "审核证据不足",
            "controversial": True,
            "created_at": "2026-11-30 10:00:00",
            "status": "pending",
        }

    async def asyncSetUp(self):
        await self.start_stack(
            kb_name=f"review-{uuid.uuid4().hex[:10]}",
            with_decision=False,
            with_plugin=True,
            config={"maintenance": {"enabled": False}, "auto_memorize": False},
        )
        self.plugin.plugin_id = f"memory-review-{uuid.uuid4().hex[:12]}"
        # 走真实启动路径：maintenance.enabled 关闭时不创建后台循环
        await self.plugin._start_scheduler()
        self.assertIsNotNone(self.plugin._scheduler)

    async def _seed_queue(self, *items: dict) -> None:
        await self.plugin.put_kv_data("maintenance_pending_review", list(items))

    async def _queue(self) -> list:
        return await self.plugin.get_kv_data("maintenance_pending_review", None) or []

    def _admin_event(self, **kwargs):
        event = real_message_event(**kwargs)
        event.role = "admin"
        return event

    def _interaction_event(
        self,
        action_id: str,
        target_id: int | None = None,
        *,
        view_name: str = chatui_views.REVIEW_VIEW_NAME,
        payload: dict | None = None,
        view_data: dict | None = None,
        support_ui_interaction: bool = True,
    ):
        from astrbot.core.message.components import UIInteraction, ViewContext

        event = self._admin_event(support_ui_interaction=support_ui_interaction)
        action_data = (
            payload
            if payload is not None
            else ({"id": target_id} if target_id is not None else {})
        )
        event.message_obj.message = [
            UIInteraction(
                action_id=action_id,
                interaction_id=f"it-{uuid.uuid4().hex[:8]}",
                data=action_data,
                view=ViewContext(
                    id="view-1",
                    name=view_name,
                    version=1,
                    revision=1,
                    data={"items": []} if view_data is None else view_data,
                ),
            )
        ]
        return event

    async def _collect(self, generator):
        return [result async for result in generator]

    async def test_chatui_event_yields_real_view_result(self):
        from astrbot.api.interactive_ui import ViewResult

        op = {
            "type": "create",
            "content": "用户喜欢拿铁",
            "umo": "qq:private:u1",
            "subject": "u1",
        }
        await self._seed_queue(self._queue_item(1, op))
        event = self._admin_event(
            message_str="memory review list", support_ui_interaction=True
        )
        results = await self._collect(self.plugin.cmd_review(event))
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertIsInstance(result, ViewResult)
        self.assertEqual(result.name, chatui_views.REVIEW_VIEW_NAME)
        self.assertEqual(result.title, "记忆待审列表")
        # 文本回退必须保留 approve/reject 用法说明
        self.assertIn("/memory review approve <id>", result.text)
        self.assertIn("/memory review reject <id>", result.text)
        self.assertEqual(result.data["items"][0]["id"], 1)
        self.assertEqual(result.data["items"][0]["op_type"], "create")
        self.assertEqual(result.data["items"][0]["summary"], "用户喜欢拿铁")

        uri = await self._store_review_memory("手冲偏好")
        await self._store_review_memory("咖啡不加糖")
        await self._store_review_memory("咖啡偏好浅烘焙")
        memories, total, truncated = await self.plugin._fetch_memory_page(
            event, query="咖啡", page_size=1, all_users=True
        )
        self.assertEqual(len(memories), 1)
        self.assertEqual(total, 3)
        self.assertFalse(truncated)
        for args, handler, expected in (
            ("list", self.plugin.cmd_list, "memory_browser"),
            (f"show {uri}", self.plugin.cmd_show, "memory_editor"),
        ):
            event.message_str = f"memory {args}"
            (card,) = await self._collect(handler(event))
            self.assertIsInstance(card, ViewResult)
            self.assertEqual(card.name, expected)
            self.assertNotIn("buttons", card.data)

    async def _store_review_memory(
        self,
        content: str,
        *,
        domain: str = "facts",
        uri: str | None = None,
        disclosure: str = "",
        importance: int = 3,
    ) -> str:
        seed_event = self._admin_event(umo="webchat:GroupMessage:g1", sender_id="u1")
        return await self.mgr.store_memory(
            event=seed_event,
            content=content,
            domain=domain,
            uri=uri,
            disclosure=disclosure,
            importance=importance,
        )

    async def test_plain_platform_yields_text_listing(self):
        import astrbot.api.message_components as Comp
        from astrbot.api.interactive_ui import ViewResult

        uri = await self._store_review_memory("旧事实", uri="facts://old")
        op = {"type": "archive", "uri": uri, "reason": "过时"}
        await self._seed_queue(self._queue_item(2, op))
        event = self._admin_event(message_str="memory review list")
        results = await self._collect(self.plugin.cmd_review(event))
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertNotIsInstance(result, ViewResult)
        text = result.chain[0].text
        self.assertIn("待审争议 (1 条)", text)
        self.assertIn("#2", text)
        self.assertIn("archive", text)
        self.assertIn("/memory review approve <id>", text)
        row = result.chain[1]
        self.assertIsInstance(row, Comp.ActionRow)
        self.assertIn("/memory review approve 2", row.fallback_text)
        self.assertIn("/memory review reject 2", row.fallback_text)
        button = next(b for b in row.buttons if b.id.endswith(":review_approve"))
        click = real_message_event(sender_id="u2", admin=False)
        click.message_obj.message = [
            Comp.ButtonInteraction(
                action_id=button.id, data=button.action.data, interaction_id="review-2"
            )
        ]
        rejected = await self._collect(self.plugin.review_approve_button(click))
        self.assertIn("仅管理员可操作待审队列", rejected[0].chain[0].text)
        self.assertEqual((await self._queue())[0]["status"], "pending")

    async def test_overflow_is_visible_and_clearable(self):
        await self._seed_queue()
        overflow_uri = await self._store_review_memory(
            "排队中的旧事实", uri="facts://overflow"
        )
        await self.plugin.put_kv_data(
            "maintenance_pending_review_overflow",
            [{"op": {"type": "archive", "uri": overflow_uri}}],
        )

        listed = await self._collect(
            self.plugin.cmd_review(self._admin_event(message_str="memory review list"))
        )
        self.assertIn("1 条操作等待队列容量释放", listed[0].chain[0].text)

        cleared = await self._collect(
            self.plugin.cmd_review(self._admin_event(message_str="memory review clear"))
        )
        self.assertIn("溢出暂存已清空", cleared[0].chain[0].text)
        self.assertEqual(await self._queue(), [])
        self.assertEqual(
            await self.plugin.get_kv_data("maintenance_pending_review_overflow", None),
            [],
        )

    async def test_ui_action_non_admin_is_rejected(self):
        op = {
            "type": "create",
            "content": "用户喜欢拿铁",
            "umo": "qq:private:u1",
            "subject": "u1",
        }
        await self._seed_queue(self._queue_item(1, op))
        event = self._interaction_event("approve", 1)
        event.role = "member"
        with self.assertRaises(PermissionError):
            await self._collect(self.plugin.review_approve_action(event))
        queue = await self._queue()
        self.assertEqual(queue[0]["status"], "pending")

        event = self._interaction_event(
            "memory_danger_op",
            view_name="memory_console",
            payload={"op": "clear", "confirm": True},
        )
        event.role = "member"
        with self.assertRaises(PermissionError):
            await self._collect(self.plugin.memory_danger_op_action(event))

        owner_uri = await self._store_review_memory("u1 的私密偏好")
        snapshot = await self.plugin._build_memory_editor_payload(
            self._admin_event(), owner_uri
        )
        for action, view_name, payload in (
            ("memory_list_query", "memory_browser", {"all_users": True}),
            (
                "memory_save",
                "memory_editor",
                {"uri": owner_uri, "content": "试图篡改"},
            ),
        ):
            member_event = self._interaction_event(
                action,
                view_name=view_name,
                payload=payload,
                view_data=snapshot if action == "memory_save" else {"page": 1},
            )
            member_event.role = "member"
            (result,) = await self._collect(
                getattr(self.plugin, f"{action}_action")(member_event)
            )
            self.assertIsNone(result.name)
            self.assertTrue(result.data["error"])
        stored = await self.mgr.get_memories_by_uris([owner_uri])
        self.assertEqual(stored[owner_uri]["content"], "u1 的私密偏好")

    async def test_ui_action_approve_success_updates_card_and_kb(self):
        op = {
            "type": "create",
            "content": "用户喜欢拿铁",
            "umo": "qq:private:u1",
            "subject": "u1",
        }
        await self._seed_queue(self._queue_item(1, op))
        event = self._interaction_event("approve", 1)
        results = await self._collect(self.plugin.review_approve_action(event))
        self.assertEqual(len(results), 1)
        result = results[0]
        # 更新卡片：不带 name/text/title
        self.assertIsNone(result.name)
        self.assertEqual(result.text, "")
        self.assertEqual(result.title, "")
        self.assertEqual(result.data["items"], [])
        self.assertIn("已批准并执行", result.data["notice"])

        queue = await self._queue()
        self.assertEqual(queue[0]["status"], "approved")
        docs = await self.mgr.vec_db.document_storage.get_documents(
            metadata_filters={"is_memory_record": True, "deprecated": False},
            limit=10,
            offset=0,
        )
        self.assertEqual(len(docs), 1)
        self.assertIn("拿铁", docs[0]["text"])

    async def test_ui_action_approve_failure_keeps_pending_for_retry(self):
        op = {"type": "create", "content": "", "umo": "qq:private:u1"}
        await self._seed_queue(self._queue_item(3, op))
        event = self._interaction_event("approve", 3)
        results = await self._collect(self.plugin.review_approve_action(event))
        result = results[0]
        self.assertIsNone(result.name)
        self.assertIn("执行失败", result.data["error"])
        # 失败不标 approved：条目保留 pending 可重试
        self.assertEqual(result.data["items"][0]["id"], 3)
        queue = await self._queue()
        self.assertEqual(queue[0]["status"], "pending")

    async def test_ui_action_reject_removes_item_from_card(self):
        uri = await self._store_review_memory("旧事实", uri="facts://old")
        op = {"type": "archive", "uri": uri, "reason": "过时"}
        await self._seed_queue(self._queue_item(4, op))
        event = self._interaction_event("reject", 4)
        results = await self._collect(self.plugin.review_reject_action(event))
        result = results[0]
        self.assertIn("已废案", result.data["notice"])
        self.assertEqual(result.data["items"], [])
        queue = await self._queue()
        self.assertEqual(queue[0]["status"], "rejected")

    async def test_ui_action_missing_item_reports_notice_with_fresh_list(self):
        uri = await self._store_review_memory("旧事实", uri="facts://old")
        op = {"type": "archive", "uri": uri, "reason": "过时"}
        await self._seed_queue(self._queue_item(5, op))
        event = self._interaction_event("approve", 999)
        results = await self._collect(self.plugin.review_approve_action(event))
        result = results[0]
        self.assertIn("未找到待审项 #999", result.data["notice"])
        # 已处理/不存在的条目：卡片按最新队列刷新
        self.assertEqual(result.data["items"][0]["id"], 5)
        queue = await self._queue()
        self.assertEqual(queue[0]["status"], "pending")

    async def test_ui_action_invalid_payload_is_rejected(self):
        from astrbot.core.message.components import UIInteraction, ViewContext

        await self._seed_queue()
        event = self._admin_event()
        event.message_obj.message = [
            UIInteraction(
                action_id="approve",
                interaction_id="it-bad",
                data={"id": "not-a-number"},
                view=ViewContext(
                    id="view-1",
                    name=chatui_views.REVIEW_VIEW_NAME,
                    version=1,
                    revision=1,
                    data={"items": []},
                ),
            )
        ]
        with self.assertRaises(ValueError):
            await self._collect(self.plugin.review_approve_action(event))

    async def test_command_approve_failure_keeps_pending_for_retry(self):
        op = {"type": "create", "content": "", "umo": "qq:private:u1"}
        await self._seed_queue(self._queue_item(6, op))
        event = self._admin_event(message_str="memory review approve 6")
        results = await self._collect(self.plugin.cmd_review(event))
        self.assertEqual(len(results), 1)
        text = results[0].chain[0].text
        self.assertIn("执行失败", text)
        self.assertIn("保留待审可重试", text)
        queue = await self._queue()
        self.assertEqual(queue[0]["status"], "pending")

    async def test_concurrent_approve_of_same_id_executes_only_once(self):
        op = {
            "type": "create",
            "content": "用户喜欢拿铁",
            "umo": "qq:private:u1",
            "subject": "u1",
        }
        await self._seed_queue(self._queue_item(7, op))
        events = [self._interaction_event("approve", 7) for _ in range(2)]
        # 同一 pending id 的两个并发批准：互斥锁下只允许一个真正执行
        first, second = await asyncio.gather(
            self._collect(self.plugin.review_approve_action(events[0])),
            self._collect(self.plugin.review_approve_action(events[1])),
        )
        notices = sorted(
            [first[0].data.get("notice", ""), second[0].data.get("notice", "")]
        )
        self.assertIn("已批准并执行", notices[0] + notices[1])
        self.assertEqual(sum("已批准并执行" in n for n in notices), 1)
        self.assertEqual(sum("未找到待审项 #7" in n for n in notices), 1)
        queue = await self._queue()
        self.assertEqual(queue[0]["status"], "approved")
        docs = await self.mgr.vec_db.document_storage.get_documents(
            metadata_filters={"is_memory_record": True, "deprecated": False},
            limit=10,
            offset=0,
        )
        self.assertEqual(len(docs), 1)

    async def test_card_summary_covers_merge_and_link_ops(self):
        uri_a = await self._store_review_memory("喜欢深度烘焙豆", uri="facts://a")
        uri_b = await self._store_review_memory("偏好手冲黑咖啡", uri="facts://b")
        merge_op = {
            "type": "merge",
            "uris": [uri_a, uri_b],
            "merged_content": "合并后的偏好陈述",
            "reason": "高度相似",
        }
        link_op = {
            "type": "new_link",
            "source": uri_a,
            "target": uri_b,
            "relation": "supports",
            "reason": "相互印证",
        }
        await self._seed_queue(
            self._queue_item(8, merge_op),
            self._queue_item(9, link_op),
        )
        event = self._admin_event(
            message_str="memory review list", support_ui_interaction=True
        )
        results = await self._collect(self.plugin.cmd_review(event))
        summaries = {item["id"]: item["summary"] for item in results[0].data["items"]}
        self.assertEqual(summaries[8], "合并后的偏好陈述")
        self.assertIn("supports", summaries[9])
        self.assertIn("喜欢深度烘焙豆", summaries[9])
        self.assertIn("偏好手冲黑咖啡", summaries[9])

    async def test_new_link_and_contradiction_resolve_actual_memory_contents(self):
        from astrbot.api.interactive_ui import ViewResult

        uri_a = await self._store_review_memory(
            "2026-10-20 日报执行完成，成功率 94.7%",
            domain="events",
            disclosure="查询 10-20 日报",
            importance=3,
        )
        uri_b = await self._store_review_memory(
            "2026-10-21 日报执行完成，成功率 93.8%",
            domain="events",
            disclosure="查询 10-21 日报",
            importance=4,
        )
        uri_old = await self._store_review_memory(
            "旧偏好：喜欢美式咖啡",
            domain="preferences",
            disclosure="聊咖啡偏好时",
            importance=3,
        )
        uri_new = await self._store_review_memory(
            "新偏好：改为只喝手冲拿铁",
            domain="preferences",
            disclosure="聊咖啡偏好时",
            importance=4,
        )

        link_op = {
            "type": "new_link",
            "source": uri_a,
            "target": uri_b,
            "relation": "related",
            "reason": "相邻日期的同一日报记录",
            "confidence": 0.93,
        }
        conflict_op = {
            "type": "contradiction",
            "old_uri": uri_old,
            "new_uri": uri_new,
            "reason": "偏好冲突",
            "confidence": 0.72,
        }
        await self._seed_queue(
            self._queue_item(10, link_op),
            self._queue_item(11, conflict_op),
        )

        # 列表卡片摘要直接展示实际记忆片段而非只显示两个 URI
        list_event = self._admin_event(
            message_str="memory review list", support_ui_interaction=True
        )
        listed = await self._collect(self.plugin.cmd_review(list_event))
        summaries = {item["id"]: item["summary"] for item in listed[0].data["items"]}
        self.assertIn("2026-10-20 日报执行完成", summaries[10])
        self.assertIn("2026-10-21 日报执行完成", summaries[10])
        self.assertIn("旧偏好：喜欢美式咖啡", summaries[11])
        self.assertIn("新偏好：改为只喝手冲拿铁", summaries[11])

        # 点击查看详情：同时产出右侧工作台视图与原卡片刷新快照
        inspect_event = self._interaction_event("inspect", 10)
        results = await self._collect(self.plugin.review_inspect_action(inspect_event))
        self.assertEqual(len(results), 2)
        workbench_res, card_res = results
        self.assertIsInstance(workbench_res, ViewResult)
        self.assertEqual(workbench_res.name, chatui_views.REVIEW_DETAIL_VIEW_NAME)
        self.assertEqual(workbench_res.title, "记忆审核详情")
        self.assertIn("2026-10-20 日报执行完成", workbench_res.text)
        self.assertIn("2026-10-21 日报执行完成", workbench_res.text)

        selected = workbench_res.data["selected"]
        self.assertEqual(selected["id"], 10)
        self.assertEqual(selected["relation"], "related")
        self.assertEqual(len(selected["memories"]), 2)
        self.assertEqual(selected["memories"][0]["role"], "source")
        self.assertTrue(selected["memories"][0]["found"])
        self.assertEqual(
            selected["memories"][0]["content"], "2026-10-20 日报执行完成，成功率 94.7%"
        )
        self.assertEqual(selected["memories"][1]["role"], "target")
        self.assertEqual(
            selected["memories"][1]["content"], "2026-10-21 日报执行完成，成功率 93.8%"
        )
        # 第二个返回刷新原消息卡片
        self.assertIsNone(card_res.name)
        self.assertEqual(len(card_res.data["items"]), 2)

        # 工作台同标签切换到 #11：能同时呈现旧记忆与新记忆详情
        select_event = self._interaction_event(
            "select", 11, view_name=chatui_views.REVIEW_DETAIL_VIEW_NAME
        )
        selected_results = await self._collect(
            self.plugin.review_select_action(select_event)
        )
        self.assertEqual(len(selected_results), 1)
        self.assertIsNone(selected_results[0].name)
        conflict_detail = selected_results[0].data["selected"]
        self.assertEqual(conflict_detail["id"], 11)
        self.assertTrue(conflict_detail["memories"][0]["found"])
        self.assertFalse(conflict_detail["memories"][0]["deprecated"])
        self.assertTrue(conflict_detail["memories"][1]["found"])
        self.assertEqual(
            conflict_detail["memories"][1]["content"], "新偏好：改为只喝手冲拿铁"
        )

    async def test_workbench_approve_advances_to_next_item_and_refresh_works(self):
        uri_second = await self._store_review_memory(
            "待归档的过时事实", uri="facts://old-2"
        )
        op_first = {
            "type": "create",
            "content": "用户习惯晚上十点后不喝咖啡",
            "domain": "preferences",
            "scope": "personal",
            "umo": "qq:private:u1",
            "subject": "u1",
            "disclosure": "晚间饮品建议时",
            "importance": 4,
            "source_excerpt": "u1: 我晚上十点以后不喝咖啡，会睡不着",
            "truncated_block": True,
        }
        op_second = {
            "type": "archive",
            "uri": uri_second,
            "reason": "信息已过期",
        }
        await self._seed_queue(
            self._queue_item(21, op_first),
            self._queue_item(22, op_second),
        )

        # 在工作台直接批准 #21：执行写入并自动切到下一条 #22，提示明确标出已切换目标
        approve_event = self._interaction_event(
            "approve", 21, view_name=chatui_views.REVIEW_DETAIL_VIEW_NAME
        )
        approved = await self._collect(self.plugin.review_approve_action(approve_event))
        self.assertEqual(len(approved), 1)
        self.assertIsNone(approved[0].name)
        self.assertIn("已批准并执行", approved[0].data["notice"])
        self.assertIn("已切换至下一条 #22", approved[0].data["notice"])
        self.assertEqual(approved[0].data["selected_id"], 22)
        self.assertEqual(approved[0].data["selected"]["id"], 22)
        self.assertEqual(len(approved[0].data["items"]), 1)

        # 刷新工作台保持当前选中项
        refresh_event = self._interaction_event(
            "refresh", 22, view_name=chatui_views.REVIEW_DETAIL_VIEW_NAME
        )
        refreshed = await self._collect(
            self.plugin.review_refresh_action(refresh_event)
        )
        self.assertEqual(refreshed[0].data["selected_id"], 22)

    async def test_inspect_through_real_call_handler_emits_workbench_view(self):
        """端到端走真实 AstrBot 4.30 call_handler + emit_view + ViewStore。"""
        import tempfile
        from unittest.mock import patch

        from astrbot.core.message.components import InteractiveView
        from astrbot.core.message.interactive_ui import ViewStore
        from astrbot.core.pipeline.context_utils import call_handler
        from astrbot.core.star.star import StarMetadata, star_map

        op = {
            "type": "create",
            "content": "喜欢手冲耶加雪菲",
            "domain": "preferences",
            "scope": "personal",
            "umo": "qq:private:u1",
            "subject": "u1",
        }
        await self._seed_queue(self._queue_item(31, op))
        event = self._interaction_event("inspect", 31)
        event.message_obj.message_id = "run-1"
        sent_chains = []

        async def _capture_send(chain):
            sent_chains.append(chain)

        event.send = _capture_send

        meta = yaml.safe_load(
            (PROJECT_ROOT / "metadata.yaml").read_text(encoding="utf-8")
        )
        specs = [ViewSpec.model_validate(view) for view in meta["views"]]
        module_name = self.plugin.review_inspect_action.__module__
        plugin_meta = StarMetadata(
            name=meta["name"],
            author=meta["author"],
            desc=meta["desc"],
            version=meta["version"],
            star_cls=self.plugin,
            module_path=module_name,
            activated=True,
            views=specs,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = ViewStore(Path(tmp_dir) / "views.db")
            with store.connect() as db:
                db.execute(
                    "CREATE TABLE interactive_views ("
                    "id TEXT PRIMARY KEY, owner TEXT, session_id TEXT, "
                    "platform_id TEXT, history_platform_id TEXT, module TEXT, "
                    "name TEXT, version INTEGER, revision INTEGER, data TEXT, "
                    "text TEXT, message_id TEXT, run_id TEXT)"
                )

            with (
                patch.dict(star_map, {module_name: plugin_meta}),
                patch("astrbot.core.message.interactive_ui.view_store", store),
            ):
                yielded = [
                    item
                    async for item in call_handler(
                        event, self.plugin.review_inspect_action
                    )
                ]

            # 第一次 yield 由 call_handler 转为 emit_view 发送 InteractiveView(chat_workbench)
            self.assertEqual(len(sent_chains), 1)
            comp = sent_chains[0].chain[0]
            self.assertIsInstance(comp, InteractiveView)
            self.assertEqual(comp.name, chatui_views.REVIEW_DETAIL_VIEW_NAME)
            persisted = store.get(comp.view_id)
            self.assertEqual(persisted["name"], chatui_views.REVIEW_DETAIL_VIEW_NAME)
            self.assertEqual(persisted["data"]["selected"]["id"], 31)
            # 第二次 yield 原样返回未命名 ViewResult，用于更新原卡片快照
            self.assertEqual(yielded[-1].name, None)
            self.assertEqual(yielded[-1].data["items"][0]["id"], 31)

    async def test_review_detail_command_on_chatui_and_plain_platform(self):
        from astrbot.api.interactive_ui import ViewResult

        seed_event = self._admin_event(umo="webchat:GroupMessage:g1", sender_id="u1")
        uri_a = await self.mgr.store_memory(
            event=seed_event,
            content="源记忆正文 A",
            domain="facts",
        )
        uri_b = await self.mgr.store_memory(
            event=seed_event,
            content="目标记忆正文 B",
            domain="facts",
        )
        await self._seed_queue(
            self._queue_item(
                41,
                {
                    "type": "new_link",
                    "source": uri_a,
                    "target": uri_b,
                    "relation": "supports",
                    "reason": "相互佐证",
                },
            )
        )

        # ChatUI: /memory review detail 41 直接打开右侧工作台视图
        chatui_event = self._admin_event(
            message_str="memory review detail 41", support_ui_interaction=True
        )
        chatui_res = await self._collect(self.plugin.cmd_review(chatui_event))
        self.assertEqual(len(chatui_res), 1)
        self.assertIsInstance(chatui_res[0], ViewResult)
        self.assertEqual(chatui_res[0].name, chatui_views.REVIEW_DETAIL_VIEW_NAME)
        self.assertIn("源记忆正文 A", chatui_res[0].text)
        self.assertIn("目标记忆正文 B", chatui_res[0].text)

        # 普通平台: /memory review detail 41 返回包含完整双边记忆正文的纯文本
        plain_event = self._admin_event(message_str="memory review detail 41")
        plain_res = await self._collect(self.plugin.cmd_review(plain_event))
        self.assertEqual(len(plain_res), 1)
        self.assertNotIsInstance(plain_res[0], ViewResult)
        text = plain_res[0].chain[0].text
        self.assertIn("源记忆正文 A", text)
        self.assertIn("目标记忆正文 B", text)
        self.assertIn("相互佐证", text)

    async def test_workbench_deprecate_memory_marks_deprecated_and_enforces_scope(self):
        seed_event = self._admin_event(umo="webchat:GroupMessage:g1", sender_id="u1")
        uri_a = await self.mgr.store_memory(
            event=seed_event,
            content="2026-10-20 日报执行完成，耗时 40.6s，sha256 c4d03766",
            domain="events",
        )
        uri_b = await self.mgr.store_memory(
            event=seed_event,
            content="2026-10-21 日报执行完成，耗时 40.9s，sha256 93ec3747",
            domain="events",
        )
        uri_unrelated = await self.mgr.store_memory(
            event=seed_event,
            content="与本待审无关的正常记忆",
            domain="facts",
        )
        await self._seed_queue(
            self._queue_item(
                51,
                {
                    "type": "new_link",
                    "source": uri_a,
                    "target": uri_b,
                    "relation": "related",
                    "reason": "相邻日期的日报记录",
                },
            )
        )

        # 废弃 source 记忆：保留当前待审项，原地刷新为已废弃，target 保持活跃
        dep_event = self._interaction_event(
            "deprecate_memory",
            view_name=chatui_views.REVIEW_DETAIL_VIEW_NAME,
            payload={"id": 51, "uri": uri_a},
        )
        res = await self._collect(self.plugin.review_deprecate_memory_action(dep_event))
        self.assertEqual(len(res), 1)
        self.assertIsNone(res[0].name)
        self.assertIn(uri_a, res[0].data["notice"])
        self.assertEqual(res[0].data["selected_id"], 51)
        mems = {m["uri"]: m for m in res[0].data["selected"]["memories"]}
        self.assertTrue(mems[uri_a]["deprecated"])
        self.assertFalse(mems[uri_b]["deprecated"])

        # 再次点击已废弃记忆：幂等提示，不报错
        again_res = await self._collect(
            self.plugin.review_deprecate_memory_action(dep_event)
        )
        self.assertIn("已处于废弃状态", again_res[0].data["notice"])
        self.assertEqual(again_res[0].data.get("error", ""), "")

        # 不属于当前待审项的 URI 必须拒绝
        bad_uri_event = self._interaction_event(
            "deprecate_memory",
            view_name=chatui_views.REVIEW_DETAIL_VIEW_NAME,
            payload={"id": 51, "uri": uri_unrelated},
        )
        with self.assertRaises(ValueError):
            await self._collect(
                self.plugin.review_deprecate_memory_action(bad_uri_event)
            )

        # 非管理员必须拒绝
        non_admin_event = self._interaction_event(
            "deprecate_memory",
            view_name=chatui_views.REVIEW_DETAIL_VIEW_NAME,
            payload={"id": 51, "uri": uri_b},
        )
        non_admin_event.role = "member"
        with self.assertRaises(PermissionError):
            await self._collect(
                self.plugin.review_deprecate_memory_action(non_admin_event)
            )

        # 废弃同一待审项的最后一条活跃记忆后，当前待审项自动清理，队列归零
        dep_b_event = self._interaction_event(
            "deprecate_memory",
            view_name=chatui_views.REVIEW_DETAIL_VIEW_NAME,
            payload={"id": 51, "uri": uri_b},
        )
        done_res = await self._collect(
            self.plugin.review_deprecate_memory_action(dep_b_event)
        )
        self.assertIn("当前待审项已自动清理", done_res[0].data["notice"])
        self.assertEqual(done_res[0].data["items"], [])
        queue = await self._queue()
        self.assertEqual(queue[0]["status"], "expired")

    async def test_stale_pending_and_overflow_items_auto_prune_and_approve_expires(
        self,
    ):
        uri_active = await self._store_review_memory("仍然活跃的偏好记忆")
        uri_deprecated = await self._store_review_memory("已被废弃的旧记忆")
        await self.mgr.deprecate_memory(uri_deprecated, reason="测试废弃")

        await self._seed_queue(
            self._queue_item(
                61,
                {
                    "type": "contradiction",
                    "old_uri": "preferences://gone-old",
                    "new_uri": uri_active,
                    "reason": "旧记忆已被物理清理",
                },
            ),
            self._queue_item(
                62,
                {
                    "type": "new_link",
                    "source": uri_deprecated,
                    "target": uri_active,
                    "relation": "related",
                    "reason": "源记忆已废弃",
                },
            ),
            self._queue_item(
                63,
                {
                    "type": "create",
                    "content": "应保留的新记忆提案",
                    "umo": "qq:private:u1",
                    "subject": "u1",
                },
            ),
        )
        await self.plugin.put_kv_data(
            "maintenance_pending_review_overflow",
            [{"op": {"type": "archive", "uri": "facts://gone-overflow"}}],
        )

        # 刷新待审卡片时，缺失/已废弃记忆对应的待审项与溢出项均自动消失，有效 create 保留
        refresh_event = self._interaction_event("refresh")
        refreshed = await self._collect(
            self.plugin.review_refresh_action(refresh_event)
        )
        data = refreshed[0].data
        self.assertEqual([item["id"] for item in data["items"]], [63])
        self.assertEqual(data["overflow_count"], 0)
        self.assertIn("已自动清理 3 条", data["notice"])
        statuses = {item["id"]: item["status"] for item in await self._queue()}
        self.assertEqual(statuses, {61: "expired", 62: "expired", 63: "pending"})
        self.assertEqual(
            await self.plugin.get_kv_data("maintenance_pending_review_overflow", None),
            [],
        )

        # 直接对已缺失 old_uri 的 contradiction 点通过：自动标 expired 并切至下一条，不卡在失败重试
        await self._seed_queue(
            self._queue_item(
                64,
                {
                    "type": "contradiction",
                    "old_uri": "preferences://gone-540",
                    "new_uri": uri_active,
                    "reason": "模拟旧记忆已消失",
                },
            ),
            self._queue_item(
                65,
                {
                    "type": "create",
                    "content": "下一条有效待审",
                    "umo": "qq:private:u1",
                    "subject": "u1",
                },
            ),
        )
        approve_stale = self._interaction_event(
            "approve", 64, view_name=chatui_views.REVIEW_DETAIL_VIEW_NAME
        )
        res = await self._collect(self.plugin.review_approve_action(approve_stale))
        self.assertEqual(res[0].data.get("error", ""), "")
        self.assertIn("#64 引用的记忆已不存在，已自动清理", res[0].data["notice"])
        self.assertIn("已切换至下一条 #65", res[0].data["notice"])
        self.assertEqual(res[0].data["selected_id"], 65)
        self.assertEqual([item["id"] for item in res[0].data["items"]], [65])
        statuses = {item["id"]: item["status"] for item in await self._queue()}
        self.assertEqual(statuses, {64: "expired", 65: "pending"})

    async def test_deprecate_memory_auto_prunes_other_referencing_items(self):
        uri_a = await self._store_review_memory("噪音日报 A", domain="events")
        uri_b = await self._store_review_memory("噪音日报 B", domain="events")
        uri_c = await self._store_review_memory("正常记忆 C", domain="facts")
        await self._seed_queue(
            self._queue_item(
                71,
                {
                    "type": "new_link",
                    "source": uri_a,
                    "target": uri_b,
                    "relation": "related",
                    "reason": "日报关联 1",
                },
            ),
            self._queue_item(
                72,
                {
                    "type": "new_link",
                    "source": uri_a,
                    "target": uri_c,
                    "relation": "related",
                    "reason": "日报关联 2",
                },
            ),
            self._queue_item(
                73,
                {
                    "type": "create",
                    "content": "有效新记忆",
                    "umo": "qq:private:u1",
                    "subject": "u1",
                },
            ),
        )

        # 在 #71 废弃 uri_a：#71 因 uri_b 仍活跃而留屏，同时另一条引用 uri_a 的 #72 自动消失
        dep_a = self._interaction_event(
            "deprecate_memory",
            view_name=chatui_views.REVIEW_DETAIL_VIEW_NAME,
            payload={"id": 71, "uri": uri_a},
        )
        res = await self._collect(self.plugin.review_deprecate_memory_action(dep_a))
        self.assertEqual(res[0].data["selected_id"], 71)
        self.assertEqual([item["id"] for item in res[0].data["items"]], [71, 73])
        self.assertIn("已自动清理 1 条关联失效待审项", res[0].data["notice"])

        # 再废弃 uri_b：#71 关联记忆全部失效，自动清理并切到 #73
        dep_b = self._interaction_event(
            "deprecate_memory",
            view_name=chatui_views.REVIEW_DETAIL_VIEW_NAME,
            payload={"id": 71, "uri": uri_b},
        )
        res2 = await self._collect(self.plugin.review_deprecate_memory_action(dep_b))
        self.assertEqual(res2[0].data["selected_id"], 73)
        self.assertEqual([item["id"] for item in res2[0].data["items"]], [73])
        self.assertIn("已切换至下一条 #73", res2[0].data["notice"])

    async def test_stale_prune_is_skipped_while_rebuilding(self):
        await self._seed_queue(
            self._queue_item(
                81,
                {"type": "archive", "uri": "facts://temporarily-migrating"},
            )
        )
        self.mgr._rebuilding = True
        try:
            refresh_event = self._interaction_event("refresh")
            res = await self._collect(self.plugin.review_refresh_action(refresh_event))
            self.assertEqual([item["id"] for item in res[0].data["items"]], [81])
            self.assertEqual((await self._queue())[0]["status"], "pending")
        finally:
            self.mgr._rebuilding = False


if __name__ == "__main__":
    unittest.main()
