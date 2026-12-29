"""WebChat 视图交互回调。"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, Callable, Coroutine
from typing import TYPE_CHECKING, Any

import astrbot.api.message_components as Comp
from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain

from ..core.kb_readiness import KBNotReadyError
from ..core.prompts import VALID_TOOL_DOMAINS
from ..core.prompts import sanitize_memory_content as _sanitize_memory_content
from ..core.protocol import MemoryScope
from ..maintenance.runner import VALID_RUN_STAGES
from . import ADMIN_MANAGED_SCOPES, _ensure_initialized
from .chatui_views import (
    MEMORY_EDITOR_VIEW_NAME,
    REVIEW_DETAIL_VIEW_NAME,
    REVIEW_VIEW_NAME,
    _format_memory_editor_text,
    _memory_editor_unavailable_data,
    _next_review_selection,
    _snapshot_version,
    collect_op_uris,
    format_review_detail_text,
    review_op_has_active_memory,
)
from .commands import CONFIRMATION_TIMEOUT_SECONDS

if TYPE_CHECKING:
    from astrbot.api.star import Context

    from ..core.manager import MemoryManager
    from ..maintenance.scheduler import MaintenanceScheduler

_MEMORY_LIST_QUERY_KEYS = frozenset(
    {"query", "page", "all_users", "scope", "domain", "user_id", "deprecated"}
)
_MEMORY_SAVE_KEYS = frozenset(
    {"uri", "content", "disclosure", "importance", "scope", "domain", "owner_id"}
)


def _require_action_interaction(event: AstrMessageEvent):
    interaction = event.get_ui_interaction()
    if interaction is None:
        raise ValueError("视图操作参数必须是对象")
    return interaction


def _require_action_data(
    interaction: Any, allowed_keys: frozenset[str]
) -> dict[str, Any]:
    """校验视图回调数据为对象且不包含未声明字段。"""
    if interaction is None or not isinstance(interaction.data, dict):
        raise ValueError("视图操作参数必须是对象")
    data = interaction.data
    unknown = set(data) - allowed_keys
    if unknown:
        raise ValueError(f"不支持的视图参数: {', '.join(sorted(unknown))}")
    return data


def _optional_action_str(
    data: dict[str, Any], key: str, *, max_chars: int = 200
) -> str:
    """读取可选字符串字段，拒绝非字符串、纯空白与超长值。"""
    if key not in data or data[key] is None:
        return ""
    value = data[key]
    if not isinstance(value, str):
        raise ValueError(f"{key} 必须是字符串")
    value = value.strip()
    if not value:
        return ""
    if len(value) > max_chars:
        raise ValueError(f"{key} 长度不能超过 {max_chars} 字符")
    return value


def _required_action_str(
    data: dict[str, Any], key: str, *, max_chars: int = 500
) -> str:
    value = _optional_action_str(data, key, max_chars=max_chars)
    if not value:
        raise ValueError(f"缺少有效的 {key}")
    return value


def _optional_action_bool(data: dict[str, Any], key: str) -> bool:
    if key not in data or data[key] is None:
        return False
    value = data[key]
    if not isinstance(value, bool):
        raise ValueError(f"{key} 必须是布尔值")
    return value


def _required_action_bool(data: dict[str, Any], key: str) -> bool:
    if key not in data:
        raise ValueError(f"缺少 {key} 参数")
    value = data[key]
    if not isinstance(value, bool):
        raise ValueError(f"{key} 必须是布尔值")
    return value


def _optional_action_page(data: dict[str, Any], key: str = "page") -> int:
    if key not in data or data[key] is None:
        return 1
    value = data[key]
    if type(value) is not int or value < 1:
        raise ValueError("页码必须是大于等于 1 的整数")
    return value


def _optional_action_importance(data: dict[str, Any]) -> int | None:
    if "importance" not in data or data["importance"] is None:
        return None
    value = data["importance"]
    if type(value) is not int or not 1 <= value <= 5:
        raise ValueError("重要度必须是 1 到 5 的整数")
    return value


class ChatUIActionMixin:
    """WebChat 视图交互回调。"""

    if TYPE_CHECKING:
        context: Context
        memory_mgr: MemoryManager
        _background_tasks: set[asyncio.Task[Any]]
        _danger_op_lock: asyncio.Lock
        _review_lock: asyncio.Lock
        _scheduler: MaintenanceScheduler | None

        _build_clear_preview: Callable[..., Any]
        _build_console_payload: Callable[..., Any]
        _build_memory_editor_payload: Callable[..., Any]
        _build_rebuild_preview: Callable[..., Any]
        _build_review_card_payload: Callable[..., Any]
        _build_review_workbench_payload: Callable[..., Any]
        _decide_review_item: Callable[..., Any]
        _execute_approve_all_snapshot: Callable[..., Any]
        _execute_clear_memories: Callable[..., Any]
        _fetch_review_memories: Callable[..., Any]
        _format_pruned_notice: Callable[..., Any]
        _gate_tool_content: Callable[..., Any]
        _load_pending_review: Callable[..., Any]
        _memory_action_error_result: Callable[..., Any]
        _preview_clear_memories: Callable[..., Any]
        _prune_stale_review_locked: Callable[..., Any]
        _query_memory_browser_from_snapshot: Callable[..., Any]
        _query_memory_browser_page: Callable[..., Any]
        _resolve_review_memories: Callable[..., Any]
        _run_maintenance_stage: Callable[..., Any]
        _run_rebuild: Callable[..., Any]
        get_kv_data: Callable[..., Any]
        put_kv_data: Callable[..., Any]

    async def _save_new_editor_memory(
        self, event: AstrMessageEvent, data: dict[str, Any]
    ) -> dict[str, Any]:
        """从工作台表单新增记忆；普通用户限本人 personal 并经过准入闸门。"""
        is_admin = event.is_admin()
        content = _sanitize_memory_content(
            _required_action_str(data, "content", max_chars=60000)
        )
        if not content:
            raise ValueError("正文不能为空")
        scope = (
            _optional_action_str(data, "scope", max_chars=32).lower()
            or MemoryScope.PERSONAL
        )
        if scope not in ADMIN_MANAGED_SCOPES:
            raise ValueError(f"无效作用域: {scope}")
        if not is_admin and scope != MemoryScope.PERSONAL:
            raise PermissionError("普通用户只能新增本人 personal 记忆")
        domain = _optional_action_str(data, "domain", max_chars=32).lower() or "facts"
        if domain not in VALID_TOOL_DOMAINS:
            raise ValueError(f"无效域: {domain}")
        owner_id = _optional_action_str(data, "owner_id", max_chars=200)
        if owner_id and (not is_admin or scope != MemoryScope.PERSONAL):
            raise PermissionError("owner_id 仅管理员新增 personal 记忆时可用")
        importance = _optional_action_importance(data)
        disclosure = _sanitize_memory_content(
            _optional_action_str(data, "disclosure", max_chars=2000)
        )[:200]
        error = ""
        if not is_admin:
            error = await self._gate_tool_content(event, content, disclosure) or ""
        uri = ""
        if not error:
            uri, error = await self.memory_mgr.add_managed_memory(
                event,
                content=content,
                memory_scope=scope,
                domain=domain,
                importance=importance,
                disclosure=disclosure,
                owner_id=owner_id,
            )
        return await self._build_memory_editor_payload(
            event,
            uri or "",
            draft={**data, "content": content, "disclosure": disclosure},
            notice="" if error else "已新增记忆",
            error=error or "",
        )

    async def _save_existing_editor_memory(
        self,
        event: AstrMessageEvent,
        uri: str,
        data: dict[str, Any],
        snapshot: dict[str, Any],
    ) -> dict[str, Any]:
        """按快照版本保存编辑；仅传递实际变动字段，未改动的长正文不重新截断。"""
        is_admin = event.is_admin()
        expected_version = _snapshot_version(snapshot)
        original = snapshot.get("original")
        base = original if isinstance(original, dict) else snapshot
        kwargs: dict[str, Any] = {}
        if "content" in data:
            raw_content = data["content"]
            if not isinstance(raw_content, str):
                raise ValueError("content 必须是字符串")
            if raw_content.strip() != str(base.get("content") or "").strip():
                content = _sanitize_memory_content(raw_content)
                if not content:
                    raise ValueError("正文不能为空")
                kwargs["content"] = content
        if "disclosure" in data:
            raw_disclosure = data["disclosure"]
            if not isinstance(raw_disclosure, str):
                raise ValueError("disclosure 必须是字符串")
            disclosure = _sanitize_memory_content(raw_disclosure)[:200]
            if disclosure != str(base.get("disclosure") or ""):
                kwargs["disclosure"] = disclosure
        importance = _optional_action_importance(data)
        if importance is not None and importance != base.get("importance"):
            kwargs["importance"] = importance
        if "scope" in data:
            scope = _optional_action_str(data, "scope", max_chars=32).lower()
            if scope and scope not in ADMIN_MANAGED_SCOPES:
                raise ValueError(f"无效作用域: {scope}")
            if scope and scope != base.get("scope"):
                if not is_admin:
                    raise PermissionError("修改作用域需要管理员权限")
                kwargs["memory_scope"] = scope
        if "domain" in data:
            domain = _optional_action_str(data, "domain", max_chars=32).lower()
            if domain and domain not in VALID_TOOL_DOMAINS:
                raise ValueError(f"无效域: {domain}")
            if domain and domain != base.get("domain"):
                if not is_admin:
                    raise PermissionError("修改记忆域需要管理员权限")
                kwargs["domain"] = domain
        if "owner_id" in data:
            owner_id = _optional_action_str(data, "owner_id", max_chars=200)
            if owner_id:
                if not is_admin:
                    raise PermissionError("owner_id 仅管理员可用")
                if (
                    kwargs.get("memory_scope", base.get("scope"))
                    != MemoryScope.PERSONAL
                ):
                    raise PermissionError("owner_id 仅支持 personal 记忆")
                kwargs["owner_id"] = owner_id
        if not kwargs:
            return await self._build_memory_editor_payload(
                event, uri, notice="没有需要修改的内容"
            )
        gate = (
            None
            if is_admin
            else lambda text, disc: self._gate_tool_content(event, text, disc)
        )
        updated_uri, error = await self.memory_mgr.edit_managed_memory(
            event,
            uri,
            gate=gate,
            expected_version=expected_version,
            **kwargs,
        )
        if error or not updated_uri:
            message = error or "编辑记忆失败，请重试"
            try:
                payload = await self._build_memory_editor_payload(
                    event, uri, error=message
                )
            except Exception as exc:
                logger.warning(
                    "[简单长期记忆] 编辑失败后刷新状态异常: error_type=%s",
                    type(exc).__name__,
                )
                payload = _memory_editor_unavailable_data(is_admin, uri, error=message)
            return payload
        return await self._build_memory_editor_payload(
            event, updated_uri, notice="已更新记忆"
        )

    async def memory_list_query_action(self, event: AstrMessageEvent):
        interaction = None
        try:
            interaction = _require_action_interaction(event)
            data = _require_action_data(interaction, _MEMORY_LIST_QUERY_KEYS)
            payload = await self._query_memory_browser_page(
                event,
                query=_optional_action_str(data, "query", max_chars=500),
                page=_optional_action_page(data),
                all_users=_optional_action_bool(data, "all_users"),
                scope=_optional_action_str(data, "scope", max_chars=32).lower(),
                domain=_optional_action_str(data, "domain", max_chars=32).lower(),
                user_id=_optional_action_str(data, "user_id", max_chars=200),
                deprecated=_optional_action_bool(data, "deprecated"),
            )
        except (KBNotReadyError, ValueError, PermissionError) as exc:
            yield await self._memory_action_error_result(event, interaction, str(exc))
            return
        except Exception as exc:
            logger.warning(
                "[简单长期记忆] 浏览查询失败: error_type=%s", type(exc).__name__
            )
            yield await self._memory_action_error_result(
                event, interaction, "查询记忆失败，请稍后重试"
            )
            return
        yield event.view_result(data=payload)

    async def memory_detail_action(self, event: AstrMessageEvent):
        interaction = None
        try:
            interaction = _require_action_interaction(event)
            data = _require_action_data(interaction, frozenset({"uri"}))
            uri = _required_action_str(data, "uri")
            if err := _ensure_initialized(self.memory_mgr):
                raise ValueError(err)
            payload = await self._build_memory_editor_payload(event, uri)
        except (KBNotReadyError, ValueError, PermissionError) as exc:
            yield await self._memory_action_error_result(event, interaction, str(exc))
            return
        except Exception as exc:
            logger.warning(
                "[简单长期记忆] 查看记忆详情失败: error_type=%s", type(exc).__name__
            )
            yield await self._memory_action_error_result(
                event, interaction, "查看记忆详情失败，请稍后重试"
            )
            return
        if payload["error"]:
            if interaction.view.name == MEMORY_EDITOR_VIEW_NAME:
                yield event.view_result(data=payload)
            else:
                yield await self._memory_action_error_result(
                    event, interaction, payload["error"]
                )
            return
        if interaction.view.name == MEMORY_EDITOR_VIEW_NAME:
            yield event.view_result(data=payload)
            return
        browser_data = await self._query_memory_browser_from_snapshot(
            event, interaction.view.data
        )
        yield event.view_result(
            name=MEMORY_EDITOR_VIEW_NAME,
            data=payload,
            text=_format_memory_editor_text(payload),
            title="记忆详情",
        )
        yield event.view_result(data=browser_data)

    async def memory_open_editor_action(self, event: AstrMessageEvent):
        interaction = None
        try:
            interaction = _require_action_interaction(event)
            _require_action_data(interaction, frozenset())
            if err := _ensure_initialized(self.memory_mgr):
                raise ValueError(err)
            payload = await self._build_memory_editor_payload(event)
            browser_data = await self._query_memory_browser_from_snapshot(
                event, interaction.view.data
            )
        except (KBNotReadyError, ValueError, PermissionError) as exc:
            yield await self._memory_action_error_result(event, interaction, str(exc))
            return
        except Exception as exc:
            logger.warning(
                "[简单长期记忆] 打开新建记忆表单失败: error_type=%s",
                type(exc).__name__,
            )
            yield await self._memory_action_error_result(
                event, interaction, "打开新建表单失败，请稍后重试"
            )
            return
        yield event.view_result(
            name=MEMORY_EDITOR_VIEW_NAME,
            data=payload,
            text=_format_memory_editor_text(payload),
            title="新建记忆",
        )
        yield event.view_result(data=browser_data)

    async def memory_save_action(self, event: AstrMessageEvent):
        interaction = None
        data: dict[str, Any] = {}
        try:
            interaction = _require_action_interaction(event)
            data = _require_action_data(interaction, _MEMORY_SAVE_KEYS)
            if err := _ensure_initialized(self.memory_mgr):
                raise ValueError(err)
            snapshot = (
                interaction.view.data if isinstance(interaction.view.data, dict) else {}
            )
            raw_uri = data.get("uri", "")
            if not isinstance(raw_uri, str):
                raise ValueError("uri 必须是字符串")
            uri = raw_uri.strip()
            snapshot_uri = (
                snapshot.get("uri") if isinstance(snapshot.get("uri"), str) else ""
            )
            if uri != snapshot_uri:
                raise ValueError("记忆 URI 与当前编辑会话不一致，请重新打开")
            if snapshot.get("deleted"):
                raise ValueError("记忆已删除，无法保存")
            if uri:
                payload = await self._save_existing_editor_memory(
                    event, uri, data, snapshot
                )
            else:
                payload = await self._save_new_editor_memory(event, data)
        except (KBNotReadyError, ValueError, PermissionError) as exc:
            yield await self._memory_action_error_result(
                event, interaction, str(exc), draft=data
            )
            return
        except Exception as exc:
            logger.warning(
                "[简单长期记忆] 保存记忆视图操作失败: error_type=%s",
                type(exc).__name__,
            )
            yield await self._memory_action_error_result(
                event, interaction, "保存失败，请稍后重试", draft=data
            )
            return
        yield event.view_result(data=payload)

    async def memory_toggle_deprecated_action(self, event: AstrMessageEvent):
        interaction = None
        try:
            interaction = _require_action_interaction(event)
            data = _require_action_data(
                interaction, frozenset({"uri", "deprecated", "confirm"})
            )
            if err := _ensure_initialized(self.memory_mgr):
                raise ValueError(err)
            snapshot = (
                interaction.view.data if isinstance(interaction.view.data, dict) else {}
            )
            uri = _required_action_str(data, "uri")
            if uri != snapshot.get("uri"):
                raise ValueError("记忆 URI 与当前编辑会话不一致，请重新打开")
            target = _required_action_bool(data, "deprecated")
            if not _required_action_bool(data, "confirm"):
                raise ValueError("请确认后再执行该操作")
            if bool(snapshot.get("deleted")):
                raise ValueError("记忆已删除，无法变更状态")
            expected_version = _snapshot_version(snapshot)
            ok, error = await self.memory_mgr.set_managed_deprecated(
                event, uri, target, expected_version=expected_version
            )
            if not ok:
                payload = await self._build_memory_editor_payload(
                    event, uri, error=error or "操作失败，请重试"
                )
            else:
                notice = "已废弃记忆" if target else "已恢复记忆"
                payload = await self._build_memory_editor_payload(
                    event, uri, notice=notice
                )
        except (KBNotReadyError, ValueError, PermissionError) as exc:
            yield await self._memory_action_error_result(event, interaction, str(exc))
            return
        except Exception as exc:
            logger.warning(
                "[简单长期记忆] 废弃或恢复记忆失败: error_type=%s",
                type(exc).__name__,
            )
            yield await self._memory_action_error_result(
                event, interaction, "操作失败，请稍后重试"
            )
            return
        yield event.view_result(data=payload)

    async def memory_delete_action(self, event: AstrMessageEvent):
        interaction = None
        try:
            interaction = _require_action_interaction(event)
            data = _require_action_data(interaction, frozenset({"uri", "confirm"}))
            if err := _ensure_initialized(self.memory_mgr):
                raise ValueError(err)
            snapshot = (
                interaction.view.data if isinstance(interaction.view.data, dict) else {}
            )
            uri = _required_action_str(data, "uri")
            if uri != snapshot.get("uri"):
                raise ValueError("记忆 URI 与当前编辑会话不一致，请重新打开")
            if not _required_action_bool(data, "confirm"):
                raise ValueError("请确认后再执行删除")
            if snapshot.get("deleted"):
                raise ValueError("记忆已被删除")
            expected_version = _snapshot_version(snapshot)
            _deleted, error = await self.memory_mgr.delete_managed_memory(
                event, uri, expected_version=expected_version
            )
            if error:
                payload = await self._build_memory_editor_payload(
                    event, uri, error=error
                )
            else:
                payload = _memory_editor_unavailable_data(
                    event.is_admin(), uri, notice="已删除记忆", deleted=True
                )
        except (KBNotReadyError, ValueError, PermissionError) as exc:
            yield await self._memory_action_error_result(event, interaction, str(exc))
            return
        except Exception as exc:
            logger.warning(
                "[简单长期记忆] 删除记忆视图操作失败: error_type=%s",
                type(exc).__name__,
            )
            yield await self._memory_action_error_result(
                event, interaction, "删除失败，请稍后重试"
            )
            return
        yield event.view_result(data=payload)

    @staticmethod
    def _validate_console_preview(
        event: AstrMessageEvent, op: str, preview: Any
    ) -> str:
        """复核危险操作预览的操作类型、时效与操作者身份。"""
        if not isinstance(preview, dict) or preview.get("op") != op:
            return "预览不存在或操作类型不匹配，请重新预览"
        count = preview.get("count")
        created_at = preview.get("created_at")
        if (
            not isinstance(count, int)
            or isinstance(count, bool)
            or not isinstance(created_at, (int, float))
            or isinstance(created_at, bool)
            or not isinstance(preview.get("kb_name"), str)
            or not preview["kb_name"]
            or not isinstance(preview.get("kb_id"), str)
            or not preview["kb_id"]
        ):
            return "预览数据无效，请重新预览"
        if time.time() - created_at > CONFIRMATION_TIMEOUT_SECONDS:
            return "预览已过期，请重新预览确认"
        if (
            preview.get("sender_id") != str(event.get_sender_id())
            or preview.get("umo") != event.unified_msg_origin
        ):
            return "当前会话或操作者与预览不一致，已拒绝执行"
        return ""

    async def memory_stats_refresh_action(self, event: AstrMessageEvent):
        interaction = event.get_ui_interaction()
        if interaction is None or interaction.view.name != "memory_console":
            return
        if err := _ensure_initialized(self.memory_mgr):
            raise RuntimeError(err)
        data = interaction.data if isinstance(interaction.data, dict) else {}
        all_users = data.get("all_users", False)
        if not isinstance(all_users, bool):
            raise ValueError("all_users 必须是布尔值")
        error = ""
        if all_users and not event.is_admin():
            all_users = False
            error = "该操作需要管理员权限"
        payload = await self._build_console_payload(
            event, all_users=all_users, error=error
        )
        yield event.view_result(data=payload)

    async def _run_view_job(
        self, event: AstrMessageEvent, operation: Coroutine[Any, Any, str]
    ) -> str | None:
        """等待视图耗时任务最多 15 秒；超时或外层取消后转后台，完成后向原会话发送一次结果。"""
        umo = event.unified_msg_origin
        background = False

        async def run_and_report() -> str:
            try:
                report = await operation
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "[简单长期记忆] 视图后台任务异常: error_type=%s",
                    type(exc).__name__,
                )
                report = "任务执行失败，请查看日志"
            if background:
                try:
                    sent = await self.context.send_message(
                        umo, MessageChain(chain=[Comp.Plain(report)])
                    )
                    if not sent:
                        logger.warning(
                            "[简单长期记忆] 视图后台结果未匹配到可用平台，未能发送"
                        )
                except Exception as exc:
                    logger.warning(
                        "[简单长期记忆] 视图后台结果发送失败: error_type=%s",
                        type(exc).__name__,
                    )
            return report

        task = asyncio.create_task(run_and_report())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        try:
            done, _ = await asyncio.wait({task}, timeout=15)
        except asyncio.CancelledError:
            background = True
            raise
        if not done:
            background = True
            return None
        return task.result()

    async def memory_run_stage_action(self, event: AstrMessageEvent):
        interaction = event.get_ui_interaction()
        if interaction is None or interaction.view.name != "memory_console":
            return
        if not event.is_admin():
            raise PermissionError("该操作需要管理员权限")
        if err := _ensure_initialized(self.memory_mgr):
            raise RuntimeError(err)
        data = interaction.data if isinstance(interaction.data, dict) else {}
        stage = data.get("stage")
        if not isinstance(stage, str) or stage.strip().lower() not in VALID_RUN_STAGES:
            raise ValueError(
                "无效阶段，合法值: purge, extract, organizer, analyst, reviewer, cycle"
            )
        normalized = stage.strip().lower()
        report = await self._run_view_job(
            event, self._run_maintenance_stage(event, normalized)
        )
        view_all_users = bool(interaction.view.data.get("all_users"))
        if report is None:
            payload = dict(interaction.view.data)
            payload["notice"] = "任务仍在后台执行，完成后会在本会话发送结果"
            payload["error"] = ""
            yield event.view_result(data=payload)
            return
        succeeded = report.startswith("[后台整理执行:")
        yield event.view_result(
            data=await self._build_console_payload(
                event,
                all_users=view_all_users,
                stage=normalized,
                notice=report if succeeded else "",
                error="" if succeeded else report,
            )
        )

    async def memory_danger_op_action(self, event: AstrMessageEvent):
        interaction = event.get_ui_interaction()
        if interaction is None or interaction.view.name != "memory_console":
            return
        data = interaction.data if isinstance(interaction.data, dict) else {}
        op = data.get("op")
        is_confirm = data.get("confirm") is True
        is_cancel = data.get("cancel") is True
        if not event.is_admin():
            raise PermissionError("该操作需要管理员权限")
        if err := _ensure_initialized(self.memory_mgr):
            raise RuntimeError(err)
        view_all_users = bool(interaction.view.data.get("all_users"))
        if not isinstance(op, str) or op not in {"clear", "rebuild"}:
            raise ValueError("无效操作类型")
        if is_confirm and is_cancel:
            raise ValueError("确认与取消参数不能同时提交")
        if is_confirm and set(data) - {"op", "confirm"}:
            raise ValueError("确认请求不允许携带目标参数，请重新预览")
        if is_cancel:
            if set(data) - {"op", "cancel"}:
                raise ValueError("取消请求参数无效")
            yield event.view_result(
                data=await self._build_console_payload(
                    event,
                    all_users=view_all_users,
                    notice="操作已取消，未执行",
                )
            )
            return

        if not is_confirm:
            if set(data) - {"op", "all_users", "user_id"}:
                raise ValueError("预览请求参数无效")
            all_users = data.get("all_users", False)
            target_user_id = data.get("user_id", "")
            if not isinstance(all_users, bool) or not isinstance(target_user_id, str):
                raise ValueError("预览参数类型无效")
            target_user_id = target_user_id.strip()
            if all_users and target_user_id:
                raise ValueError("all_users 与 user_id 不可同时使用")
            if op == "rebuild" and (all_users or target_user_id):
                raise ValueError("rebuild 仅支持当前知识库原地重建")
            try:
                preview = (
                    await self._build_clear_preview(
                        event,
                        all_users=all_users,
                        target_user_id=target_user_id,
                    )
                    if op == "clear"
                    else await self._build_rebuild_preview(event)
                )
            except ValueError as exc:
                payload = await self._build_console_payload(
                    event, all_users=view_all_users, error=str(exc)
                )
            else:
                payload = await self._build_console_payload(
                    event, all_users=view_all_users, preview=preview
                )
            yield event.view_result(data=payload)
            return

        preview = interaction.view.data.get("preview")
        if error := self._validate_console_preview(event, op, preview):
            yield event.view_result(
                data=await self._build_console_payload(
                    event, all_users=view_all_users, error=error
                )
            )
            return
        if not isinstance(preview, dict):
            return

        async def execute_confirmed() -> str:
            if not isinstance(preview, dict):
                return "预览数据无效，请重新预览确认"
            async with self._danger_op_lock:
                if not event.is_admin():
                    return "该操作需要管理员权限"
                if self.memory_mgr.is_rebuilding:
                    return "重建/迁移正在进行中，请稍后重试"
                if error := self._validate_console_preview(event, op, preview):
                    return error
                kb_name = self.memory_mgr.current_kb_name
                kb_id = await self.memory_mgr.get_kb_id_by_name(kb_name)
                if kb_name != preview["kb_name"] or kb_id != preview["kb_id"]:
                    return "知识库状态已变化，请重新预览确认"
                if op == "clear":
                    preview_all = bool(preview.get("all_users", False))
                    target_user_id = str(preview.get("user_id") or "")
                    if preview_all and target_user_id:
                        return "预览范围无效，请重新预览"
                    current_count, _ = await self._preview_clear_memories(
                        event, all_users=preview_all, target_user_id=target_user_id
                    )
                    if current_count != preview["count"]:
                        return "确认期间目标数量已变化，请重新预览确认"
                    return await self._execute_clear_memories(
                        event, all_users=preview_all, target_user_id=target_user_id
                    )
                current_count = await self.memory_mgr.count_kb_memory_records_by_name(
                    kb_name
                )
                if current_count != preview["count"]:
                    return "确认期间目标数量已变化，请重新预览确认"
                return await self._run_rebuild(event, target_kb_name=None)

        notice = await self._run_view_job(event, execute_confirmed())
        if notice is None:
            payload = dict(interaction.view.data)
            payload["preview"] = None
            payload["notice"] = "任务仍在后台执行，完成后会在本会话发送结果"
            payload["error"] = ""
            yield event.view_result(data=payload)
            return
        if not notice.startswith(("[重建完成]", "已清空")):
            yield event.view_result(
                data=await self._build_console_payload(
                    event, all_users=view_all_users, error=notice
                )
            )
            return
        yield event.view_result(
            data=await self._build_console_payload(
                event, all_users=view_all_users, notice=notice
            )
        )

    @staticmethod
    def _parse_optional_review_id(data: Any) -> int | None:
        if not isinstance(data, dict) or data.get("id") is None:
            return None
        raw_id = data.get("id")
        if not isinstance(raw_id, int) or isinstance(raw_id, bool):
            raise ValueError("视图操作缺少有效的待审 id")
        return raw_id

    @staticmethod
    def _parse_required_review_id(data: Any) -> int:
        raw_id = data.get("id") if isinstance(data, dict) else None
        if not isinstance(raw_id, int) or isinstance(raw_id, bool):
            raise ValueError("视图操作缺少有效的待审 id")
        return raw_id

    async def _handle_review_action(
        self, event: AstrMessageEvent, action: str
    ) -> AsyncGenerator[Any, None]:
        """处理审核卡片与右侧工作台的通过/驳回回调，并按来源视图刷新快照。"""
        if not event.is_admin():
            raise PermissionError("仅管理员可操作待审队列")
        interaction = event.get_ui_interaction()
        if interaction is None:
            return
        target_id = self._parse_required_review_id(interaction.data)
        (
            feedback,
            pending,
            next_id,
            overflow_count,
            resolved,
        ) = await self._decide_review_item(action, target_id)
        error = feedback if feedback.startswith("⚠️") else ""
        notice = "" if error else feedback
        if interaction.view.name == REVIEW_DETAIL_VIEW_NAME:
            if notice and next_id is not None and next_id != target_id:
                notice = f"{notice}，已切换至下一条 #{next_id}"
            yield event.view_result(
                data=await self._build_review_workbench_payload(
                    pending,
                    next_id,
                    overflow_count=overflow_count,
                    notice=notice,
                    error=error,
                    resolved=resolved,
                )
            )
            return
        yield event.view_result(
            data=await self._build_review_card_payload(
                pending,
                overflow_count=overflow_count,
                notice=notice,
                error=error,
                resolved=resolved,
            )
        )

    async def review_inspect_action(self, event: AstrMessageEvent):
        if not event.is_admin():
            raise PermissionError("仅管理员可查看待审详情")
        interaction = event.get_ui_interaction()
        if interaction is None:
            return
        target_id = self._parse_optional_review_id(interaction.data)
        (
            pending,
            overflow_count,
            resolved,
            pruned_count,
        ) = await self._load_pending_review()
        prune_notice = self._format_pruned_notice(pruned_count)
        if not pending:
            notice = (
                f"当前无待审争议项（{prune_notice}）"
                if prune_notice
                else "当前无待审争议项"
            )
            yield event.view_result(
                data=await self._build_review_card_payload(
                    [],
                    overflow_count=overflow_count,
                    notice=notice,
                    resolved=resolved,
                )
            )
            return

        notices: list[str] = []
        if target_id is not None and not any(q.get("id") == target_id for q in pending):
            notices.append(
                f"未找到待审项 #{target_id}（可能已被处理或关联记忆已失效），已切换到当前待审项"
            )
            target_id = None
        if prune_notice:
            notices.append(prune_notice)
        notice = "；".join(notices)

        workbench_data = await self._build_review_workbench_payload(
            pending,
            target_id,
            overflow_count=overflow_count,
            notice=notice,
            resolved=resolved,
        )
        detail_text = format_review_detail_text(workbench_data["selected"])
        yield event.view_result(
            name=REVIEW_DETAIL_VIEW_NAME,
            data=workbench_data,
            text=detail_text,
            title="记忆审核详情",
        )
        yield event.view_result(
            data=await self._build_review_card_payload(
                pending,
                overflow_count=overflow_count,
                notice=notice,
                resolved=resolved,
            )
        )

    async def review_select_action(self, event: AstrMessageEvent):
        if not event.is_admin():
            raise PermissionError("仅管理员可查看待审详情")
        interaction = event.get_ui_interaction()
        if interaction is None:
            return
        target_id = self._parse_required_review_id(interaction.data)
        (
            pending,
            overflow_count,
            resolved,
            pruned_count,
        ) = await self._load_pending_review()
        notices: list[str] = []
        if pending and not any(q.get("id") == target_id for q in pending):
            notices.append(f"未找到待审项 #{target_id}（可能已被处理或关联记忆已失效）")
        prune_notice = self._format_pruned_notice(pruned_count)
        if prune_notice:
            notices.append(prune_notice)
        yield event.view_result(
            data=await self._build_review_workbench_payload(
                pending,
                target_id,
                overflow_count=overflow_count,
                notice="；".join(notices),
                resolved=resolved,
            )
        )

    async def review_refresh_action(self, event: AstrMessageEvent):
        if not event.is_admin():
            raise PermissionError("仅管理员可刷新待审队列")
        interaction = event.get_ui_interaction()
        if interaction is None:
            return
        (
            pending,
            overflow_count,
            resolved,
            pruned_count,
        ) = await self._load_pending_review()
        notice = self._format_pruned_notice(pruned_count)
        if interaction.view.name == REVIEW_DETAIL_VIEW_NAME:
            target_id = self._parse_optional_review_id(interaction.data)
            yield event.view_result(
                data=await self._build_review_workbench_payload(
                    pending,
                    target_id,
                    overflow_count=overflow_count,
                    notice=notice,
                    resolved=resolved,
                )
            )
            return
        yield event.view_result(
            data=await self._build_review_card_payload(
                pending,
                overflow_count=overflow_count,
                notice=notice,
                resolved=resolved,
            )
        )

    @staticmethod
    def _parse_required_review_uri(data: Any) -> str:
        raw_uri = data.get("uri") if isinstance(data, dict) else None
        if not isinstance(raw_uri, str) or not raw_uri.strip():
            raise ValueError("视图操作缺少有效的记忆 URI")
        return raw_uri.strip()

    async def _deprecate_review_memory(
        self, target_id: int, target_uri: str
    ) -> tuple[
        str, str, list[dict[str, Any]], int, int | None, dict[str, dict[str, Any]]
    ]:
        """在审核详情中废弃某条关联记忆；若该条目仍有其他活跃记忆则留屏继续处理，否则自动清理。"""
        async with self._review_lock:
            queue = await self.get_kv_data("maintenance_pending_review", None) or []
            overflow = (
                await self.get_kv_data("maintenance_pending_review_overflow", None)
                or []
            )
            if not isinstance(queue, list):
                queue = []
            if not isinstance(overflow, list):
                overflow = []
            pending_before = [
                q for q in queue if isinstance(q, dict) and q.get("status") == "pending"
            ]
            found = next((q for q in pending_before if q.get("id") == target_id), None)
            if found is None:
                (
                    kept_overflow,
                    resolved,
                    pruned_queue,
                    pruned_overflow,
                ) = await self._prune_stale_review_locked(queue, overflow)
                if pruned_queue:
                    await self.put_kv_data("maintenance_pending_review", queue)
                if pruned_overflow:
                    await self.put_kv_data(
                        "maintenance_pending_review_overflow", kept_overflow
                    )
                remaining = [
                    q
                    for q in queue
                    if isinstance(q, dict) and q.get("status") == "pending"
                ]
                fallback_id = remaining[0].get("id") if remaining else None
                return (
                    f"未找到待审项 #{target_id}（可能已被处理）",
                    "",
                    remaining,
                    len(kept_overflow),
                    fallback_id,
                    resolved,
                )
            if target_uri not in collect_op_uris(found.get("op")):
                raise ValueError("指定记忆不属于当前待审项")

            mgr = self.memory_mgr
            if not mgr or not mgr.is_kb_connected:
                return (
                    "",
                    "知识库未连接，无法废弃记忆",
                    pending_before,
                    len(overflow),
                    target_id,
                    {},
                )

            existing = await mgr.get_memories_by_uris(
                [target_uri], include_deprecated=True
            )
            record = existing.get(target_uri)
            if not record:
                (
                    kept_overflow,
                    resolved,
                    pruned_queue,
                    pruned_overflow,
                ) = await self._prune_stale_review_locked(queue, overflow)
                if pruned_queue:
                    await self.put_kv_data("maintenance_pending_review", queue)
                if pruned_overflow:
                    await self.put_kv_data(
                        "maintenance_pending_review_overflow", kept_overflow
                    )
                remaining = [
                    q
                    for q in queue
                    if isinstance(q, dict) and q.get("status") == "pending"
                ]
                next_id = _next_review_selection(pending_before, target_id, remaining)
                return (
                    f"记忆 {target_uri} 不存在或已被删除，已清理失效待审项",
                    "",
                    remaining,
                    len(kept_overflow),
                    next_id,
                    resolved,
                )
            if record.get("metadata", {}).get("deprecated", False):
                current_resolved = await self._fetch_review_memories([found])
                keep_current = current_resolved is not None and (
                    review_op_has_active_memory(found.get("op"), current_resolved)
                )
                (
                    kept_overflow,
                    resolved,
                    pruned_queue,
                    pruned_overflow,
                ) = await self._prune_stale_review_locked(
                    queue,
                    overflow,
                    keep_ids={target_id} if keep_current else None,
                )
                if pruned_queue:
                    await self.put_kv_data("maintenance_pending_review", queue)
                if pruned_overflow:
                    await self.put_kv_data(
                        "maintenance_pending_review_overflow", kept_overflow
                    )
                remaining = [
                    q
                    for q in queue
                    if isinstance(q, dict) and q.get("status") == "pending"
                ]
                selected_id = (
                    target_id
                    if keep_current and any(q.get("id") == target_id for q in remaining)
                    else _next_review_selection(pending_before, target_id, remaining)
                )
                return (
                    f"记忆 {target_uri} 已处于废弃状态",
                    "",
                    remaining,
                    len(kept_overflow),
                    selected_id,
                    resolved,
                )

            runner = self._scheduler.runner if self._scheduler else None
            try:
                if runner is not None:
                    ok = await runner.execute_approved(
                        {
                            "type": "archive",
                            "uri": target_uri,
                            "reason": "人工审核废弃",
                        }
                    )
                else:
                    ok = await mgr.deprecate_memory(target_uri, reason="人工审核废弃")
            except Exception as e:
                resolved = await self._resolve_review_memories(pending_before)
                return (
                    "",
                    f"废弃记忆 {target_uri} 异常: {e}",
                    pending_before,
                    len(overflow),
                    target_id,
                    resolved,
                )
            if not ok:
                resolved = await self._resolve_review_memories(pending_before)
                return (
                    "",
                    f"废弃记忆 {target_uri} 失败，请重试",
                    pending_before,
                    len(overflow),
                    target_id,
                    resolved,
                )

            post_resolved = await self._fetch_review_memories([found])
            keep_current = post_resolved is not None and review_op_has_active_memory(
                found.get("op"), post_resolved
            )
            (
                kept_overflow,
                resolved,
                pruned_queue,
                pruned_overflow,
            ) = await self._prune_stale_review_locked(
                queue,
                overflow,
                keep_ids={target_id} if keep_current else None,
            )
            if pruned_queue:
                await self.put_kv_data("maintenance_pending_review", queue)
            if pruned_overflow:
                await self.put_kv_data(
                    "maintenance_pending_review_overflow", kept_overflow
                )
            remaining = [
                q for q in queue if isinstance(q, dict) and q.get("status") == "pending"
            ]
            if keep_current:
                total_pruned = pruned_queue + pruned_overflow
                notice = f"已废弃记忆 {target_uri}"
                if total_pruned:
                    notice = f"{notice}，已自动清理 {total_pruned} 条关联失效待审项"
                return (
                    notice,
                    "",
                    remaining,
                    len(kept_overflow),
                    target_id,
                    resolved,
                )

            next_id = _next_review_selection(pending_before, target_id, remaining)
            notice = f"已废弃记忆 {target_uri}，当前待审项已自动清理"
            if next_id is not None:
                notice = f"{notice}，已切换至下一条 #{next_id}"
            return (
                notice,
                "",
                remaining,
                len(kept_overflow),
                next_id,
                resolved,
            )

    async def review_deprecate_memory_action(self, event: AstrMessageEvent):
        if not event.is_admin():
            raise PermissionError("仅管理员可废弃记忆")
        interaction = event.get_ui_interaction()
        if interaction is None:
            return
        target_id = self._parse_required_review_id(interaction.data)
        target_uri = self._parse_required_review_uri(interaction.data)
        (
            notice,
            error,
            pending,
            overflow_count,
            selected_id,
            resolved,
        ) = await self._deprecate_review_memory(target_id, target_uri)
        yield event.view_result(
            data=await self._build_review_workbench_payload(
                pending,
                selected_id,
                overflow_count=overflow_count,
                notice=notice,
                error=error,
                resolved=resolved,
            )
        )

    async def review_approve_action(self, event: AstrMessageEvent):
        async for result in self._handle_review_action(event, "approve"):
            yield result

    async def review_approve_all_action(self, event: AstrMessageEvent):
        if not event.is_admin():
            raise PermissionError("仅管理员可操作待审队列")
        interaction = event.get_ui_interaction()
        if interaction is None or interaction.view.name not in {
            REVIEW_VIEW_NAME,
            REVIEW_DETAIL_VIEW_NAME,
        }:
            return
        view_name = interaction.view.name
        raw_data = interaction.data if isinstance(interaction.data, dict) else {}
        if set(raw_data) != {"confirm"} or raw_data.get("confirm") is not True:
            raise ValueError("批量审批需要 confirm=true 确认")
        if self._scheduler is None:
            raise RuntimeError("后台调度器未运行，无法执行审批")
        expected_digest = interaction.view.data.get("snapshot")
        if not isinstance(expected_digest, str):
            raise ValueError("审核快照无效，请刷新后重试")
        result_text = await self._run_view_job(
            event, self._execute_approve_all_snapshot(expected_digest)
        )
        if result_text is None:
            payload = dict(interaction.view.data)
            payload["snapshot"] = ""
            payload["notice"] = "任务仍在后台执行，完成后会在本会话发送结果"
            payload["error"] = ""
            yield event.view_result(data=payload)
            return
        is_error = result_text.startswith(("待审队列已变化", "审核快照缺失"))
        notice = "" if is_error else result_text
        error = result_text if is_error else ""

        (
            pending,
            overflow_count,
            resolved,
            pruned_count,
        ) = await self._load_pending_review()
        prune_notice = self._format_pruned_notice(pruned_count)
        if prune_notice:
            notice = f"{notice}；{prune_notice}" if notice else prune_notice
        if view_name == REVIEW_DETAIL_VIEW_NAME:
            raw_selected = interaction.view.data.get("selected_id")
            selected_id = (
                raw_selected
                if isinstance(raw_selected, int) and not isinstance(raw_selected, bool)
                else None
            )
            yield event.view_result(
                data=await self._build_review_workbench_payload(
                    pending,
                    selected_id,
                    overflow_count=overflow_count,
                    notice=notice,
                    error=error,
                    resolved=resolved,
                )
            )
            return
        yield event.view_result(
            data=await self._build_review_card_payload(
                pending,
                overflow_count=overflow_count,
                notice=notice,
                error=error,
                resolved=resolved,
            )
        )

    async def review_reject_action(self, event: AstrMessageEvent):
        async for result in self._handle_review_action(event, "reject"):
            yield result
