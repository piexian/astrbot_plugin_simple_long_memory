"""原文证据采集与 Agent 生命周期状态接入。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, cast

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, ResultContentType, filter
from astrbot.api.event.filter import EventMessageType
from astrbot.api.provider import LLMResponse

from ..core.archive import SOURCE_ID_EXTRA, MessageArchive
from ..core.protocol import UMOInfo


def _is_subagent_run(run_context: Any) -> bool:
    """判断当前 Agent 运行上下文是否属于原生子代理。"""
    return bool(getattr(getattr(run_context, "context", None), "is_subagent", False))


def _is_group_event(event: AstrMessageEvent) -> bool:
    """只按平台结构化群组字段或有效 UMO 识别群消息。"""
    group_id = getattr(event, "get_group_id", lambda: "")()
    return (
        bool(str(group_id or "").strip())
        or UMOInfo.parse(event.unified_msg_origin).is_group
    )


def _capture_enabled(plugin: Any) -> bool:
    config = getattr(plugin, "config", {})
    if not isinstance(config, dict):
        return False
    return bool(config.get("archive_enabled", True)) and bool(
        config.get("auto_memorize", True) or config.get("maintenance_enabled", False)
    )


def _archive(plugin: Any) -> MessageArchive | None:
    value = getattr(plugin, "_archive", None)
    return value if isinstance(value, MessageArchive) else None


class ArchiveCaptureMixin:
    """在安全检查后的真实消息事件中保存原文，并记录发送生命周期。"""

    @filter.event_message_type(EventMessageType.ALL)
    async def capture_archive_message(self, event: AstrMessageEvent) -> None:
        archive = _archive(self)
        if archive is None or not _capture_enabled(self):
            return
        if getattr(event, "event_kind", "message") == "agent_wakeup":
            return
        if getattr(event, "_is_maintenance_internal", False):
            return
        if event.is_button_interaction() or event.get_ui_interaction() is not None:
            return
        if _is_group_event(event) and not event.is_at_or_wake_command:
            config = getattr(self, "config", {})
            if not isinstance(config, dict) or not config.get(
                "archive_unprompted_groups", False
            ):
                return
        try:
            await archive.receive(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(
                "[简单长期记忆] 原文消息采集失败: error_type=%s",
                type(exc).__name__,
            )

    async def archive_on_agent_begin(
        self, event: AstrMessageEvent, run_context: Any
    ) -> None:
        archive = _archive(self)
        if archive is None or not _capture_enabled(self):
            return
        if _is_subagent_run(run_context):
            return
        if getattr(event, "event_kind", "message") == "agent_wakeup":
            return
        if getattr(event, "_is_maintenance_internal", False):
            return

        try:
            agent_events = getattr(self, "_archive_agent_events", None)
            if agent_events is not None:
                agent_events.add(event)
        except (AttributeError, TypeError):
            pass

        if event.get_extra(SOURCE_ID_EXTRA, None) is None:
            return
        get_cid = getattr(self, "_get_current_conversation_id", None)
        if not callable(get_cid):
            return
        try:
            cid = await cast(Callable[[str], Awaitable[Any]], get_cid)(
                event.unified_msg_origin
            )
            if not isinstance(cid, str) or not cid.strip():
                return
            await archive.bind(event, cid)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(
                "[简单长期记忆] 原文会话绑定失败: error_type=%s",
                type(exc).__name__,
            )

    async def archive_on_agent_done(
        self,
        event: AstrMessageEvent,
        run_context: Any,
        response: LLMResponse | None = None,
    ) -> None:
        if _is_subagent_run(run_context):
            return
        archive = _archive(self)
        if archive is None or not _capture_enabled(self):
            return

        reason = str(getattr(run_context, "run_end_reason", "completed") or "completed")
        reason = reason.rsplit(".", 1)[-1].lower()
        status = {
            "cancelled": "cancelled",
            "error": "error",
            "failed": "failed",
            "max_steps": "max_steps",
        }.get(
            reason, "error" if getattr(run_context, "run_error", None) else "generated"
        )
        assistant_text = ""
        if status == "generated" and response is not None:
            if getattr(response, "role", "assistant") == "assistant":
                assistant_text = str(getattr(response, "completion_text", "") or "")
        try:
            await archive.finish(event, status, assistant_text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(
                "[简单长期记忆] 原文 Agent 状态更新失败: error_type=%s",
                type(exc).__name__,
            )
        finally:
            try:
                agent_events = getattr(self, "_archive_agent_events", None)
                if agent_events is not None:
                    agent_events.discard(event)
            except (AttributeError, TypeError):
                pass

    async def on_llm_response(
        self, event: AstrMessageEvent, response: LLMResponse
    ) -> None:
        archive = _archive(self)
        if archive is None or not _capture_enabled(self):
            return
        try:
            agent_events = getattr(self, "_archive_agent_events", None)
            if agent_events is not None and event in agent_events:
                return
        except (AttributeError, TypeError):
            pass
        if (
            response.is_chunk
            or response.tools_call_name
            or response.role != "assistant"
        ):
            return
        try:
            await archive.finish(
                event,
                "generated",
                str(response.completion_text or ""),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(
                "[简单长期记忆] 原文生成状态更新失败: error_type=%s",
                type(exc).__name__,
            )

    @filter.after_message_sent()
    async def after_message_sent(self, event: AstrMessageEvent) -> None:
        archive = _archive(self)
        if archive is None or not _capture_enabled(self):
            return
        result = event.get_result()
        if (
            result is not None
            and result.result_content_type == ResultContentType.STREAMING_RESULT
        ):
            return
        assistant_text = result.get_plain_text() if result is not None else ""
        try:
            await archive.finish(event, "sent", assistant_text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(
                "[简单长期记忆] 原文发送状态更新失败: error_type=%s",
                type(exc).__name__,
            )
