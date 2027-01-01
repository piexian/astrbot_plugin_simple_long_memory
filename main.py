"""AstrBot 长期记忆插件入口。"""

from __future__ import annotations

import asyncio
import json
import re
import time
import weakref
from collections.abc import Awaitable, Callable, Iterator
from contextlib import aclosing
from datetime import datetime, timedelta, timezone
from typing import Any, cast

from astrbot.api import logger
from astrbot.api.agents import TextPart
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.api.star import Context, Star, StarTools
from astrbot.api.util import SessionWaiter

from .core.archive import CONVERSATION_ID_EXTRA, SOURCE_ID_EXTRA, MessageArchive
from .core.config import build_flat_config_view
from .core.extraction import parse_realtime_memories
from .core.extraction import strip_json_fence as _strip_json_fence_text
from .core.manager import MemoryManager
from .core.prompts import MEMORY_EXTRACTION_PROMPT, RECALL_QUERY_PROMPT
from .core.protocol import (
    MemoryScope,
    UMOInfo,
    _debug_content_summary,
    _debug_memory_summary,
    format_memory_for_injection,
    normalize_domain,
    validate_owner_ids,
)
from .core.recall import bound_query, query_max_chars, recall_timeout
from .core.storage import (
    LayerSummaryStore,
    MemorySourceStore,
    PluginStateStore,
    PluginStore,
)
from .handlers.archive_capture import ArchiveCaptureMixin
from .handlers.button_actions import ButtonActionMixin
from .handlers.chatui_actions import ChatUIActionMixin
from .handlers.chatui_views import ChatUIViewMixin
from .handlers.commands import (
    CommandMixin,
    _ChatUIBareMemoryCommandFilter,
    _ChatUIBareMemoryGroupFilter,
)
from .handlers.llm_tools import LLMToolMixin
from .maintenance.decision_provider import UpstreamRefused, is_upstream_refusal
from .maintenance.inbox import (
    INBOX_ASSISTANT_BRIEF_MAX_CHARS,
    INBOX_USER_TEXT_MAX_CHARS,
    InboxRecord,
)
from .maintenance.memory_gate import (
    GATE_DECISION_CONFIG_ERROR,
    GateCandidate,
    GateOutcome,
    LlmGenerateJudge,
    MemoryGate,
)
from .maintenance.realtime_inbox import RealtimeBatch, RealtimeWindows
from .maintenance.runner import _MaintenanceEvent
from .maintenance.scheduler import MaintenanceScheduler

FOREIGN_CONVERSATION_EXTRA = "slm_foreign_conversation"

DEFAULT_RECALL_QUERY_OPTIMIZATION_TIMEOUT = 10
REALTIME_PROMPT_MAX_CHARS = 20000

# 命令轮次排除：本插件命令组与核心管理命令（核心会剥离唤醒前缀，两种形式等价）
INBOX_COMMAND_TOKENS = frozenset({"memory", "reset"})
INBOX_MIN_USER_TEXT_CHARS = 2
"""低于该用户文本长度的轮次视为无有效用户输入，不入缓冲表。"""
INBOX_LOW_INFO_ASSISTANT_CHARS = 200
"""用户文本极短且助手输出超过该长度时视为单向回显，不入缓冲表。"""
INBOX_LOW_INFO_USER_CHARS = 8
"""判定单向回显时用户文本的极短阈值。"""
GATE_TOOL_TIMEOUT_SECONDS = 20
"""memory_store 工具与实时提取的闸门 Chat 判定超时。"""
DEFAULT_MAX_SNAPSHOT_CHARS = 8000

PLUGIN_STATE_MIGRATION_MARKER = "__slm_plugin_state_migration_v2__"
PLUGIN_STATE_MIGRATION_ERROR = "__slm_plugin_state_migration_error__"
PLUGIN_STATE_MIGRATION_KEYS = (
    "maintenance_extract_journal",
    "maintenance_pending_review",
    "maintenance_pending_review_overflow",
    "maintenance_pending_review_seq",
    "maintenance_refused_candidates",
    "rebuild_status",
    "rebuild_memory_records",
    "rebuild_pending_writes",
    "rebuild_context",
    "migration_source",
)


class _MissingStateValue:
    def __deepcopy__(self, memo: dict[int, Any]) -> _MissingStateValue:
        return self


_MISSING_STATE_VALUE = _MissingStateValue()


def _current_speaker_subject(
    event: AstrMessageEvent | _MaintenanceEvent, scope: str
) -> str:
    parsed = UMOInfo.parse(event.unified_msg_origin)
    if scope == MemoryScope.GROUP:
        return parsed.session_id
    if scope == MemoryScope.CONVERSATION:
        return event.unified_msg_origin
    return event.get_sender_id()


def _flatten_content(content: Any) -> str:
    """将内容转换为字符串，跳过临时块与非纯文本块。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part for item in content if (part := _flatten_content(item)))
    if isinstance(content, dict):
        if content.get("_no_save"):
            return ""
        part_type = content.get("type")
        if part_type and part_type != "text":
            return ""
        return str(content.get("text") or content.get("content") or "")
    if getattr(content, "_no_save", False):
        return ""
    part_type = getattr(content, "type", None)
    if part_type is not None:
        if part_type != "text":
            return ""
        return str(getattr(content, "text", "") or "")
    return str(content)


def _is_wakeup_event(event: Any) -> bool:
    """判断是否为程序唤醒事件（定时任务、后台任务、run_turn）。"""
    return getattr(event, "event_kind", "message") == "agent_wakeup"


def _has_real_wakeup_sender(event: Any) -> bool:
    """判断唤醒事件是否携带真实发送者，而非框架默认的 System/astrbot 占位身份。"""
    get_sender_id = getattr(event, "get_sender_id", None)
    sender_id = str((get_sender_id() if callable(get_sender_id) else "") or "").strip()
    if not sender_id:
        return False
    get_sender_name = getattr(event, "get_sender_name", None)
    sender_name = str(
        (get_sender_name() if callable(get_sender_name) else "") or ""
    ).strip()
    if sender_id == "astrbot" and sender_name in ("", "System"):
        return False
    get_self_id = getattr(event, "get_self_id", None)
    self_id = str((get_self_id() if callable(get_self_id) else "") or "").strip()
    # AstrBot 4.30 (#10965) 无 source_event 的唤醒事件会把 self_id 设为 astrbot、
    # sender 设为 MessageMember(user_id=session_id, nickname="System")，不能当作真实发送者。
    if self_id == "astrbot" and sender_name == "System":
        return False
    if self_id and sender_id == self_id:
        return False
    return True


def _is_subagent_run(run_context: Any) -> bool:
    """判断当前 Agent 运行上下文是否属于原生子代理。"""
    return bool(getattr(getattr(run_context, "context", None), "is_subagent", False))


def _read_astrbot_config(context: Any, umo: str | None = None) -> Any:
    """安全读取 AstrBot 全局或会话级配置，兼容仅暴露 astrbot_config 的测试桩。"""
    if context is None:
        return None
    get_config = getattr(context, "get_config", None)
    if callable(get_config):
        if umo:
            try:
                return get_config(umo=umo)
            except TypeError:
                pass
        return get_config()
    return getattr(context, "astrbot_config", None)


def _extract_visible_message_text(message: Any) -> str:
    """从 AstrBot Message 对象或字典中提取可持久化的纯文本内容。"""
    if isinstance(message, dict):
        if message.get("_no_save"):
            return ""
        content = message.get("content")
    else:
        if getattr(message, "_no_save", False):
            return ""
        content = getattr(message, "content", None)

    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""

    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            if part:
                parts.append(part)
            continue
        if isinstance(part, dict):
            if part.get("_no_save") or part.get("type") != "text":
                continue
            text = str(part.get("text") or "")
            if text:
                parts.append(text)
            continue
        if getattr(part, "_no_save", False) or getattr(part, "type", None) != "text":
            continue
        text = str(getattr(part, "text", "") or "")
        if text:
            parts.append(text)
    return "".join(parts).strip()


def _message_role(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("role") or "")
    return str(getattr(message, "role", "") or "")


def _normalize_contexts(contexts: Any) -> list[dict[str, Any]]:
    """标准化 contexts 为列表"""
    return list(contexts) if isinstance(contexts, list) else []


def _build_recall_query(
    prompt: str, contexts: list[dict[str, Any]], max_chars: int = 1200
) -> str:
    """优先保留当前提问，用剩余预算补最近的自然语言上下文。"""
    query = bound_query(prompt, max_chars)
    for ctx in reversed(contexts[-3:]):
        if not isinstance(ctx, dict) or ctx.get("role") not in {"user", "assistant"}:
            continue
        remaining = max_chars - len(query)
        if remaining <= 15:
            break
        content = _flatten_content(ctx.get("content", ""))
        if content:
            query += f"\n[{ctx['role']}]: {content[:400]}"[:remaining]
    return query.strip()


def _inject_memory_context(request: ProviderRequest, content: str) -> str:
    """以本轮临时用户内容块注入记忆上下文，避免落入持久化对话历史。"""
    parts = getattr(request, "extra_user_content_parts", None)
    if parts is None:
        parts = []
        request.extra_user_content_parts = parts
    parts.append(TextPart(text=content).mark_as_temp())
    return "extra_user_content_parts"


def _clamp_timeout(
    value: Any, default: int = DEFAULT_RECALL_QUERY_OPTIMIZATION_TIMEOUT
) -> int:
    try:
        timeout = int(value)
    except (TypeError, ValueError):
        timeout = default
    return max(1, min(20, timeout))


def _read_positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(0, parsed)


def _read_retention_days(value: Any, default: int = 30) -> int:
    """将负数保留期限恢复为默认值，零保留为显式关闭清理。"""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else default


_SUBAGENT_RESULTS_REMINDER_RE = re.compile(
    r"<system_reminder>\s*\[Subagent results\][\s\S]*?</system_reminder>",
    re.IGNORECASE,
)
_ASTRBOT_INTERRUPTION_REQUEST = "Stop output."
_ASTRBOT_INTERRUPTION_MESSAGE = "Output stopped."


def _is_turn_continuation(message: Any) -> bool:
    """判断消息是否带有 AstrBot Steering 续轮标记（兼容对象与字典）。"""
    if isinstance(message, dict):
        return bool(message.get("_turn_continuation", False))
    return bool(getattr(message, "_turn_continuation", False))


def _sanitize_turn_user_text(text: str) -> str:
    """去除框架通过 Steering 注入的系统提醒与中断控制消息，保留真实用户输入。"""
    cleaned = _SUBAGENT_RESULTS_REMINDER_RE.sub("", text).strip()
    if not cleaned or cleaned == _ASTRBOT_INTERRUPTION_REQUEST:
        return ""
    return cleaned


_MAX_UNWEAKREFABLE_EVENTS = 512


def _get_agent_tracking(
    plugin: Any,
) -> tuple[
    weakref.WeakSet[Any],
    list[Any],
    weakref.WeakKeyDictionary[Any, dict[str, Any]],
    list[tuple[Any, dict[str, Any]]],
    weakref.WeakKeyDictionary[Any, dict[str, str]],
    list[tuple[Any, dict[str, str]]],
]:
    managed_events = getattr(plugin, "_agent_managed_events", None)
    if managed_events is None:
        managed_events = weakref.WeakSet()
        setattr(plugin, "_agent_managed_events", managed_events)
    managed_fallback = getattr(plugin, "_agent_managed_events_fallback", None)
    if managed_fallback is None:
        managed_fallback = []
        setattr(plugin, "_agent_managed_events_fallback", managed_fallback)
    run_states = getattr(plugin, "_agent_run_states", None)
    if run_states is None:
        run_states = weakref.WeakKeyDictionary()
        setattr(plugin, "_agent_run_states", run_states)
    run_states_fallback = getattr(plugin, "_agent_run_states_fallback", None)
    if run_states_fallback is None:
        run_states_fallback = []
        setattr(plugin, "_agent_run_states_fallback", run_states_fallback)
    pending_snapshots = getattr(plugin, "_pending_event_snapshots", None)
    if pending_snapshots is None:
        pending_snapshots = weakref.WeakKeyDictionary()
        setattr(plugin, "_pending_event_snapshots", pending_snapshots)
    pending_fallback = getattr(plugin, "_pending_event_snapshots_fallback", None)
    if pending_fallback is None:
        pending_fallback = []
        setattr(plugin, "_pending_event_snapshots_fallback", pending_fallback)
    return (
        managed_events,
        managed_fallback,
        run_states,
        run_states_fallback,
        pending_snapshots,
        pending_fallback,
    )


def _mark_agent_managed_event(plugin: Any, event: Any) -> None:
    managed_events, managed_fallback, _, _, _, _ = _get_agent_tracking(plugin)
    try:
        managed_events.add(event)
    except TypeError:
        if not any(item is event for item in managed_fallback):
            managed_fallback.append(event)
            if len(managed_fallback) > _MAX_UNWEAKREFABLE_EVENTS:
                del managed_fallback[:-_MAX_UNWEAKREFABLE_EVENTS]


def _is_agent_managed_event(plugin: Any, event: Any) -> bool:
    managed_events, managed_fallback, _, _, _, _ = _get_agent_tracking(plugin)
    try:
        if event in managed_events:
            return True
    except TypeError:
        pass
    return any(item is event for item in managed_fallback)


def _set_agent_run_state(plugin: Any, event: Any, state: dict[str, Any]) -> None:
    _, _, run_states, run_states_fallback, _, _ = _get_agent_tracking(plugin)
    try:
        run_states[event] = state
    except TypeError:
        for idx, (existing, _) in enumerate(run_states_fallback):
            if existing is event:
                run_states_fallback[idx] = (event, state)
                return
        run_states_fallback.append((event, state))
        if len(run_states_fallback) > _MAX_UNWEAKREFABLE_EVENTS:
            del run_states_fallback[:-_MAX_UNWEAKREFABLE_EVENTS]


def _pop_agent_run_state(plugin: Any, event: Any) -> dict[str, Any] | None:
    _, _, run_states, run_states_fallback, _, _ = _get_agent_tracking(plugin)
    try:
        state = run_states.pop(event, None)
        if state is not None:
            return state
    except TypeError:
        pass
    for idx, (existing, state) in enumerate(run_states_fallback):
        if existing is event:
            run_states_fallback.pop(idx)
            return state
    return None


def _set_pending_event_snapshot(
    plugin: Any, event: Any, pending: dict[str, str]
) -> None:
    _, _, _, _, pending_snapshots, pending_fallback = _get_agent_tracking(plugin)
    try:
        pending_snapshots[event] = pending
    except TypeError:
        for idx, (existing, _) in enumerate(pending_fallback):
            if existing is event:
                pending_fallback[idx] = (event, pending)
                return
        pending_fallback.append((event, pending))
        if len(pending_fallback) > _MAX_UNWEAKREFABLE_EVENTS:
            del pending_fallback[:-_MAX_UNWEAKREFABLE_EVENTS]


def _pop_pending_event_snapshot(plugin: Any, event: Any) -> dict[str, str] | None:
    _, _, _, _, pending_snapshots, pending_fallback = _get_agent_tracking(plugin)
    try:
        pending = pending_snapshots.pop(event, None)
        if pending is not None:
            return pending
    except TypeError:
        pass
    for idx, (existing, pending) in enumerate(pending_fallback):
        if existing is event:
            pending_fallback.pop(idx)
            return pending
    return None


def _snapshot_time_suffix(value: Any) -> str:
    if value in (None, ""):
        return ""
    try:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(float(value)))
    except (OverflowError, OSError, TypeError, ValueError):
        return ""
    return f" [消息时间: {stamp}]"


def _snapshot_prefix(role: str, sender_id: str) -> str:
    if role == "assistant":
        return "[助手]: "
    return f"[用户:{sender_id}]: " if sender_id else "[用户]: "


def _collect_turn_messages(
    run_context: Any, run_state: dict[str, Any] | None
) -> list[tuple[str, str]]:
    """按时间顺序提取本轮新增的真实用户追问与可见助手回复。"""
    raw_messages = getattr(run_context, "messages", None)
    if not isinstance(raw_messages, list) or not raw_messages:
        return []

    new_messages: list[Any] | None = None
    if run_state:
        anchor = run_state.get("anchor")
        start_len = int(run_state.get("start_len", 0) or 0)
        if anchor is not None:
            for idx in range(len(raw_messages) - 1, -1, -1):
                if raw_messages[idx] is anchor:
                    new_messages = raw_messages[idx + 1 :]
                    break
        elif start_len <= len(raw_messages):
            new_messages = raw_messages[start_len:]

    if new_messages is None:
        # 轮内发生上下文压缩导致起始锚点变化时，从最后一个非 Steering 用户消息之后恢复本轮消息。
        last_turn_start = -1
        for idx in range(len(raw_messages) - 1, -1, -1):
            msg = raw_messages[idx]
            if _message_role(msg) == "user" and not _is_turn_continuation(msg):
                last_turn_start = idx
                break
        new_messages = (
            raw_messages[last_turn_start + 1 :] if last_turn_start >= 0 else []
        )

    end_reason = getattr(run_context, "run_end_reason", None)
    turn_messages: list[tuple[str, str]] = []
    for msg in new_messages:
        role = _message_role(msg)
        if role not in ("user", "assistant"):
            continue
        text = _extract_visible_message_text(msg)
        if not text:
            continue
        if role == "user":
            text = _sanitize_turn_user_text(text)
            if not text:
                continue
        elif end_reason == "cancelled" and text == _ASTRBOT_INTERRUPTION_MESSAGE:
            continue
        turn_messages.append((role, text))
    return turn_messages


def _is_inbox_command_turn(message_str: str) -> bool:
    """命令轮次不入缓冲表；核心会剥离唤醒前缀，两种形式等价处理。"""
    text = str(message_str or "").strip()
    if not text:
        return False
    if text.startswith("/"):
        return True
    first_token = text.split(None, 1)[0].strip("/")
    return first_token in INBOX_COMMAND_TOKENS


def _is_inbox_command_event(event: Any) -> bool:
    """保留普通唤醒词，只排除斜杠和核心已匹配的命令。"""
    is_slash_command = getattr(event, "is_slash_command", None)
    if callable(is_slash_command):
        try:
            if is_slash_command():
                return True
        except Exception:
            pass
    prefix = event.get_extra("_consumed_wake_prefix") or ""
    return prefix.startswith("/") or bool(event.get_extra("handlers_parsed_params"))


def _build_inbox_user_text(
    initial: str, turn_messages: list[tuple[str, str]], group: bool
) -> str:
    """群内追加输入不继承首条消息的作者标签。"""
    parts = [initial.strip()] if initial.strip() else []
    for role, text in turn_messages:
        if role == "user":
            parts.append(f"[用户]: {text}" if group else text)
    return "\n".join(parts)


# AstrBot 按入口模块名绑定处理器和工具。
class MemoryPlugin(
    ArchiveCaptureMixin,
    CommandMixin,
    LLMToolMixin,
    ButtonActionMixin,
    ChatUIActionMixin,
    ChatUIViewMixin,
    Star,
):
    """长期记忆插件"""

    TTL_EXPIRE_INTERVAL = 3600  # TTL 过期扫描间隔（秒）
    CONTACT_WRITE_INTERVAL = 60
    CONTACT_WRITE_CACHE_MAX = 10000
    MAX_SNAPSHOT_CHARS = DEFAULT_MAX_SNAPSHOT_CHARS
    EXTRACTION_ASSISTANT_MAX_CHARS = 300  # 实时提取对话中助手回复的截断长度

    def __init__(self, context: Context, config=None):
        super().__init__(context, config)
        raw_config = config or {}
        # self.config 为嵌套配置展平后的单一视图，卡片/命令/后台与 MemoryManager 读取同一来源
        self.config = build_flat_config_view(raw_config)
        self._flat_config = self.config
        # 命令与审核卡片的待审裁决互斥锁，覆盖读队列→执行→写回
        self._review_lock = asyncio.Lock()
        self._danger_op_lock = asyncio.Lock()
        self.memory_mgr: MemoryManager | None = None
        self._contact_write_times: dict[tuple[str, ...], float] = {}
        self._last_ttl_expire = 0.0
        self._background_tasks: set[asyncio.Task] = set()
        self._confirmation_waiters: set[SessionWaiter] = set()
        # 原始 AstrBotConfig，用于保存建库/迁移知识库时的知识库选择
        self._config_store = raw_config
        # 建库流程串行锁，避免双适配器重复投递时建出两个知识库
        self._kb_create_lock = asyncio.Lock()
        self._agent_managed_events: weakref.WeakSet[Any] = weakref.WeakSet()
        self._agent_managed_events_fallback: list[Any] = []
        self._agent_run_states: weakref.WeakKeyDictionary[Any, dict[str, Any]] = (
            weakref.WeakKeyDictionary()
        )
        self._agent_run_states_fallback: list[tuple[Any, dict[str, Any]]] = []
        self._pending_event_snapshots: weakref.WeakKeyDictionary[
            Any, dict[str, str]
        ] = weakref.WeakKeyDictionary()
        self._pending_event_snapshots_fallback: list[tuple[Any, dict[str, str]]] = []
        self._scheduler: MaintenanceScheduler | None = None
        self._archive_store: PluginStore | None = None
        self._source_store: MemorySourceStore | None = None
        self._state_store: PluginStateStore | None = None
        self._archive: MessageArchive | None = None
        self._archive_agent_events: weakref.WeakSet[Any] = weakref.WeakSet()
        self._archive_agent_event_counts: dict[int, int] = {}
        self._startup_recovery_lock = asyncio.Lock()
        self._startup_recovered = False
        self._memory_gate: MemoryGate | None = None

    async def get_kv_data(self, key: str, default: Any) -> Any:
        state_store = self._state_store
        if state_store is None:
            return await super().get_kv_data(key, default)
        return await state_store.get(key, default)

    async def put_kv_data(
        self,
        key: str,
        value: int | float | str | bytes | bool | dict | list | None,
    ) -> None:
        state_store = self._state_store
        if state_store is None:
            await super().put_kv_data(key, value)
            return
        await state_store.put(key, value)

    async def delete_kv_data(self, key: str) -> None:
        state_store = self._state_store
        if state_store is None:
            await super().delete_kv_data(key)
            return
        await state_store.delete(key)

    async def _migrate_legacy_kv(self, state_store: PluginStateStore) -> None:
        for key in PLUGIN_STATE_MIGRATION_KEYS:
            current = await state_store.get(key, _MISSING_STATE_VALUE)
            if current is not _MISSING_STATE_VALUE:
                continue
            legacy = await super().get_kv_data(key, _MISSING_STATE_VALUE)
            if legacy is not _MISSING_STATE_VALUE:
                await state_store.put(key, legacy)

    async def _initialize_state_store(self, store: PluginStore) -> None:
        state_store = PluginStateStore(store)
        try:
            marker = await state_store.get(
                PLUGIN_STATE_MIGRATION_MARKER, _MISSING_STATE_VALUE
            )
            if marker is _MISSING_STATE_VALUE:
                await self._migrate_legacy_kv(state_store)
                await state_store.delete(PLUGIN_STATE_MIGRATION_ERROR)
                await state_store.put(
                    PLUGIN_STATE_MIGRATION_MARKER,
                    {"status": "completed", "version": 2},
                )
            elif not (
                isinstance(marker, dict)
                and marker.get("status") == "completed"
                and marker.get("version") == 2
            ):
                raise ValueError("Invalid plugin state migration marker")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._state_store = None
            try:
                await state_store.put(
                    PLUGIN_STATE_MIGRATION_ERROR,
                    {"error_type": type(exc).__name__},
                )
            except asyncio.CancelledError:
                raise
            except Exception as record_error:
                logger.error(
                    "[简单长期记忆] 业务 KV 迁移失败，记录 error_type 也失败: "
                    "error_type=%s, record_error_type=%s",
                    type(exc).__name__,
                    type(record_error).__name__,
                )
            else:
                logger.error(
                    "[简单长期记忆] 业务 KV 迁移失败，保留旧 KV 路由: error_type=%s",
                    type(exc).__name__,
                )
            return
        self._state_store = state_store

    async def initialize(self):
        """插件初始化：先初始化独立存储和业务状态，再校验并连接 KB。"""
        await self._initialize_archive()
        try:
            self.memory_mgr = MemoryManager(
                kb_mgr=self.context.kb_manager,
                config=self.config,
                kv_put=self.put_kv_data,
                kv_get=self.get_kv_data,
                kv_delete=self.delete_kv_data,
            )
            self.memory_mgr.set_source_store(self._source_store)
            self.memory_mgr.initialize()
        except Exception as e:
            logger.error(f"[简单长期记忆] 配置校验失败: {e}")
            self.memory_mgr = None
            return

        # 尝试立即连接 KB（热重载时 KB 已就绪）
        try:
            await self.memory_mgr.connect_kb()
        except Exception:
            # 首次启动时 KB 尚未就绪，由 on_astrbot_loaded 钩子处理
            logger.info("[简单长期记忆] 配置校验通过，等待知识库就绪")
            return
        logger.info("[简单长期记忆] 插件初始化成功")
        await self._recover_connected_kb()

    @filter.on_astrbot_loaded()
    async def on_loaded(self):
        if not self.memory_mgr or self.memory_mgr.is_kb_connected:
            # KB 已连接（热重载场景），但仍需检查中断恢复
            if self.memory_mgr:
                await self._recover_connected_kb(start_scheduler=False)
            return
        connected = False
        try:
            await self.memory_mgr.connect_kb()
            connected = True
            logger.info("[简单长期记忆] 插件初始化成功")
        except Exception as e:
            logger.error(f"[简单长期记忆] 连接知识库失败，将先尝试恢复重建缓存: {e}")

        if not connected:
            # 主快照可按缓存中的目标 KB ID 恢复，不强依赖当前配置的源 KB 仍可连接
            await self._recover_interrupted_rebuild()
            self.memory_mgr = None
            return

        await self._recover_connected_kb()

    async def _recover_connected_kb(self, *, start_scheduler: bool = True) -> None:
        """KB 连接后仅执行一次中断恢复、关联清理和实时残留批次续跑。"""
        async with self._startup_recovery_lock:
            if self._startup_recovered or not self.memory_mgr:
                return
            await self._recover_interrupted_rebuild()
            await self.memory_mgr.cleanup_orphan_links()
            self._startup_recovered = True
            await self._schedule_realtime_resume()
            if start_scheduler:
                await self._start_scheduler()

    async def _recover_interrupted_rebuild(self) -> None:
        """启动时检测并恢复上次中断的重建

        恢复优先级：
        1. 主数据快照 (rebuild_memory_records) — 从中断点继续重建
        2. 缓冲写入 (rebuild_pending_writes) — flush 未处理的写入
        无论主数据快照是否恢复成功，都继续处理缓冲写入。
        """
        if not self.memory_mgr:
            return

        # 优先恢复主数据快照（更严重的崩溃场景）
        try:
            rebuild_status = await self.get_kv_data("rebuild_status", None)
            memory_records = await self.get_kv_data("rebuild_memory_records", None)
            rebuild_context = await self.get_kv_data("rebuild_context", None)

            if (
                rebuild_status == "in_progress"
                and not memory_records
                and not self.memory_mgr.is_rebuilding
            ):
                await self.put_kv_data("rebuild_status", "interrupted")
                rebuild_status = "interrupted"

            if (
                rebuild_status in {"in_progress", "interrupted"}
                and memory_records
                and isinstance(memory_records, list)
            ):
                logger.warning(
                    f"[简单长期记忆] 检测到未完成的重建，"
                    f"状态: {rebuild_status}, "
                    f"主数据快照 {len(memory_records)} 条，正在恢复..."
                )
                # 从 KV 快照继续重建（不重新拉取源 KB，因为可能已被清空）
                recovery_result = await self.memory_mgr._resume_rebuild_from_snapshot(
                    memory_records,
                    rebuild_context if isinstance(rebuild_context, dict) else None,
                )
                recovered = recovery_result["success"]
                remaining_records = recovery_result["remaining_records"]

                if recovered:
                    logger.info(f"[简单长期记忆] 主数据快照恢复完成: {recovered} 条")

                if remaining_records:
                    logger.warning(
                        f"[简单长期记忆] 仍有 {len(remaining_records)} 条快照"
                        "未恢复，已保留到 KV，等待下次继续恢复"
                    )
                    await self.put_kv_data("rebuild_memory_records", remaining_records)
                    await self.put_kv_data("rebuild_status", "interrupted")
                else:
                    await self.delete_kv_data("rebuild_memory_records")
                    await self.put_kv_data("rebuild_status", "completed")
        except Exception as e:
            logger.warning(f"[简单长期记忆] 恢复主数据快照失败: {e}")
            try:
                await self.put_kv_data("rebuild_status", "interrupted")
            except Exception:
                pass

        # 无论主数据快照是否恢复成功，都继续恢复缓冲写入
        try:
            pending = await self.get_kv_data("rebuild_pending_writes", None)
            if not pending or not isinstance(pending, list):
                return
            self.memory_mgr.load_pending_writes(pending)
            flushed = await self.memory_mgr._flush_pending_writes()
            if flushed:
                logger.info(
                    f"[简单长期记忆] 已恢复上次中断的缓冲写入: "
                    f"{len(pending)} 条中写入 {flushed} 条"
                )
        except Exception as e:
            logger.warning(f"[简单长期记忆] 恢复缓冲写入失败: {e}")

    async def _cleanup_deleted_sources(
        self, source_ids: list[int], memory_uris: list[str]
    ) -> dict[str, int]:
        """清理来源删除后仍可能保留原文的 Inbox 和 KB 记录。"""
        memory_mgr = self.memory_mgr
        if memory_mgr is None:
            if memory_uris:
                raise RuntimeError("memory manager is unavailable for source cleanup")
            return {"memory_records": 0, "inbox_rows": 0}
        return await memory_mgr.delete_source_evidence(source_ids, memory_uris)

    async def _initialize_archive(self) -> None:
        """初始化独立原文存储和业务状态；失败时保留现有 KB 初始化路径。"""
        if self._archive is not None:
            return
        try:
            store = PluginStore(
                StarTools.get_data_dir("astrbot_plugin_simple_long_memory")
                / "memory.db"
            )
            await store.initialize()
            self._archive_store = store
            self._source_store = MemorySourceStore(store)
            if self.memory_mgr is not None:
                self.memory_mgr.set_source_store(self._source_store)
            await self._initialize_state_store(store)
            self._archive = MessageArchive(store, self._cleanup_deleted_sources)
            retention_days = _read_retention_days(
                self.config.get("archive_retention_days", 30), 30
            )
            if retention_days > 0:
                cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
                try:
                    await self._archive.purge_before(cutoff)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.error(
                        "[简单长期记忆] 原文清理失败: error_type=%s",
                        type(exc).__name__,
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(
                "[简单长期记忆] 原文存储初始化失败: error_type=%s",
                type(exc).__name__,
            )
            self._archive = None

    async def terminate(self):
        """插件销毁：先停止后台任务，再关闭业务状态和原文存储。"""
        for waiter in tuple(self._confirmation_waiters):
            waiter.session_controller.stop()
        self._confirmation_waiters.clear()
        if self._scheduler:
            await self._scheduler.stop()
            self._scheduler = None
        self._agent_managed_events.clear()
        self._agent_managed_events_fallback.clear()
        self._agent_run_states.clear()
        self._agent_run_states_fallback.clear()
        self._pending_event_snapshots.clear()
        self._pending_event_snapshots_fallback.clear()
        tasks = tuple(self._background_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._background_tasks.clear()
        self._contact_write_times.clear()
        self._archive_agent_events.clear()
        self._archive_agent_event_counts.clear()
        self._state_store = None
        if self.memory_mgr is not None:
            self.memory_mgr.set_source_store(None)
        self._source_store = None
        archive_store = self._archive_store
        self._archive_store = None
        self._archive = None
        if archive_store is not None:
            try:
                await archive_store.close()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error(
                    "[简单长期记忆] 原文存储关闭失败: error_type=%s",
                    type(exc).__name__,
                )
        logger.info("[简单长期记忆] 插件已卸载")

    async def _start_scheduler(self) -> None:
        """KB 连接后启动后台整理调度器。"""
        if not self.memory_mgr or not self.memory_mgr.is_kb_connected:
            return
        if self._scheduler:
            return  # 已启动
        self._scheduler = MaintenanceScheduler(
            context=self.context,
            memory_mgr=self.memory_mgr,
            config=self.config,
            kv_put=self.put_kv_data,
            kv_get=self.get_kv_data,
            review_lock=self._review_lock,
            summary_store=(
                LayerSummaryStore(self._archive_store)
                if self._archive_store is not None
                else None
            ),
        )
        await self._scheduler.start()

    def _get_display_timezone(self, umo: str | None = None) -> str | None:
        """读取 AstrBot 全局或会话时区，用于注入内容的时间展示。"""
        try:
            cfg = _read_astrbot_config(self.context, umo)
            if isinstance(cfg, dict):
                return cfg.get("timezone") or None
        except Exception:
            pass
        return None

    def _get_viewer_user_id(self, event: AstrMessageEvent) -> str | None:
        """获取当前会话用户 ID，用于标注共享记忆归属。"""
        if not self.memory_mgr:
            return None
        try:
            return self.memory_mgr._current_owner_user_id(event)
        except Exception:
            return None

    def _get_cmd_prefix(self, umo: str | None = None) -> str:
        """从 AstrBot 配置读取命令前缀，默认 /"""
        try:
            cfg = _read_astrbot_config(self.context, umo)
            prefixes = cfg.get("wake_prefix", []) if isinstance(cfg, dict) else []
            if prefixes and isinstance(prefixes, list):
                return prefixes[0]
        except Exception:
            pass
        return "/"

    async def _get_llm_provider_id(
        self, event: AstrMessageEvent | _MaintenanceEvent
    ) -> str | None:
        """获取 LLM Provider ID，优先使用配置的提取模型，否则使用会话主 LLM。"""
        provider_id = self.config.get("extraction_provider_id", "")

        if provider_id:
            return provider_id

        # 使用会话主 LLM
        try:
            return await self.context.get_current_chat_provider_id(
                event.unified_msg_origin
            )
        except Exception:
            return None

    def _realtime_interval(self) -> int:
        if not self.config.get("auto_memorize", True):
            return 0
        return _read_positive_int(self.config.get("extraction_interval", 20), 20)

    async def _turn_source(
        self, event: AstrMessageEvent, request: ProviderRequest | None = None
    ) -> dict:
        """在请求开始时绑定对话，避免收口时已经切换到其他 cid。"""
        umo = event.unified_msg_origin
        conversation = request.conversation if request else None
        foreign_conversation = False
        if conversation is None:
            cid = await self._get_current_conversation_id(umo)
        else:
            foreign_conversation = conversation.user_id != umo
            cid = conversation.cid if not foreign_conversation else None
            if not isinstance(cid, str) or not cid.strip():
                cid = None
        prompt = (request.prompt if request else event.message_str) or ""
        return {
            "prompt": prompt[: self.MAX_SNAPSHOT_CHARS],
            "sender_id": event.get_sender_id() or "",
            "cid": cid,
            "umo": umo,
            "foreign_conversation": foreign_conversation,
        }

    def _turn_snapshot(
        self,
        event: AstrMessageEvent,
        prompt: str,
        sender_id: str,
        turn_messages: list[tuple[str, str]],
    ) -> dict:
        """保留有序的可见消息；群聊追加输入没有独立的可信发送者。"""
        private = UMOInfo.parse(event.unified_msg_origin).session_type == "private"
        messages = []
        remaining: dict[str, int] = dict.fromkeys(
            ("user", "assistant"), self.MAX_SNAPSHOT_CHARS
        )
        rendered_left = sum(remaining.values())
        suffix = _snapshot_time_suffix(event.created_at)
        for index, (role, value) in enumerate([("user", prompt), *turn_messages]):
            speaker = sender_id if role == "user" and (index == 0 or private) else ""
            framing = len(_snapshot_prefix(role, speaker)) + len(suffix) + 1
            limit = min(remaining[role], rendered_left - framing)
            if role == "assistant":
                limit = min(limit, self.EXTRACTION_ASSISTANT_MAX_CHARS)
            if not value or limit <= 0:
                continue
            text = value[:limit]
            message = {"role": role, "text": text}
            if role == "user":
                message["sender_id"] = speaker
            messages.append(message)
            remaining[role] -= len(text)
            rendered_left -= len(text) + framing
        return {
            "messages": messages,
            "sender_id": sender_id,
            "timestamp": event.created_at,
        }

    async def _maybe_expire_stale_memories(self) -> None:
        """按扫描间隔触发记忆 TTL 过期。"""
        now = time.time()
        if now - self._last_ttl_expire < self.TTL_EXPIRE_INTERVAL:
            return
        self._last_ttl_expire = now
        mgr = self.memory_mgr
        if not mgr or not mgr.is_kb_connected:
            return
        ttl_days = _read_positive_int(self.config.get("memory_ttl_days", 30), 30)
        if ttl_days <= 0:
            return
        try:
            expired = await mgr.expire_stale_memories(ttl_days)
            if expired:
                logger.info(f"[简单长期记忆] TTL 过期标记 {expired} 条记忆")
        except Exception as e:
            logger.debug(f"[简单长期记忆] TTL 过期任务失败: {e}")

    def _strip_json_fence(self, text: str) -> str:
        """移除 markdown JSON 围栏"""
        return _strip_json_fence_text(text)

    def _build_conversation_from_snapshots(
        self, snapshots: list[dict[str, Any]]
    ) -> str:
        """从快照列表构建带消息时间的对话文本。"""
        assistant_limit = self.EXTRACTION_ASSISTANT_MAX_CHARS
        lines = []
        for snapshot in snapshots:
            messages = snapshot.get("messages") or [
                {
                    "role": "user",
                    "text": snapshot.get("prompt"),
                    "sender_id": snapshot.get("sender_id", ""),
                },
                {"role": "assistant", "text": snapshot.get("response")},
            ]
            for item in messages:
                role, text = item["role"], item.get("text")
                if role not in ("user", "assistant") or not text:
                    continue
                if role == "assistant" and len(text) > assistant_limit:
                    text = text[:assistant_limit] + "…"
                prefix = _snapshot_prefix(role, item.get("sender_id", ""))
                suffix = _snapshot_time_suffix(
                    item.get("timestamp", snapshot.get("timestamp"))
                )
                lines.append(f"{prefix}{text}{suffix}")
        return "\n".join(lines)

    @staticmethod
    def _snapshot_user_text_length(snapshots: list[dict[str, Any]]) -> int:
        """统计快照中的有效用户文本长度（不含角色标签与助手输出）。"""
        total = 0
        for snapshot in snapshots:
            ordered_messages = snapshot.get("messages")
            if isinstance(ordered_messages, list) and ordered_messages:
                for item in ordered_messages:
                    if item.get("role") == "user":
                        total += len(item.get("text", "") or "")
                continue
            total += len(snapshot.get("prompt", "") or "")
        return total

    async def _optimize_recall_query(
        self, event: AstrMessageEvent, raw_query: str
    ) -> str:
        """调用 LLM 从对话上下文中提炼检索关键词"""
        provider_id = await self._get_llm_provider_id(event)
        if not provider_id:
            return raw_query

        prompt = RECALL_QUERY_PROMPT.substitute(context=raw_query[:1000])
        try:
            timeout = _clamp_timeout(
                self.config.get(
                    "optimize_recall_query_timeout",
                    DEFAULT_RECALL_QUERY_OPTIMIZATION_TIMEOUT,
                )
            )
            llm_response = await asyncio.wait_for(
                self.context.llm_generate(
                    chat_provider_id=provider_id,
                    prompt=prompt,
                    request_max_retries=1,
                ),
                timeout=timeout,
            )
            result = getattr(llm_response, "completion_text", "") or ""
            result = self._strip_json_fence(result).strip()
            keywords = json.loads(result)
            if isinstance(keywords, list) and keywords:
                optimized = " ".join(str(k) for k in keywords[:5])
                logger.debug(
                    "[简单长期记忆] 检索优化: %s", _debug_content_summary(optimized)
                )
                return optimized
        except asyncio.TimeoutError:
            logger.debug("[简单长期记忆] 检索优化超时，使用原始查询")
        except Exception as e:
            logger.debug(
                "[简单长期记忆] 检索优化失败，使用原始查询: %s", type(e).__name__
            )

        return raw_query

    async def _maybe_observe_contact(self, event: AstrMessageEvent) -> None:
        """节流记录当前发送者的接触事实。"""
        if not self.memory_mgr:
            return
        try:
            key = (
                str(event.get_platform_id() or ""),
                str(event.get_self_id() or ""),
                str(event.get_sender_id() or ""),
                event.unified_msg_origin,
            )
            now = time.monotonic()
            if (
                now - self._contact_write_times.get(key, 0.0)
                < self.CONTACT_WRITE_INTERVAL
            ):
                return
            if len(self._contact_write_times) >= self.CONTACT_WRITE_CACHE_MAX:
                self._contact_write_times.clear()
            if await self.memory_mgr.observe_contact(event):
                self._contact_write_times[key] = now
        except Exception as e:
            logger.debug(f"[简单长期记忆] 接触记录节流处理失败: {e}")

    @filter.on_llm_request()
    async def inject_memories(self, event: AstrMessageEvent, request: ProviderRequest):
        if getattr(event, "_is_maintenance_internal", False):
            return
        is_wakeup = _is_wakeup_event(event)
        if not is_wakeup:
            source = await self._turn_source(event, request)
            cid = source.get("cid")
            event.set_extra(
                CONVERSATION_ID_EXTRA,
                cid if isinstance(cid, str) and cid.strip() else None,
            )
            event.set_extra(
                FOREIGN_CONVERSATION_EXTRA,
                bool(source.get("foreign_conversation", False)),
            )
            if (
                self._archive is not None
                and event.get_extra(SOURCE_ID_EXTRA, None) is not None
                and isinstance(cid, str)
                and cid.strip()
            ):
                try:
                    await self._archive.bind(event, cid)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.error(
                        "[简单长期记忆] 原文会话绑定失败: error_type=%s",
                        type(exc).__name__,
                    )
            if (
                self.memory_mgr
                and (self._realtime_interval() or self._inbox_collection_active())
                and not _is_agent_managed_event(self, event)
            ):
                _set_pending_event_snapshot(self, event, source)
        if not self.memory_mgr:
            return
        if not self.config.get("auto_memorize", True):
            return
        if is_wakeup:
            if not _has_real_wakeup_sender(event):
                return
        else:
            await self._maybe_observe_contact(event)
            await self._maybe_expire_stale_memories()

        try:
            # 构建召回查询
            contexts = _normalize_contexts(request.contexts)
            deadline = time.monotonic() + recall_timeout(self.config)
            query = _build_recall_query(
                request.prompt or "", contexts, query_max_chars(self.config)
            )

            contact_summary = await self.memory_mgr.get_contact_summary(event)
            logger.debug(
                "[简单长期记忆] 自动注入查询已构建: contexts=%s, query=%s",
                len(contexts),
                _debug_content_summary(query),
            )

            # 池空短路：无活跃记忆时跳过查询优化与召回，避免空库白烧 LLM/embedding
            if not await asyncio.wait_for(
                self.memory_mgr.has_any_active_memory(),
                timeout=max(0.001, deadline - time.monotonic()),
            ):
                logger.debug("[简单长期记忆] 召回短路: 无活跃记忆, source=auto_inject")
                if contact_summary:
                    _inject_memory_context(request, contact_summary)
                return

            # 检索优化：调用 LLM 提炼关键词
            if self.config.get("optimize_recall_query", False):
                try:
                    query = await asyncio.wait_for(
                        self._optimize_recall_query(event, query),
                        timeout=min(
                            recall_timeout(self.config) * 0.4,
                            max(0.001, deadline - time.monotonic()),
                        ),
                    )
                except Exception as e:
                    logger.debug(
                        "[简单长期记忆] 查询优化降级: error_type=%s", type(e).__name__
                    )

            # 召回相关记忆（普通对话计入 recall_count，唤醒路径只读注入）
            memories = await self.memory_mgr.recall_memories(
                event=event,
                query=query,
                top_k=self.config.get("max_memories_per_inject", 5),
                bump=not is_wakeup,
                source="auto_inject",
                deadline=deadline,
            )

            safe_memory_context = ""
            if memories:
                # format_memory_for_injection 已返回含 <user_context_reference> 包装的完整字符串
                safe_memory_context = format_memory_for_injection(
                    memories,
                    timezone_name=self._get_display_timezone(event.unified_msg_origin),
                    viewer_user_id=self._get_viewer_user_id(event),
                    viewer_umo=event.unified_msg_origin,
                )
            injection_content = "\n".join(
                part for part in (safe_memory_context, contact_summary) if part
            )
            if injection_content:
                inject_target = _inject_memory_context(request, injection_content)
                logger.debug(
                    "[简单长期记忆] 自动注入完成: target=%s, memory_count=%s, "
                    "has_contact_summary=%s, context_len=%s, memories=%s",
                    inject_target,
                    len(memories),
                    bool(contact_summary),
                    len(injection_content),
                    [_debug_memory_summary(memory) for memory in memories],
                )
        except Exception as e:
            logger.warning(f"[简单长期记忆] 注入记忆失败: {e}")

    @filter.on_agent_begin()
    async def on_agent_begin(self, event: AstrMessageEvent, run_context: Any):
        """标记由 Agent 生命周期收口的事件，避免子代理与 Steering 重复触发提取。"""
        await self.archive_on_agent_begin(event, run_context)
        if not self.memory_mgr:
            return
        if not (self._realtime_interval() or self._inbox_collection_active()):
            return
        if _is_wakeup_event(event) or getattr(event, "_is_maintenance_internal", False):
            return
        _mark_agent_managed_event(self, event)
        if _is_subagent_run(run_context):
            return

        if event.get_extra(FOREIGN_CONVERSATION_EXTRA, False):
            _pop_pending_event_snapshot(self, event)
            return
        raw_messages = getattr(run_context, "messages", None)
        messages = raw_messages if isinstance(raw_messages, list) else []
        source = _pop_pending_event_snapshot(self, event) or await self._turn_source(
            event
        )
        _set_agent_run_state(
            self,
            event,
            {
                "start_len": len(messages),
                "anchor": messages[-1] if messages else None,
                "message_str": str(getattr(event, "message_str", "") or "").strip(),
                "source": source,
            },
        )

    @filter.on_agent_done()
    async def on_agent_done(
        self,
        event: AstrMessageEvent,
        run_context: Any,
        response: LLMResponse | None = None,
    ):
        """只让主 Agent 的正常终态提交一次轮次。"""
        if _is_subagent_run(run_context):
            return
        await self.archive_on_agent_done(event, run_context, response)
        run_state = _pop_agent_run_state(self, event)
        if run_state is None:
            return
        if getattr(run_context, "run_end_reason", None) in {"cancelled", "error"}:
            return
        if response is not None and response.role != "assistant":
            return
        messages = _collect_turn_messages(run_context, run_state)
        final = (response.completion_text or "").strip() if response else ""
        last_reply = next(
            (text for role, text in reversed(messages) if role == "assistant"), ""
        )
        if final and final != last_reply:
            messages.append(("assistant", final))
        await self._finish_memory_turn(
            event,
            run_state["source"],
            run_state["message_str"],
            messages,
            final or last_reply,
        )

    def _inbox_collection_active(self) -> bool:
        """后台提取缓冲采集是否开启。"""
        return bool(self.config.get("maintenance_enabled", False))

    async def _get_current_conversation_id(self, umo: str) -> str | None:
        """从真实 ConversationManager 读取当前会话 cid，不额外创建会话。"""
        manager = getattr(self.context, "conversation_manager", None)
        get_curr = getattr(manager, "get_curr_conversation_id", None)
        if not callable(get_curr):
            return None
        try:
            cid = await cast(Callable[[str], Awaitable[Any]], get_curr)(umo)
        except Exception as e:
            logger.debug(
                "[简单长期记忆] 读取当前会话 cid 失败: error_type=%s", type(e).__name__
            )
            return None
        if cid is None:
            return ""
        return cid if isinstance(cid, str) and cid.strip() else None

    async def _finish_memory_turn(
        self,
        event: AstrMessageEvent,
        source: dict,
        initial: str,
        messages: list[tuple[str, str]],
        assistant_text: str,
    ) -> None:
        interval = self._realtime_interval()
        nightly = self._inbox_collection_active()
        if not (interval or nightly) or not self.memory_mgr:
            return
        inbox = self.memory_mgr.inbox
        if inbox is None or not await inbox.ensure_table():
            return
        umo = event.unified_msg_origin
        parsed = UMOInfo.parse(umo)
        if not parsed.is_valid or source["umo"] != umo:
            return
        cid = source["cid"]
        if cid is None:
            # 仅夜间采集可用空 ID 兜底，避免把归属不明的消息混入实时窗口。
            if interval:
                return
            cid = ""
        if _is_inbox_command_event(event) or _is_inbox_command_turn(initial):
            return
        prompt = source["prompt"] or initial
        if _is_inbox_command_turn(prompt):
            return
        user_text = _build_inbox_user_text(initial or prompt, messages, parsed.is_group)
        user_text = "\n".join(line.strip() for line in user_text.splitlines())[
            :INBOX_USER_TEXT_MAX_CHARS
        ]
        brief = assistant_text.strip()[:INBOX_ASSISTANT_BRIEF_MAX_CHARS]
        source_id = event.get_extra(SOURCE_ID_EXTRA, None)
        if (
            isinstance(source_id, bool)
            or not isinstance(source_id, int)
            or source_id <= 0
        ):
            source_id = None
        if len(user_text) < INBOX_MIN_USER_TEXT_CHARS or (
            len(user_text) < INBOX_LOW_INFO_USER_CHARS
            and len(brief) > INBOX_LOW_INFO_ASSISTANT_CHARS
        ):
            return
        sender = source["sender_id"] if prompt.strip() or not parsed.is_group else ""
        snapshot = (
            self._turn_snapshot(event, prompt, sender, messages) if interval else None
        )
        record = InboxRecord(
            umo=umo,
            platform_id=parsed.platform_id,
            session_type=parsed.session_type,
            session_id=parsed.session_id,
            conversation_id=cid,
            sender_id=sender,
            sender_name=event.get_sender_name() if nightly else "",
            user_text=user_text if nightly else "",
            assistant_brief=brief if nightly else "",
            created_at=datetime.fromtimestamp(
                event.created_at, timezone.utc
            ).isoformat(),
            source_id=source_id,
        )
        row_id = await inbox.append(record, snapshot=snapshot, nightly=nightly)
        if row_id is None or not interval:
            return
        windows = inbox.realtime
        task = asyncio.create_task(
            self._process_realtime_window(event, windows, umo, cid, interval, parsed)
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _schedule_realtime_resume(self) -> None:
        """中断恢复后查询一次残留实时批次，有待续跑项时才投递后台任务。"""
        if not self.memory_mgr or not self._realtime_interval():
            return
        inbox = self.memory_mgr.inbox
        if inbox is None:
            return
        try:
            pending = await inbox.realtime.pending_batches()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "[简单长期记忆] 实时残留批次查询失败: error_type=%s",
                type(exc).__name__,
            )
            return
        if not pending:
            return
        task = asyncio.create_task(
            self._resume_realtime_batches(inbox.realtime, pending)
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _resume_realtime_batches(
        self, windows: RealtimeWindows, pending: list[tuple[str, str, str]]
    ) -> None:
        for umo, cid, key in pending:
            try:
                async with windows.lock(umo, cid):
                    batch = await windows.load(key)
                    if batch is not None:
                        event = _MaintenanceEvent(umo, batch.snapshots[-1]["sender_id"])
                        await self._process_realtime_batch(event, windows, batch)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "[简单长期记忆] 实时残留批次续跑失败: error_type=%s",
                    type(exc).__name__,
                )

    async def _process_realtime_window(
        self,
        event: AstrMessageEvent,
        windows: RealtimeWindows,
        umo: str,
        cid: str,
        interval: int,
        parsed: UMOInfo,
    ) -> None:
        """后台处理实时窗口，不阻塞会话结束钩子。"""
        try:
            async with windows.lock(umo, cid):
                keys = await windows.prepare(
                    umo,
                    cid,
                    interval,
                    lambda rows: self._split_realtime_window(parsed, rows),
                )
                for key in keys:
                    batch = await windows.load(key)
                    if batch is not None:
                        await self._process_realtime_batch(event, windows, batch)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "[简单长期记忆] 实时窗口进度更新失败: error_type=%s",
                type(exc).__name__,
            )

    def _plugin_gate(self) -> MemoryGate:
        """实时提取和工具写入复用同一个准入闸门。"""
        gate = getattr(self, "_memory_gate", None)
        if gate is None:
            gate = MemoryGate(
                decision_service=getattr(self.context, "decision", None),
                provider_manager=getattr(self.context, "provider_manager", None),
                decision_provider_id=self.config.get("decision_provider_id"),
            )
            self._memory_gate = gate
        return gate

    @filter.on_llm_response()
    async def extract_memories(self, event: AstrMessageEvent, response: LLMResponse):
        await self.on_llm_response(event, response)
        if (
            not self.memory_mgr
            or _is_wakeup_event(event)
            or _is_agent_managed_event(self, event)
            or getattr(event, "_is_maintenance_internal", False)
        ):
            return
        if response.is_chunk or response.tools_call_name or response.role == "tool":
            return
        pending = _pop_pending_event_snapshot(self, event)
        if pending is None or response.role != "assistant":
            return
        final = (response.completion_text or "").strip()
        await self._finish_memory_turn(
            event, pending, event.message_str, [("assistant", final)], final
        )

    def _realtime_input(
        self, parsed: UMOInfo, snapshots: list[dict]
    ) -> tuple[str, list[str], str]:
        senders = list(
            dict.fromkeys(
                item["sender_id"]
                for snapshot in snapshots
                for item in snapshot["messages"]
                if item["role"] == "user" and item.get("sender_id")
            )
        )
        conversation = self._build_conversation_from_snapshots(snapshots)
        prompt = MEMORY_EXTRACTION_PROMPT.substitute(
            platform_id=parsed.platform_id,
            session_type=parsed.session_type,
            session_id=parsed.session_id,
            sender_id=snapshots[-1]["sender_id"],
            known_sender_ids=json.dumps(senders, ensure_ascii=False),
            conversation=conversation,
        )
        return prompt, senders, conversation

    def _split_realtime_window(
        self, parsed: UMOInfo, rows: list[tuple[int, dict]]
    ) -> Iterator[list[int]]:
        min_chars = self.config.get("extraction_min_content_length", 150)
        if self._snapshot_user_text_length([s for _, s in rows]) < min_chars:
            return
        ids: list[int] = []
        snapshots: list[dict] = []
        for row_id, snapshot in rows:
            snapshots.append(snapshot)
            prompt_chars = len(self._realtime_input(parsed, snapshots)[0])
            if ids and prompt_chars > REALTIME_PROMPT_MAX_CHARS:
                yield ids
                ids = []
                snapshots = [snapshot]
            ids.append(row_id)
        yield ids

    async def _process_realtime_batch(
        self,
        event: AstrMessageEvent | _MaintenanceEvent,
        windows: RealtimeWindows,
        batch: RealtimeBatch,
    ) -> None:
        if event.unified_msg_origin != batch.umo:
            raise ValueError("realtime batch origin mismatch")
        parsed = UMOInfo.parse(batch.umo)
        prompt, senders, conversation = self._realtime_input(parsed, batch.snapshots)
        plan = batch.plan
        if plan and plan.get("refused"):
            await windows.settle(batch.key, refused=True)
            return
        try:
            provider = None
            if plan is None or plan["gate"]:
                provider = await self._get_llm_provider_id(event)
                if not provider:
                    raise RuntimeError("no extraction provider")
            if plan is None:
                if provider is None:
                    raise RuntimeError("no extraction provider")
                memories = await self._extract_realtime_candidates(
                    provider, prompt, parsed.session_type
                )
                plan = {
                    "gate": [
                        {
                            **mem,
                            "extraction_id": f"realtime:{batch.key}:{i}",
                            "_source_ids": list(batch.source_ids),
                        }
                        for i, mem in enumerate(memories)
                    ],
                    "store": [],
                }
                await windows.save_plan(batch.key, plan)
            if candidates := plan["gate"]:
                outcomes = await self._evaluate_store_gate(
                    candidates, conversation, provider
                )
                if any(
                    outcome.status == "upstream_refused"
                    for outcome in outcomes.values()
                ):
                    raise UpstreamRefused
                unavailable = []
                for i, candidate in enumerate(candidates):
                    outcome = outcomes.get(str(i))
                    if outcome is None or outcome.status == "unavailable":
                        unavailable.append(candidate)
                    elif outcome.approved:
                        plan["store"].append(candidate)
                plan["gate"] = unavailable
                await windows.save_plan(batch.key, plan)
            source = _MaintenanceEvent(batch.umo, batch.snapshots[-1]["sender_id"])
            while plan["store"]:
                await self._store_realtime_candidate(
                    source,
                    senders,
                    plan["store"][0],
                    batch.conversation_id,
                    batch.source_ids,
                )
                plan["store"].pop(0)
                await windows.save_plan(batch.key, plan)
            if plan["gate"]:
                raise RuntimeError("gate unavailable")
        except UpstreamRefused:
            await windows.save_plan(batch.key, {"refused": True})
            await windows.settle(batch.key, refused=True)
            logger.info(
                "[简单长期记忆] 上游拒绝实时提取，已隔离 %s 轮", len(batch.snapshots)
            )
            return
        except Exception as exc:
            await windows.failed(batch.key)
            logger.warning(
                "[简单长期记忆] 实时提取未完成: turns=%s, error_type=%s",
                len(batch.snapshots),
                type(exc).__name__,
            )
            return
        await windows.settle(batch.key)

    async def _extract_realtime_candidates(
        self, provider: str, prompt: str, session_type: str
    ) -> list[dict]:
        if len(prompt) > REALTIME_PROMPT_MAX_CHARS:
            raise ValueError("realtime input exceeds character limit")
        try:
            response = await asyncio.wait_for(
                self.context.llm_generate(chat_provider_id=provider, prompt=prompt),
                timeout=self.config.get("maintenance_llm_timeout", 120),
            )
        except Exception as exc:
            if is_upstream_refusal(exc):
                raise UpstreamRefused from None
            raise
        choices = getattr(response.raw_completion, "choices", ())
        if any(getattr(choice.message, "refusal", None) for choice in choices):
            raise UpstreamRefused
        if response.role != "assistant":
            raise ValueError("invalid extraction role")
        return parse_realtime_memories(response.completion_text, session_type)

    async def _store_realtime_candidate(
        self,
        event: _MaintenanceEvent,
        senders: list[str],
        mem: dict,
        conversation_id: str,
        batch_source_ids: list[int | None] | None = None,
    ) -> None:
        scope = mem["scope"]
        owners = []
        if scope == MemoryScope.PERSONAL:
            try:
                owners = validate_owner_ids(mem["subjects"], senders)
            except ValueError:
                logger.warning("[简单长期记忆] 自动提取拒绝个人记忆: untrusted_subject")
                return
        memory_mgr = self.memory_mgr
        if memory_mgr is None:
            return
        await memory_mgr.store_memory(
            event=event,
            content=mem["content"],
            domain=normalize_domain(mem["type"]),
            disclosure=mem["disclosure"],
            importance=mem["importance"],
            memory_scope=scope,
            subject=owners[0] if owners else _current_speaker_subject(event, scope),
            entities=mem["entities"],
            topics=mem["topics"],
            owner_sender_ids=owners,
            allowed_sender_ids=senders,
            extra_metadata={
                "extraction_id": mem["extraction_id"],
                "source_conversation_id": conversation_id,
            },
            source_ids=mem.get("_source_ids", batch_source_ids),
            deduplicate=True,
        )

    async def _evaluate_store_gate(
        self,
        memories: list[dict[str, Any]],
        conversation: str,
        provider_id: str | None,
    ) -> dict[str, GateOutcome]:
        """对实时提取候选批量执行准入闸门；异常时全部按 unavailable fail closed。"""
        candidates = [
            GateCandidate(
                candidate_id=str(idx),
                content=str(mem.get("content", "")),
                evidence=conversation,
            )
            for idx, mem in enumerate(memories)
        ]
        try:
            gate = self._plugin_gate()
            judge = (
                LlmGenerateJudge(self.context, provider_id, GATE_TOOL_TIMEOUT_SECONDS)
                if provider_id
                else None
            )
            return await gate.evaluate(candidates, chat_judge=judge)
        except Exception as e:
            logger.warning(
                "[简单长期记忆] 闸门判定异常，候选全部 fail closed: error_type=%s",
                type(e).__name__,
            )
            return {
                candidate.candidate_id: GateOutcome(
                    "unavailable", "gate evaluation error"
                )
                for candidate in candidates
            }

    async def _gate_tool_content(
        self, event: AstrMessageEvent, content: str, disclosure: str = ""
    ) -> str | None:
        """memory_store 与 memory_update 工具的准入闸门；返回错误文案或 None（放行）。"""
        provider_id = await self._get_llm_provider_id(event)
        outcome: GateOutcome | None = None
        try:
            gate = self._plugin_gate()
            judge = (
                LlmGenerateJudge(self.context, provider_id, GATE_TOOL_TIMEOUT_SECONDS)
                if provider_id
                else None
            )
            gate_content = (
                f"{content}\n触发条件: {disclosure}" if disclosure else content
            )
            outcomes = await gate.evaluate(
                [GateCandidate(candidate_id="tool", content=gate_content)],
                chat_judge=judge,
            )
            outcome = outcomes.get("tool")
        except Exception as e:
            logger.warning(
                "[简单长期记忆] 工具写入闸门异常: error_type=%s", type(e).__name__
            )
        if outcome is not None and outcome.status == "approved":
            return None
        if outcome is not None and outcome.status == "rejected":
            return f"Error: memory rejected by admission gate ({outcome.reason})"
        if outcome is not None and outcome.status == "upstream_refused":
            return "Error: memory admission refused by upstream provider"
        if outcome is not None and outcome.reason == GATE_DECISION_CONFIG_ERROR:
            return f"Error: {outcome.reason}; check the plugin's Decision provider ID"
        return "Error: memory gate temporarily unavailable, please retry later"

    @filter.custom_filter(_ChatUIBareMemoryGroupFilter)
    @filter.command_group("memory")
    def memory_group(self):
        """记忆管理指令组"""
        pass

    @filter.custom_filter(_ChatUIBareMemoryCommandFilter)
    async def cmd_memory_browser(self, event: AstrMessageEvent):
        """ChatUI 裸 /memory 打开记忆浏览卡片。"""
        async for result in super().cmd_memory_browser(event):
            yield result

    @memory_group.command("list")
    async def cmd_list(self, event: AstrMessageEvent):
        """列出记忆 /memory list [--all] [页码]；管理员可加 --user/--scope/--domain/--deprecated"""
        async for result in super().cmd_list(event):
            yield result

    @filter.button_action("simple_long_memory:list_page")
    async def memory_list_page_button(self, event: AstrMessageEvent):
        """外部 IM 记忆列表分页回调：复核发起者、会话与管理员权限后查询目标页。"""
        async for result in super().memory_list_page_button(event):
            yield result

    @memory_group.command("search")
    async def cmd_search(self, event: AstrMessageEvent):
        """搜索记忆 /memory search [--all] <关键词>；管理员可加 --user/--scope/--domain/--deprecated"""
        async for result in super().cmd_search(event):
            yield result

    @memory_group.command("show")
    async def cmd_show(self, event: AstrMessageEvent):
        """查看记忆完整详情与双向一跳关联 /memory show <uri>"""
        async for result in super().cmd_show(event):
            yield result

    @filter.button_action("simple_long_memory:toggle_deprecated")
    async def memory_toggle_deprecated_button(self, event: AstrMessageEvent):
        """外部 IM 详情按钮回调：复核发起者、会话、权限与版本后废弃或恢复记忆。"""
        async for result in super().memory_toggle_deprecated_button(event):
            yield result

    @memory_group.command("add")
    async def cmd_add(self, event: AstrMessageEvent):
        """新增记忆 /memory add <内容> [--scope ... --type ... --importance 1..5 --user ID --disclosure ...]"""
        async for result in super().cmd_add(event):
            yield result

    @memory_group.command("edit")
    async def cmd_edit(self, event: AstrMessageEvent):
        """原地编辑记忆 /memory edit <URI> [--content ... --disclosure ... --importance 1..5 --scope ... --domain ...]"""
        async for result in super().cmd_edit(event):
            yield result

    @filter.ui_action("memory_list_query")
    async def memory_list_query_action(self, event: AstrMessageEvent):
        """浏览卡片回调：按关键词与管理筛选分页查询记忆。"""
        async for result in super().memory_list_query_action(event):
            yield result

    @filter.ui_action("memory_detail")
    async def memory_detail_action(self, event: AstrMessageEvent):
        """浏览卡片或工作台回调：在右侧打开详情，工作台内切换关联条目。"""
        async for result in super().memory_detail_action(event):
            yield result

    @filter.ui_action("memory_open_editor")
    async def memory_open_editor_action(self, event: AstrMessageEvent):
        """浏览卡片回调：在右侧工作台打开新建记忆表单并刷新原浏览卡片。"""
        async for result in super().memory_open_editor_action(event):
            yield result

    @filter.ui_action("memory_save")
    async def memory_save_action(self, event: AstrMessageEvent):
        """右侧工作台回调：新增记忆或保存编辑，仅更新工作台。"""
        async for result in super().memory_save_action(event):
            yield result

    @filter.ui_action("memory_toggle_deprecated")
    async def memory_toggle_deprecated_action(self, event: AstrMessageEvent):
        """右侧工作台回调：确认后废弃或恢复当前记忆。"""
        async for result in super().memory_toggle_deprecated_action(event):
            yield result

    @filter.ui_action("memory_delete")
    async def memory_delete_action(self, event: AstrMessageEvent):
        """右侧工作台回调：确认后物理删除当前记忆。"""
        async for result in super().memory_delete_action(event):
            yield result

    @memory_group.command("restore")
    async def cmd_restore(self, event: AstrMessageEvent):
        """恢复废弃记忆 /memory restore <URI>"""
        async for result in super().cmd_restore(event):
            yield result

    @memory_group.command("deprecate")
    async def cmd_deprecate(self, event: AstrMessageEvent):
        """废弃记忆 /memory deprecate <URI>"""
        async for result in super().cmd_deprecate(event):
            yield result

    @memory_group.command("stats")
    async def cmd_stats(self, event: AstrMessageEvent):
        """查看记忆统计 /memory stats [--all]"""
        async for result in super().cmd_stats(event):
            yield result

    @memory_group.command("test")
    async def cmd_test(self, event: AstrMessageEvent):
        """测试读写或后台整理阶段（管理员）。"""
        async for result in super().cmd_test(event):
            yield result

    @memory_group.command("run")
    async def cmd_run(self, event: AstrMessageEvent):
        """真实执行后台阶段（管理员） /memory run [purge|extract|organizer|analyst|reviewer|summary|cycle]"""
        async for result in super().cmd_run(event):
            yield result

    @memory_group.command("source")
    async def cmd_source(self, event: AstrMessageEvent):
        """显式查询或删除已授权的原文来源证据。"""
        async for result in super().cmd_source(event):
            yield result

    @memory_group.command("forget")
    async def cmd_forget(self, event: AstrMessageEvent):
        """删除记忆 /memory forget <uri> [--user <id>]"""
        async for result in super().cmd_forget(event):
            yield result

    @memory_group.command("clear")
    async def cmd_clear(self, event: AstrMessageEvent):
        """清空当前用户记忆；管理员可指定用户或全部记忆。"""
        async with aclosing(super().cmd_clear(event)) as results:
            async for result in results:
                yield result

    @filter.button_action("simple_long_memory:confirm")
    async def confirm_action_button(self, event: AstrMessageEvent):
        """外部 IM 高危确认按钮：唤醒当前 nonce 对应的确认等待器。"""
        async for result in super().confirm_action_button(event):
            yield result

    @filter.button_action("simple_long_memory:cancel")
    async def confirm_cancel_button(self, event: AstrMessageEvent):
        """外部 IM 高危取消按钮：唤醒当前 nonce 对应的取消等待器。"""
        async for result in super().confirm_cancel_button(event):
            yield result

    @filter.ui_action("memory_stats_refresh")
    async def memory_stats_refresh_action(self, event: AstrMessageEvent):
        """控制台统计刷新回调：普通用户仅刷新本人统计，管理员可切换全局。"""
        async for result in super().memory_stats_refresh_action(event):
            yield result

    @filter.ui_action("memory_run_stage")
    async def memory_run_stage_action(self, event: AstrMessageEvent):
        """控制台后台阶段回调：仅管理员可真实执行指定维护阶段并刷新统计。"""
        async for result in super().memory_run_stage_action(event):
            yield result

    @filter.ui_action("memory_danger_op")
    async def memory_danger_op_action(self, event: AstrMessageEvent):
        """控制台危险操作回调：生成预览，或仅凭视图快照在 60 秒内复核执行/取消。"""
        async for result in super().memory_danger_op_action(event):
            yield result

    @memory_group.command("rebuild")
    async def cmd_rebuild(self, event: AstrMessageEvent):
        """重建、迁移或清理知识库（管理员）"""
        async with aclosing(super().cmd_rebuild(event)) as results:
            async for result in results:
                yield result

    @memory_group.command("review")
    async def cmd_review(self, event: AstrMessageEvent):
        """争议审查 /memory review [list|detail [id]|approve <id>|reject <id>|approve-all|clear]"""
        async with aclosing(super().cmd_review(event)) as results:
            async for result in results:
                yield result

    @filter.ui_action("inspect")
    async def review_inspect_action(self, event: AstrMessageEvent):
        """审核卡片回调：在右侧工作台打开完整详情并刷新当前卡片。"""
        async for result in super().review_inspect_action(event):
            yield result

    @filter.ui_action("select")
    async def review_select_action(self, event: AstrMessageEvent):
        """右侧工作台回调：在同一标签内切换查看另一条待审操作。"""
        async for result in super().review_select_action(event):
            yield result

    @filter.ui_action("refresh")
    async def review_refresh_action(self, event: AstrMessageEvent):
        """审核卡片与右侧工作台共用回调：重新拉取最新待审队列。"""
        async for result in super().review_refresh_action(event):
            yield result

    @filter.ui_action("deprecate_memory")
    async def review_deprecate_memory_action(self, event: AstrMessageEvent):
        """右侧工作台回调：废弃当前待审项引用的某条活跃记忆。"""
        async for result in super().review_deprecate_memory_action(event):
            yield result

    @filter.ui_action("approve")
    async def review_approve_action(self, event: AstrMessageEvent):
        """审核卡片与工作台回调：通过一条待审操作。"""
        async for result in super().review_approve_action(event):
            yield result

    @filter.ui_action("approve_all")
    async def review_approve_all_action(self, event: AstrMessageEvent):
        """审核卡片与工作台回调：按当前视图快照批量批准全部 pending（不含溢出）。"""
        async for result in super().review_approve_all_action(event):
            yield result

    @filter.ui_action("reject")
    async def review_reject_action(self, event: AstrMessageEvent):
        """审核卡片与工作台回调：驳回一条待审操作。"""
        async for result in super().review_reject_action(event):
            yield result

    @filter.button_action("simple_long_memory:review_approve")
    async def review_approve_button(self, event: AstrMessageEvent):
        """外部 IM 审核按钮：批准当前指纹匹配的待审项并给出下一条。"""
        async for result in super().review_approve_button(event):
            yield result

    @filter.button_action("simple_long_memory:review_reject")
    async def review_reject_button(self, event: AstrMessageEvent):
        """外部 IM 审核按钮：驳回当前指纹匹配的待审项并给出下一条。"""
        async for result in super().review_reject_button(event):
            yield result

    @filter.button_action("simple_long_memory:review_detail")
    async def review_detail_button(self, event: AstrMessageEvent):
        """外部 IM 审核按钮：查看当前指纹匹配的待审项详情。"""
        async for result in super().review_detail_button(event):
            yield result

    @filter.button_action("simple_long_memory:review_next")
    async def review_next_button(self, event: AstrMessageEvent):
        """外部 IM 审核按钮：循环切换到下一条待审项并刷新按钮行。"""
        async for result in super().review_next_button(event):
            yield result

    @filter.llm_tool(name="memory_contacts")
    async def tool_contacts(
        self,
        event: AstrMessageEvent,
        user_id: str = "",
        scope: str = "self",
        limit: int = 10,
    ) -> str:
        """Query known contact/session observations, not complete platform membership

        Args:
            user_id(string): canonical user ID, required only when scope is user
            scope(string): self, current_group, or user
            limit(int): maximum records to return, from 1 to 20
        """
        return await super().tool_contacts(event, user_id, scope, limit)

    @filter.llm_tool(name="memory_source_query")
    async def tool_source_query(
        self,
        event: AstrMessageEvent,
        source_id: int = 0,
        umo: str = "",
        conversation_id: str = "",
        sender_id: str = "",
        limit: int = 10,
    ) -> str:
        """Query explicitly authorized archived source turns.

        Args:
            source_id(int): exact source row ID; use 0 with an authorized session target
            umo(string): exact UMO required for administrator queries
            conversation_id(string): exact conversation ID for group queries
            sender_id(string): exact sender ID for administrator targets
            limit(int): maximum rows from 1 to 50
        """
        return await super().tool_source_query(
            event, source_id, umo, conversation_id, sender_id, limit
        )

    @filter.llm_tool(name="memory_source_delete")
    async def tool_source_delete(
        self,
        event: AstrMessageEvent,
        source_id: int = 0,
        umo: str = "",
        conversation_id: str = "",
        sender_id: str = "",
        confirm: str = "",
    ) -> str:
        """Delete archived source evidence by an exact authorized target.

        Args:
            source_id(int): exact source row ID for ordinary users
            umo(string): exact target UMO for administrator deletion
            conversation_id(string): exact target conversation ID for administrators
            sender_id(string): exact target sender ID for administrators
            confirm(string): confirmation code returned by the administrator preview
        """
        return await super().tool_source_delete(
            event, source_id, umo, conversation_id, sender_id, confirm
        )

    @filter.llm_tool(name="memory_recall")
    async def tool_recall(
        self,
        event: AstrMessageEvent,
        query: str,
        domain: str = "",
        scope: str = "",
    ) -> str:
        """Search long-term memory for relevant information

        Args:
            query(string): search keywords or question
            domain(string): optional filter by memory domain (user_profile/preferences/facts/events/context)
            scope(string): optional filter by memory scope (personal/group/conversation/global)
        """
        return await super().tool_recall(event, query, domain, scope)

    @filter.llm_tool(name="memory_store")
    async def tool_store(
        self,
        event: AstrMessageEvent,
        content: str,
        memory_type: str = "fact",
        disclosure: str = "",
        importance: int = 3,
        scope: str = "personal",
    ) -> str:
        """Store information to long-term memory

        Args:
            content(string): content to remember
            memory_type(string): memory type (fact/preference/event/context)
            disclosure(string): condition description for triggering recall
            importance(int): importance level 1-5, where 5 is most important
            scope(string): memory scope (personal/group/conversation)
        """
        return await super().tool_store(
            event, content, memory_type, disclosure, importance, scope
        )

    @filter.llm_tool(name="memory_update")
    async def tool_update(
        self,
        event: AstrMessageEvent,
        uri: str,
        content: str = "",
        disclosure: str = "",
        importance: float | None = None,
    ) -> str:
        """Update your own memory by URI; every update passes admission review

        Args:
            uri(string): URI of your personal, group or conversation memory to update
            content(string): optional new content to replace the old memory
            disclosure(string): optional new condition description for triggering recall
            importance(number): optional importance weight between 0.0 and 1.0 (mapped to 1-5)
        """
        return await super().tool_update(event, uri, content, disclosure, importance)

    @filter.llm_tool(name="memory_admin_query")
    async def tool_admin_query(
        self,
        event: AstrMessageEvent,
        action: str = "",
        query: str = "",
        uri: str = "",
        user_id: str = "",
        domain: str = "",
        scope: str = "",
        deprecated: bool = False,
        page: int = 1,
        page_size: int = 10,
        top_k: int = 5,
    ) -> str:
        """Query memories, details, stats or pending reviews for an administrator

        Args:
            action(string): query action: search, list, detail, stats, review_list
            query(string): keyword for search action
            uri(string): exact memory URI for detail action
            user_id(string): optional owner user ID filter (raw platform ID or platform_user_id)
            domain(string): optional domain filter (user_profile/preferences/facts/events/context)
            scope(string): optional scope filter (global/personal/group/conversation)
            deprecated(boolean): set true to query deprecated memories instead of active ones
            page(int): page number starting from 1 for list action
            page_size(int): items per page from 1 to 50 for list action
            top_k(int): number of search results from 1 to 20 for search action
        """
        return await super().tool_admin_query(
            event,
            action,
            query,
            uri,
            user_id,
            domain,
            scope,
            deprecated,
            page,
            page_size,
            top_k,
        )

    @filter.llm_tool(name="memory_admin_mutate")
    async def tool_admin_mutate(
        self,
        event: AstrMessageEvent,
        action: str = "",
        uri: str = "",
        content: str = "",
        scope: str = "",
        owner_id: str = "",
        domain: str = "",
        memory_type: str = "",
        importance: int | None = None,
        disclosure: str = "",
        confirm: str = "",
    ) -> str:
        """Store, update, delete or restore memories for an administrator

        Args:
            action(string): mutate action: store, update, delete, restore
            uri(string): target URI for update, delete or restore
            content(string): memory content for store or new content for update
            scope(string): global, personal, group or conversation
            owner_id(string): exact target user ID for personal, group ID, or full UMO for conversation
            domain(string): optional domain (user_profile/preferences/facts/events/context)
            memory_type(string): optional type for store (fact/preference/event/context)
            importance(int): optional importance from 1 to 5 (default 3, or 5 for global)
            disclosure(string): optional recall trigger description
            confirm(string): confirmation code returned by delete preview
        """
        return await super().tool_admin_mutate(
            event,
            action,
            uri,
            content,
            scope,
            owner_id,
            domain,
            memory_type,
            importance,
            disclosure,
            confirm,
        )

    @filter.llm_tool(name="memory_admin_ops")
    async def tool_admin_ops(
        self,
        event: AstrMessageEvent,
        action: str = "",
        review_id: int = 0,
        stage: str = "",
    ) -> str:
        """Execute review decisions or run a maintenance stage for an administrator

        Args:
            action(string): ops action: review_approve, review_reject, run_stage
            review_id(int): pending review item ID for review_approve or review_reject
            stage(string): maintenance stage for run_stage (purge/extract/organizer/analyst/reviewer/summary/cycle)
        """
        return await super().tool_admin_ops(event, action, review_id, stage)

    @filter.llm_tool(name="memory_forget")
    async def tool_forget(self, event: AstrMessageEvent, uri: str) -> str:
        """Delete a specific memory by URI

        Args:
            uri(string): memory URI identifier
        """
        return await super().tool_forget(event, uri)
