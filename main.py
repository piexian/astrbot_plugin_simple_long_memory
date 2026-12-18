"""
AstrBot 长期记忆插件主入口

功能:
- LLM 请求前注入记忆上下文
- LLM 响应后自动提取记忆
- 提供记忆管理命令
- 提供 LLM 工具供 AI 主动操作记忆
"""

from __future__ import annotations

import asyncio
import hashlib
import html
import json
import math
import re
import secrets
import shlex
import time
import weakref
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Coroutine,
    Iterator,
)
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import astrbot.api.message_components as Comp
from astrbot.api import logger
from astrbot.api.agents import TextPart
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.api.star import Context, Star
from astrbot.api.util import SessionController, SessionWaiter
from astrbot.core.config import AstrBotConfig

from .config_compat import build_flat_config_view
from .extraction_utils import parse_realtime_memories
from .extraction_utils import (
    strip_json_fence as _strip_json_fence_text,
)
from .kb_readiness import KBNotReadyError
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
from .maintenance.runner import (
    VALID_RUN_STAGES,
    MaintenanceReport,
    _MaintenanceEvent,
    format_extract_counts,
)
from .maintenance.scheduler import MaintenanceScheduler
from .memory_manager import (
    MemoryManager,
    MemoryRebuildingError,
    _current_platform_raw_id,
    _debug_content_summary,
    _debug_memory_summary,
    normalize_domain,
)
from .memory_protocol import (
    MemoryMetadata,
    MemoryScope,
    MemoryType,
    MemoryURI,
    UMOInfo,
    build_user_id,
    format_memory_for_injection,
    format_memory_for_user,
    memory_owner_label,
    validate_owner_ids,
)
from .prompts import (
    ALLOWED_MEMORY_TYPES,
    MEMORY_EXTRACTION_PROMPT,
    RECALL_QUERY_PROMPT,
    VALID_TOOL_DOMAINS,
    VALID_TOOL_SCOPES,
)
from .prompts import (
    sanitize_memory_content as _sanitize_memory_content,
)
from .recall_utils import bound_query, query_max_chars, recall_timeout
from .review_views import (
    REVIEW_DETAIL_VIEW_NAME,
    REVIEW_VIEW_NAME,
    build_review_action_row,
    build_review_card_data,
    build_review_detail_item,
    build_review_workbench_data,
    collect_op_uris,
    collect_review_uris,
    format_review_detail_text,
    review_item_summary,
    review_op_has_active_memory,
    review_op_stale_reason,
)
from .review_views import (
    review_item_fingerprint as _review_item_fingerprint,
)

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


def _current_speaker_subject(event: AstrMessageEvent, scope: str) -> str:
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


def _confirmation_code(action: str, target: str = "") -> str:
    seed = f"{action}:{target}".encode()
    digest = hashlib.sha256(seed).hexdigest()[:8]
    return f"{action}-{digest}"


CONFIRMATION_TIMEOUT_SECONDS = 60
CONFIRMATION_WORD = "确认"
CONFIRMATION_CANCEL_WORDS = frozenset({"取消", "退出"})
AUTO_CREATED_KB_DESCRIPTION = (
    "由插件 astrbot_plugin_simple_long_memory 自动创建，请勿在知识库管理中删除"
)


@dataclass(frozen=True)
class ConfirmationResult:
    status: str
    event: AstrMessageEvent | None = None


class _ConfirmationSessionFilter:
    """Bind a confirmation session to one UMO and its original sender."""

    def __init__(self, event: AstrMessageEvent, nonce: str = ""):
        self._umo = event.unified_msg_origin
        self._sender_id = str(event.get_sender_id())
        self.nonce = nonce
        self.session_id = (
            f"simple_long_memory:confirmation:{self._umo}:{self._sender_id}"
        )

    @property
    def umo(self) -> str:
        return self._umo

    @property
    def sender_id(self) -> str:
        return self._sender_id

    def filter(self, event: AstrMessageEvent) -> str:
        if (
            not event.is_button_interaction()
            and event.unified_msg_origin == self._umo
            and str(event.get_sender_id()) == self._sender_id
        ):
            return self.session_id
        return f"{self.session_id}:unmatched:{id(self)}"


def _build_confirmation_row(
    event: AstrMessageEvent, nonce: str
) -> Comp.ActionRow | None:
    """为外部 IM 构造 60 秒确认/取消按钮行；ChatUI 不附加按钮。"""
    if _chatui_view_supported(event):
        return None
    data = {
        "sender_id": str(event.get_sender_id()),
        "umo": event.unified_msg_origin,
        "nonce": nonce,
    }
    return Comp.ActionRow(
        buttons=[
            Comp.Button(
                id="simple_long_memory:confirm",
                label="确认执行",
                action=Comp.Button.CallbackAction(data=data),
                style=Comp.Button.Style.DANGER,
            ),
            Comp.Button(
                id="simple_long_memory:cancel",
                label="取消",
                action=Comp.Button.CallbackAction(data=dict(data)),
                style=Comp.Button.Style.DEFAULT,
            ),
        ],
        action_timeout=CONFIRMATION_TIMEOUT_SECONDS,
        fallback_text=(
            f"请原发送者（{data['sender_id']}）在原会话 "
            f"{CONFIRMATION_TIMEOUT_SECONDS} 秒内回复“确认”执行，或回复“取消”放弃。"
        ),
    )


@contextmanager
def _confirmation_session(
    event: AstrMessageEvent,
    waiters: set[SessionWaiter],
    *,
    text: str,
    timeout: int = CONFIRMATION_TIMEOUT_SECONDS,
    nonce: str | None = None,
) -> Iterator[tuple[Any | None, Callable[[], Awaitable[ConfirmationResult]]]]:
    """登记确认会话并返回待发送提示与等待函数，退出时同步撤销等待器。"""
    session_filter = _ConfirmationSessionFilter(
        event, nonce=secrets.token_hex(12) if nonce is None else nonce
    )
    if any(waiter.session_id == session_filter.session_id for waiter in waiters):

        async def busy_wait() -> ConfirmationResult:
            return ConfirmationResult("busy")

        yield None, busy_wait
        return

    waiter = SessionWaiter(session_filter, session_filter.session_id, False)
    result: ConfirmationResult | None = None

    async def handle(controller: SessionController, incoming: AstrMessageEvent) -> None:
        nonlocal result
        if (
            incoming.unified_msg_origin != session_filter.umo
            or str(incoming.get_sender_id()) != session_filter.sender_id
        ):
            return
        if incoming.is_button_interaction():
            interaction = incoming.get_button_interaction()
            data = interaction.data if interaction is not None else None
            action_id = interaction.action_id if interaction is not None else ""
            if (
                action_id
                not in {"simple_long_memory:confirm", "simple_long_memory:cancel"}
                or not isinstance(data, dict)
                or data.get("nonce") != session_filter.nonce
            ):
                return
            status = (
                "confirmed"
                if action_id == "simple_long_memory:confirm"
                else "cancelled"
            )
            result = ConfirmationResult(status, incoming)
            controller.stop()
            return
        text_in = (incoming.message_str or "").strip()
        if text_in == CONFIRMATION_WORD:
            result = ConfirmationResult("confirmed", incoming)
            controller.stop()
            return
        if text_in in CONFIRMATION_CANCEL_WORDS:
            result = ConfirmationResult("cancelled", incoming)
            controller.stop()
            return
        await incoming.send(incoming.plain_result("请输入“确认”执行，发送“取消”放弃。"))

    async def wait() -> ConfirmationResult:
        try:
            await future
        except TimeoutError:
            return ConfirmationResult("timeout")
        return result or ConfirmationResult("cancelled")

    row = _build_confirmation_row(event, session_filter.nonce)
    prompt = (
        event.plain_result(text)
        if row is None
        else event.chain_result([Comp.Plain(text), row])
    )
    waiters.add(waiter)
    future = waiter.start_wait(handle, timeout=timeout)
    try:
        yield prompt, wait
    finally:
        waiter.close()
        waiters.discard(waiter)


async def _wait_for_confirmation(
    event: AstrMessageEvent,
    waiters: set[SessionWaiter],
    *,
    timeout: int = CONFIRMATION_TIMEOUT_SECONDS,
    nonce: str = "",
) -> ConfirmationResult:
    """Wait for an exact confirmation message or button from the original sender."""
    with _confirmation_session(
        event, waiters, text="", timeout=timeout, nonce=nonce
    ) as (_prompt, wait):
        return await wait()


@dataclass(frozen=True)
class ChoiceResult:
    """序号选择结果。"""

    status: str
    event: AstrMessageEvent | None = None
    index: int = 0


async def _wait_for_choice(
    event: AstrMessageEvent,
    waiters: set[SessionWaiter],
    count: int,
    *,
    timeout: int = CONFIRMATION_TIMEOUT_SECONDS,
) -> ChoiceResult:
    """等待原发送者回复 1-count 的序号。"""
    session_filter = _ConfirmationSessionFilter(event)
    if any(waiter.session_id == session_filter.session_id for waiter in waiters):
        return ChoiceResult("busy")

    waiter = SessionWaiter(session_filter, session_filter.session_id, False)
    waiters.add(waiter)
    result: ChoiceResult | None = None

    async def handle(controller: SessionController, incoming: AstrMessageEvent) -> None:
        nonlocal result
        text = (incoming.message_str or "").strip()
        if text in CONFIRMATION_CANCEL_WORDS:
            result = ChoiceResult("cancelled", incoming)
            controller.stop()
            return
        if text.isdigit() and 1 <= int(text) <= count:
            result = ChoiceResult("selected", incoming, int(text))
            controller.stop()
            return
        await incoming.send(
            incoming.plain_result(f"请输入 1-{count} 的序号，发送“取消”放弃。")
        )

    try:
        await waiter.register_wait(handle, timeout=timeout)
    except TimeoutError:
        return ChoiceResult("timeout")
    finally:
        waiters.discard(waiter)
    return result or ChoiceResult("cancelled")


def _list_embedding_providers(context: Any) -> list[dict[str, Any]]:
    """列出已加载的嵌入提供商，按提供商 ID 排序。"""
    from astrbot.api.provider import ProviderType

    manager = getattr(context, "provider_manager", None)
    if manager is None:
        return []
    providers: list[dict[str, Any]] = []
    for instance in manager.inst_map.values():
        try:
            meta = instance.meta()
        except Exception as e:
            logger.debug(f"[简单长期记忆] 读取提供商信息失败: {e}")
            continue
        if meta.provider_type != ProviderType.EMBEDDING:
            continue
        providers.append(
            {
                "id": str(meta.id),
                "model": str(meta.model or meta.id),
                "dim": int(instance.get_dim()),
                "instance": instance,
            }
        )
    providers.sort(key=lambda item: item["id"])
    return providers


async def _preflight_embedding(provider: dict[str, Any]) -> tuple[bool, str]:
    """调用一次嵌入接口，校验可用性与实际维度。"""
    model = provider["model"]
    try:
        vector = await provider["instance"].get_embedding("ping")
    except Exception as e:
        return False, f"嵌入模型 {model} 不可用: {type(e).__name__}: {e}"
    actual = len(vector or [])
    configured = provider["dim"]
    if actual != configured:
        return False, (
            f"嵌入模型 {model} 返回 {actual} 维，与配置的 {configured} 维不一致，"
            "请先修正该提供商的嵌入维度或维度发送模式"
        )
    return True, ""


ADMIN_MANAGED_SCOPES = {
    MemoryScope.GLOBAL,
    MemoryScope.PERSONAL,
    MemoryScope.GROUP,
    MemoryScope.CONVERSATION,
}
ADMIN_SCOPE_OWNER_FIELDS = {
    MemoryScope.PERSONAL: "owner_user_id",
    MemoryScope.GROUP: "owner_session_id",
    MemoryScope.CONVERSATION: "umo",
}


def _format_admin_removal_preview(
    uri: str,
    scope: str,
    owner_id: str,
    preview: dict[str, Any],
    confirmation_code: str,
    owner_field: str = "",
) -> str:
    """渲染管理员记忆删除预览，不输出完整正文。"""
    records = preview.get("records", [])
    lines = [
        "[Administrator memory removal confirmation]",
        f"URI: {uri}",
        f"Scope: {scope}",
        f"Owner: {owner_id or 'global'}",
        f"Matching active records: {preview.get('count', 0)}",
    ]
    for index, record in enumerate(records[:10], start=1):
        lines.append(
            f"{index}. len={record.get('content_len', 0)}, "
            f"sha256={record.get('content_sha256', '')}, "
            f"preview={record.get('preview', '')}"
        )
    if len(records) > 10:
        lines.append(f"... {len(records) - 10} more matching records")
    target_args = f"uri='{uri}', scope='{scope}'"
    if owner_field:
        target_args += f", owner_id='{owner_id}'"
    lines.append(
        "No deletion has occurred. To confirm the exact current records, call "
        f"memory_admin_mutate(action='delete', {target_args}, confirm='{confirmation_code}')."
    )
    return "\n".join(lines)


def _render_cmd_prefix(prefix: str) -> str:
    return prefix or "/"


def _parse_command_args(event: AstrMessageEvent, full_cmd: str) -> str:
    """从 event.message_str 提取命令名之后的原始参数文本，保留引号内空白。

    AstrBot 在进入 handler 前已剥离 wake prefix（如 /），
    因此 event.message_str 实际格式为 "memory list 1" 而非 "/memory list 1"。
    逐词剥离命令名并跳过词间空白，不折叠参数或引号内的空白。
    """
    msg = event.message_str.strip()
    for token in full_cmd.split():
        if not msg.startswith(token) or (
            len(msg) > len(token) and not msg[len(token)].isspace()
        ):
            return msg
        msg = msg[len(token) :].lstrip()
    return msg


def _parse_memory_flags(args_text: str) -> dict[str, Any]:
    """解析 --all / --user <id> / --to <name> / --clear-cache 等标志

    Returns:
        {"all": bool, "user": str, "to": str, "clear_cache": bool,
         "clean_source": str, "drop_source": str,
         "positional": str, "user_missing_value": bool,
         "to_missing_value": bool, "unknown_flags": list[str]}
    """
    result: dict[str, Any] = {
        "all": False,
        "user": "",
        "to": "",
        "clean_source": "",
        "drop_source": "",
        "clear_cache": False,
        "positional": "",
        "user_missing_value": False,
        "to_missing_value": False,
        "clean_source_missing_value": False,
        "drop_source_missing_value": False,
        "parse_error": "",
        "unknown_flags": [],
    }
    try:
        tokens = shlex.split(args_text)
    except ValueError as e:
        result["parse_error"] = str(e)
        return result
    i = 0
    positional_parts = []
    while i < len(tokens):
        token = tokens[i]
        if token == "--all":
            result["all"] = True
        elif token == "--user":
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                i += 1
                result["user"] = tokens[i]
            else:
                result["user_missing_value"] = True
        elif token == "--to":
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                i += 1
                result["to"] = tokens[i]
            else:
                result["to_missing_value"] = True
        elif token == "--clear-cache":
            result["clear_cache"] = True
        elif token == "--clean-source":
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                i += 1
                result["clean_source"] = tokens[i]
            else:
                result["clean_source_missing_value"] = True
        elif token == "--drop-source":
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                i += 1
                result["drop_source"] = tokens[i]
            else:
                result["drop_source_missing_value"] = True
        elif token.startswith("--"):
            result["unknown_flags"].append(token)
        else:
            positional_parts.append(token)
        i += 1
    result["positional"] = " ".join(positional_parts).strip()
    return result


_MEMORY_QUERY_VALUE_OPTIONS = frozenset({"--user", "--scope", "--domain"})
_MEMORY_QUERY_FLAG_OPTIONS = frozenset({"--all", "--deprecated"})
_MEMORY_ADD_VALUE_OPTIONS = frozenset(
    {"--scope", "--type", "--importance", "--user", "--disclosure"}
)
_MEMORY_EDIT_VALUE_OPTIONS = frozenset(
    {"--content", "--disclosure", "--importance", "--scope", "--domain"}
)


def _parse_strict_options(
    args_text: str,
    *,
    value_options: frozenset[str] = frozenset(),
    flag_options: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], str | None]:
    """用 shlex 解析参数，拒绝重复、空值和未声明选项。"""
    try:
        tokens = shlex.split(args_text)
    except ValueError as exc:
        return {}, f"参数解析失败: {exc}"
    options: dict[str, Any] = {}
    positional: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.startswith("--"):
            if token not in value_options and token not in flag_options:
                return {}, f"未知参数: {token}"
            if token in options:
                return {}, f"重复参数: {token}"
            if token in value_options:
                if i + 1 >= len(tokens) or tokens[i + 1].startswith("--"):
                    return {}, f"{token} 需要指定值"
                value = tokens[i + 1].strip()
                if not value:
                    return {}, f"{token} 的值不能为空"
                options[token] = value
                i += 1
            else:
                options[token] = True
        else:
            positional.append(token)
        i += 1
    return {"options": options, "positional": " ".join(positional).strip()}, None


def _strict_str(value: Any, name: str) -> tuple[str | None, str | None]:
    """严格校验工具字符串参数，拒绝非字符串与纯空白值。"""
    if not isinstance(value, str):
        return None, f"Error: {name} must be a string, got '{type(value).__name__}'"
    if value and not value.strip():
        return None, f"Error: {name} is required"
    return value.strip(), None


def _parse_importance(raw: str | None) -> tuple[int | None, str | None]:
    """严格解析 1..5 整数重要度。"""
    if raw is None:
        return None, None
    text = raw.strip()
    try:
        value = int(text)
    except ValueError:
        return None, f"重要度必须是 1 到 5 的整数，收到 '{raw}'"
    if str(value) != text or not 1 <= value <= 5:
        return None, f"重要度必须是 1 到 5 的整数，收到 '{raw}'"
    return value, None


def _format_option_args(options: dict[str, Any]) -> str:
    parts = [
        f"{flag} {shlex.quote(value)}"
        for flag, value in options.items()
        if isinstance(value, str)
    ]
    parts.extend(flag for flag, value in options.items() if value is True)
    return " ".join(parts)


def _normalize_query_user_id(event: AstrMessageEvent, raw_user: str) -> str:
    """把当前平台原始 ID 规范为归属 ID；仅识别完整当前前缀，不跨实例路由。"""
    platform_id = event.get_platform_id()
    raw_id = _current_platform_raw_id(platform_id, raw_user, "用户 ID")
    return build_user_id(platform_id, raw_id)


def _parse_memory_query_args(
    event: AstrMessageEvent, full_cmd: str
) -> tuple[dict[str, Any], str | None]:
    """解析 list/search 管理过滤项；任一管理过滤都要求管理员权限。"""
    parsed, err = _parse_strict_options(
        _parse_command_args(event, full_cmd),
        value_options=_MEMORY_QUERY_VALUE_OPTIONS,
        flag_options=_MEMORY_QUERY_FLAG_OPTIONS,
    )
    if err:
        return {}, err
    options = parsed["options"]
    all_users = bool(options.get("--all", False))
    if all_users and not event.is_admin():
        return {}, "--all 标志需要管理员权限"
    has_admin_filter = any(
        key in options for key in ("--user", "--scope", "--domain", "--deprecated")
    )
    if has_admin_filter and not event.is_admin():
        return {}, "该操作需要管理员权限"
    filters: dict[str, Any] = {}
    if "--scope" in options:
        scope = options["--scope"].lower()
        if scope not in ADMIN_MANAGED_SCOPES:
            valid = ", ".join(sorted(ADMIN_MANAGED_SCOPES))
            return {}, f"无效作用域: {options['--scope']}（合法值: {valid}）"
        filters["memory_scope"] = scope
    if "--domain" in options:
        domain = options["--domain"].lower()
        if domain not in VALID_TOOL_DOMAINS:
            valid = ", ".join(sorted(VALID_TOOL_DOMAINS))
            return {}, f"无效域: {options['--domain']}（合法值: {valid}）"
        filters["domain"] = domain
    if "--user" in options:
        try:
            filters["owner_user_id"] = _normalize_query_user_id(
                event, options["--user"]
            )
        except ValueError as exc:
            return {}, str(exc)
    if options.get("--deprecated"):
        filters["deprecated"] = True
    return (
        {
            "all_users": all_users,
            "has_admin_filter": has_admin_filter,
            "filters": filters,
            "filter_args": _format_option_args(options),
            "positional": parsed["positional"],
        },
        None,
    )


def _format_memory_detail(detail: dict[str, Any]) -> str:
    """把 get_memory_detail 结果渲染为完整正文、元数据与双向一跳关联。"""
    memory = detail["memory"]
    raw_meta = memory.get("metadata") or {}
    meta = MemoryMetadata.from_dict(raw_meta)
    lines = [
        "[记忆详情]",
        f"  URI: {meta.uri}",
        f"  状态: {'已废弃' if meta.deprecated else '活跃'}",
        f"  类型: {raw_meta.get('memory_type') or meta.memory_type}",
        f"  废弃时间: {raw_meta.get('deprecated_at') or 'N/A'}",
        f"  作用域: {meta.memory_scope}",
        f"  域: {meta.domain or 'unknown'}",
        f"  归属: {memory_owner_label(meta)}",
        f"  重要度: {meta.importance}",
        f"  召回次数: {meta.recall_count}",
        f"  触发条件: {meta.disclosure or '无'}",
        f"  创建时间: {raw_meta.get('created_at') or 'N/A'}",
        f"  更新时间: {raw_meta.get('updated_at') or 'N/A'}",
        f"  最后召回: {raw_meta.get('last_recalled_at') or 'N/A'}",
        f"  正文:\n{memory.get('content') or ''}",
    ]
    for title, key in (("出边关联", "outgoing"), ("入边关联", "incoming")):
        lines.append(f"{title}:")
        edges = detail[key]
        if not edges:
            lines.append("  无")
        for edge in edges:
            line = (
                f"  - {edge['peer_uri']} | {edge['relation_type']}"
                f" | 置信度: {edge['confidence']:.2f}"
            )
            if edge["peer_deprecated"]:
                line += " | 已废弃"
            if edge["reason"]:
                line += f" | {edge['reason']}"
            lines.append(line)
    return "\n".join(lines)


def _ensure_initialized(memory_mgr: MemoryManager | None) -> str | None:
    """检查记忆管理器是否就绪，返回错误消息或 None"""
    if not memory_mgr:
        return "长期记忆插件未正确初始化，请检查配置"
    return None


def _get_confirmation_waiters(plugin: Any) -> set[SessionWaiter]:
    waiters = getattr(plugin, "_confirmation_waiters", None)
    if waiters is None:
        waiters = set()
        setattr(plugin, "_confirmation_waiters", waiters)
    return waiters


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
    """核心消费过唤醒前缀或原生标记为命令的轮次视为命令调用。

    唤醒检查阶段消费斜杠前缀后 message_str 不再带 "/"，需要靠
    _consumed_wake_prefix 标记识别；Discord 等平台另有原生 is_slash_command。
    """
    is_slash_command = getattr(event, "is_slash_command", None)
    if callable(is_slash_command):
        try:
            if is_slash_command():
                return True
        except Exception:
            pass
    try:
        return bool(event.get_extra("_consumed_wake_prefix"))
    except Exception:
        return False


def _build_inbox_user_text(
    initial: str, turn_messages: list[tuple[str, str]], group: bool
) -> str:
    """群内追加输入不继承首条消息的作者标签。"""
    parts = [initial.strip()] if initial.strip() else []
    for role, text in turn_messages:
        if role == "user":
            parts.append(f"[用户]: {text}" if group else text)
    return "\n".join(parts)


def authorize_memory_mutation(
    event: AstrMessageEvent,
    *,
    target_user_id: str | None = None,
    all_users: bool = False,
) -> str | None:
    """校验记忆修改目标，普通用户只能操作自己的记忆。"""
    if all_users and not event.is_admin():
        return "该操作需要管理员权限"
    if event.is_admin() or not target_user_id:
        return None
    current_user_id = build_user_id(event.get_platform_id(), event.get_sender_id())
    if target_user_id != current_user_id:
        return "普通用户只能修改自己的记忆"
    return None


def _validate_command(
    event: AstrMessageEvent,
    args: dict[str, Any],
    *,
    cmd_name: str,
    require_admin: bool = False,
    allow_all: bool = False,
    allow_user: bool = False,
    allow_to: bool = False,
    allow_clean_source: bool = False,
    allow_drop_source: bool = False,
    allow_clear_cache: bool = False,
    allow_positional: bool = True,
) -> str | None:
    """统一的命令参数校验，返回首个错误消息或 None。

    校验顺序与原各命令保持一致：未知 flag → user 缺值 → to 缺值 →
    各 flag 是否被允许 → positional → 管理员权限 → --all 管理员权限。
    """
    if args["unknown_flags"]:
        return f"未知参数: {', '.join(args['unknown_flags'])}"
    if args["parse_error"]:
        return f"参数解析失败: {args['parse_error']}"
    if args["user_missing_value"]:
        return "--user 需要指定用户 ID"
    if args["to_missing_value"]:
        if not allow_to:
            return f"{cmd_name} 命令不支持 --to 参数"
        return "需要指定知识库名称，用法: /memory rebuild --to <知识库名>"
    if not allow_user and args["user"]:
        return f"{cmd_name} 命令不支持 --user 参数"
    if not allow_to and args["to"]:
        return f"{cmd_name} 命令不支持 --to 参数"
    if args["clean_source_missing_value"]:
        if not allow_clean_source:
            return f"{cmd_name} 命令不支持 --clean-source 参数"
        return "需要指定旧知识库名称，用法: /memory rebuild --clean-source <旧知识库名>"
    if args["drop_source_missing_value"]:
        if not allow_drop_source:
            return f"{cmd_name} 命令不支持 --drop-source 参数"
        return "需要指定旧知识库名称，用法: /memory rebuild --drop-source <旧知识库名>"
    if not allow_clean_source and args["clean_source"]:
        return f"{cmd_name} 命令不支持 --clean-source 参数"
    if not allow_drop_source and args["drop_source"]:
        return f"{cmd_name} 命令不支持 --drop-source 参数"
    if not allow_clear_cache and args["clear_cache"]:
        return f"{cmd_name} 命令不支持 --clear-cache 参数"
    if not allow_all and args["all"]:
        return f"{cmd_name} 命令不支持 --all 参数"
    if not allow_positional and args["positional"]:
        return f"未知参数: {args['positional']}"
    if require_admin and not event.is_admin():
        return "该操作需要管理员权限"
    if args["all"] and not event.is_admin():
        return "--all 标志需要管理员权限"
    return None


def _chatui_view_supported(event: AstrMessageEvent) -> bool:
    """当前平台是否支持 ChatUI 交互视图。"""
    return bool(getattr(event.platform_meta, "support_ui_interaction", False))


MEMORY_BROWSER_VIEW_NAME = "memory_browser"
MEMORY_EDITOR_VIEW_NAME = "memory_editor"
MEMORY_BROWSER_PAGE_SIZE = 10
MEMORY_RECALL_BROWSE_LIMIT = 100
_MEMORY_LIST_QUERY_KEYS = frozenset(
    {"query", "page", "all_users", "scope", "domain", "user_id", "deprecated"}
)
_MEMORY_SAVE_KEYS = frozenset(
    {"uri", "content", "disclosure", "importance", "scope", "domain", "owner_id"}
)


class _ChatUIBareMemoryGroupFilter(filter.CustomFilter):
    """ChatUI 裸 /memory 跳过指令组帮助，交由独立 handler 打开浏览卡片。"""

    def filter(self, event: AstrMessageEvent, cfg: AstrBotConfig) -> bool:
        if not event.is_at_or_wake_command or not _chatui_view_supported(event):
            return True
        return re.sub(r"\s+", " ", event.get_message_str().strip()) != "memory"


class _ChatUIBareMemoryCommandFilter(filter.CustomFilter):
    """仅匹配支持 ChatUI 交互的平台上的裸 /memory 命令。"""

    def filter(self, event: AstrMessageEvent, cfg: AstrBotConfig) -> bool:
        if not event.is_at_or_wake_command or not _chatui_view_supported(event):
            return False
        return re.sub(r"\s+", " ", event.get_message_str().strip()) == "memory"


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


def _snapshot_version(snapshot: dict[str, Any]) -> int:
    version = snapshot.get("version")
    if type(version) is not int or version < 1:
        raise ValueError("当前编辑快照缺少有效版本，请重新打开记忆")
    return version


def _memory_browser_item(memory: dict[str, Any]) -> dict[str, Any]:
    """将记忆记录投影为浏览卡片白名单字段。"""
    meta = MemoryMetadata.from_dict(memory.get("metadata") or {})
    content = str(memory.get("content") or meta.memory_content or "").strip()
    if not content:
        for line in str(memory.get("text") or "").splitlines():
            if line.startswith("memory: "):
                content = line.removeprefix("memory: ").strip()
                break
        else:
            content = str(memory.get("text") or "")
    try:
        importance = max(1, min(5, int(meta.importance)))
    except (TypeError, ValueError):
        importance = 3
    return {
        "uri": meta.uri,
        "content": content,
        "scope": meta.memory_scope,
        "domain": meta.domain or "unknown",
        "importance": importance,
        "deprecated": bool(meta.deprecated),
        "owner": memory_owner_label(meta),
    }


def _memory_editor_unavailable_data(
    admin: bool,
    uri: str,
    *,
    notice: str = "",
    error: str = "",
    deleted: bool = False,
) -> dict[str, Any]:
    """已删除或失权时的安全工作台数据，不回传旧快照正文或草稿。"""
    return {
        "admin": admin,
        "uri": uri,
        "content": "",
        "disclosure": "",
        "importance": 3,
        "scope": MemoryScope.PERSONAL,
        "domain": "facts",
        "owner": "",
        "owner_id": "",
        "deprecated": False,
        "can_edit": False,
        "can_manage": False,
        "deleted": deleted,
        "version": 0,
        "links": [],
        "notice": notice,
        "error": error,
    }


def _format_memory_browser_text(data: dict[str, Any]) -> str:
    """生成浏览卡片的纯文本回退。"""
    header = f"记忆浏览：第 {data['page']} 页，共 {data['total']} 条"
    if data.get("query"):
        header += f"，关键词: {data['query']}"
    lines = [header]
    if data.get("error"):
        lines.append(f"错误: {data['error']}")
    if not data.get("items"):
        lines.append("暂无记忆")
    for item in data.get("items", []):
        preview = item["content"][:100] + ("..." if len(item["content"]) > 100 else "")
        lines.append(f"- [{item['uri']}] {preview}")
    return "\n".join(lines)


def _format_memory_editor_text(data: dict[str, Any]) -> str:
    """生成编辑工作台的纯文本回退。"""
    if data.get("error") and not data.get("content") and not data.get("uri"):
        return f"记忆表单：{data['error']}"
    if data.get("deleted"):
        status = "已删除"
    elif data.get("deprecated"):
        status = "已废弃"
    else:
        status = "活跃"
    lines = [
        "[记忆新建]" if not data.get("uri") else "[记忆详情]",
        f"URI: {data.get('uri') or '(未保存)'}",
        f"状态: {status}",
        f"作用域: {data.get('scope')}",
        f"域: {data.get('domain')}",
        f"归属: {data.get('owner') or 'unknown'}",
        f"重要度: {data.get('importance', 3)}",
        f"正文:\n{data.get('content') or ''}",
    ]
    if data.get("error"):
        lines.append(f"错误: {data['error']}")
    return "\n".join(lines)


def _next_review_selection(
    pending_before: list[dict[str, Any]],
    target_id: int,
    pending_after: list[dict[str, Any]],
    *,
    keep_target: bool = False,
) -> int | None:
    """计算裁决后工作台应自动定位的下一条待审 ID。"""
    if keep_target and any(q.get("id") == target_id for q in pending_after):
        return target_id
    if not pending_after:
        return None
    before_index = next(
        (idx for idx, item in enumerate(pending_before) if item.get("id") == target_id),
        0,
    )
    next_index = min(before_index, len(pending_after) - 1)
    return pending_after[next_index].get("id")


class MemoryPlugin(Star):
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
        self._startup_recovery_lock = asyncio.Lock()
        self._startup_recovered = False
        self._memory_gate: MemoryGate | None = None

    async def initialize(self):
        """插件初始化：校验配置，并尝试立即连接 KB（重载场景）"""
        try:
            self.memory_mgr = MemoryManager(
                kb_mgr=self.context.kb_manager,
                config=self.config,
                kv_put=self.put_kv_data,
                kv_get=self.get_kv_data,
                kv_delete=self.delete_kv_data,
            )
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

    async def terminate(self):
        """插件销毁"""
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
        cid = getattr(request.conversation, "cid", None) if request else None
        if not cid:
            cid = await self._get_current_conversation_id(event.unified_msg_origin)
        prompt = (request.prompt if request else event.message_str) or ""
        return {
            "prompt": prompt[: self.MAX_SNAPSHOT_CHARS],
            "sender_id": event.get_sender_id() or "",
            "cid": cid,
            "umo": event.unified_msg_origin,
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
        remaining = dict.fromkeys(("user", "assistant"), self.MAX_SNAPSHOT_CHARS)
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

    # ==================== JSON 解析辅助 ====================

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

    # ==================== 检索优化 ====================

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

    # ==================== LLM 钩子 ====================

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
        if not self.memory_mgr or getattr(event, "_is_maintenance_internal", False):
            return
        is_wakeup = _is_wakeup_event(event)
        if (
            not is_wakeup
            and (self._realtime_interval() or self._inbox_collection_active())
            and not _is_agent_managed_event(self, event)
        ):
            source = await self._turn_source(event, request)
            _set_pending_event_snapshot(self, event, source)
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
        if not self.memory_mgr:
            return
        if not (self._realtime_interval() or self._inbox_collection_active()):
            return
        if _is_wakeup_event(event) or getattr(event, "_is_maintenance_internal", False):
            return
        _mark_agent_managed_event(self, event)
        if _is_subagent_run(run_context):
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
            cid = await get_curr(umo)
        except Exception as e:
            logger.debug(
                "[简单长期记忆] 读取当前会话 cid 失败: error_type=%s", type(e).__name__
            )
            return None
        return str(cid or "")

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
        cid = source["cid"]
        if not parsed.is_valid or source["umo"] != umo or cid is None:
            return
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
        parsed = UMOInfo.parse(event.unified_msg_origin)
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
                memories = await self._extract_realtime_candidates(
                    provider, prompt, parsed.session_type
                )
                plan = {
                    "gate": [
                        {**mem, "extraction_id": f"realtime:{batch.key}:{i}"}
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
            source = _MaintenanceEvent(
                event.unified_msg_origin, batch.snapshots[-1]["sender_id"]
            )
            while plan["store"]:
                await self._store_realtime_candidate(source, senders, plan["store"][0])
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
        self, event: _MaintenanceEvent, senders: list[str], mem: dict
    ) -> None:
        scope = mem["scope"]
        owners = []
        if scope == MemoryScope.PERSONAL:
            try:
                owners = validate_owner_ids(mem["subjects"], senders)
            except ValueError:
                logger.warning("[简单长期记忆] 自动提取拒绝个人记忆: untrusted_subject")
                return
        await self.memory_mgr.store_memory(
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
            extra_metadata={"extraction_id": mem["extraction_id"]},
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

    # ==================== 用户命令 ====================

    @filter.custom_filter(_ChatUIBareMemoryGroupFilter)
    @filter.command_group("memory")
    def memory_group(self):
        """记忆管理指令组"""
        pass

    @filter.custom_filter(_ChatUIBareMemoryCommandFilter)
    async def cmd_memory_browser(self, event: AstrMessageEvent):
        """ChatUI 裸 /memory 打开记忆浏览卡片。"""
        if err := _ensure_initialized(self.memory_mgr):
            yield event.plain_result(err)
            return
        try:
            data = await self._query_memory_browser_page(event)
        except (KBNotReadyError, ValueError, PermissionError) as exc:
            yield event.plain_result(str(exc))
            return
        yield event.view_result(
            name=MEMORY_BROWSER_VIEW_NAME,
            data=data,
            text=_format_memory_browser_text(data),
            title="记忆浏览",
        )

    @memory_group.command("list")
    async def cmd_list(self, event: AstrMessageEvent):
        """列出记忆 /memory list [--all] [页码]；管理员可加 --user/--scope/--domain/--deprecated"""
        if err := _ensure_initialized(self.memory_mgr):
            yield event.plain_result(err)
            return
        spec, err = _parse_memory_query_args(event, "memory list")
        if err:
            yield event.plain_result(err)
            return
        page = 1
        positional = spec["positional"]
        if positional:
            try:
                page = int(positional)
            except ValueError:
                yield event.plain_result("页码必须是正整数")
                return
            if page < 1:
                yield event.plain_result("页码必须是正整数")
                return
        page_size = 10
        memories, total, truncated = await self._fetch_memory_page(
            event,
            page=page,
            all_users=spec["all_users"],
            filters=spec["filters"] if spec["has_admin_filter"] else None,
        )
        if _chatui_view_supported(event):
            data = self._build_memory_browser_data(
                event,
                memories,
                page=page,
                total=total,
                truncated=truncated,
                all_users=bool(spec["all_users"] or spec["has_admin_filter"]),
                filters=spec["filters"],
            )
            yield event.view_result(
                name=MEMORY_BROWSER_VIEW_NAME,
                data=data,
                text=_format_memory_browser_text(data),
                title="记忆浏览",
            )
            return
        text = self._render_memory_list_page(
            event,
            memories,
            page=page,
            total=total,
            truncated=truncated,
            all_users=spec["all_users"],
            has_admin_filter=spec["has_admin_filter"],
            filter_args=spec["filter_args"],
            page_size=page_size,
        )
        row = self._build_list_page_row(
            event,
            page=page,
            total=total,
            all_users=spec["all_users"],
            filters=spec["filters"] if spec["has_admin_filter"] else {},
            filter_args=spec["filter_args"],
            page_size=page_size,
        )
        yield event.chain_result(
            [Comp.Plain(text), *([row] if row is not None else [])]
        )

    def _render_memory_list_page(
        self,
        event: AstrMessageEvent,
        memories: list[dict[str, Any]],
        *,
        page: int,
        total: int,
        truncated: bool,
        all_users: bool,
        has_admin_filter: bool,
        filter_args: str = "",
        page_size: int = MEMORY_BROWSER_PAGE_SIZE,
    ) -> str:
        """渲染外部 IM 列表页文本，与原 /memory list 输出保持一致。"""
        cmd_prefix = self._get_cmd_prefix(event.unified_msg_origin)
        if has_admin_filter:
            result = format_memory_for_user(
                memories,
                page=page,
                total=total,
                page_size=page_size,
                cmd_prefix=cmd_prefix,
                filter_args=filter_args,
                management=True,
            )
            return f"[管理记忆]\n{result}"
        scope = "全局" if all_users else "个人"
        result = format_memory_for_user(
            memories,
            page=page,
            total=total,
            page_size=page_size,
            all_mode=all_users,
            cmd_prefix=cmd_prefix,
        )
        if truncated:
            result += (
                "\n\n提示: 群聊可见记忆较多，当前总数受扫描上限影响，可能还有更多记录。"
            )
        return f"[{scope}记忆]\n{result}"

    def _build_list_page_row(
        self,
        event: AstrMessageEvent,
        *,
        page: int,
        total: int,
        all_users: bool,
        filters: dict[str, Any],
        filter_args: str = "",
        page_size: int = MEMORY_BROWSER_PAGE_SIZE,
    ) -> Comp.ActionRow | None:
        """为外部 IM 列表构造上一页/下一页按钮；仅一页时返回 None。"""
        total_pages = max(1, math.ceil(total / page_size))
        if total_pages <= 1 or page > total_pages:
            return None
        prefix = _render_cmd_prefix(self._get_cmd_prefix(event.unified_msg_origin))
        base_data = {
            "sender_id": str(event.get_sender_id()),
            "umo": event.unified_msg_origin,
            "all_users": all_users,
            "filters": filters,
        }
        buttons: list[Comp.Button] = []
        fallback_lines: list[str] = []
        for label, target_page in (
            ("上一页", page - 1),
            ("下一页", page + 1),
        ):
            if not 1 <= target_page <= total_pages:
                continue
            buttons.append(
                Comp.Button(
                    id="simple_long_memory:list_page",
                    label=label,
                    action=Comp.Button.CallbackAction(
                        data={**base_data, "page": target_page}
                    ),
                    style=Comp.Button.Style.PRIMARY,
                )
            )
            command = " ".join(
                part
                for part in (f"{prefix}memory list", filter_args, str(target_page))
                if part
            )
            fallback_lines.append(f"{label}：{command}")
        if not buttons:
            return None
        return Comp.ActionRow(
            buttons=buttons,
            action_timeout=300,
            fallback_text="\n".join(fallback_lines),
        )

    @staticmethod
    def _parse_list_page_data(
        event: AstrMessageEvent, data: Any
    ) -> tuple[int, bool, dict[str, Any]]:
        """校验外部 IM 分页按钮的发起者、会话与结构化筛选参数。"""
        if not isinstance(data, dict) or set(data) != {
            "sender_id",
            "umo",
            "page",
            "all_users",
            "filters",
        }:
            raise ValueError("无效的分页按钮数据")
        if data.get("sender_id") != str(event.get_sender_id()):
            raise PermissionError("仅原发起者可操作此分页按钮")
        if data.get("umo") != event.unified_msg_origin:
            raise PermissionError("会话已变化，请重新执行 /memory list")
        page = data.get("page")
        all_users = data.get("all_users")
        filters = data.get("filters")
        if not isinstance(page, int) or isinstance(page, bool) or page < 1:
            raise ValueError("页码必须是正整数")
        if not isinstance(all_users, bool) or not isinstance(filters, dict):
            raise ValueError("分页筛选参数无效")
        if set(filters) - {"memory_scope", "domain", "owner_user_id", "deprecated"}:
            raise ValueError("分页筛选参数无效")
        scope = filters.get("memory_scope", "")
        domain = filters.get("domain", "")
        owner = filters.get("owner_user_id", "")
        deprecated = filters.get("deprecated", False)
        if (
            not isinstance(scope, str)
            or not isinstance(domain, str)
            or not isinstance(owner, str)
            or type(deprecated) is not bool
            or (scope and scope not in ADMIN_MANAGED_SCOPES)
            or (domain and domain not in VALID_TOOL_DOMAINS)
        ):
            raise ValueError("分页筛选参数无效")
        return page, all_users, dict(filters)

    @filter.button_action("simple_long_memory:list_page")
    async def memory_list_page_button(self, event: AstrMessageEvent):
        """外部 IM 记忆列表分页回调：复核发起者、会话与管理员权限后查询目标页。"""
        interaction = event.get_button_interaction()
        if interaction is None or _chatui_view_supported(event):
            return
        try:
            page, all_users, filters = self._parse_list_page_data(
                event, interaction.data
            )
            if err := _ensure_initialized(self.memory_mgr):
                raise ValueError(err)
            if (all_users or filters) and not event.is_admin():
                raise PermissionError("该操作需要管理员权限")
        except (ValueError, PermissionError) as exc:
            yield event.plain_result(str(exc))
            return
        memories, total, truncated = await self._fetch_memory_page(
            event, page=page, all_users=all_users, filters=filters or None
        )
        options = {
            **({"--all": True} if all_users else {}),
            **{
                flag: filters[key]
                for key, flag in (
                    ("owner_user_id", "--user"),
                    ("memory_scope", "--scope"),
                    ("domain", "--domain"),
                )
                if filters.get(key)
            },
            **({"--deprecated": True} if filters.get("deprecated") else {}),
        }
        filter_args = _format_option_args(options)
        text = self._render_memory_list_page(
            event,
            memories,
            page=page,
            total=total,
            truncated=truncated,
            all_users=all_users,
            has_admin_filter=bool(filters),
            filter_args=filter_args,
        )
        row = self._build_list_page_row(
            event,
            page=page,
            total=total,
            all_users=all_users,
            filters=filters,
            filter_args=filter_args,
        )
        yield event.chain_result(
            [Comp.Plain(text), *([row] if row is not None else [])]
        )

    @memory_group.command("search")
    async def cmd_search(self, event: AstrMessageEvent):
        """搜索记忆 /memory search [--all] <关键词>；管理员可加 --user/--scope/--domain/--deprecated"""
        if err := _ensure_initialized(self.memory_mgr):
            yield event.plain_result(err)
            return
        spec, err = _parse_memory_query_args(event, "memory search")
        if err:
            yield event.plain_result(err)
            return
        query = spec["positional"]
        if not query and not _chatui_view_supported(event):
            yield event.plain_result("请提供搜索关键词")
            return
        if _chatui_view_supported(event):
            memories, total, truncated = await self._fetch_memory_page(
                event,
                query=query,
                all_users=spec["all_users"],
                filters=spec["filters"] if spec["has_admin_filter"] else None,
            )
            data = self._build_memory_browser_data(
                event,
                memories,
                query=query,
                total=total,
                truncated=truncated,
                all_users=bool(spec["all_users"] or spec["has_admin_filter"]),
                filters=spec["filters"],
            )
            yield event.view_result(
                name=MEMORY_BROWSER_VIEW_NAME,
                data=data,
                text=_format_memory_browser_text(data),
                title="记忆搜索",
            )
            return
        cmd_prefix = self._get_cmd_prefix(event.unified_msg_origin)
        if spec["has_admin_filter"]:
            memories, total = await self.memory_mgr.query_memories_admin(
                event, filters=spec["filters"], page=1, page_size=20, keyword=query
            )
            result = format_memory_for_user(
                memories,
                total=len(memories),
                page_size=max(1, len(memories)),
                cmd_prefix=cmd_prefix,
                management=True,
            )
            if total > len(memories):
                result += f"\n\n提示: 命中 {total} 条，仅显示前 {len(memories)} 条，请补充过滤条件。"
            yield event.plain_result(f"[管理搜索]\n{result}")
            return
        all_users = spec["all_users"]
        memories = await self.memory_mgr.recall_memories(
            event, query, all_users=all_users, source="command_search"
        )
        scope = "全局" if all_users else "个人"
        result = format_memory_for_user(
            memories,
            total=len(memories),
            page_size=max(1, len(memories)),
            cmd_prefix=cmd_prefix,
        )
        yield event.plain_result(f"[{scope}搜索]\n{result}")

    @memory_group.command("show")
    async def cmd_show(self, event: AstrMessageEvent):
        """查看记忆完整详情与双向一跳关联 /memory show <uri>"""
        if err := _ensure_initialized(self.memory_mgr):
            yield event.plain_result(err)
            return
        parsed, err = _parse_strict_options(_parse_command_args(event, "memory show"))
        if err:
            yield event.plain_result(err)
            return
        uri = parsed["positional"]
        if not uri or len(uri.split()) > 1:
            yield event.plain_result("请提供单个记忆 URI，用法: /memory show <uri>")
            return
        detail = await self.memory_mgr.get_memory_detail(event, uri)
        if detail is None:
            yield event.plain_result(f"未找到或无权限查看记忆: {uri}")
            return
        if _chatui_view_supported(event):
            payload = self._memory_editor_detail_payload(event, detail)
            yield event.view_result(
                name=MEMORY_EDITOR_VIEW_NAME,
                data=payload,
                text=_format_memory_detail(detail),
                title="记忆详情",
            )
            return
        text = _format_memory_detail(detail)
        row = self._build_memory_toggle_row(event, detail)
        if row is not None:
            yield event.chain_result([Comp.Plain(text), row])
            return
        yield event.plain_result(text)

    def _build_memory_toggle_row(
        self, event: AstrMessageEvent, detail: dict[str, Any]
    ) -> Comp.ActionRow | None:
        """为外部 IM 记忆详情构造废弃/恢复按钮；无编辑权限时返回 None。"""
        memory = detail["memory"]
        raw_meta = memory.get("metadata") or {}
        if not self.memory_mgr.can_edit_managed_memory(event, raw_meta):
            return None
        uri = str(MemoryMetadata.from_dict(raw_meta).uri or "").strip()
        if not uri:
            return None
        target_deprecated = not bool(raw_meta.get("deprecated", False))
        version = raw_meta.get("version", 1)
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            version = 1
        label = "恢复此记忆" if not target_deprecated else "废弃此记忆"
        prefix = _render_cmd_prefix(self._get_cmd_prefix(event.unified_msg_origin))
        command = (
            f"{prefix}memory restore {uri}"
            if not target_deprecated
            else f"{prefix}memory deprecate {uri}"
        )
        return Comp.ActionRow(
            buttons=[
                Comp.Button(
                    id="simple_long_memory:toggle_deprecated",
                    label=label,
                    action=Comp.Button.CallbackAction(
                        data={
                            "uri": uri,
                            "deprecated": target_deprecated,
                            "version": version,
                            "umo": event.unified_msg_origin,
                            "sender_id": str(event.get_sender_id()),
                        }
                    ),
                    style=(
                        Comp.Button.Style.DEFAULT
                        if not target_deprecated
                        else Comp.Button.Style.DANGER
                    ),
                )
            ],
            action_timeout=120,
            fallback_text=f"{label}：{command}",
        )

    @filter.button_action("simple_long_memory:toggle_deprecated")
    async def memory_toggle_deprecated_button(self, event: AstrMessageEvent):
        """外部 IM 详情按钮回调：复核发起者、会话、权限与版本后废弃或恢复记忆。"""
        interaction = event.get_button_interaction()
        if interaction is None or _chatui_view_supported(event):
            return
        data = interaction.data
        try:
            if not isinstance(data, dict) or set(data) != {
                "uri",
                "deprecated",
                "version",
                "umo",
                "sender_id",
            }:
                raise ValueError("无效的记忆操作按钮数据")
            if data.get("sender_id") != str(event.get_sender_id()):
                raise PermissionError("仅原发起者可操作此按钮")
            if data.get("umo") != event.unified_msg_origin:
                raise PermissionError("会话已变化，请重新执行 /memory show")
            uri = data.get("uri")
            target_deprecated = data.get("deprecated")
            version = data.get("version")
            if (
                not isinstance(uri, str)
                or not uri.strip()
                or not isinstance(target_deprecated, bool)
                or not isinstance(version, int)
                or isinstance(version, bool)
                or version < 1
            ):
                raise ValueError("记忆操作参数无效")
            if err := _ensure_initialized(self.memory_mgr):
                raise ValueError(err)
        except (ValueError, PermissionError) as exc:
            yield event.plain_result(str(exc))
            return
        uri = uri.strip()
        ok, err = await self.memory_mgr.set_managed_deprecated(
            event, uri, target_deprecated, expected_version=version
        )
        if not ok:
            yield event.plain_result(err or "操作失败，请重试")
            return
        notice = "已恢复记忆" if not target_deprecated else "已废弃记忆"
        detail = await self.memory_mgr.get_memory_detail(event, uri)
        if detail is None:
            yield event.plain_result(f"{notice}: {uri}")
            return
        text = f"{notice}: {uri}\n\n{_format_memory_detail(detail)}"
        row = self._build_memory_toggle_row(event, detail)
        yield event.chain_result(
            [Comp.Plain(text), *([row] if row is not None else [])]
        )

    @memory_group.command("add")
    async def cmd_add(self, event: AstrMessageEvent):
        """新增记忆 /memory add <内容> [--scope ... --type ... --importance 1..5 --user ID --disclosure ...]"""
        if err := _ensure_initialized(self.memory_mgr):
            yield event.plain_result(err)
            return
        parsed, err = _parse_strict_options(
            _parse_command_args(event, "memory add"),
            value_options=_MEMORY_ADD_VALUE_OPTIONS,
        )
        if err:
            yield event.plain_result(err)
            return
        options = parsed["options"]
        content = _sanitize_memory_content(parsed["positional"])
        if not content and not _chatui_view_supported(event):
            yield event.plain_result("请提供记忆内容")
            return
        scope = options.get("--scope", MemoryScope.PERSONAL).lower()
        if scope not in ADMIN_MANAGED_SCOPES:
            valid = ", ".join(sorted(ADMIN_MANAGED_SCOPES))
            yield event.plain_result(f"无效作用域: {scope}（合法值: {valid}）")
            return
        if scope != MemoryScope.PERSONAL and not event.is_admin():
            yield event.plain_result("该操作需要管理员权限")
            return
        if "--user" in options and (
            not event.is_admin() or scope != MemoryScope.PERSONAL
        ):
            yield event.plain_result("--user 仅支持管理员新增 personal 记忆")
            return
        mem_type = options.get("--type", "fact").lower()
        if mem_type not in ALLOWED_MEMORY_TYPES:
            valid = ", ".join(sorted(ALLOWED_MEMORY_TYPES))
            yield event.plain_result(f"无效类型: {mem_type}（合法值: {valid}）")
            return
        importance, err = _parse_importance(options.get("--importance"))
        if err:
            yield event.plain_result(err)
            return
        disclosure = _sanitize_memory_content(options.get("--disclosure", ""))[:200]
        if _chatui_view_supported(event):
            form = await self._build_memory_editor_payload(
                event,
                draft={
                    "content": content,
                    "disclosure": disclosure,
                    "importance": importance,
                    "scope": scope,
                    "domain": normalize_domain(mem_type),
                    "owner_id": options.get("--user", ""),
                },
            )
            yield event.view_result(
                name=MEMORY_EDITOR_VIEW_NAME,
                data=form,
                text=_format_memory_editor_text(form),
                title="新建记忆",
            )
            return
        if not event.is_admin():
            if gate_err := await self._gate_tool_content(event, content, disclosure):
                yield event.plain_result(gate_err)
                return
        uri, err = await self.memory_mgr.add_managed_memory(
            event,
            content=content,
            memory_scope=scope,
            domain=normalize_domain(mem_type),
            importance=importance,
            disclosure=disclosure,
            owner_id=options.get("--user", ""),
        )
        if err:
            yield event.plain_result(err)
            return
        yield event.plain_result(f"已新增记忆: {uri}")

    @memory_group.command("edit")
    async def cmd_edit(self, event: AstrMessageEvent):
        """原地编辑记忆 /memory edit <URI> [--content ... --disclosure ... --importance 1..5 --scope ... --domain ...]"""
        if err := _ensure_initialized(self.memory_mgr):
            yield event.plain_result(err)
            return
        parsed, err = _parse_strict_options(
            _parse_command_args(event, "memory edit"),
            value_options=_MEMORY_EDIT_VALUE_OPTIONS,
        )
        if err:
            yield event.plain_result(err)
            return
        uri = parsed["positional"]
        if not uri or len(uri.split()) > 1:
            yield event.plain_result("用法: /memory edit <URI> [选项]")
            return
        try:
            MemoryURI.parse(uri)
        except ValueError as exc:
            yield event.plain_result(f"无效记忆 URI: {exc}")
            return
        options = parsed["options"]
        content = (
            _sanitize_memory_content(options["--content"])
            if "--content" in options
            else None
        )
        if content == "":
            yield event.plain_result("正文不能为空")
            return
        disclosure = (
            _sanitize_memory_content(options["--disclosure"])[:200]
            if "--disclosure" in options
            else None
        )
        importance, err = _parse_importance(options.get("--importance"))
        if err:
            yield event.plain_result(err)
            return
        scope = options.get("--scope", "").lower() or None
        domain = options.get("--domain", "").lower() or None
        if scope and not event.is_admin():
            yield event.plain_result("修改作用域需要管理员权限")
            return
        if domain and not event.is_admin():
            yield event.plain_result("修改记忆域需要管理员权限")
            return
        if scope and scope not in ADMIN_MANAGED_SCOPES:
            valid = ", ".join(sorted(ADMIN_MANAGED_SCOPES))
            yield event.plain_result(f"无效作用域: {scope}（合法值: {valid}）")
            return
        if domain and domain not in VALID_TOOL_DOMAINS:
            valid = ", ".join(sorted(VALID_TOOL_DOMAINS))
            yield event.plain_result(f"无效域: {domain}（合法值: {valid}）")
            return
        if _chatui_view_supported(event):
            payload = await self._build_memory_editor_payload(event, uri)
            if payload["error"]:
                yield event.plain_result(payload["error"])
                return
            original = {
                key: payload[key]
                for key in ("content", "disclosure", "importance", "scope", "domain")
            }
            overrides = {
                "content": content,
                "disclosure": disclosure,
                "importance": importance,
                "scope": scope,
                "domain": domain,
            }
            for key, value in overrides.items():
                if value is not None:
                    payload[key] = value
            if scope == MemoryScope.GLOBAL and importance is None:
                payload["importance"] = 5
            payload["original"] = original
            yield event.view_result(
                name=MEMORY_EDITOR_VIEW_NAME,
                data=payload,
                text=_format_memory_editor_text(payload),
                title="编辑记忆",
            )
            return
        gate = (
            None
            if event.is_admin()
            else lambda text, disc: self._gate_tool_content(event, text, disc)
        )
        updated_uri, err = await self.memory_mgr.edit_managed_memory(
            event,
            uri,
            content=content,
            disclosure=disclosure,
            importance=importance,
            memory_scope=scope,
            domain=domain,
            gate=gate,
        )
        if err:
            yield event.plain_result(err)
            return
        yield event.plain_result(f"已更新记忆: {updated_uri}")

    async def _fetch_memory_page(
        self,
        event: AstrMessageEvent,
        *,
        query: str = "",
        page: int = 1,
        page_size: int = MEMORY_BROWSER_PAGE_SIZE,
        all_users: bool = False,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], int, bool]:
        """共用分页查询：管理筛选走 SQL 过滤，关键词走语义召回，空关键词走可见列表。"""
        if filters:
            memories, total = await self.memory_mgr.query_memories_admin(
                event, filters=filters, page=page, page_size=page_size, keyword=query
            )
            return memories, total, False
        if query:
            offset = (page - 1) * page_size
            if offset >= MEMORY_RECALL_BROWSE_LIMIT:
                return [], MEMORY_RECALL_BROWSE_LIMIT, False
            recalled = await self.memory_mgr.recall_memories(
                event,
                query,
                all_users=all_users,
                top_k=MEMORY_RECALL_BROWSE_LIMIT + 1,
                source="command_search",
            )
            capped = recalled[:MEMORY_RECALL_BROWSE_LIMIT]
            items = capped[offset : offset + page_size]
            truncated = len(recalled) > MEMORY_RECALL_BROWSE_LIMIT
            return items, len(capped), truncated
        return await self.memory_mgr.list_memories(
            event, page=page, page_size=page_size, all_users=all_users
        )

    def _build_memory_browser_data(
        self,
        event: AstrMessageEvent,
        memories: list[dict[str, Any]],
        *,
        query: str = "",
        page: int = 1,
        total: int = 0,
        truncated: bool = False,
        all_users: bool = False,
        filters: dict[str, Any] | None = None,
        notice: str = "",
        error: str = "",
    ) -> dict[str, Any]:
        """组装浏览卡片白名单数据；管理筛选生效时 all_users 标记管理状态。"""
        filters = filters or {}
        return {
            "admin": event.is_admin(),
            "query": query,
            "page": page,
            "page_size": MEMORY_BROWSER_PAGE_SIZE,
            "total": total,
            "truncated": truncated,
            "all_users": all_users,
            "scope": filters.get("memory_scope", ""),
            "domain": filters.get("domain", ""),
            "user_id": filters.get("owner_user_id", ""),
            "deprecated": bool(filters.get("deprecated", False)),
            "items": [_memory_browser_item(mem) for mem in memories],
            "notice": notice,
            "error": error,
        }

    async def _query_memory_browser_page(
        self,
        event: AstrMessageEvent,
        *,
        query: str = "",
        page: int = 1,
        all_users: bool = False,
        scope: str = "",
        domain: str = "",
        user_id: str = "",
        deprecated: bool = False,
        notice: str = "",
        error: str = "",
    ) -> dict[str, Any]:
        """校验浏览筛选参数并查询一页记忆；管理筛选仅管理员可用。"""
        if err := _ensure_initialized(self.memory_mgr):
            raise ValueError(err)
        if type(page) is not int or page < 1:
            raise ValueError("页码必须是大于等于 1 的整数")
        is_admin = event.is_admin()
        if not is_admin and (all_users or scope or domain or user_id or deprecated):
            raise PermissionError("管理筛选仅管理员可用")
        filters: dict[str, Any] = {}
        if scope:
            if scope not in ADMIN_MANAGED_SCOPES:
                valid = ", ".join(sorted(ADMIN_MANAGED_SCOPES))
                raise ValueError(f"无效作用域: {scope}（合法值: {valid}）")
            filters["memory_scope"] = scope
        if domain:
            if domain not in VALID_TOOL_DOMAINS:
                valid = ", ".join(sorted(VALID_TOOL_DOMAINS))
                raise ValueError(f"无效域: {domain}（合法值: {valid}）")
            filters["domain"] = domain
        if user_id:
            filters["owner_user_id"] = _normalize_query_user_id(event, user_id)
        if deprecated:
            filters["deprecated"] = True
        memories, total, truncated = await self._fetch_memory_page(
            event,
            query=query,
            page=page,
            all_users=all_users,
            filters=filters or None,
        )
        return self._build_memory_browser_data(
            event,
            memories,
            query=query,
            page=page,
            total=total,
            truncated=truncated,
            all_users=bool(all_users or filters),
            filters=filters,
            notice=notice,
            error=error,
        )

    async def _query_memory_browser_from_snapshot(
        self, event: AstrMessageEvent, snapshot: Any
    ) -> dict[str, Any]:
        """按浏览卡片持久快照重新查询当前页。"""
        snap = snapshot if isinstance(snapshot, dict) else {}
        return await self._query_memory_browser_page(
            event,
            query=snap.get("query") if isinstance(snap.get("query"), str) else "",
            page=snap["page"]
            if type(snap.get("page")) is int and snap["page"] >= 1
            else 1,
            all_users=bool(snap.get("all_users")),
            scope=snap.get("scope") if isinstance(snap.get("scope"), str) else "",
            domain=snap.get("domain") if isinstance(snap.get("domain"), str) else "",
            user_id=snap.get("user_id") if isinstance(snap.get("user_id"), str) else "",
            deprecated=bool(snap.get("deprecated")),
        )

    async def _build_memory_editor_payload(
        self,
        event: AstrMessageEvent,
        uri: str = "",
        *,
        draft: dict[str, Any] | None = None,
        notice: str = "",
        error: str = "",
    ) -> dict[str, Any]:
        """构造新建或已有记忆的右侧工作台白名单数据；已有记录 can_manage 与本人可改权限一致。"""
        is_admin = event.is_admin()
        if not uri:
            form = draft or {}
            scope = form.get("scope")
            domain = form.get("domain")
            importance = form.get("importance")
            normalized_scope = (
                scope.lower()
                if is_admin
                and isinstance(scope, str)
                and scope.lower() in ADMIN_MANAGED_SCOPES
                else MemoryScope.PERSONAL
            )
            default_importance = 5 if normalized_scope == MemoryScope.GLOBAL else 3
            return {
                "admin": is_admin,
                "uri": "",
                "content": (
                    form.get("content") if isinstance(form.get("content"), str) else ""
                ),
                "disclosure": (
                    form.get("disclosure")
                    if isinstance(form.get("disclosure"), str)
                    else ""
                ),
                "importance": (
                    importance
                    if type(importance) is int and 1 <= importance <= 5
                    else default_importance
                ),
                "scope": normalized_scope,
                "domain": (
                    domain.lower()
                    if isinstance(domain, str) and domain.lower() in VALID_TOOL_DOMAINS
                    else "facts"
                ),
                "owner": build_user_id(event.get_platform_id(), event.get_sender_id()),
                "owner_id": (
                    form.get("owner_id")
                    if is_admin and isinstance(form.get("owner_id"), str)
                    else ""
                ),
                "deprecated": False,
                "can_edit": True,
                "can_manage": False,
                "deleted": False,
                "version": 0,
                "links": [],
                "notice": notice,
                "error": error,
            }
        detail = await self.memory_mgr.get_memory_detail(event, uri)
        if detail is None:
            return _memory_editor_unavailable_data(
                is_admin, uri, error=error or "未找到或无权限查看记忆"
            )
        return self._memory_editor_detail_payload(
            event, detail, notice=notice, error=error
        )

    def _memory_editor_detail_payload(
        self,
        event: AstrMessageEvent,
        detail: dict[str, Any],
        *,
        notice: str = "",
        error: str = "",
    ) -> dict[str, Any]:
        """将已读取的记忆详情投影为工作台数据，避免重复查询。"""
        is_admin = event.is_admin()
        memory = detail["memory"]
        raw_meta = memory["metadata"]
        meta = MemoryMetadata.from_dict(raw_meta)
        uri = str(meta.uri or "")
        try:
            clamped_importance = max(1, min(5, int(meta.importance)))
        except (TypeError, ValueError):
            clamped_importance = 3
        deprecated = bool(meta.deprecated)
        can_mutate = self.memory_mgr.can_edit_managed_memory(event, raw_meta)
        links = [
            {
                "uri": edge["peer_uri"],
                "relation_type": edge["relation_type"],
                "direction": direction,
                "confidence": float(edge["confidence"]),
            }
            for direction, key in (("out", "outgoing"), ("in", "incoming"))
            for edge in detail[key]
        ]
        return {
            "admin": is_admin,
            "uri": uri,
            "content": str(memory.get("content") or ""),
            "disclosure": meta.disclosure or "",
            "importance": clamped_importance,
            "scope": meta.memory_scope,
            "domain": meta.domain or "facts",
            "owner": memory_owner_label(meta),
            "owner_id": "",
            "deprecated": deprecated,
            "can_edit": not deprecated and can_mutate,
            "can_manage": can_mutate,
            "deleted": False,
            "version": int(raw_meta.get("version", 1)),
            "links": links,
            "notice": notice,
            "error": error,
        }

    async def _memory_action_error_result(
        self,
        event: AstrMessageEvent,
        interaction: Any,
        error: str,
        *,
        draft: dict[str, Any] | None = None,
    ):
        """将校验或权限错误写回来源视图；仍有权限时刷新并保留草稿，失权或删除时清空正文。"""
        view = interaction.view if interaction is not None else None
        snapshot = view.data if view is not None and isinstance(view.data, dict) else {}
        is_admin = event.is_admin()
        if getattr(view, "name", "") == MEMORY_EDITOR_VIEW_NAME:
            uri = snapshot.get("uri") if isinstance(snapshot.get("uri"), str) else ""
            draft_data = draft if draft is not None else snapshot
            if not uri:
                payload = await self._build_memory_editor_payload(
                    event, draft=draft_data, error=error
                )
                return event.view_result(data=payload)
            try:
                payload = await self._build_memory_editor_payload(
                    event, uri, error=error
                )
            except Exception as exc:
                logger.warning(
                    "[简单长期记忆] 刷新工作台错误状态失败: error_type=%s",
                    type(exc).__name__,
                )
                payload = _memory_editor_unavailable_data(is_admin, uri, error=error)
            return event.view_result(data=payload)
        try:
            if is_admin:
                data = await self._query_memory_browser_from_snapshot(event, snapshot)
            else:
                data = await self._query_memory_browser_page(
                    event,
                    query=(
                        snapshot.get("query")
                        if isinstance(snapshot.get("query"), str)
                        else ""
                    ),
                    page=(
                        snapshot["page"]
                        if type(snapshot.get("page")) is int and snapshot["page"] >= 1
                        else 1
                    ),
                    error=error,
                )
            data["error"] = error
        except Exception as exc:
            logger.warning(
                "[简单长期记忆] 刷新浏览错误快照失败: error_type=%s",
                type(exc).__name__,
            )
            data = {
                "admin": is_admin,
                "query": "",
                "page": 1,
                "page_size": MEMORY_BROWSER_PAGE_SIZE,
                "total": 0,
                "truncated": False,
                "all_users": False,
                "scope": "",
                "domain": "",
                "user_id": "",
                "deprecated": False,
                "items": [],
                "notice": "",
                "error": error,
            }
        return event.view_result(data=data)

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

    @filter.ui_action("memory_list_query")
    async def memory_list_query_action(self, event: AstrMessageEvent):
        """浏览卡片回调：按关键词与管理筛选分页查询记忆。"""
        interaction = event.get_ui_interaction()
        try:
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

    @filter.ui_action("memory_detail")
    async def memory_detail_action(self, event: AstrMessageEvent):
        """浏览卡片或工作台回调：在右侧打开详情，工作台内切换关联条目。"""
        interaction = event.get_ui_interaction()
        try:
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

    @filter.ui_action("memory_open_editor")
    async def memory_open_editor_action(self, event: AstrMessageEvent):
        """浏览卡片回调：在右侧工作台打开新建记忆表单并刷新原浏览卡片。"""
        interaction = event.get_ui_interaction()
        try:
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

    @filter.ui_action("memory_save")
    async def memory_save_action(self, event: AstrMessageEvent):
        """右侧工作台回调：新增记忆或保存编辑，仅更新工作台。"""
        interaction = event.get_ui_interaction()
        data: dict[str, Any] = {}
        try:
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

    @filter.ui_action("memory_toggle_deprecated")
    async def memory_toggle_deprecated_action(self, event: AstrMessageEvent):
        """右侧工作台回调：确认后废弃或恢复当前记忆。"""
        interaction = event.get_ui_interaction()
        try:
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

    @filter.ui_action("memory_delete")
    async def memory_delete_action(self, event: AstrMessageEvent):
        """右侧工作台回调：确认后物理删除当前记忆。"""
        interaction = event.get_ui_interaction()
        try:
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

    @memory_group.command("restore")
    async def cmd_restore(self, event: AstrMessageEvent):
        """恢复废弃记忆 /memory restore <URI>"""
        if err := _ensure_initialized(self.memory_mgr):
            yield event.plain_result(err)
            return
        parsed, err = _parse_strict_options(
            _parse_command_args(event, "memory restore")
        )
        if err:
            yield event.plain_result(err)
            return
        uri = parsed["positional"]
        if not uri or len(uri.split()) > 1:
            yield event.plain_result("用法: /memory restore <URI>")
            return
        try:
            MemoryURI.parse(uri)
        except ValueError as exc:
            yield event.plain_result(f"无效记忆 URI: {exc}")
            return
        ok, err = await self.memory_mgr.restore_memory(event, uri)
        if err:
            yield event.plain_result(err)
            return
        yield event.plain_result(f"已恢复记忆: {uri}")

    @memory_group.command("deprecate")
    async def cmd_deprecate(self, event: AstrMessageEvent):
        """废弃记忆 /memory deprecate <URI>"""
        if err := _ensure_initialized(self.memory_mgr):
            yield event.plain_result(err)
            return
        parsed, err = _parse_strict_options(
            _parse_command_args(event, "memory deprecate")
        )
        if err:
            yield event.plain_result(err)
            return
        uri = parsed["positional"]
        if not uri or len(uri.split()) > 1:
            yield event.plain_result("用法: /memory deprecate <URI>")
            return
        try:
            MemoryURI.parse(uri)
        except ValueError as exc:
            yield event.plain_result(f"无效记忆 URI: {exc}")
            return
        ok, err = await self.memory_mgr.set_managed_deprecated(event, uri, True)
        if not ok:
            yield event.plain_result(err or "废弃失败，请重试")
            return
        yield event.plain_result(f"已废弃记忆: {uri}")

    @memory_group.command("stats")
    async def cmd_stats(self, event: AstrMessageEvent):
        """查看记忆统计 /memory stats [--all]"""
        if err := _ensure_initialized(self.memory_mgr):
            yield event.plain_result(err)
            return
        args = _parse_memory_flags(_parse_command_args(event, "memory stats"))
        if err := _validate_command(
            event, args, cmd_name="stats", allow_all=True, allow_positional=False
        ):
            yield event.plain_result(err)
            return
        if _chatui_view_supported(event):
            stats = await self._collect_memory_stats(
                event, all_users=args["all"], include_scopes=True
            )
            text = self._format_memory_stats_text(stats, all_users=args["all"])
            yield event.view_result(
                name="memory_console",
                data=await self._build_console_payload(
                    event, all_users=args["all"], stats=stats
                ),
                text=text,
                title="记忆控制台",
            )
            return
        yield event.plain_result(
            await self._memory_stats_text(event, all_users=args["all"])
        )

    async def _count_pending_review_items(self) -> tuple[int, int]:
        """读取待审队列与溢出暂存中的有效条目数。"""
        pending = 0
        queue = await self.get_kv_data("maintenance_pending_review", None)
        if isinstance(queue, list):
            pending = sum(
                1
                for item in queue
                if isinstance(item, dict) and item.get("status") == "pending"
            )
        overflow = 0
        overflow_items = await self.get_kv_data(
            "maintenance_pending_review_overflow", None
        )
        if isinstance(overflow_items, list):
            overflow = sum(
                1
                for item in overflow_items
                if isinstance(item, dict) and isinstance(item.get("op"), dict)
            )
        return pending, overflow

    async def _collect_memory_stats(
        self,
        event: AstrMessageEvent,
        *,
        all_users: bool = False,
        include_scopes: bool = False,
    ) -> dict[str, Any]:
        """汇总记忆统计；仅视图生成时统计作用域分布，仅管理员全局模式读取维护统计。"""
        is_admin = event.is_admin()
        all_users = bool(all_users and is_admin)
        stats = await self.memory_mgr.get_memory_stats(event, all_users=all_users)
        result: dict[str, Any] = dict(stats)
        if include_scopes:
            vec_db = await self.memory_mgr.ensure_kb_ready()
            base_filter = self.memory_mgr._build_query_filter(
                None if all_users else event, all_users=all_users
            )
            scopes: dict[str, int] = {}
            for scope in (
                MemoryScope.PERSONAL,
                MemoryScope.GROUP,
                MemoryScope.CONVERSATION,
                MemoryScope.GLOBAL,
            ):
                scopes[scope] = await vec_db.count_documents(
                    metadata_filter={**base_filter, "memory_scope": scope}
                )
            result["scopes"] = scopes
        if not all_users:
            return result
        admin_stats = await self.memory_mgr.get_admin_memory_stats()
        pending, overflow = await self._count_pending_review_items()
        result.update(
            {
                "deprecated": admin_stats["deprecated"],
                "links": admin_stats["links"],
                "pending": pending + overflow,
                "overflow": overflow,
                "inbox_backlog": admin_stats["inbox_backlog"],
                "inbox_oldest_at": admin_stats["inbox_oldest_at"],
            }
        )
        return result

    async def _build_console_payload(
        self,
        event: AstrMessageEvent,
        *,
        all_users: bool = False,
        stage: str = "",
        notice: str = "",
        error: str = "",
        preview: dict[str, Any] | None = None,
        stats: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """构造 memory_console 视图数据，管理字段与预览仅对管理员开放。"""
        is_admin = event.is_admin()
        effective_all = bool(all_users and is_admin)
        if stats is None:
            stats = await self._collect_memory_stats(
                event, all_users=effective_all, include_scopes=True
            )
        return {
            "admin": is_admin,
            "all_users": effective_all,
            "stats": stats,
            "stage": stage if is_admin else "",
            "notice": notice,
            "error": error,
            "preview": preview if is_admin else None,
        }

    @staticmethod
    def _format_memory_stats_text(stats: dict[str, Any], *, all_users: bool) -> str:
        """把已收集的记忆统计数据格式化为纯文本。"""
        scope = "全局" if all_users else "个人"
        lines = [
            f"[{scope}记忆统计]",
            f"  总数: {stats['total']}",
            f"  永久记忆: {stats['permanent']}",
            f"  普通记忆: {stats['normal']}",
            f"  历史已压缩: {stats['compressed']}",
        ]
        if all_users:
            lines.extend(
                [
                    f"  已废弃: {stats['deprecated']}",
                    f"  关联边: {stats['links']}",
                    f"  待审: {stats['pending']}（含溢出）",
                    f"  待审溢出: {stats['overflow']}",
                    f"  缓冲待提取: {stats['inbox_backlog']}",
                    f"  最老缓冲时间: {stats['inbox_oldest_at'] or '无'}",
                ]
            )
        return "\n".join(lines)

    async def _memory_stats_text(
        self, event: AstrMessageEvent, *, all_users: bool = False
    ) -> str:
        """生成个人或全局统计文本；全局模式读取插件 KV 中待审与溢出条目。"""
        if all_users and not event.is_admin():
            return "该操作需要管理员权限"
        stats = await self._collect_memory_stats(event, all_users=all_users)
        return self._format_memory_stats_text(stats, all_users=all_users)

    @memory_group.command("test")
    async def cmd_test(self, event: AstrMessageEvent):
        """测试读写或后台整理阶段（管理员）。"""
        if err := _ensure_initialized(self.memory_mgr):
            yield event.plain_result(err)
            return
        if not event.is_admin():
            yield event.plain_result("该操作需要管理员权限")
            return

        args_text = _parse_command_args(event, "memory test")
        try:
            args = shlex.split(args_text)
        except ValueError as e:
            yield event.plain_result(f"参数解析失败: {e}")
            return
        if len(args) > 1:
            yield event.plain_result(
                "用法: /memory test [purge|extract|organizer|analyst|reviewer|cycle]"
            )
            return
        stage = args[0].lower() if args else "storage"
        if stage in {"help", "--help", "-h"}:
            yield event.plain_result(
                "用法: /memory test [purge|extract|organizer|analyst|reviewer|cycle]\n"
                "不带参数测试记忆读写；后台阶段固定 dry-run，不写入记忆或待审队列。"
            )
            return
        if stage in {"storage", "memory"}:
            yield event.plain_result(await self._run_memory_test(event))
            return
        if stage not in {
            "purge",
            "extract",
            "organizer",
            "analyst",
            "reviewer",
            "cycle",
        }:
            yield event.plain_result(
                "未知测试项。合法值: purge, extract, organizer, analyst, reviewer, cycle"
            )
            return
        yield event.plain_result(await self._run_maintenance_test(stage))

    @memory_group.command("run")
    async def cmd_run(self, event: AstrMessageEvent):
        """真实执行后台阶段（管理员） /memory run [purge|extract|organizer|analyst|reviewer|cycle]"""
        if err := _ensure_initialized(self.memory_mgr):
            yield event.plain_result(err)
            return
        if not event.is_admin():
            yield event.plain_result("该操作需要管理员权限")
            return
        parsed, err = _parse_strict_options(_parse_command_args(event, "memory run"))
        if err:
            yield event.plain_result(err)
            return
        stage = parsed["positional"]
        if stage and len(stage.split()) > 1:
            yield event.plain_result(
                "用法: /memory run [purge|extract|organizer|analyst|reviewer|cycle]"
            )
            return
        normalized = stage.strip().lower()
        if _chatui_view_supported(event):
            if normalized and normalized not in VALID_RUN_STAGES:
                valid = ", ".join(sorted(VALID_RUN_STAGES))
                yield event.plain_result(f"无效阶段: {normalized}（合法值: {valid}）")
                return
            notice = (
                f"已预选阶段 {normalized}，请在控制台确认执行"
                if normalized
                else "请在控制台选择要执行的后台阶段"
            )
            yield event.view_result(
                name="memory_console",
                data=await self._build_console_payload(
                    event, stage=normalized, notice=notice
                ),
                text=(
                    f"{notice}\n"
                    "可选阶段: purge, extract, organizer, analyst, reviewer, cycle"
                ),
                title="记忆控制台",
            )
            return
        if not normalized:
            yield event.plain_result(
                "用法: /memory run <purge|extract|organizer|analyst|reviewer|cycle>"
            )
            return
        yield event.plain_result(await self._run_maintenance_stage(event, normalized))

    @memory_group.command("forget")
    async def cmd_forget(self, event: AstrMessageEvent):
        """删除记忆 /memory forget <uri> [--user <id>]"""
        if err := _ensure_initialized(self.memory_mgr):
            yield event.plain_result(err)
            return
        args = _parse_memory_flags(_parse_command_args(event, "memory forget"))
        if err := _validate_command(event, args, cmd_name="forget", allow_user=True):
            yield event.plain_result(err)
            return
        target_user_id = args["user"]
        uri = args["positional"]
        if not uri:
            yield event.plain_result("请提供要删除的记忆 URI")
            return

        is_admin = event.is_admin()

        if err := authorize_memory_mutation(event, target_user_id=target_user_id):
            yield event.plain_result(err)
            return

        if target_user_id:
            # 管理员删除指定用户的记忆
            deleted = await self.memory_mgr.forget_memory_by_user(
                event, uri, target_user_id
            )
            if deleted == 0:
                yield event.plain_result(f"未找到用户 {target_user_id} 的记忆: {uri}")
            else:
                yield event.plain_result(
                    f"已删除用户 {target_user_id} 的 {deleted} 条记忆: {uri}"
                )
        elif is_admin:
            # 管理员按 URI 删除所有用户
            deleted = await self.memory_mgr.forget_memory_by_uri(uri)
            if deleted == 0:
                yield event.plain_result(f"未找到匹配的记忆: {uri}")
            else:
                yield event.plain_result(f"已删除 {deleted} 条记忆: {uri}")
        else:
            # 普通用户只能删自己的
            deleted = await self.memory_mgr.forget_memory(event, uri)
            if deleted > 0:
                yield event.plain_result(f"已删除记忆: {uri}")
            else:
                yield event.plain_result(f"未找到或无权限删除记忆: {uri}")

    async def _preview_clear_memories(
        self,
        event: AstrMessageEvent,
        *,
        all_users: bool = False,
        target_user_id: str = "",
    ) -> tuple[int, str]:
        """统计指定清空范围的影响条数并返回范围说明。"""
        if all_users:
            count = await self.memory_mgr.count_clear_memories(event, all_users=True)
            return count, "全部记忆"
        if target_user_id:
            count = await self.memory_mgr.count_clear_memories_by_user(
                event, target_user_id
            )
            return count, f"用户 {target_user_id} 的记忆"
        count = await self.memory_mgr.count_clear_memories(event)
        return count, "当前用户记忆"

    async def _execute_clear_memories(
        self,
        event: AstrMessageEvent,
        *,
        all_users: bool = False,
        target_user_id: str = "",
    ) -> str:
        """执行指定范围的清空并返回结果说明。"""
        if all_users:
            result = await self.memory_mgr.clear_memories(event, all_users=True)
            message = f"已清空全部 {result.memory_count} 条记忆"
        elif target_user_id:
            result = await self.memory_mgr.clear_memories_by_user(event, target_user_id)
            message = f"已清空用户 {target_user_id} 的 {result.memory_count} 条记忆"
        else:
            result = await self.memory_mgr.clear_memories(event)
            message = f"已清空 {result.memory_count} 条记忆"
        if result.contact_cleanup_failed:
            message += "\n接触记录清理失败；记忆已清空，请查看日志后重试"
        return message

    @memory_group.command("clear")
    async def cmd_clear(self, event: AstrMessageEvent):
        """清空当前用户记忆；管理员可指定用户或全部记忆。"""
        if err := _ensure_initialized(self.memory_mgr):
            yield event.plain_result(err)
            return
        args = _parse_memory_flags(_parse_command_args(event, "memory clear"))
        if err := _validate_command(
            event,
            args,
            cmd_name="clear",
            allow_all=True,
            allow_user=True,
            allow_positional=False,
        ):
            yield event.plain_result(err)
            return
        if args["all"] and args["user"]:
            yield event.plain_result("--all 与 --user 不可同时使用")
            return

        if err := authorize_memory_mutation(
            event,
            target_user_id=args["user"],
            all_users=args["all"],
        ):
            yield event.plain_result(err)
            return
        if _chatui_view_supported(event) and event.is_admin():
            preview = await self._build_clear_preview(
                event, all_users=args["all"], target_user_id=args["user"]
            )
            yield event.view_result(
                name="memory_console",
                data=await self._build_console_payload(
                    event, all_users=args["all"], preview=preview
                ),
                text=f"{preview['text']}\n请在弹窗中确认或取消。",
                title="记忆控制台",
            )
            return

        preview, scope = await self._preview_clear_memories(
            event, all_users=args["all"], target_user_id=args["user"]
        )
        with _confirmation_session(
            event,
            _get_confirmation_waiters(self),
            text=(
                "[清空确认]\n"
                f"  范围: {scope}\n"
                f"  预计影响: {preview} 条\n"
                "  接触记录: 同范围一并清空\n"
                "  请在本会话发送“确认”执行，发送“取消”放弃"
            ),
        ) as (prompt, wait):
            if prompt is not None:
                yield prompt
            confirmation = await wait()
        if confirmation.status == "timeout":
            yield event.plain_result("确认超时，操作未执行")
            return
        if confirmation.status == "busy":
            yield event.plain_result("已有待确认操作，请先发送“确认”或“取消”")
            return
        if confirmation.status != "confirmed":
            yield event.plain_result("操作已取消，未删除任何记忆")
            return
        event = confirmation.event or event
        if err := authorize_memory_mutation(
            event,
            target_user_id=args["user"],
            all_users=args["all"],
        ):
            yield event.plain_result(err)
            return
        current_preview, _ = await self._preview_clear_memories(
            event, all_users=args["all"], target_user_id=args["user"]
        )
        if current_preview != preview:
            yield event.plain_result("确认期间目标数量已变化，请重新预览确认")
            return
        yield event.plain_result(
            await self._execute_clear_memories(
                event, all_users=args["all"], target_user_id=args["user"]
            )
        )

    async def _handle_confirmation_button(
        self, event: AstrMessageEvent
    ) -> AsyncGenerator[Any, None]:
        """校验按钮发起者、会话与 nonce，仅通过 SessionWaiter.trigger 唤醒原命令。"""
        if _chatui_view_supported(event):
            return
        interaction = event.get_button_interaction()
        if interaction is None:
            return
        data = interaction.data if isinstance(interaction.data, dict) else {}
        nonce = data.get("nonce")
        if (
            set(data) != {"sender_id", "umo", "nonce"}
            or data.get("sender_id") != str(event.get_sender_id())
            or data.get("umo") != event.unified_msg_origin
            or not isinstance(nonce, str)
            or not nonce
        ):
            yield event.plain_result("仅原发起者可在原会话操作此按钮。")
            return
        session_id = _ConfirmationSessionFilter(event).session_id
        waiter = next(
            (
                item
                for item in _get_confirmation_waiters(self)
                if item.session_id == session_id
                and getattr(item.session_filter, "nonce", None) == nonce
                and not item.session_controller.future.done()
            ),
            None,
        )
        if waiter is None:
            yield event.plain_result("按钮已失效或操作已结束，请忽略。")
            return
        await SessionWaiter.trigger(waiter.session_id, event)

    @filter.button_action("simple_long_memory:confirm")
    async def confirm_action_button(self, event: AstrMessageEvent):
        """外部 IM 高危确认按钮：唤醒当前 nonce 对应的确认等待器。"""
        async for result in self._handle_confirmation_button(event):
            yield result

    @filter.button_action("simple_long_memory:cancel")
    async def confirm_cancel_button(self, event: AstrMessageEvent):
        """外部 IM 高危取消按钮：唤醒当前 nonce 对应的取消等待器。"""
        async for result in self._handle_confirmation_button(event):
            yield result

    def _new_console_preview(
        self,
        event: AstrMessageEvent,
        *,
        op: str,
        count: int,
        kb_id: str,
        text: str,
        **extra: Any,
    ) -> dict[str, Any]:
        """生成绑定操作者、会话、知识库与数量的 60 秒危险操作预览快照。"""
        return {
            "op": op,
            "text": text,
            "count": count,
            "kb_name": self.memory_mgr.current_kb_name,
            "kb_id": kb_id,
            "sender_id": str(event.get_sender_id()),
            "umo": event.unified_msg_origin,
            "created_at": time.time(),
            **extra,
        }

    async def _build_clear_preview(
        self,
        event: AstrMessageEvent,
        *,
        all_users: bool = False,
        target_user_id: str = "",
    ) -> dict[str, Any]:
        """生成清空本人、指定用户或全部记忆的预览快照。"""
        count, _ = await self._preview_clear_memories(
            event, all_users=all_users, target_user_id=target_user_id
        )
        kb_name = self.memory_mgr.current_kb_name
        kb_id = await self.memory_mgr.get_kb_id_by_name(kb_name)
        if not kb_id:
            raise ValueError("当前知识库不存在，请检查配置")
        owner = build_user_id(event.get_platform_id(), event.get_sender_id())
        if all_users:
            target_text = "全部记忆（含所有用户与作用域）"
        elif target_user_id:
            target_text = f"指定用户 {target_user_id} 的记忆"
        else:
            target_text = f"本人记忆（{owner}）"
        text = (
            f"清空{target_text}：共 {count} 条（含已废弃），"
            "同范围接触记录将一并清空，且不可撤销。"
        )
        return self._new_console_preview(
            event,
            op="clear",
            count=count,
            kb_id=kb_id,
            text=text,
            scope="all" if all_users else ("user" if target_user_id else "self"),
            all_users=all_users,
            user_id=target_user_id,
        )

    async def _build_rebuild_preview(self, event: AstrMessageEvent) -> dict[str, Any]:
        """生成当前知识库原地重建的预览快照。"""
        kb_name = self.memory_mgr.current_kb_name
        kb_id = await self.memory_mgr.get_kb_id_by_name(kb_name)
        if not kb_id:
            raise ValueError("当前知识库不存在，请检查配置")
        count = await self.memory_mgr.count_kb_memory_records_by_name(kb_name)
        text = (
            f"在当前知识库「{kb_name}」原地重建全部 {count} 条记忆："
            "将重新生成向量索引，期间新写入会进入缓冲。"
        )
        return self._new_console_preview(
            event,
            op="rebuild",
            count=count,
            kb_id=kb_id,
            text=text,
            scope="current",
        )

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

    @filter.ui_action("memory_stats_refresh")
    async def memory_stats_refresh_action(self, event: AstrMessageEvent):
        """控制台统计刷新回调：普通用户仅刷新本人统计，管理员可切换全局。"""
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

    @filter.ui_action("memory_run_stage")
    async def memory_run_stage_action(self, event: AstrMessageEvent):
        """控制台后台阶段回调：仅管理员可真实执行指定维护阶段并刷新统计。"""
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

    @filter.ui_action("memory_danger_op")
    async def memory_danger_op_action(self, event: AstrMessageEvent):
        """控制台危险操作回调：生成预览，或仅凭视图快照在 60 秒内复核执行/取消。"""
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

        async def execute_confirmed() -> str:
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

    @memory_group.command("rebuild")
    async def cmd_rebuild(self, event: AstrMessageEvent):
        """重建、迁移或清理知识库（管理员）"""
        if err := _ensure_initialized(self.memory_mgr):
            yield event.plain_result(err)
            return
        args = _parse_memory_flags(_parse_command_args(event, "memory rebuild"))
        if err := _validate_command(
            event,
            args,
            cmd_name="rebuild",
            require_admin=True,
            allow_to=True,
            allow_clean_source=True,
            allow_drop_source=True,
            allow_clear_cache=True,
            allow_positional=False,
        ):
            yield event.plain_result(err)
            return

        if _chatui_view_supported(event) and not any(
            args[key] for key in ("to", "clean_source", "drop_source", "clear_cache")
        ):
            preview = await self._build_rebuild_preview(event)
            yield event.view_result(
                name="memory_console",
                data=await self._build_console_payload(event, preview=preview),
                text=f"{preview['text']}\n请在弹窗中确认或取消。",
                title="记忆控制台",
            )
            return

        if args["clean_source"] or args["drop_source"]:
            if args["clean_source"] and args["drop_source"]:
                yield event.plain_result("--clean-source 与 --drop-source 不能同时使用")
                return
            if args["to"] or args["clear_cache"]:
                yield event.plain_result(
                    "清理旧库不能与 --to 或 --clear-cache 同时使用"
                )
                return
            name = args["clean_source"] or args["drop_source"]
            async for chunk in self._cmd_cleanup_source(
                event, name, drop=bool(args["drop_source"])
            ):
                yield chunk
            return

        # --clear-cache: 清理重建缓存
        if args["clear_cache"]:
            if args["to"]:
                yield event.plain_result("--clear-cache 不能与 --to 同时使用")
                return
            cache_status = await self.memory_mgr.get_rebuild_cache_status()
            if (
                self.memory_mgr.is_rebuilding
                or cache_status.get("status") == "in_progress"
            ):
                yield event.plain_result("重建/迁移正在进行中，不能清理缓存")
                return
            cache_fingerprint = self.memory_mgr.rebuild_cache_fingerprint(cache_status)
            with _confirmation_session(
                event,
                _get_confirmation_waiters(self),
                text=(
                    "[清理重建缓存确认]\n"
                    f"  缓存记录数: {cache_status.get('memory_records', 0)}\n"
                    f"  缓冲写入数: {cache_status.get('pending_writes', 0)}\n"
                    f"  上次状态: {cache_status.get('status', '无')}\n"
                    f"  源知识库: {cache_status.get('source_kb', '无')}\n"
                    f"  目标知识库: {cache_status.get('target_kb', '无')}\n"
                    "  请在本会话发送“确认”执行，发送“取消”放弃"
                ),
            ) as (prompt, wait):
                if prompt is not None:
                    yield prompt
                confirmation = await wait()
            if confirmation.status == "timeout":
                yield event.plain_result("确认超时，操作未执行")
                return
            if confirmation.status == "busy":
                yield event.plain_result("已有待确认操作，请先发送“确认”或“取消”")
                return
            if confirmation.status != "confirmed":
                yield event.plain_result("操作已取消，未清理重建缓存")
                return
            event = confirmation.event or event
            if not event.is_admin():
                yield event.plain_result("该操作需要管理员权限")
                return
            current_status = await self.memory_mgr.get_rebuild_cache_status()
            if (
                self.memory_mgr.rebuild_cache_fingerprint(current_status)
                != cache_fingerprint
            ):
                yield event.plain_result("重建缓存状态已变化，请重新预览确认")
                return
            result = await self.memory_mgr.clear_rebuild_cache()
            report = "[清理重建缓存]\n"
            report += f"  缓存记录数: {cache_status.get('memory_records', 0)}\n"
            report += f"  缓冲写入数: {cache_status.get('pending_writes', 0)}\n"
            report += f"  上次状态: {cache_status.get('status', '无')}\n"
            report += f"  源知识库: {cache_status.get('source_kb', '无')}\n"
            report += f"  目标知识库: {cache_status.get('target_kb', '无')}\n"
            report += "  清理结果:\n"
            for key, ok in result.items():
                report += f"    {key}: {'成功' if ok else '失败'}\n"
            yield event.plain_result(report.rstrip("\n"))
            return

        target_kb_name = args["to"] or None
        logger.debug(
            "[简单长期记忆] rebuild 命令开始: target_kb=%s, clear_cache=%s, "
            "current_kb=%s",
            target_kb_name or "(current)",
            args["clear_cache"],
            self.memory_mgr.current_kb_name,
        )

        # --to 与当前 KB 同名时视为原地重建
        if target_kb_name and self.memory_mgr.current_kb_name == target_kb_name:
            target_kb_name = None

        source_kb_id = await self.memory_mgr.get_kb_id_by_name(
            self.memory_mgr.current_kb_name
        )
        target_kb_id = (
            await self.memory_mgr.get_kb_id_by_name(target_kb_name)
            if target_kb_name
            else source_kb_id
        )
        source_count = await self.memory_mgr.count_kb_memory_records_by_name(
            self.memory_mgr.current_kb_name
        )
        target_count = (
            await self.memory_mgr.count_kb_memory_records_by_name(target_kb_name)
            if target_kb_name
            else source_count
        )
        target_missing = target_kb_name is not None and not target_kb_id
        mode = "迁移" if target_kb_name else "重建"
        report = (
            f"[{mode}确认]\n"
            f"  当前知识库: {self.memory_mgr.current_kb_name}\n"
            f"  目标知识库: {target_kb_name or self.memory_mgr.current_kb_name}\n"
            f"  当前记忆数: {source_count}\n"
        )
        if target_kb_name:
            if target_missing:
                async for chunk in self._cmd_rebuild_create(
                    event, target_kb_name, source_count=source_count
                ):
                    yield chunk
                return
            report += f"  目标已有记忆数: {target_count}\n"
            if target_count > 0:
                report += "  目标已有记忆，执行前需要先清空或更换目标"
                yield event.plain_result(report)
                return
        report += "  请在本会话发送“确认”执行，发送“取消”放弃"
        with _confirmation_session(
            event, _get_confirmation_waiters(self), text=report
        ) as (prompt, wait):
            if prompt is not None:
                yield prompt
            confirmation = await wait()
        logger.debug(
            "[简单长期记忆] rebuild 确认预览: mode=%s, source_count=%s, "
            "target_count=%s, target_missing=%s, session_confirmation=%s",
            mode,
            source_count,
            target_count,
            target_missing,
            True,
        )
        if confirmation.status == "timeout":
            yield event.plain_result("确认超时，操作未执行")
            return
        if confirmation.status == "busy":
            yield event.plain_result("已有待确认操作，请先发送“确认”或“取消”")
            return
        if confirmation.status != "confirmed":
            yield event.plain_result("操作已取消，未执行重建或迁移")
            return
        event = confirmation.event or event
        if not event.is_admin():
            yield event.plain_result("该操作需要管理员权限")
            return
        current_source_id = await self.memory_mgr.get_kb_id_by_name(
            self.memory_mgr.current_kb_name
        )
        current_target_id = (
            await self.memory_mgr.get_kb_id_by_name(target_kb_name)
            if target_kb_name
            else current_source_id
        )
        if current_source_id != source_kb_id or current_target_id != target_kb_id:
            yield event.plain_result("知识库状态已变化，请重新预览确认")
            return
        if not source_kb_id:
            yield event.plain_result("当前知识库不存在，请检查配置")
            return
        if target_kb_name and not target_kb_id:
            yield event.plain_result("目标知识库不存在，请重新预览确认")
            return
        current_source_count = await self.memory_mgr.count_kb_memory_records_by_name(
            self.memory_mgr.current_kb_name
        )
        current_target_count = (
            await self.memory_mgr.count_kb_memory_records_by_name(target_kb_name)
            if target_kb_name
            else current_source_count
        )
        if current_source_count != source_count or current_target_count != target_count:
            yield event.plain_result("确认期间记忆数量已变化，请重新预览确认")
            return
        if target_kb_name:
            yield event.plain_result(
                f"正在迁移记忆到知识库 '{target_kb_name}'，请稍候..."
            )
        else:
            yield event.plain_result("正在当前知识库重建所有记忆，请稍候...")
        yield event.plain_result(await self._run_rebuild(event, target_kb_name))

    async def _run_rebuild(
        self, event: AstrMessageEvent, target_kb_name: str | None = None
    ) -> str:
        """执行重建/迁移并格式化报告；异常日志仅记录类型，不回显异常正文。"""
        source_kb_name = self.memory_mgr.current_kb_name
        cmd_prefix = _render_cmd_prefix(self._get_cmd_prefix(event.unified_msg_origin))
        logger.debug(
            "[简单长期记忆] rebuild 执行确认: target_kb=%s",
            target_kb_name or "(current)",
        )
        try:
            result = await self.memory_mgr.rebuild_memories(
                target_kb_name=target_kb_name
            )
            logger.debug(
                "[简单长期记忆] rebuild 执行返回: status=%s, total=%s, success=%s, "
                "failed=%s, pending_flushed=%s, verification=%s",
                result.get("status"),
                result.get("total"),
                result.get("success"),
                result.get("failed"),
                result.get("pending_flushed"),
                result.get("verification", {}).get("passed"),
            )
            return await self._format_rebuild_report(
                result,
                source_kb_name=source_kb_name,
                cmd_prefix=cmd_prefix,
            )
        except ValueError as exc:
            return str(exc)
        except Exception as exc:
            logger.warning(
                "[简单长期记忆] rebuild 执行失败: error_type=%s",
                type(exc).__name__,
            )
            return f"重建失败: {type(exc).__name__}"

    async def _format_rebuild_report(
        self,
        result: dict[str, Any],
        *,
        source_kb_name: str,
        cmd_prefix: str,
    ) -> str:
        """把 rebuild_memories 结果格式化为完成/中断报告，并在迁移提交后保存配置。"""
        if result.get("status", "completed") == "interrupted":
            mode = "迁移" if result["is_migration"] else "重建"
            error_msg = result.get("error", "未知错误")
            if result["is_migration"] and result.get("success", 0) > 0:
                error_msg += "；目标知识库可能已有已写入副本，源知识库未确认清理完成"
            return (
                f"[{mode}异常终止]\n"
                f"  原因: {error_msg}\n"
                f"  已处理: {result['success']} 条\n"
                f"  缓冲写入: {result.get('pending_flushed', 0)} 条"
                "\n\n  重建缓存已保留，请排查问题后重试。"
                "\n  确认无需恢复后可执行:"
                f"\n  {cmd_prefix}memory rebuild --clear-cache"
            )

        mode = "迁移" if result["is_migration"] else "重建"
        report = (
            f"[{mode}完成]\n"
            f"  目标知识库: {result['target_kb']}\n"
            f"  总计: {result['total']}\n"
            f"  成功: {result['success']}\n"
            f"  失败: {result['failed']}"
        )
        if result["pending_flushed"]:
            report += f"\n  缓冲写入: {result['pending_flushed']} 条"

        verification = result.get("verification", {})
        if verification:
            report += "\n\n[完整性校验]"
            if verification.get("error"):
                report += f"\n  校验异常: {verification['error']}"
            elif verification["passed"]:
                report += (
                    "\n  状态: 通过"
                    f"\n  预期: {verification['expected']} 条, "
                    f"实际: {verification['actual']} 条"
                )
            else:
                report += (
                    "\n  状态: 不一致"
                    f"\n  预期: {verification['expected']} 条, "
                    f"实际: {verification['actual']} 条, "
                    f"差异: {verification['diff']:+d} 条"
                )

        config_saved = False
        if result["is_migration"] and result.get("migration_committed"):
            config_saved = await self._persist_kb_name(result["target_kb"])
        if result["is_migration"]:
            if result.get("migration_committed"):
                report += f"\n\n  插件已切换到知识库: {result['target_kb']}"
                if config_saved:
                    report += "\n  插件配置已保存，重启后仍使用该知识库"
                else:
                    report += (
                        "\n  插件配置写入失败，请把知识库选项改为 "
                        f"{result['target_kb']}，否则重启会回退"
                    )
                report += (
                    "\n  迁移只复制，源库数据仍在，可按需分别清理:"
                    f"\n  {cmd_prefix}memory rebuild --clean-source {source_kb_name}"
                    f"\n  {cmd_prefix}memory rebuild --drop-source {source_kb_name}"
                )
            else:
                report += "\n\n  迁移未完成（存在失败），插件仍使用原知识库"

        if verification and verification.get("passed"):
            report += (
                "\n\n  数据校验通过，请确认记忆无误后执行:"
                f"\n  {cmd_prefix}memory rebuild --clear-cache"
            )
        elif (
            verification
            and not verification.get("passed")
            and not verification.get("error")
        ):
            report += (
                "\n\n  数据校验未通过，请排查后重试。"
                "重建缓存已保留，可执行:"
                f"\n  {cmd_prefix}memory rebuild --clear-cache 清理缓存"
            )
        return report

    async def _persist_kb_name(self, target_kb_name: str) -> bool:
        """把插件配置的知识库选项写为目标库。"""
        try:
            self._config_store["kb_name"] = [target_kb_name]
            self.config["kb_name"] = [target_kb_name]
            await self._config_store.save_config_async()
            return True
        except Exception as e:
            logger.warning(f"[简单长期记忆] 写入知识库配置失败: {e}")
            return False

    async def _drop_created_kb(self, kb_id: str) -> bool:
        """删除本次流程新建的知识库，失败返回 False。"""
        try:
            return bool(await self.context.kb_manager.delete_kb(kb_id))
        except Exception as e:
            logger.warning(f"[简单长期记忆] 删除新建知识库失败: {e}")
            return False

    async def _cmd_rebuild_create(
        self,
        event: AstrMessageEvent,
        target_kb_name: str,
        *,
        source_count: int,
    ) -> AsyncGenerator[Any, None]:
        """目标库不存在时：确认创建、选模型、预检、建库、迁移、写配置。"""
        if self._kb_create_lock.locked():
            yield event.plain_result("已有建库或迁移流程在进行中，请稍后重试")
            return

        async with self._kb_create_lock:
            with _confirmation_session(
                event,
                _get_confirmation_waiters(self),
                text=(
                    f"[创建确认]\n"
                    f"  知识库 '{target_kb_name}' 不存在\n"
                    f"  当前知识库: {self.memory_mgr.current_kb_name}"
                    f"（{source_count} 条记忆）\n"
                    f"  回复“确认”创建并选择嵌入模型，发送“取消”放弃"
                ),
            ) as (prompt, wait):
                if prompt is not None:
                    yield prompt
                create_confirm = await wait()
            if create_confirm.status == "timeout":
                yield event.plain_result("确认超时，未创建知识库")
                return
            if create_confirm.status == "busy":
                yield event.plain_result("已有待确认操作，请先发送“确认”或“取消”")
                return
            if create_confirm.status != "confirmed":
                yield event.plain_result("操作已取消，未创建知识库")
                return
            event = create_confirm.event or event
            if not event.is_admin():
                yield event.plain_result("该操作需要管理员权限")
                return

            providers = _list_embedding_providers(self.context)
            if not providers:
                yield event.plain_result(
                    "没有可用的嵌入模型，请先在模型提供商中添加 embedding 提供商"
                )
                return
            if await self.memory_mgr.kb_exists(target_kb_name):
                yield event.plain_result(
                    f"知识库 '{target_kb_name}' 已存在，"
                    f"请直接使用 --to {target_kb_name}"
                )
                return

            lines = ["[选择嵌入模型]"]
            for index, provider in enumerate(providers, start=1):
                lines.append(
                    f"  {index}. {provider['id']}（{provider['model']}，"
                    f"{provider['dim']} 维）"
                )
            lines.append(f"  回复 1-{len(providers)} 选择，发送“取消”放弃")
            yield event.plain_result("\n".join(lines))

            choice = await _wait_for_choice(
                event, _get_confirmation_waiters(self), len(providers)
            )
            if choice.status == "timeout":
                yield event.plain_result("选择超时，未创建知识库")
                return
            if choice.status == "busy":
                yield event.plain_result("已有待确认操作，请先发送“确认”或“取消”")
                return
            if choice.status != "selected":
                yield event.plain_result("操作已取消，未创建知识库")
                return

            event = choice.event or event
            if not event.is_admin():
                yield event.plain_result("该操作需要管理员权限")
                return
            provider = providers[choice.index - 1]
            ready, detail = await _preflight_embedding(provider)
            if not ready:
                yield event.plain_result(detail)
                return

            cmd_prefix = _render_cmd_prefix(
                self._get_cmd_prefix(event.unified_msg_origin)
            )
            source_kb_name = self.memory_mgr.current_kb_name
            source_kb_id = await self.memory_mgr.get_kb_id_by_name(source_kb_name)
            with _confirmation_session(
                event,
                _get_confirmation_waiters(self),
                text=(
                    f"[迁移确认]\n"
                    f"  源知识库: {source_kb_name}\n"
                    f"  新知识库: {target_kb_name}\n"
                    f"  嵌入模型: {provider['model']}（{provider['dim']} 维）\n"
                    f"  待复制记忆: {source_count} 条\n"
                    f"  迁移只复制，源库保持原样\n"
                    f"  请在本会话发送“确认”执行，发送“取消”放弃"
                ),
            ) as (prompt, wait):
                if prompt is not None:
                    yield prompt
                confirmation = await wait()
            if confirmation.status == "timeout":
                yield event.plain_result("确认超时，未创建知识库")
                return
            if confirmation.status == "busy":
                yield event.plain_result("已有待确认操作，请先发送“确认”或“取消”")
                return
            if confirmation.status != "confirmed":
                yield event.plain_result("操作已取消，未创建知识库")
                return
            event = confirmation.event or event
            if not event.is_admin():
                yield event.plain_result("该操作需要管理员权限")
                return
            current_source_id = await self.memory_mgr.get_kb_id_by_name(
                self.memory_mgr.current_kb_name
            )
            current_source_count = (
                await self.memory_mgr.count_kb_memory_records_by_name(source_kb_name)
            )
            if (
                current_source_id != source_kb_id
                or current_source_count != source_count
            ):
                yield event.plain_result("知识库状态已变化，请重新预览确认")
                return

            try:
                kb_helper = await self.context.kb_manager.create_kb(
                    kb_name=target_kb_name,
                    description=AUTO_CREATED_KB_DESCRIPTION,
                    embedding_provider_id=provider["id"],
                )
            except Exception as e:
                yield event.plain_result(f"创建知识库失败: {e}")
                return
            target_kb_id = kb_helper.kb.kb_id
            yield event.plain_result(
                f"正在迁移记忆到知识库 '{target_kb_name}'，请稍候..."
            )
            try:
                result = await self.memory_mgr.rebuild_memories(
                    target_kb_name=target_kb_name
                )
            except Exception as e:
                logger.exception("[简单长期记忆] 新建知识库迁移异常")
                removed = await self._drop_created_kb(target_kb_id)
                report = f"迁移失败: {e}\n  源知识库未改动"
                if removed:
                    report += f"\n  已删除新建的知识库: {target_kb_name}"
                yield event.plain_result(report)
                return

            committed = bool(result.get("migration_committed"))
            if committed and not result.get("failed"):
                config_saved = await self._persist_kb_name(target_kb_name)
                report = (
                    f"[迁移完成]\n"
                    f"  源知识库: {source_kb_name}\n"
                    f"  新知识库: {target_kb_name}\n"
                    f"  总计: {result['total']}\n"
                    f"  成功: {result['success']}\n"
                    f"  失败: {result['failed']}"
                )
                if result.get("pending_flushed"):
                    report += f"\n  缓冲写入: {result['pending_flushed']} 条"
                verification = result.get("verification", {})
                if verification:
                    report += "\n\n[完整性校验]"
                    status = "通过" if verification.get("passed") else "不一致"
                    report += (
                        f"\n  状态: {status}"
                        f"\n  预期: {verification.get('expected')} 条, "
                        f"实际: {verification.get('actual')} 条"
                    )
                report += "\n  插件已切换到新知识库"
                if config_saved:
                    report += "\n  插件配置已保存，重启后仍使用该知识库"
                else:
                    report += (
                        "\n  插件配置写入失败，请把知识库选项改为 "
                        f"{target_kb_name}，否则重启会回退"
                    )
                report += (
                    "\n  迁移只复制，源库数据仍在，可按需分别清理:"
                    f"\n  {cmd_prefix}memory rebuild --clean-source {source_kb_name}"
                    f"\n  {cmd_prefix}memory rebuild --drop-source {source_kb_name}"
                )
                yield event.plain_result(report)
                return

            remaining = await self.memory_mgr.count_kb_memory_records_by_name(
                target_kb_name
            )
            removed = False
            if remaining == 0:
                removed = await self._drop_created_kb(target_kb_id)
            report = (
                f"[迁移未完成]\n"
                f"  原因: {result.get('error') or '迁移未提交'}\n"
                f"  总计: {result['total']}\n"
                f"  成功: {result['success']}\n"
                f"  失败: {result['failed']}\n"
                f"  源知识库未改动"
            )
            if removed:
                report += f"\n  已删除新建的知识库: {target_kb_name}"
            elif remaining:
                report += (
                    f"\n  新知识库保留 {remaining} 条已写入记录，请人工核对: "
                    f"{target_kb_name}"
                )
            else:
                report += f"\n  新知识库保留在知识库管理中: {target_kb_name}"
            yield event.plain_result(report)

    async def _cmd_cleanup_source(
        self,
        event: AstrMessageEvent,
        source_kb_name: str,
        *,
        drop: bool,
    ) -> AsyncGenerator[Any, None]:
        """清理或删除迁移后的源知识库，两种操作各自单独确认。"""
        check = await self.memory_mgr.verify_migration_source(source_kb_name)
        if not check["ok"]:
            yield event.plain_result(f"不能清理: {check['reason']}")
            return

        if drop:
            title = "[删除旧知识库确认]"
            action = "删除整个知识库（含 doc.db 与 index.faiss 文件）"
        else:
            title = "[清理旧库记忆确认]"
            action = "删除旧库中的插件记忆、关联、接触与缓冲数据，保留知识库本体"
        with _confirmation_session(
            event,
            _get_confirmation_waiters(self),
            text=(
                f"{title}\n"
                f"  源知识库: {source_kb_name}（{check['source_count']} 条记忆）\n"
                f"  当前知识库: {self.memory_mgr.current_kb_name}"
                f"（{check['target_count']} 条记忆）\n"
                f"  操作: {action}\n"
                f"  请在本会话发送“确认”执行，发送“取消”放弃"
            ),
        ) as (prompt, wait):
            if prompt is not None:
                yield prompt
            confirmation = await wait()
        if confirmation.status == "timeout":
            yield event.plain_result("确认超时，操作未执行")
            return
        if confirmation.status == "busy":
            yield event.plain_result("已有待确认操作，请先发送“确认”或“取消”")
            return
        if confirmation.status != "confirmed":
            yield event.plain_result("操作已取消，未执行清理")
            return
        event = confirmation.event or event
        if not event.is_admin():
            yield event.plain_result("该操作需要管理员权限")
            return

        recheck = await self.memory_mgr.verify_migration_source(source_kb_name)
        if not recheck["ok"]:
            yield event.plain_result(f"核对未通过，操作未执行: {recheck['reason']}")
            return

        if drop:
            result = await self.memory_mgr.drop_migration_source_kb(source_kb_name)
            if not result["ok"]:
                yield event.plain_result(f"删除失败: {result['reason']}")
                return
            yield event.plain_result(
                f"[已删除旧知识库]\n"
                f"  知识库: {result['kb_name']}\n"
                f"  记忆: {result['memory_count']} 条"
            )
            return

        result = await self.memory_mgr.clean_migration_source(source_kb_name)
        if not result["ok"]:
            yield event.plain_result(f"清理失败: {result['reason']}")
            return
        yield event.plain_result(
            f"[已清理旧库记忆]\n"
            f"  知识库: {result['kb_name']}\n"
            f"  记忆: {result['memory_count']} 条\n"
            f"  关联: {result['links']} 条\n"
            f"  接触记录: {result['contacts']} 条\n"
            f"  缓冲行: {result['inbox']} 条"
        )

    async def _fetch_review_memories(
        self, items: list[dict[str, Any]]
    ) -> dict[str, dict[str, Any]] | None:
        """批量查询待审条目引用的知识库记忆；KB 未就绪、重建中或查询失败返回 None。"""
        mgr = self.memory_mgr
        if not mgr or not mgr.is_kb_connected or getattr(mgr, "is_rebuilding", False):
            return None
        uris = collect_review_uris(items)
        if not uris:
            return {}
        try:
            return await mgr.get_memories_by_uris(uris, include_deprecated=True)
        except Exception as e:
            logger.debug(
                "[简单长期记忆] 解析待审关联记忆失败，降级跳过自动清理: error_type=%s",
                type(e).__name__,
            )
            return None

    async def _resolve_review_memories(
        self, items: list[dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        """批量解析待审条目引用的知识库记忆，失败时降级为空映射。"""
        return await self._fetch_review_memories(items) or {}

    async def _prune_stale_review_locked(
        self,
        queue: list[Any],
        overflow: list[Any],
        *,
        keep_ids: set[int] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], int, int]:
        """在持有 _review_lock 时检测并标记已失效的待审项（调用方负责写回 KV）。"""
        pending_items = [
            q for q in queue if isinstance(q, dict) and q.get("status") == "pending"
        ]
        valid_overflow = [
            entry
            for entry in overflow
            if isinstance(entry, dict) and isinstance(entry.get("op"), dict)
        ]
        resolved = await self._fetch_review_memories(pending_items + valid_overflow)
        if resolved is None:
            return valid_overflow, {}, 0, 0

        keep = keep_ids or set()
        pruned_queue = 0
        for item in pending_items:
            if item.get("id") in keep:
                continue
            if review_op_stale_reason(item.get("op"), resolved):
                item["status"] = "expired"
                pruned_queue += 1

        kept_overflow: list[dict[str, Any]] = []
        pruned_overflow = 0
        for entry in valid_overflow:
            if review_op_stale_reason(entry.get("op"), resolved):
                pruned_overflow += 1
                continue
            kept_overflow.append(entry)
        if pruned_overflow:
            overflow[:] = kept_overflow

        if pruned_queue or pruned_overflow:
            logger.info(
                "[简单长期记忆] 自动清理失效待审项: 队列 %s 条, 溢出 %s 条",
                pruned_queue,
                pruned_overflow,
            )
        return kept_overflow, resolved, pruned_queue, pruned_overflow

    async def _load_pending_review(
        self,
        *,
        prune_stale: bool = True,
        keep_ids: set[int] | None = None,
    ) -> tuple[list[dict[str, Any]], int, dict[str, dict[str, Any]], int]:
        """读取当前待审列表、溢出数量与已解析记忆，并自动清理引用已失效记忆的条目。"""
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
            if prune_stale:
                (
                    kept_overflow,
                    resolved,
                    pruned_queue,
                    pruned_overflow,
                ) = await self._prune_stale_review_locked(
                    queue, overflow, keep_ids=keep_ids
                )
                if pruned_queue:
                    await self.put_kv_data("maintenance_pending_review", queue)
                if pruned_overflow:
                    await self.put_kv_data(
                        "maintenance_pending_review_overflow", kept_overflow
                    )
                pending = [
                    q
                    for q in queue
                    if isinstance(q, dict) and q.get("status") == "pending"
                ]
                return (
                    pending,
                    len(kept_overflow),
                    resolved,
                    pruned_queue + pruned_overflow,
                )

            pending = [
                q for q in queue if isinstance(q, dict) and q.get("status") == "pending"
            ]
            resolved = await self._resolve_review_memories(pending)
            return pending, len(overflow), resolved, 0

    async def _build_review_card_payload(
        self,
        pending: list[dict[str, Any]],
        *,
        overflow_count: int = 0,
        notice: str = "",
        error: str = "",
        resolved: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        resolved_map = (
            resolved
            if resolved is not None
            else await self._resolve_review_memories(pending)
        )
        data = build_review_card_data(
            pending,
            resolved=resolved_map,
            overflow_count=overflow_count,
            notice=notice,
            error=error,
        )
        data["snapshot"] = self._build_review_snapshot_summary(pending)
        return data

    async def _build_review_workbench_payload(
        self,
        pending: list[dict[str, Any]],
        selected_id: int | None,
        *,
        overflow_count: int = 0,
        notice: str = "",
        error: str = "",
        resolved: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        resolved_map = (
            resolved
            if resolved is not None
            else await self._resolve_review_memories(pending)
        )
        data = build_review_workbench_data(
            pending,
            selected_id,
            resolved=resolved_map,
            overflow_count=overflow_count,
            notice=notice,
            error=error,
        )
        data["snapshot"] = self._build_review_snapshot_summary(pending)
        return data

    @staticmethod
    def _pending_review_snapshot(items: list[Any]) -> list[tuple[int, str]]:
        """提取全部 pending 条目的 ID 与操作指纹，不含原始正文。"""
        return [
            (item["id"], _review_item_fingerprint(item))
            for item in items
            if isinstance(item, dict)
            and item.get("status") == "pending"
            and isinstance(item.get("id"), int)
            and not isinstance(item.get("id"), bool)
        ]

    @staticmethod
    def _review_snapshot_digest(snapshot: list[tuple[int, str]]) -> str:
        """计算 pending 快照列表的 SHA-256 摘要。"""
        return hashlib.sha256(
            json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()

    @classmethod
    def _build_review_snapshot_summary(cls, pending: list[dict[str, Any]]) -> str:
        """生成完整 pending 快照的摘要字符串，供 approve_all 复核队列是否变化。"""
        snapshot = cls._pending_review_snapshot(pending)
        return cls._review_snapshot_digest(snapshot) if snapshot else ""

    async def _execute_approve_all_snapshot(self, expected_digest: str) -> str:
        """在 _review_lock 内比对快照摘要并批准当前快照，调用方不得持锁等待用户。"""
        if not expected_digest:
            return "审核快照缺失，请刷新后重试"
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
            current_snapshot = self._pending_review_snapshot(queue)
            if (
                not current_snapshot
                or len({item_id for item_id, _ in current_snapshot})
                != len(current_snapshot)
                or self._review_snapshot_digest(current_snapshot) != expected_digest
            ):
                return "待审队列已变化，请重新预览确认"
            for item_id, _ in current_snapshot:
                await self._decide_review_item_locked(
                    "approve", item_id, queue, overflow
                )
            final_status = {
                item["id"]: item.get("status")
                for item in queue
                if isinstance(item, dict) and isinstance(item.get("id"), int)
            }
            approved = sum(
                final_status.get(item_id) == "approved"
                for item_id, _ in current_snapshot
            )
            failed = sum(
                final_status.get(item_id) == "pending"
                for item_id, _ in current_snapshot
            )
            invalidated = len(current_snapshot) - approved - failed
            return (
                f"批量审批完成: 成功 {approved}，失效 {invalidated}，"
                f"失败 {failed}（保留待审）"
            )

    @staticmethod
    def _format_pruned_notice(pruned_count: int) -> str:
        if pruned_count <= 0:
            return ""
        return f"已自动清理 {pruned_count} 条关联记忆已失效的待审项"

    @memory_group.command("review")
    async def cmd_review(self, event: AstrMessageEvent):
        """争议审查 /memory review [list|detail [id]|approve <id>|reject <id>|approve-all|clear]"""
        if not event.is_admin():
            yield event.plain_result("仅管理员可用")
            return
        args = _parse_command_args(event, "memory review").strip().split()
        action = args[0] if args else "list"

        if action == "list":
            (
                pending,
                overflow_count,
                resolved,
                pruned_count,
            ) = await self._load_pending_review()
            prune_notice = self._format_pruned_notice(pruned_count)
            if not pending:
                suffix = f"（{prune_notice}）" if prune_notice else ""
                if overflow_count:
                    yield event.plain_result(
                        f"✅ 当前无待审争议项，另有 {overflow_count} 条操作等待队列容量释放{suffix}"
                    )
                else:
                    yield event.plain_result(f"✅ 无待审争议项{suffix}")
                return
            lines = [f"📝 待审争议 ({len(pending)} 条)："]
            if prune_notice:
                lines.append(prune_notice)
            for item in pending:
                op = item.get("op") if isinstance(item.get("op"), dict) else {}
                summary = review_item_summary(op, resolved)
                reason = str(item.get("verdict_reason") or "").strip()
                detail_hint = (
                    f"{summary} | {reason}"
                    if summary and reason
                    else (summary or reason)
                )
                lines.append(
                    f"#{item['id']} [{item.get('op_type', '?')}] "
                    f"{detail_hint} ({item.get('created_at', '')})"
                )
            if overflow_count:
                lines.append(
                    f"\n另有 {overflow_count} 条操作等待队列容量释放后自动进入待审"
                )
            lines.append("\n/memory review detail <id> 查看详情")
            lines.append("/memory review approve <id> 批准")
            lines.append("/memory review approve-all 全部批准")
            lines.append("/memory review reject <id> 废案")
            lines.append("/memory review clear 清空")
            text = "\n".join(lines)
            if _chatui_view_supported(event):
                # ChatUI 平台发精简交互卡片，text 同时作为非 ChatUI 平台的文字回退
                yield event.view_result(
                    name=REVIEW_VIEW_NAME,
                    data=await self._build_review_card_payload(
                        pending,
                        overflow_count=overflow_count,
                        notice=prune_notice,
                        resolved=resolved,
                    ),
                    text=text,
                    title="记忆待审列表",
                )
            else:
                yield event.chain_result(
                    self._build_review_view_outcome(
                        event, pending, pending[0], text=text
                    )
                )

        elif action == "detail":
            (
                pending,
                overflow_count,
                resolved,
                pruned_count,
            ) = await self._load_pending_review()
            prune_notice = self._format_pruned_notice(pruned_count)
            if not pending:
                suffix = f"（{prune_notice}）" if prune_notice else ""
                yield event.plain_result(f"✅ 无待审争议项{suffix}")
                return
            target_id: int | None = None
            if len(args) >= 2:
                try:
                    target_id = int(args[1])
                except ValueError:
                    yield event.plain_result("id 必须是数字")
                    return
                if not any(q.get("id") == target_id for q in pending):
                    yield event.plain_result(
                        f"未找到待审项 #{target_id}（可能已被处理或关联记忆已失效）"
                    )
                    return
            workbench_data = await self._build_review_workbench_payload(
                pending,
                target_id,
                overflow_count=overflow_count,
                notice=prune_notice,
                resolved=resolved,
            )
            detail_text = format_review_detail_text(workbench_data["selected"])
            if _chatui_view_supported(event):
                yield event.view_result(
                    name=REVIEW_DETAIL_VIEW_NAME,
                    data=workbench_data,
                    text=detail_text,
                    title="记忆审核详情",
                )
            else:
                selected = next(
                    q for q in pending if q.get("id") == workbench_data["selected_id"]
                )
                yield event.chain_result(
                    self._build_review_view_outcome(
                        event, pending, selected, text=detail_text
                    )
                )

        elif action == "clear":
            async with self._review_lock:
                await self.put_kv_data("maintenance_pending_review", [])
                await self.put_kv_data("maintenance_pending_review_overflow", [])
            yield event.plain_result("✅ 待审队列及溢出暂存已清空")

        elif action in ("approve", "reject"):
            if len(args) < 2:
                yield event.plain_result(f"用法: /memory review {action} <id>")
                return
            try:
                target_id = int(args[1])
            except ValueError:
                yield event.plain_result("id 必须是数字")
                return
            (
                feedback,
                _pending,
                _next_id,
                _overflow_count,
                _resolved,
            ) = await self._decide_review_item(action, target_id)
            yield event.plain_result(feedback)
        elif action == "approve-all":
            if len(args) > 1:
                yield event.plain_result("用法: /memory review approve-all")
                return
            if _chatui_view_supported(event):
                (
                    pending,
                    overflow_count,
                    resolved,
                    pruned_count,
                ) = await self._load_pending_review()
                if not pending:
                    prune_notice = self._format_pruned_notice(pruned_count)
                    suffix = f"（{prune_notice}）" if prune_notice else ""
                    yield event.plain_result(f"当前无待审条目{suffix}")
                    return
                if self._scheduler is None:
                    yield event.plain_result("后台调度器未运行，无法执行审批")
                    return
                text = (
                    f"当前共有 {len(pending)} 条待审争议（不含 {overflow_count} 条溢出）。\n"
                    "请在卡片中点击“全部通过”确认；仅批准当前快照，队列变化需刷新后重试。"
                )
                yield event.view_result(
                    name=REVIEW_VIEW_NAME,
                    data=await self._build_review_card_payload(
                        pending,
                        overflow_count=overflow_count,
                        notice="点击“全部通过”可批量批准当前快照中的全部待审项",
                        resolved=resolved,
                    ),
                    text=text,
                    title="记忆待审列表",
                )
                return
            async for chunk in self._approve_all_pending_review(event):
                yield chunk
        else:
            yield event.plain_result(
                "用法: /memory review [list|detail [id]|approve <id>|reject <id>|approve-all|clear]"
            )

    async def _decide_review_item(
        self,
        action: str,
        target_id: int,
        *,
        expected_fingerprint: str | None = None,
    ) -> tuple[str, list[dict[str, Any]], int | None, int, dict[str, dict[str, Any]]]:
        """裁决一条待审项；approve 复用 runner.execute_approved，失败保留待审可重试。"""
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
            if expected_fingerprint is not None:
                matches = [
                    q
                    for q in queue
                    if isinstance(q, dict)
                    and q.get("status") == "pending"
                    and q.get("id") == target_id
                ]
                if len(matches) != 1:
                    return (
                        f"未找到唯一的待审项 #{target_id}（可能已被处理），请刷新列表",
                        [],
                        None,
                        len(overflow),
                        {},
                    )
                if _review_item_fingerprint(matches[0]) != expected_fingerprint:
                    return (
                        "待审项内容已变化，请重新执行 /memory review 查看",
                        [],
                        None,
                        len(overflow),
                        {},
                    )
            return await self._decide_review_item_locked(
                action, target_id, queue, overflow
            )

    async def _decide_review_item_locked(
        self,
        action: str,
        target_id: int,
        queue: list[dict[str, Any]],
        overflow: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]], int | None, int, dict[str, dict[str, Any]]]:
        """在已持有 _review_lock 时裁决单条待审项，供单条与 approve-all 复用。"""
        pending = [
            q for q in queue if isinstance(q, dict) and q.get("status") == "pending"
        ]
        found = next((q for q in pending if q.get("id") == target_id), None)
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
                q for q in queue if isinstance(q, dict) and q.get("status") == "pending"
            ]
            fallback_id = remaining[0].get("id") if remaining else None
            return (
                f"未找到待审项 #{target_id}（可能已被处理）",
                remaining,
                fallback_id,
                len(kept_overflow),
                resolved,
            )

        if action == "reject":
            found["status"] = "rejected"
            (
                kept_overflow,
                resolved,
                _pruned_queue,
                pruned_overflow,
            ) = await self._prune_stale_review_locked(queue, overflow)
            await self.put_kv_data("maintenance_pending_review", queue)
            if pruned_overflow:
                await self.put_kv_data(
                    "maintenance_pending_review_overflow", kept_overflow
                )
            remaining = [
                q for q in queue if isinstance(q, dict) and q.get("status") == "pending"
            ]
            next_id = _next_review_selection(pending, target_id, remaining)
            return (
                f"🚫 #{target_id} 已废案",
                remaining,
                next_id,
                len(kept_overflow),
                resolved,
            )

        # 批准前先校验关联记忆是否仍有效，避免已删除/已废弃目标反复执行失败卡在待审队列
        pre_resolved = await self._fetch_review_memories([found])
        if pre_resolved is not None:
            stale_reason = review_op_stale_reason(found.get("op"), pre_resolved)
            if stale_reason:
                found["status"] = "expired"
                (
                    kept_overflow,
                    resolved,
                    _pruned_queue,
                    pruned_overflow,
                ) = await self._prune_stale_review_locked(queue, overflow)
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
                next_id = _next_review_selection(pending, target_id, remaining)
                reason_text = (
                    "已不存在" if stale_reason == "missing" else "已处于废弃状态"
                )
                return (
                    f"#{target_id} 引用的记忆{reason_text}，已自动清理",
                    remaining,
                    next_id,
                    len(kept_overflow),
                    resolved,
                )

        runner = self._scheduler.runner if self._scheduler else None
        if not runner:
            resolved = await self._resolve_review_memories(pending)
            return (
                f"⚠️ #{target_id} 调度器未运行，无法执行",
                pending,
                target_id,
                len(overflow),
                resolved,
            )
        try:
            ok = await runner.execute_approved(found.get("op", {}))
        except Exception as e:
            resolved = await self._resolve_review_memories(pending)
            return (
                f"⚠️ #{target_id} 执行异常: {type(e).__name__}",
                pending,
                target_id,
                len(overflow),
                resolved,
            )
        if not ok:
            resolved = await self._resolve_review_memories(pending)
            return (
                f"⚠️ #{target_id} 执行失败，条目保留待审可重试",
                pending,
                target_id,
                len(overflow),
                resolved,
            )
        found["status"] = "approved"
        (
            kept_overflow,
            resolved,
            _pruned_queue,
            pruned_overflow,
        ) = await self._prune_stale_review_locked(queue, overflow)
        await self.put_kv_data("maintenance_pending_review", queue)
        if pruned_overflow:
            await self.put_kv_data("maintenance_pending_review_overflow", kept_overflow)
        remaining = [
            q for q in queue if isinstance(q, dict) and q.get("status") == "pending"
        ]
        next_id = _next_review_selection(pending, target_id, remaining)
        return (
            f"✅ #{target_id} 已批准并执行",
            remaining,
            next_id,
            len(kept_overflow),
            resolved,
        )

    async def _approve_all_pending_review(
        self, event: AstrMessageEvent
    ) -> AsyncGenerator[Any, None]:
        """预览全量 pending 快照并确认后批量批准；不持锁等待，变化即拒绝。"""
        if not event.is_admin():
            yield event.plain_result("该操作需要管理员权限")
            return
        if self._scheduler is None:
            yield event.plain_result("后台调度器未运行，无法执行审批")
            return

        async with self._review_lock:
            queue = await self.get_kv_data("maintenance_pending_review", None) or []
            if not isinstance(queue, list):
                queue = []
            snapshot = self._pending_review_snapshot(queue)
        if not snapshot:
            yield event.plain_result("当前无待审条目")
            return
        if len({item_id for item_id, _ in snapshot}) != len(snapshot):
            yield event.plain_result("待审队列存在重复 ID，请先清理后再批量审批")
            return
        snapshot_digest = self._review_snapshot_digest(snapshot)
        preview_lines = [
            "[批量审批确认]",
            f"  待审条目: {len(snapshot)} 条（不含溢出）",
        ]
        for item_id, _ in snapshot[:10]:
            preview_lines.append(f"  - #{item_id}")
        if len(snapshot) > 10:
            preview_lines.append(f"  - 其余 {len(snapshot) - 10} 条")
        preview_lines.append(
            f"  请在 {CONFIRMATION_TIMEOUT_SECONDS} 秒内发送“确认”执行，发送“取消”放弃"
        )
        with _confirmation_session(
            event,
            _get_confirmation_waiters(self),
            text="\n".join(preview_lines),
        ) as (prompt, wait):
            if prompt is not None:
                yield prompt
            confirmation = await wait()
        if confirmation.status == "timeout":
            yield event.plain_result("确认超时，操作未执行")
            return
        if confirmation.status == "busy":
            yield event.plain_result("已有待确认操作，请先发送“确认”或“取消”")
            return
        if confirmation.status != "confirmed":
            yield event.plain_result("操作已取消，未审批任何条目")
            return
        if not (confirmation.event and confirmation.event.is_admin()):
            yield event.plain_result("该操作需要管理员权限")
            return

        yield event.plain_result(
            await self._execute_approve_all_snapshot(snapshot_digest)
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

    @filter.ui_action("inspect")
    async def review_inspect_action(self, event: AstrMessageEvent):
        """审核卡片回调：在右侧工作台打开完整详情并刷新当前卡片。"""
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

    @filter.ui_action("select")
    async def review_select_action(self, event: AstrMessageEvent):
        """右侧工作台回调：在同一标签内切换查看另一条待审操作。"""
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

    @filter.ui_action("refresh")
    async def review_refresh_action(self, event: AstrMessageEvent):
        """审核卡片与右侧工作台共用回调：重新拉取最新待审队列。"""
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

    @filter.ui_action("deprecate_memory")
    async def review_deprecate_memory_action(self, event: AstrMessageEvent):
        """右侧工作台回调：废弃当前待审项引用的某条活跃记忆。"""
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

    @filter.ui_action("approve")
    async def review_approve_action(self, event: AstrMessageEvent):
        """审核卡片与工作台回调：通过一条待审操作。"""
        async for result in self._handle_review_action(event, "approve"):
            yield result

    @filter.ui_action("approve_all")
    async def review_approve_all_action(self, event: AstrMessageEvent):
        """审核卡片与工作台回调：按当前视图快照批量批准全部 pending（不含溢出）。"""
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

    @filter.ui_action("reject")
    async def review_reject_action(self, event: AstrMessageEvent):
        """审核卡片与工作台回调：驳回一条待审操作。"""
        async for result in self._handle_review_action(event, "reject"):
            yield result

    def _build_review_view_outcome(
        self,
        event: AstrMessageEvent,
        pending: list[dict[str, Any]],
        selected: dict[str, Any],
        *,
        text: str,
        notice: str = "",
    ) -> list[Any]:
        """组装外部 IM 审核详情文本与按钮行，标示按钮对应的实际待审 ID。"""
        selected_id = selected["id"]
        index = pending.index(selected)
        next_id = (
            pending[(index + 1) % len(pending)]["id"] if len(pending) > 1 else None
        )
        prefix = _render_cmd_prefix(self._get_cmd_prefix(event.unified_msg_origin))
        row = build_review_action_row(selected, next_id=next_id, prefix=prefix)
        if notice:
            text = f"{notice}\n\n{text}"
        text = f"{text}\n\n当前按钮操作对象: #{selected_id}"
        return [Comp.Plain(text), row]

    @staticmethod
    def _parse_review_button_data(data: Any) -> tuple[int, str]:
        """校验审核按钮携带的待审 ID 与指纹。"""
        if not isinstance(data, dict) or set(data) != {"id", "fingerprint"}:
            raise ValueError("无效的审核按钮数据")
        item_id = data.get("id")
        fingerprint = data.get("fingerprint")
        if not isinstance(item_id, int) or isinstance(item_id, bool) or item_id < 1:
            raise ValueError("无效的待审 ID")
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError("无效的待审指纹")
        return item_id, fingerprint

    @staticmethod
    def _review_item_brief(
        item: dict[str, Any], resolved: dict[str, dict[str, Any]]
    ) -> str:
        """生成待审项的一句话摘要，供按钮裁决后提示下一条。"""
        op = item.get("op") if isinstance(item.get("op"), dict) else {}
        op_type = item.get("op_type") or op.get("type") or "?"
        summary = review_item_summary(op, resolved)
        return f"#{item.get('id')} [{op_type}] {summary}".rstrip()

    async def _load_review_button_view(
        self, target_id: int, fingerprint: str, *, advance: bool = False
    ) -> tuple[
        list[dict[str, Any]], dict[str, Any] | None, dict[str, dict[str, Any]], str
    ]:
        """复用 _load_pending_review 校验按钮对应的待审项，并返回详情或循环下一条。"""
        (
            pending,
            _overflow_count,
            resolved,
            pruned_count,
        ) = await self._load_pending_review()
        if not pending:
            suffix = self._format_pruned_notice(pruned_count)
            text = f"当前无待审争议项（{suffix}）" if suffix else "当前无待审争议项"
            return [], None, {}, text
        found = next((q for q in pending if q.get("id") == target_id), None)
        notice = ""
        if found is None:
            selected = pending[0]
            notice = f"原待审项 #{target_id} 已被处理或失效，已切换至当前待审项"
        elif _review_item_fingerprint(found) != fingerprint:
            return [], None, {}, "待审项内容已变化，请重新执行 /memory review 查看"
        elif advance:
            index = pending.index(found)
            selected = pending[(index + 1) % len(pending)]
        else:
            selected = found
        return pending, selected, resolved, notice

    def _format_review_decision_outcome(
        self,
        event: AstrMessageEvent,
        feedback: str,
        pending: list[dict[str, Any]],
        next_id: int | None,
        resolved: dict[str, dict[str, Any]],
        *,
        target_id: int,
    ) -> list[Any]:
        """组装按钮裁决结果与下一条按钮行；无剩余待审项时只返回结果文本。"""
        if not pending or next_id is None:
            return [Comp.Plain(feedback)]
        next_item = next((q for q in pending if q.get("id") == next_id), None)
        if next_item is None:
            return [Comp.Plain(feedback)]
        label = "下一待审项" if next_id != target_id else "保留待审"
        brief = self._review_item_brief(next_item, resolved)
        return self._build_review_view_outcome(
            event,
            pending,
            next_item,
            text=f"{feedback}\n\n{label}: {brief}",
        )

    async def _handle_review_button(
        self, event: AstrMessageEvent, action: str
    ) -> list[Any]:
        """处理外部 IM 审核按钮点击，统一校验平台、权限、交互与参数。"""
        if _chatui_view_supported(event):
            return []
        if not event.is_admin():
            return [Comp.Plain("仅管理员可操作待审队列")]
        interaction = event.get_button_interaction()
        if interaction is None:
            return []
        try:
            target_id, fingerprint = self._parse_review_button_data(interaction.data)
        except ValueError as exc:
            return [Comp.Plain(str(exc))]
        if action in {"approve", "reject"}:
            (
                feedback,
                pending,
                next_id,
                _overflow_count,
                resolved,
            ) = await self._decide_review_item(
                action, target_id, expected_fingerprint=fingerprint
            )
            return self._format_review_decision_outcome(
                event, feedback, pending, next_id, resolved, target_id=target_id
            )
        pending, selected, resolved, notice = await self._load_review_button_view(
            target_id, fingerprint, advance=action == "next"
        )
        if selected is None:
            return [Comp.Plain(notice)]
        detail_text = format_review_detail_text(
            build_review_detail_item(selected, resolved)
        )
        return self._build_review_view_outcome(
            event, pending, selected, text=detail_text, notice=notice
        )

    @filter.button_action("simple_long_memory:review_approve")
    async def review_approve_button(self, event: AstrMessageEvent):
        """外部 IM 审核按钮：批准当前指纹匹配的待审项并给出下一条。"""
        if chain := await self._handle_review_button(event, "approve"):
            yield event.chain_result(chain)

    @filter.button_action("simple_long_memory:review_reject")
    async def review_reject_button(self, event: AstrMessageEvent):
        """外部 IM 审核按钮：驳回当前指纹匹配的待审项并给出下一条。"""
        if chain := await self._handle_review_button(event, "reject"):
            yield event.chain_result(chain)

    @filter.button_action("simple_long_memory:review_detail")
    async def review_detail_button(self, event: AstrMessageEvent):
        """外部 IM 审核按钮：查看当前指纹匹配的待审项详情。"""
        if chain := await self._handle_review_button(event, "detail"):
            yield event.chain_result(chain)

    @filter.button_action("simple_long_memory:review_next")
    async def review_next_button(self, event: AstrMessageEvent):
        """外部 IM 审核按钮：循环切换到下一条待审项并刷新按钮行。"""
        if chain := await self._handle_review_button(event, "next"):
            yield event.chain_result(chain)

    async def _run_memory_test(self, event: AstrMessageEvent) -> str:
        """执行一次记忆写入-读取测试并返回报告"""
        test_content = "memory_test_probe_这是一条测试记忆"
        test_domain = "facts"
        uri = str(MemoryURI.generate(test_domain))
        report = ["[记忆读写测试]"]

        # 写入测试
        try:
            await self.memory_mgr.store_memory(
                event=event,
                content=test_content,
                domain=test_domain,
                uri=uri,
                memory_type=MemoryType.NORMAL,
                disclosure="测试",
                importance=1,
            )
            report.append(f"  写入: 成功 (URI: {uri})")
        except Exception as e:
            report.append(f"  写入: 失败 ({e})")
            return "\n".join(report)

        # 读取测试
        hit = False
        try:
            results = await self.memory_mgr.recall_memories(
                event=event,
                query=test_content,
                top_k=3,
                source="command_test",
            )
            hit = any("memory_test_probe" in r.get("text", "") for r in results)
            report.append(
                f"  召回: {'命中' if hit else '未命中'} (返回 {len(results)} 条)"
            )
        except Exception as e:
            report.append(f"  召回: 失败 ({e})")

        # 清理测试数据
        try:
            deleted = await self.memory_mgr.forget_memory(event=event, uri=uri)
            report.append(
                "  清理: 已删除测试记忆" if deleted > 0 else "  清理: 未找到测试记忆"
            )
        except Exception as e:
            report.append(f"  清理: 失败 ({e})")

        report.append(
            "  结论: " + ("全部通过" if hit else "召回异常，请检查 embedding 配置")
        )
        return "\n".join(report)

    async def _run_maintenance_stage(self, event: AstrMessageEvent, stage: str) -> str:
        """管理员真实执行指定后台阶段，供命令与管理员工具复用。"""
        if not event.is_admin():
            return "该操作需要管理员权限"
        if err := _ensure_initialized(self.memory_mgr):
            return err
        normalized = stage.strip().lower()
        if normalized not in VALID_RUN_STAGES:
            valid = ", ".join(sorted(VALID_RUN_STAGES))
            return f"无效阶段: {stage}（合法值: {valid}）"
        if self.memory_mgr.is_rebuilding:
            return "记忆重建进行中，请稍后重试"
        if self._scheduler is None:
            await self._start_scheduler()
        if self._scheduler is None:
            return "后台调度器不可用，请检查知识库连接"
        runner = self._scheduler.runner
        if runner._running:
            return "后台整理任务正在运行，请稍后重试"
        try:
            report = await runner.run_cycle(stage=normalized)
        except Exception as exc:
            busy = runner._running
            logger.warning(
                "[简单长期记忆] 手动阶段执行失败: stage=%s, busy=%s, error_type=%s",
                normalized,
                busy,
                type(exc).__name__,
            )
            if busy:
                return "后台整理任务正在运行，请稍后重试"
            return f"执行失败: {type(exc).__name__}"
        return self._format_maintenance_run_report(normalized, report)

    @staticmethod
    def _format_maintenance_run_report(stage: str, report: MaintenanceReport) -> str:
        """只回显执行计数、模型调用和阶段错误，不回显正文或异常内容。"""
        lines = [f"[后台整理执行: {stage}]", "  模式: 真实写入"]
        if report.purge_result:
            lines.append(
                f"  purge: 清理 {report.purge_result.get('purged', 0)}，"
                f"关联清理 {report.purge_result.get('links_cleaned', 0)}，"
                f"失败 {report.purge_result.get('failed', 0)}"
            )
        for name, manifest in (
            ("extract", report.extract_manifest),
            ("organizer", report.organizer_manifest),
            ("analyst", report.analyst_manifest),
        ):
            if manifest is not None:
                count = len(manifest.operations) if manifest.parsed else 0
                parsed = "成功" if manifest.parsed else "失败"
                lines.append(f"  {name}: 提案 {count}，解析 {parsed}")
        if report.reviewer_verdicts or stage != "purge":
            approved = sum(
                v.get("verdict") == "approve" for v in report.reviewer_verdicts
            )
            rejected = sum(
                v.get("verdict") == "reject" for v in report.reviewer_verdicts
            )
            lines.append(
                f"  reviewer: 裁决 {len(report.reviewer_verdicts)}"
                f"（通过 {approved}，拒绝 {rejected}）"
            )
        if stage != "purge":
            lines.append(
                f"  执行: 成功 {report.executed_ops}，"
                f"跳过 {report.skipped_ops}，失败 {report.failed_ops}"
            )
            lines.append(
                f"  模型调用: {report.llm_stats.get('calls', 0)}，"
                f"错误 {report.llm_stats.get('errors', 0)}"
            )
        lines.append(f"  阶段错误: {report.stage_errors}")
        return "\n".join(lines)

    async def _run_maintenance_test(self, stage: str) -> str:
        """运行后台阶段 dry-run，并只返回计数摘要。"""
        scheduler = self._scheduler
        if scheduler is None:
            scheduler = MaintenanceScheduler(
                context=self.context,
                memory_mgr=self.memory_mgr,
                config=self.config,
                kv_put=self.put_kv_data,
                kv_get=self.get_kv_data,
            )
        try:
            result = await scheduler.runner.run_test_stage(stage)
        except Exception as e:
            logger.warning(
                "[简单长期记忆] 后台测试失败: stage=%s, error_type=%s",
                stage,
                type(e).__name__,
            )
            return f"[后台整理测试: {stage}]\n  结果: 失败 ({type(e).__name__})\n  模式: dry-run，无持久化写入"

        report = [f"[后台整理测试: {stage}]", "  模式: dry-run（不执行持久化写入）"]
        purge = result.get("purge")
        if isinstance(purge, dict):
            report.append(
                "  purge: 候选 {candidates}，实际清理 {purged}，失败 {failed}".format(
                    candidates=purge.get("candidates", 0),
                    purged=purge.get("purged", 0),
                    failed=purge.get("failed", 0),
                )
            )
        extract = result.get("extract")
        if isinstance(extract, dict):
            metrics = extract.get("metrics") or {}
            inbox_stats = metrics.get("inbox") or {}
            report.append(
                f"  extract: 解析 {'成功' if extract.get('parsed') else '失败'}，"
                f"缓冲行 {inbox_stats.get('rows_fetched', 0)}，{format_extract_counts(metrics)}，"
                f"待处理行={result.get('pending_rows')}，最老时间={result.get('oldest_pending_at') or '—'}，"
                f"新增提案={metrics.get('created', 0)}，更新提案={metrics.get('updated', 0)}"
            )
        for name in ("organizer", "analyst"):
            manifest = result.get(name)
            if isinstance(manifest, dict):
                metrics = manifest.get("metrics") or {}
                parts = [
                    "  {name}: 解析 {parsed}，操作 {operations}，记忆 {memories}，"
                    "向量 {vectors}，缺失 {missing}，候选 {candidates}".format(
                        name=name,
                        parsed="成功" if manifest.get("parsed") else "失败",
                        operations=manifest.get(
                            "operations", manifest.get("ops_count", 0)
                        ),
                        memories=metrics.get("memory_count", 0),
                        vectors=metrics.get("vector_count", 0),
                        missing=metrics.get("vector_missing", 0),
                        candidates=metrics.get("candidates_screened", 0),
                    )
                ]
                if name == "organizer":
                    parts.append(
                        "巡检 {inspected}，上游拒绝 {refused}，预算延期 {deferred}，"
                        "merge {merge}，archive {archive}，update {update}".format(
                            inspected=metrics.get("inspected", 0),
                            refused=metrics.get("inspection_upstream_refused", 0),
                            deferred=metrics.get("inspection_budget_deferred", 0),
                            merge=metrics.get("op_merge", 0),
                            archive=metrics.get("op_archive", 0),
                            update=metrics.get("op_update", 0),
                        )
                    )
                else:
                    parts.append(
                        "link {link}，conflict {conflict}，merge {merge}，上游拒绝 {refused}".format(
                            link=metrics.get("op_new_link", 0),
                            refused=metrics.get("upstream_refused", 0),
                            conflict=metrics.get("op_contradiction", 0),
                            merge=metrics.get("op_merge", 0),
                        )
                    )
                parts.append(
                    "需核验 {needed}，实际核验 {executed}，预算跳过 {skipped}".format(
                        needed=metrics.get("verification_needed", 0),
                        executed=metrics.get("verification_executed", 0),
                        skipped=metrics.get("verification_budget_skipped", 0),
                    )
                )
                report.append("，".join(parts))
        reviewer = result.get("reviewer")
        if isinstance(reviewer, dict):
            report.append(
                "  reviewer: 裁决 {verdicts}，通过 {approved}，拒绝 {rejected}".format(
                    verdicts=reviewer.get(
                        "verdicts", result.get("reviewer_verdicts_count", 0)
                    ),
                    approved=reviewer.get("approved", 0),
                    rejected=reviewer.get("rejected", 0),
                )
            )
        elif "reviewer_verdicts_count" in result:
            report.append(f"  reviewer: 裁决 {result['reviewer_verdicts_count']}")
        llm_stats = result.get("llm_stats") or {}
        report.append(
            "  LLM: 调用 {calls}，缓存命中 {cache_hits}，模型错误 {errors}".format(
                calls=llm_stats.get("calls", 0),
                cache_hits=llm_stats.get("cache_hits", 0),
                errors=llm_stats.get("errors", 0),
            )
        )
        stage_errors = result.get("stage_errors")
        if stage_errors is None:
            stage_errors = sum(
                bool(value.get("error"))
                for value in result.values()
                if isinstance(value, dict)
            )
        report.append(f"  结论: 阶段错误 {stage_errors}")
        return "\n".join(report)

    # ==================== LLM 工具 ====================

    def _format_contact_records(self, records: list[dict[str, Any]], scope: str) -> str:
        """格式化已知接触记录，不包含消息正文。"""
        titles = {
            "self": "当前用户的已知会话",
            "current_group": "当前群的已知联系人",
            "user": "指定用户的已知会话",
        }
        lines = [f"[{titles[scope]}；仅为历史接触，不是完整平台通讯录]"]
        show_bot = bool(self.config.get("share_contacts_across_bots", False))
        for record in records:
            user_id = html.escape(str(record["user_id"]), quote=False)
            sender_name = html.escape(str(record["sender_name"] or ""), quote=False)
            date = str(record["last_seen_at"] or "")[:10] or "未知"
            bot_suffix = (
                f"；bot_id={html.escape(str(record['bot_id']), quote=False)}"
                if show_bot
                else ""
            )
            if scope == "current_group":
                display_name = sender_name or user_id
                lines.append(
                    f"- {display_name}（{user_id}）；最近接触 {date}{bot_suffix}"
                )
                continue
            if record["session_type"] == "group":
                label = record["group_name"] or record["group_id"] or "群聊"
            elif record["session_type"] == "private":
                label = "私聊"
            else:
                label = record["session_type"] or "其他会话"
            label = html.escape(str(label), quote=False)
            lines.append(f"- {label}；最近接触 {date}{bot_suffix}")
        return "<user_history_info>\n" + "\n".join(lines) + "\n</user_history_info>"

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
        if not self.memory_mgr:
            return "Memory plugin not initialized"
        scope = (scope or "self").lower().strip()
        valid_scopes = ("current_group", "self", "user")
        if scope not in valid_scopes:
            valid = ", ".join(valid_scopes)
            return f"Error: invalid scope '{scope}'. Valid scopes: {valid}"
        try:
            limit_value = int(limit)
        except (TypeError, ValueError):
            return f"Error: limit must be an integer between 1 and 20, got '{limit}'"
        if not 1 <= limit_value <= 20:
            return f"Error: limit must be between 1 and 20, got {limit_value}"
        user_id = (user_id or "").strip()
        if scope != "user" and user_id:
            return "Error: user_id is only allowed when scope='user'"
        if scope == "user":
            if not self.config.get("enable_admin_tools", False):
                return (
                    "Administrator memory management tool is disabled in plugin config"
                )
            if not event.is_admin():
                return "Only administrators can query other users' contact records"
            if not user_id:
                return "Error: user_id is required when scope='user'"
        if (
            scope == "current_group"
            and not UMOInfo.parse(event.unified_msg_origin).is_group
        ):
            return "Error: scope='current_group' requires a group conversation"
        records = await self.memory_mgr.list_contact_records(
            event, scope=scope, user_id=user_id, limit=limit_value
        )
        if not records:
            return "No known contact records"
        return self._format_contact_records(records, scope)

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
        if not self.memory_mgr:
            return "Memory plugin not initialized"

        # 参数校验：错误即报错，不静默降级
        domain_filter: str | None = None
        if domain:
            domain_lower = domain.lower().strip()
            if domain_lower not in VALID_TOOL_DOMAINS:
                valid = ", ".join(sorted(VALID_TOOL_DOMAINS))
                return f"Error: invalid domain '{domain}'. Valid domains: {valid}"
            domain_filter = domain_lower

        scope_filter: str | None = None
        if scope:
            scope_lower = scope.lower().strip()
            if scope_lower not in (*VALID_TOOL_SCOPES, MemoryScope.GLOBAL):
                valid = ", ".join(sorted((*VALID_TOOL_SCOPES, MemoryScope.GLOBAL)))
                return f"Error: invalid scope '{scope}'. Valid scopes: {valid}"
            scope_filter = scope_lower

        memories = await self.memory_mgr.recall_memories(
            event,
            query,
            domain=domain_filter,
            memory_scope=scope_filter,
            source="tool_recall",
        )
        if not memories:
            return "No relevant memories found"

        result = format_memory_for_injection(
            memories,
            timezone_name=self._get_display_timezone(event.unified_msg_origin),
            viewer_user_id=self._get_viewer_user_id(event),
        )
        return f"<user_history_info>\n{result}\n</user_history_info>"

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
        if not self.memory_mgr:
            return "Memory plugin not initialized"

        # 参数校验：错误即报错，不静默降级
        mem_type_lower = memory_type.lower().strip()
        if mem_type_lower not in ALLOWED_MEMORY_TYPES:
            valid = ", ".join(sorted(ALLOWED_MEMORY_TYPES))
            return f"Error: invalid memory_type '{memory_type}'. Valid types: {valid}"

        scope_lower = scope.lower().strip()
        if scope_lower == MemoryScope.GLOBAL:
            return (
                "Error: scope 'global' is not allowed here. "
                "Use the memory_admin_mutate tool instead."
            )
        if scope_lower not in VALID_TOOL_SCOPES:
            valid = ", ".join(sorted(VALID_TOOL_SCOPES))
            return f"Error: invalid scope '{scope}'. Valid scopes: {valid}"

        try:
            importance_val = int(importance)
        except (TypeError, ValueError):
            return f"Error: importance must be an integer between 1 and 5, got '{importance}'"
        if importance_val < 1 or importance_val > 5:
            return f"Error: importance must be between 1 and 5, got {importance_val}"

        # group scope 必须在群聊中使用
        if scope_lower == MemoryScope.GROUP:
            parsed_umo = UMOInfo.parse(event.unified_msg_origin)
            if parsed_umo.session_type != "group":
                return "Error: scope 'group' can only be used in group chats"

        content, err = _strict_str(content, "content")
        if err:
            return err
        disclosure, err = _strict_str(disclosure, "disclosure")
        if err:
            return err

        content = _sanitize_memory_content(content)
        if not content:
            return "Invalid memory content"
        disclosure = _sanitize_memory_content(disclosure)[:200] if disclosure else ""

        # 准入闸门：sanitize 后、入库前统一判定；失败 fail closed 不静默降级
        gate_error = await self._gate_tool_content(event, content, disclosure)
        if gate_error:
            return gate_error

        domain = normalize_domain(mem_type_lower)
        uri = str(MemoryURI.generate(domain))

        await self.memory_mgr.store_memory(
            event=event,
            content=content,
            domain=domain,
            uri=uri,
            memory_type=MemoryType.NORMAL,
            disclosure=disclosure,
            importance=importance_val,
            memory_scope=scope_lower,
        )
        return f"Memory stored: {uri}"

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
        if not self.memory_mgr:
            return "Memory plugin not initialized"
        if not uri or not uri.strip():
            return "Error: uri is required"
        importance_val: int | None = None
        if importance is not None:
            if isinstance(importance, bool) or not isinstance(importance, (int, float)):
                return f"Error: importance must be a number between 0.0 and 1.0, got '{importance}'"
            try:
                weight = float(importance)
            except (TypeError, ValueError, OverflowError):
                return f"Error: importance must be a number between 0.0 and 1.0, got '{importance}'"
            if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
                return (
                    f"Error: importance must be between 0.0 and 1.0, got '{importance}'"
                )
            importance_val = 1 + int(weight * 4 + 0.5)
        content, err = _strict_str(content, "content")
        if err:
            return err
        disclosure, err = _strict_str(disclosure, "disclosure")
        if err:
            return err

        uri = uri.strip()
        records = await self.memory_mgr.get_memories_by_uris(
            [uri], include_deprecated=True
        )
        old_memory = records.get(uri)
        if old_memory is None:
            return f"Error: memory not found or not yours: {uri}"
        old_meta = old_memory.get("metadata", {})
        if old_meta.get("deprecated") or not self.memory_mgr._can_user_mutate_owned(
            event, old_meta
        ):
            return f"Error: memory not found or not yours: {uri}"

        new_content = _sanitize_memory_content(content) if content else ""
        if content and not new_content:
            return "Invalid memory content"
        if not content and not disclosure and importance_val is None:
            return "Error: nothing to update"
        final_content = new_content or str(old_memory["content"])
        new_disclosure = (
            _sanitize_memory_content(disclosure)[:200] if disclosure else None
        )
        final_disclosure = (
            new_disclosure
            if new_disclosure is not None
            else str(old_meta.get("disclosure") or "")
        )
        gate_error = await self._gate_tool_content(
            event, final_content, final_disclosure
        )
        if gate_error:
            return gate_error
        try:
            new_uri = await self.memory_mgr.replace_memory(
                old_metadata=old_meta,
                new_content=final_content,
                new_disclosure=new_disclosure,
                updated_by="admin" if event.is_admin() else "user",
                metadata_updates=(
                    {"importance": importance_val}
                    if importance_val is not None
                    else None
                ),
            )
        except Exception as e:
            return f"Error: failed to update memory: {type(e).__name__}"
        return f"Memory updated: {uri} -> {new_uri}"

    def _check_admin_tool_access(self, event: AstrMessageEvent) -> str | None:
        """统一校验管理工具开关、管理员权限与插件初始化。"""
        if self.config.get("enable_admin_tools") is not True:
            return "Error: administrator memory tools are disabled in plugin config"
        if not event.is_admin():
            return "Error: only administrators can use memory admin tools"
        if err := _ensure_initialized(self.memory_mgr):
            return f"Error: {err}"
        return None

    def _canonical_admin_owner_id(
        self, event: AstrMessageEvent, scope: str, owner_id: str
    ) -> str:
        """按原工具严格匹配规范校验删除归属；global 不允许非空归属。"""
        owner_id = owner_id.strip()
        if scope == MemoryScope.GLOBAL:
            if owner_id:
                raise ValueError("owner_id must be empty for scope 'global'")
            return ""
        if not owner_id:
            field = ADMIN_SCOPE_OWNER_FIELDS[scope]
            raise ValueError(f"owner_id is required for scope '{scope}' ({field})")
        if scope == MemoryScope.CONVERSATION and not UMOInfo.parse(owner_id).is_valid:
            raise ValueError(f"invalid conversation UMO: '{owner_id}'")
        return owner_id

    def _build_admin_query_filters(
        self,
        event: AstrMessageEvent,
        user_id: str,
        scope: str,
        domain: str,
        deprecated: bool,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """构造 search/list 共用的管理查询过滤器，拒绝非法范围。"""
        filters: dict[str, Any] = {"deprecated": deprecated}
        if scope:
            scope_value = scope.lower()
            if scope_value not in ADMIN_MANAGED_SCOPES:
                valid = ", ".join(sorted(ADMIN_MANAGED_SCOPES))
                return None, f"Error: invalid scope '{scope}'. Valid scopes: {valid}"
            filters["memory_scope"] = scope_value
        if domain:
            domain_value = domain.lower()
            if domain_value not in VALID_TOOL_DOMAINS:
                valid = ", ".join(sorted(VALID_TOOL_DOMAINS))
                return None, f"Error: invalid domain '{domain}'. Valid domains: {valid}"
            filters["domain"] = domain_value
        if user_id:
            try:
                filters["owner_user_id"] = _normalize_query_user_id(event, user_id)
            except ValueError as exc:
                return None, f"Error: {exc}"
        return filters, None

    @staticmethod
    def _admin_targets_text(memories: list[dict[str, Any]]) -> str:
        targets = []
        for mem in memories:
            raw_meta = mem.get("metadata") or {}
            meta = MemoryMetadata.from_dict(raw_meta)
            if not meta.uri:
                continue
            if meta.memory_scope == MemoryScope.GLOBAL:
                owner_label = "global (omit owner_id)"
            elif meta.memory_scope == MemoryScope.GROUP:
                owner_label = str(raw_meta.get("owner_session_id") or meta.umo)
            elif meta.memory_scope == MemoryScope.CONVERSATION:
                owner_label = str(raw_meta.get("umo") or "")
            else:
                owner_label = str(
                    raw_meta.get("owner_user_id")
                    or meta.owner_user_id
                    or (meta.owner_user_ids[0] if meta.owner_user_ids else "")
                )
            status = "deprecated" if meta.deprecated else "active"
            targets.append(
                f"- uri={meta.uri}; scope={meta.memory_scope}; "
                f"owner_id={owner_label}; status={status}"
            )
        return "\n".join(dict.fromkeys(targets))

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
        if access_err := self._check_admin_tool_access(event):
            return access_err
        action = action.strip().lower() if isinstance(action, str) else ""
        if action not in {"search", "list", "detail", "stats", "review_list"}:
            return "Error: invalid action. Valid actions: search, list, detail, stats, review_list"
        strings: dict[str, str] = {}
        for name, value in (
            ("query", query),
            ("uri", uri),
            ("user_id", user_id),
            ("domain", domain),
            ("scope", scope),
        ):
            cleaned, err = _strict_str(value, name)
            if err:
                return err
            strings[name] = cleaned
        if not isinstance(deprecated, bool):
            return f"Error: deprecated must be a boolean, got '{deprecated}'"
        filters, filter_err = self._build_admin_query_filters(
            event,
            strings["user_id"],
            strings["scope"],
            strings["domain"],
            deprecated,
        )
        if filter_err:
            return filter_err
        filters = filters or {}

        if action == "search":
            query_text = strings["query"]
            if not query_text:
                return "Error: query is required"
            if isinstance(top_k, bool) or not isinstance(top_k, int):
                return (
                    f"Error: top_k must be an integer between 1 and 20, got '{top_k}'"
                )
            if not 1 <= top_k <= 20:
                return f"Error: top_k must be between 1 and 20, got {top_k}"
            if strings["user_id"] or deprecated:
                memories, _ = await self.memory_mgr.query_memories_admin(
                    event, filters=filters, page=1, page_size=top_k, keyword=query_text
                )
            else:
                memories = await self.memory_mgr.recall_memories(
                    event,
                    query_text,
                    domain=filters.get("domain"),
                    top_k=top_k,
                    all_users=True,
                    memory_scope=filters.get("memory_scope"),
                    bump=False,
                    source="tool_admin_query",
                )
            if not memories:
                return (
                    "No deprecated memories found"
                    if deprecated
                    else "No active memories found"
                )
            targets = self._admin_targets_text(memories)
            body = format_memory_for_injection(
                memories,
                timezone_name=self._get_display_timezone(event.unified_msg_origin),
                viewer_user_id=self._get_viewer_user_id(event),
            )
            return (
                "<administrator_memory_management_results>\n"
                f"Exact management targets:\n{targets}\n"
                f"{body}\n</administrator_memory_management_results>"
            )

        if action == "list":
            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                return f"Error: page must be an integer >= 1, got '{page}'"
            if (
                isinstance(page_size, bool)
                or not isinstance(page_size, int)
                or not 1 <= page_size <= 50
            ):
                return f"Error: page_size must be an integer between 1 and 50, got '{page_size}'"
            memories, total = await self.memory_mgr.query_memories_admin(
                event, filters=filters, page=page, page_size=page_size
            )
            if not memories and total == 0:
                return (
                    "No active memories found"
                    if not deprecated
                    else "No deprecated memories found"
                )
            targets = self._admin_targets_text(memories)
            listing = format_memory_for_user(
                memories,
                page=page,
                total=total,
                page_size=page_size,
                management=True,
                command="",
            )
            total_pages = max(1, (total + page_size - 1) // page_size)
            return (
                f"Total: {total} (page {page}/{total_pages}, page_size {page_size})\n"
                f"Exact management targets:\n{targets}\n{listing}"
            )

        if action == "detail":
            uri = strings["uri"]
            if not uri:
                return "Error: uri is required"
            try:
                MemoryURI.parse(uri)
            except ValueError as exc:
                return f"Error: invalid memory URI '{uri}': {exc}"
            detail = await self.memory_mgr.get_memory_detail(event, uri)
            if detail is None:
                return f"Error: memory not found: {uri}"
            return _format_memory_detail(detail)

        if action == "stats":
            return await self._memory_stats_text(event, all_users=True)

        (
            pending,
            overflow_count,
            resolved,
            _,
        ) = await self._load_pending_review(prune_stale=False)
        if not pending:
            return f"No pending review items (overflow: {overflow_count})"
        lines = [f"Pending review items ({len(pending)}, overflow: {overflow_count}):"]
        for item in pending:
            op = item.get("op") if isinstance(item.get("op"), dict) else {}
            summary = review_item_summary(op, resolved)
            reason = str(item.get("verdict_reason") or "").strip()
            lines.append(
                f"#{item.get('id')} [{item.get('op_type', '?')}] {summary} | {reason}".rstrip(
                    " |"
                )
            )
        return "\n".join(lines)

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
        if access_err := self._check_admin_tool_access(event):
            return access_err
        action = action.strip().lower() if isinstance(action, str) else ""
        if action not in {"store", "update", "delete", "restore"}:
            return (
                "Error: invalid action. Valid actions: store, update, delete, restore"
            )
        strings: dict[str, str] = {}
        for name, value in (
            ("uri", uri),
            ("content", content),
            ("scope", scope),
            ("owner_id", owner_id),
            ("domain", domain),
            ("memory_type", memory_type),
            ("disclosure", disclosure),
            ("confirm", confirm),
        ):
            cleaned, err = _strict_str(value, name)
            if err:
                return err
            strings[name] = cleaned
        if importance is not None and (
            isinstance(importance, bool)
            or not isinstance(importance, int)
            or not 1 <= importance <= 5
        ):
            return f"Error: importance must be an integer between 1 and 5, got '{importance}'"
        scope_value = strings["scope"].lower()
        if scope_value and scope_value not in ADMIN_MANAGED_SCOPES:
            valid = ", ".join(sorted(ADMIN_MANAGED_SCOPES))
            return f"Error: invalid scope '{scope}'. Valid scopes: {valid}"
        domain_value = strings["domain"].lower()
        if domain_value and domain_value not in VALID_TOOL_DOMAINS:
            valid = ", ".join(sorted(VALID_TOOL_DOMAINS))
            return f"Error: invalid domain '{domain}'. Valid domains: {valid}"
        uri = strings["uri"]
        content = strings["content"]
        owner_id = strings["owner_id"]
        memory_type = strings["memory_type"]
        disclosure = strings["disclosure"]
        confirm = strings["confirm"]

        if action == "store":
            if uri or confirm:
                return "Error: store does not accept uri or confirm"
            cleaned = _sanitize_memory_content(content)
            if not cleaned:
                return "Error: content is required for store"
            mem_type = memory_type.lower()
            if not mem_type:
                mem_type = "fact"
            if mem_type not in ALLOWED_MEMORY_TYPES:
                valid = ", ".join(sorted(ALLOWED_MEMORY_TYPES))
                return (
                    f"Error: invalid memory_type '{memory_type}'. Valid types: {valid}"
                )
            uri, err = await self.memory_mgr.add_managed_memory(
                event,
                content=cleaned,
                memory_scope=scope_value or MemoryScope.PERSONAL,
                domain=domain_value or normalize_domain(mem_type),
                importance=importance,
                disclosure=_sanitize_memory_content(disclosure)[:200]
                if disclosure
                else "",
                owner_id=owner_id,
            )
            return f"Error: {err}" if err else f"Memory stored: {uri}"

        if action == "update":
            if memory_type or confirm:
                return "Error: update does not accept memory_type or confirm"
            uri = uri.strip() if isinstance(uri, str) else ""
            if not uri:
                return "Error: uri is required"
            try:
                MemoryURI.parse(uri)
            except ValueError as exc:
                return f"Error: invalid memory URI '{uri}': {exc}"
            if owner_id and not scope_value:
                return "Error: owner_id requires scope when updating"
            cleaned_content = None
            if content:
                cleaned_content = _sanitize_memory_content(content)
                if not cleaned_content:
                    return "Invalid memory content"
            cleaned_disclosure = (
                _sanitize_memory_content(disclosure)[:200] if disclosure else None
            )
            updated_uri, err = await self.memory_mgr.edit_managed_memory(
                event,
                uri,
                content=cleaned_content,
                disclosure=cleaned_disclosure,
                importance=importance,
                memory_scope=scope_value or None,
                domain=domain_value or None,
                owner_id=owner_id,
            )
            if err:
                return f"Error: {err}"
            return f"Memory updated: {uri} -> {updated_uri}"

        if action == "restore":
            if (
                any(
                    (
                        content,
                        scope,
                        owner_id,
                        domain,
                        memory_type,
                        disclosure,
                        confirm,
                    )
                )
                or importance is not None
            ):
                return "Error: restore only accepts uri"
            uri = strings["uri"]
            if not uri:
                return "Error: uri is required"
            try:
                MemoryURI.parse(uri)
            except ValueError as exc:
                return f"Error: invalid memory URI '{uri}': {exc}"
            ok, err = await self.memory_mgr.restore_memory(event, uri)
            return f"Error: {err}" if err else f"Memory restored: {uri}"

        # delete: 精确 URI + scope + 归属，确认码绑定含版本号的记录指纹
        if any((content, domain, memory_type, disclosure)) or importance is not None:
            return "Error: delete only accepts uri, scope, owner_id and confirm"
        if not uri or not scope_value:
            return "Error: delete requires uri and scope"
        try:
            MemoryURI.parse(uri)
        except ValueError as exc:
            return f"Error: invalid memory URI '{uri}': {exc}"
        try:
            owner_value = self._canonical_admin_owner_id(event, scope_value, owner_id)
        except ValueError as exc:
            return f"Error: {exc}"
        if self.memory_mgr.is_rebuilding:
            return "Error: 记忆重建进行中，请稍后重试"
        preview = await self.memory_mgr.preview_admin_memory_removal(
            uri, scope_value, owner_value
        )
        if preview["count"] == 0:
            return "Error: active memory not found for the exact URI, scope, and owner"
        expected_code = _confirmation_code("remove-admin", preview["fingerprint"])
        require_confirm = self.config.get("admin_delete_require_confirm") is not False
        if require_confirm and confirm != expected_code:
            owner_field = ADMIN_SCOPE_OWNER_FIELDS.get(scope_value, "")
            return _format_admin_removal_preview(
                uri,
                scope_value,
                owner_value,
                preview,
                expected_code,
                owner_field,
            )
        try:
            outcome = await self.memory_mgr.forget_admin_memory_by_target(
                uri, scope_value, owner_value, preview["fingerprint"]
            )
        except MemoryRebuildingError:
            return "Error: 记忆重建进行中，请稍后重试"
        if outcome["status"] == "changed":
            current = outcome["preview"]
            current_code = _confirmation_code("remove-admin", current["fingerprint"])
            return (
                "Error: memory changed since preview; no deletion occurred.\n"
                + _format_admin_removal_preview(
                    uri,
                    scope_value,
                    owner_value,
                    current,
                    current_code,
                    ADMIN_SCOPE_OWNER_FIELDS.get(scope_value, ""),
                )
            )
        if outcome["status"] == "not_found":
            return "Error: active memory not found for the exact URI, scope, and owner"
        if outcome["status"] != "deleted" or outcome["deleted"] <= 0:
            return "Error: active memory not found or already deleted"
        return f"Memory deleted: {uri} ({outcome['deleted']} record(s))"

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
            stage(string): maintenance stage for run_stage (purge/extract/organizer/analyst/reviewer/cycle)
        """
        if access_err := self._check_admin_tool_access(event):
            return access_err
        action = action.strip().lower() if isinstance(action, str) else ""
        if action not in {"review_approve", "review_reject", "run_stage"}:
            return "Error: invalid action. Valid actions: review_approve, review_reject, run_stage"
        stage_value, stage_err = _strict_str(stage, "stage")
        if stage_err:
            return stage_err
        if action == "run_stage":
            if review_id:
                return "Error: run_stage does not accept review_id"
            stage = stage_value.lower()
            if stage not in VALID_RUN_STAGES:
                valid = ", ".join(sorted(VALID_RUN_STAGES))
                return f"Error: invalid stage '{stage_value}'. Valid stages: {valid}"
            return await self._run_maintenance_stage(event, stage)
        if stage:
            return f"Error: {action} does not accept stage"
        if (
            isinstance(review_id, bool)
            or not isinstance(review_id, int)
            or review_id < 1
        ):
            return f"Error: review_id must be an integer >= 1, got '{review_id}'"
        feedback, *_ = await self._decide_review_item(
            "approve" if action == "review_approve" else "reject", review_id
        )
        return feedback

    @filter.llm_tool(name="memory_forget")
    async def tool_forget(self, event: AstrMessageEvent, uri: str) -> str:
        """Delete a specific memory by URI

        Args:
            uri(string): memory URI identifier
        """
        if not self.memory_mgr:
            return "Memory plugin not initialized"

        uri = (uri or "").strip() if isinstance(uri, str) else ""
        if not uri:
            return f"Memory not found or not permitted: {uri}"
        try:
            deleted = await self.memory_mgr.forget_owned_memory(event, uri)
        except MemoryRebuildingError:
            return "Error: 记忆重建进行中，请稍后重试"
        if deleted == 0:
            return f"Memory not found or not permitted: {uri}"
        return f"Memory deleted: {uri} ({deleted} record(s))"
