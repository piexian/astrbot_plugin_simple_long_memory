"""记忆管理指令与会话确认。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import secrets
import shlex
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

import astrbot.api.message_components as Comp
from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.util import SessionController, SessionFilter, SessionWaiter

from ..core.archive import ArchiveAuthorizationError
from ..core.kb_readiness import KBNotReadyError
from ..core.prompts import ALLOWED_MEMORY_TYPES, VALID_TOOL_DOMAINS
from ..core.prompts import sanitize_memory_content as _sanitize_memory_content
from ..core.protocol import (
    MemoryScope,
    MemoryType,
    MemoryURI,
    build_user_id,
    format_memory_for_user,
    normalize_domain,
)
from ..maintenance.runner import (
    VALID_RUN_STAGES,
    MaintenanceReport,
    format_extract_counts,
)
from ..maintenance.scheduler import MaintenanceScheduler
from . import ADMIN_MANAGED_SCOPES, _ensure_initialized, _normalize_query_user_id
from .chatui_views import (
    MEMORY_BROWSER_VIEW_NAME,
    MEMORY_EDITOR_VIEW_NAME,
    REVIEW_DETAIL_VIEW_NAME,
    REVIEW_VIEW_NAME,
    _chatui_view_supported,
    _format_memory_browser_text,
    _format_memory_detail,
    _format_memory_editor_text,
    _next_review_selection,
    collect_review_uris,
    format_review_detail_text,
    review_item_fingerprint,
    review_item_summary,
    review_op_stale_reason,
)

if TYPE_CHECKING:
    from astrbot.api.star import Context

    from ..core.manager import MemoryManager


class _ConfigStore(Protocol):
    def __setitem__(self, key: str, value: Any) -> None: ...

    async def save_config_async(self, replace_config: Any = None) -> bool: ...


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
    from .button_actions import _build_confirmation_row

    session_filter = _ConfirmationSessionFilter(
        event, nonce=secrets.token_hex(12) if nonce is None else nonce
    )
    if any(waiter.session_id == session_filter.session_id for waiter in waiters):

        async def busy_wait() -> ConfirmationResult:
            return ConfirmationResult("busy")

        yield None, busy_wait
        return

    waiter = SessionWaiter(
        cast(SessionFilter, session_filter), session_filter.session_id, False
    )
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

    waiter = SessionWaiter(
        cast(SessionFilter, session_filter), session_filter.session_id, False
    )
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


def _get_confirmation_waiters(plugin: Any) -> set[SessionWaiter]:
    waiters = getattr(plugin, "_confirmation_waiters", None)
    if waiters is None:
        waiters = set()
        setattr(plugin, "_confirmation_waiters", waiters)
    return waiters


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


def _format_extract_diagnostics(
    metrics: dict[str, Any], pending_rows: int | None, oldest_pending_at: str | None
) -> str:
    """按本轮报告汇总切块、闸门和提取结果，不读取缓冲正文。"""
    parts = []
    inbox = metrics.get("inbox")
    if inbox:
        parts.append(
            f"缓冲行 {inbox['rows_fetched']}，"
            f"短块跳过={inbox['blocks_skipped_short']}，"
            f"静默期暂留块={inbox['blocks_held_quiet']}，"
            f"无效 UMO 行={inbox['invalid_umo_skipped']}，"
            f"因块数上限延期={'是' if inbox['block_cap_reached'] else '否'}"
        )
    if metrics:
        parts.append(format_extract_counts(metrics))
    parts.append(
        f"待处理行={pending_rows if pending_rows is not None else '未知'}，"
        f"最老时间={oldest_pending_at or '—'}"
    )
    return "，".join(parts)


class CommandMixin:
    """记忆管理指令与会话确认。"""

    if TYPE_CHECKING:
        config: dict[str, Any]
        memory_mgr: MemoryManager
        context: Context
        _config_store: dict[str, Any] | _ConfigStore
        _kb_create_lock: asyncio.Lock
        _review_lock: asyncio.Lock
        _scheduler: MaintenanceScheduler | None

        _build_clear_preview: Callable[..., Any]
        _build_console_payload: Callable[..., Any]
        _build_list_page_row: Callable[..., Any]
        _build_memory_browser_data: Callable[..., Any]
        _build_memory_editor_payload: Callable[..., Any]
        _build_memory_toggle_row: Callable[..., Any]
        _build_rebuild_preview: Callable[..., Any]
        _build_review_card_payload: Callable[..., Any]
        _build_review_view_outcome: Callable[..., Any]
        _build_review_workbench_payload: Callable[..., Any]
        _fetch_memory_page: Callable[..., Any]
        _format_memory_stats_text: Callable[..., Any]
        _format_pruned_notice: Callable[..., Any]
        _gate_tool_content: Callable[..., Any]
        _get_cmd_prefix: Callable[..., Any]
        _memory_editor_detail_payload: Callable[..., Any]
        _memory_stats_text: Callable[..., Any]
        _query_memory_browser_page: Callable[..., Any]
        _render_memory_list_page: Callable[..., Any]
        _start_scheduler: Callable[..., Any]
        get_kv_data: Callable[..., Any]
        put_kv_data: Callable[..., Any]

    async def cmd_memory_browser(self, event: AstrMessageEvent):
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

    async def cmd_list(self, event: AstrMessageEvent):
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

    async def cmd_search(self, event: AstrMessageEvent):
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

    async def cmd_show(self, event: AstrMessageEvent):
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

    async def cmd_add(self, event: AstrMessageEvent):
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

    async def cmd_edit(self, event: AstrMessageEvent):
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

    async def cmd_restore(self, event: AstrMessageEvent):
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

    async def cmd_deprecate(self, event: AstrMessageEvent):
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

    async def cmd_stats(self, event: AstrMessageEvent):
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
                "inbox_status_counts": admin_stats["inbox_status_counts"],
            }
        )
        return result

    async def cmd_test(self, event: AstrMessageEvent):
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

    async def cmd_run(self, event: AstrMessageEvent):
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

    async def cmd_source(self, event: AstrMessageEvent):
        """显式查询或删除已授权的原文来源证据。"""
        archive = getattr(self, "_archive", None)
        if archive is None:
            yield event.plain_result("原文来源存档不可用")
            return
        args_text = _parse_command_args(event, "memory source")
        try:
            tokens = shlex.split(args_text)
        except ValueError as exc:
            yield event.plain_result(f"参数解析失败: {exc}")
            return
        if not tokens or tokens[0].lower() not in {"query", "delete"}:
            yield event.plain_result(
                "用法: /memory source query [source_id] [--umo UMO --conversation-id CID "
                "--sender-id ID --limit 1-50]\n"
                "或 /memory source delete <source_id>；管理员删除需精确指定 "
                "--umo、--conversation-id 和 --sender-id"
            )
            return
        action = tokens.pop(0).lower()
        parsed, err = _parse_strict_options(
            " ".join(tokens),
            value_options=frozenset(
                {"--umo", "--conversation-id", "--sender-id", "--limit"}
            ),
        )
        if err:
            yield event.plain_result(err)
            return
        options = parsed["options"]
        positional = parsed["positional"]
        source_id: int | None = None
        if positional:
            if len(positional.split()) != 1:
                yield event.plain_result("source_id 必须是单个正整数")
                return
            try:
                source_id = int(positional)
            except ValueError:
                yield event.plain_result("source_id 必须是单个正整数")
                return
            if source_id <= 0:
                yield event.plain_result("source_id 必须是单个正整数")
                return
        if action == "delete" and not event.is_admin() and source_id is None:
            yield event.plain_result("普通用户删除必须指定 source_id")
            return
        if (
            action == "delete"
            and not event.is_admin()
            and any(
                key in options
                for key in ("--conversation-id", "--sender-id", "--limit")
            )
        ):
            yield event.plain_result(
                "普通用户删除只接受 source_id，可选的 --umo 必须是当前 UMO"
            )
            return
        if event.is_admin():
            access_check = getattr(self, "_check_admin_tool_access", None)
            if callable(access_check):
                access_check = cast(
                    Callable[[AstrMessageEvent], str | None], access_check
                )
                access_err = access_check(event)
                if access_err:
                    yield event.plain_result(access_err)
                    return
        values = {
            "umo": options.get("--umo", ""),
            "conversation_id": options.get("--conversation-id", ""),
            "sender_id": options.get("--sender-id", ""),
        }
        if action == "query":
            try:
                limit = int(options.get("--limit", "10"))
            except ValueError:
                yield event.plain_result("limit 必须是 1 到 50 的整数")
                return
            if not 1 <= limit <= 50:
                yield event.plain_result("limit 必须是 1 到 50 的整数")
                return
            try:
                records = await archive.query(
                    event,
                    source_id=source_id,
                    umo=values["umo"],
                    conversation_id=values["conversation_id"],
                    sender_id=values["sender_id"],
                    limit=limit,
                )
            except ArchiveAuthorizationError as exc:
                yield event.plain_result(f"原文查询未授权: {exc}")
                return
            except (TypeError, ValueError) as exc:
                yield event.plain_result(f"原文查询参数无效: {exc}")
                return
            if not records:
                yield event.plain_result("没有找到来源记录")
                return
            lines = ["[原文来源记录]"]
            for record in records:
                lines.append(
                    f"source_id={record['source_id']} umo={record['umo']} "
                    f"conversation_id={record['conversation_id']} "
                    f"sender_id={record['sender_id']} created_at={record['created_at']}\n"
                    f"原文: {record['user_text']}"
                )
            yield event.plain_result("\n".join(lines))
            return

        try:
            if not event.is_admin():
                result = await archive.delete(
                    event, source_id=source_id, umo=values["umo"]
                )
            else:
                if not all(
                    values[name] for name in ("umo", "conversation_id", "sender_id")
                ):
                    yield event.plain_result(
                        "管理员删除必须精确指定 --umo、--conversation-id 和 --sender-id"
                    )
                    return
                preview = await archive.preview_delete(
                    event,
                    source_id=source_id,
                    umo=values["umo"],
                    conversation_id=values["conversation_id"],
                    sender_id=values["sender_id"],
                )
                if not preview["count"]:
                    yield event.plain_result("没有找到精确目标的来源记录")
                    return
                with _confirmation_session(
                    event,
                    _get_confirmation_waiters(self),
                    text=(
                        "[原文来源删除确认]\n"
                        f"UMO: {values['umo']}\n"
                        f"conversation_id: {values['conversation_id']}\n"
                        f"sender_id: {values['sender_id']}\n"
                        f"预计删除来源行: {preview['count']}\n"
                        "不会输出或保留原文；请在本会话发送“确认”执行，发送“取消”放弃"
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
                    yield event.plain_result("操作已取消，未删除来源记录")
                    return
                event = confirmation.event or event
                result = await archive.delete(
                    event,
                    source_id=source_id,
                    umo=values["umo"],
                    conversation_id=values["conversation_id"],
                    sender_id=values["sender_id"],
                    expected_fingerprint=str(preview["fingerprint"]),
                )
        except ArchiveAuthorizationError as exc:
            yield event.plain_result(f"原文删除未授权: {exc}")
            return
        except (TypeError, ValueError) as exc:
            yield event.plain_result(f"原文删除参数无效: {exc}")
            return
        if result["status"] == "changed":
            yield event.plain_result("确认期间来源目标已变化，请重新预览确认")
        elif result["status"] == "not_found":
            yield event.plain_result("没有找到来源记录")
        else:
            yield event.plain_result(
                "来源证据已删除: "
                f"source_turns={result['source_turns']}, "
                f"source_memory_links={result['source_memory_links']}, "
                f"inbox_rows={result['inbox_rows']}, "
                f"memory_records={result['memory_records']}"
            )

    async def cmd_forget(self, event: AstrMessageEvent):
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

    async def cmd_clear(self, event: AstrMessageEvent):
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

    async def cmd_rebuild(self, event: AstrMessageEvent):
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
            await cast(_ConfigStore, self._config_store).save_config_async()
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

    @staticmethod
    def _pending_review_snapshot(items: list[Any]) -> list[tuple[int, str]]:
        """提取全部 pending 条目的 ID 与操作指纹，不含原始正文。"""
        return [
            (item["id"], review_item_fingerprint(item))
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

    async def cmd_review(self, event: AstrMessageEvent):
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
                raw_op = item.get("op")
                op = raw_op if isinstance(raw_op, dict) else {}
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
                if review_item_fingerprint(matches[0]) != expected_fingerprint:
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
            if name == "extract" and (manifest is not None or stage == "extract"):
                diagnostics = _format_extract_diagnostics(
                    manifest.metrics if manifest else {},
                    report.pending_rows,
                    report.oldest_pending_at,
                )
                lines.append(f"    {diagnostics}")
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
        if isinstance(extract, dict) and (
            stage == "extract" or extract.get("metrics") or extract.get("error")
        ):
            metrics = extract.get("metrics") or {}
            diagnostics = _format_extract_diagnostics(
                metrics, result.get("pending_rows"), result.get("oldest_pending_at")
            )
            report.append(
                f"  extract: 解析 {'成功' if extract.get('parsed') else '失败'}，"
                f"新增提案={metrics.get('created', 0)}，更新提案={metrics.get('updated', 0)}"
            )
            report.append(f"    {diagnostics}")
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
