"""外部 IM 按钮构造与回调。"""

from __future__ import annotations

import math
from collections.abc import AsyncGenerator, Callable
from typing import TYPE_CHECKING, Any

import astrbot.api.message_components as Comp
from astrbot.api.event import AstrMessageEvent
from astrbot.api.util import SessionWaiter

from ..core.prompts import VALID_TOOL_DOMAINS
from ..core.protocol import MemoryMetadata
from . import ADMIN_MANAGED_SCOPES, _ensure_initialized
from .chatui_views import (
    MEMORY_BROWSER_PAGE_SIZE,
    _chatui_view_supported,
    _format_memory_detail,
    build_review_detail_item,
    format_review_detail_text,
    review_item_fingerprint,
    review_item_summary,
)
from .commands import (
    CONFIRMATION_TIMEOUT_SECONDS,
    _ConfirmationSessionFilter,
    _format_option_args,
    _get_confirmation_waiters,
    _render_cmd_prefix,
)

if TYPE_CHECKING:
    from ..core.manager import MemoryManager


def build_review_action_row(
    item: dict[str, Any],
    *,
    next_id: int | None = None,
    prefix: str = "/",
) -> Comp.ActionRow:
    """构造外部 IM 审核按钮行；回调仅携带 ID 与指纹，正文经详情命令查看。"""
    item_id = item.get("id")
    fingerprint = review_item_fingerprint(item)
    buttons = [
        Comp.Button(
            id=f"simple_long_memory:review_{suffix}",
            label=label,
            action=Comp.Button.CallbackAction(
                data={"id": item_id, "fingerprint": fingerprint}
            ),
            style=style,
        )
        for suffix, label, style in [
            ("approve", "通过", Comp.Button.Style.SUCCESS),
            ("reject", "废案", Comp.Button.Style.DANGER),
            ("detail", "查看详情", Comp.Button.Style.PRIMARY),
            ("next", "下一条", Comp.Button.Style.DEFAULT),
        ]
    ]
    if next_id is not None:
        next_hint = f"下一条：{prefix}memory review detail {next_id}"
    else:
        next_hint = f"查看下一条：{prefix}memory review list"
    fallback_text = "\n".join(
        [
            f"通过：{prefix}memory review approve {item_id}",
            f"废案：{prefix}memory review reject {item_id}",
            f"查看详情：{prefix}memory review detail {item_id}",
            next_hint,
        ]
    )
    return Comp.ActionRow(
        buttons=buttons,
        action_timeout=300,
        fallback_text=fallback_text,
    )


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


class ButtonActionMixin:
    """外部 IM 按钮构造与回调。"""

    if TYPE_CHECKING:
        memory_mgr: MemoryManager

        _decide_review_item: Callable[..., Any]
        _fetch_memory_page: Callable[..., Any]
        _format_pruned_notice: Callable[..., Any]
        _get_cmd_prefix: Callable[..., Any]
        _load_pending_review: Callable[..., Any]
        _render_memory_list_page: Callable[..., Any]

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

    async def memory_list_page_button(self, event: AstrMessageEvent):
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

    async def memory_toggle_deprecated_button(self, event: AstrMessageEvent):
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

    async def confirm_action_button(self, event: AstrMessageEvent):
        async for result in self._handle_confirmation_button(event):
            yield result

    async def confirm_cancel_button(self, event: AstrMessageEvent):
        async for result in self._handle_confirmation_button(event):
            yield result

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
        raw_op = item.get("op")
        op = raw_op if isinstance(raw_op, dict) else {}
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
        elif review_item_fingerprint(found) != fingerprint:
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

    async def review_approve_button(self, event: AstrMessageEvent):
        if chain := await self._handle_review_button(event, "approve"):
            yield event.chain_result(chain)

    async def review_reject_button(self, event: AstrMessageEvent):
        if chain := await self._handle_review_button(event, "reject"):
            yield event.chain_result(chain)

    async def review_detail_button(self, event: AstrMessageEvent):
        if chain := await self._handle_review_button(event, "detail"):
            yield event.chain_result(chain)

    async def review_next_button(self, event: AstrMessageEvent):
        if chain := await self._handle_review_button(event, "next"):
            yield event.chain_result(chain)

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
