"""记忆准入与后台分类共用的 Decision 提供商选择规则。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import httpx
from astrbot.api import logger
from astrbot.api.provider import (
    DecisionAnswer,
    DecisionError,
    DecisionProvider,
    DecisionQuestion,
    DecisionState,
    ProviderType,
)


class UpstreamRefused(Exception):
    """上游拒绝了本次输入，不得换模型或拆分重试。"""


def is_upstream_refusal(error: BaseException) -> bool:
    """按 SDK 的异常链识别拒答；400/403 即使没有可用详情也停止转发。"""
    seen: set[int] = set()
    exc: BaseException | None = error
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, DecisionError):
            message = str(exc)
            if message.startswith(
                "OpenAI decision model refused question "
            ) or message in (
                "OpenAI decision endpoint returned HTTP 400",
                "OpenAI decision endpoint returned HTTP 403",
                "System One endpoint returned HTTP 400",
                "System One endpoint returned HTTP 403",
            ):
                return True
        if exc.args == ("API 返回的 completion 由于内容安全过滤被拒绝(非 AstrBot)。",):
            return True
        response = getattr(exc, "response", None)
        if isinstance(response, httpx.Response):
            if response.status_code in (400, 403):
                return True
            try:
                body = response.json()
            except ValueError:
                body = None
            if isinstance(body, dict):
                detail = body.get("error", body)
                if isinstance(detail, dict) and str(detail.get("code")) in (
                    "100701",
                    "content_filter",
                    "content_policy_violation",
                ):
                    return True
        exc = exc.__cause__ or exc.__context__
    return False


class DecisionProviderConfigError(ValueError):
    """显式指定的 Decision 提供商不可用，不能改用其他模型。"""

    def __init__(
        self,
        reason: Literal[
            "missing", "not_decision", "invalid_type", "service_unavailable"
        ],
    ) -> None:
        super().__init__(reason)
        self.reason = reason


async def _require_explicit_provider(manager: Any, provider_id: str) -> None:
    provider = await manager.get_provider_by_id(provider_id)
    if provider is None:
        raise DecisionProviderConfigError("missing")
    if not isinstance(provider, DecisionProvider):
        raise DecisionProviderConfigError("not_decision")


class DecisionSelection:
    def __init__(self, provider_id: str | None) -> None:
        if isinstance(provider_id, str):
            provider_id = provider_id.strip() or None
        self.provider_id = provider_id

    async def ready(self, service: Any, manager: Any) -> bool:
        """显式 ID 按类型校验；留空时查询当前全局 Decision 实例。"""
        if self.provider_id is not None:
            if not isinstance(self.provider_id, str):
                raise DecisionProviderConfigError("invalid_type")
            if service is None or manager is None:
                raise DecisionProviderConfigError("service_unavailable")
            await _require_explicit_provider(manager, self.provider_id)
            return True

        if service is None or manager is None:
            return False
        try:
            provider = await manager.get_using_provider_async(ProviderType.DECISION)
        except Exception as exc:
            logger.debug(
                "[简单长期记忆] 探测默认 Decision 失败: %s", type(exc).__name__
            )
            return False
        return provider is not None


async def ask_decision(
    service: Any,
    questions: Mapping[str, DecisionQuestion],
    state: DecisionState | None,
    provider_id: str | None,
) -> Mapping[str, DecisionAnswer]:
    """调用 DecisionService，区分提供商配置错误与单次请求失败。"""
    try:
        return await service.ask(questions, state, provider_id=provider_id)
    except Exception as exc:
        if is_upstream_refusal(exc):
            raise UpstreamRefused from None
        # 提供商可能在探测后被卸载，不能把配置错误当成临时请求失败。
        if provider_id and isinstance(exc, DecisionError):
            await _require_explicit_provider(service.provider_manager, provider_id)
        raise
