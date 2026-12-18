"""指令、工具和交互回调共用的输入校验。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from astrbot.api.event import AstrMessageEvent

from ..core.protocol import MemoryScope, _current_platform_raw_id, build_user_id

if TYPE_CHECKING:
    from ..core.manager import MemoryManager


ADMIN_MANAGED_SCOPES = {
    MemoryScope.GLOBAL,
    MemoryScope.PERSONAL,
    MemoryScope.GROUP,
    MemoryScope.CONVERSATION,
}


def _normalize_query_user_id(event: AstrMessageEvent, raw_user: str) -> str:
    """把当前平台原始 ID 规范为归属 ID；仅识别完整当前前缀，不跨实例路由。"""
    platform_id = event.get_platform_id()
    raw_id = _current_platform_raw_id(platform_id, raw_user, "用户 ID")
    return build_user_id(platform_id, raw_id)


def _ensure_initialized(memory_mgr: MemoryManager | None) -> str | None:
    """检查记忆管理器是否就绪，返回错误消息或 None"""
    if not memory_mgr:
        return "长期记忆插件未正确初始化，请检查配置"
    return None
