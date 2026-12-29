"""知识库连接、生命周期与记忆操作入口。"""

from __future__ import annotations

import asyncio
import html
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from weakref import WeakValueDictionary

from astrbot.api import logger

from ..maintenance.inbox import MaintenanceInbox
from ..maintenance.links import MemoryLinkManager
from .contact_index import ContactIndex, ContactObservation
from .kb_readiness import KBNotReadyError, KBReadiness
from .mutations import MutationMixin
from .protocol import UMOInfo, build_session_id, build_user_id
from .rebuild import RebuildMixin
from .recall import RecallMixin

if TYPE_CHECKING:
    from astrbot.api.event import AstrMessageEvent
    from astrbot.core.knowledge_base.kb_helper import KBHelper
    from astrbot.core.knowledge_base.kb_mgr import KnowledgeBaseManager


# KV 存储回调类型
KVPutFn = Callable[[str, Any], Any]
KVGetFn = Callable[[str, Any], Any]
KVDeleteFn = Callable[[str], Any]


class MemoryManager(RecallMixin, MutationMixin, RebuildMixin):
    """记忆管理器 - 封装单知识库操作，通过 metadata 实现用户隔离"""

    def __init__(
        self,
        kb_mgr: KnowledgeBaseManager,
        config: dict,
        kv_put: KVPutFn | None = None,
        kv_get: KVGetFn | None = None,
        kv_delete: KVDeleteFn | None = None,
    ):
        self.kb_mgr = kb_mgr
        self.config = config
        self._kb_helper: KBHelper | None = None
        self._kb_name: str = ""
        self._kb_health: KBReadiness | None = None
        self._rebuild_lock = asyncio.Lock()
        self._rebuild_finished = asyncio.Event()
        self._rebuild_finished.set()
        self._rebuilding = False  # 仅路由重建期间的写入缓冲
        self._active_direct_writes = 0
        self._direct_writes_idle = asyncio.Event()
        self._direct_writes_idle.set()
        self._pending_writes: list[dict[str, Any]] = []  # 重建期间暂存的写入
        self._pending_writes_lock = asyncio.Lock()
        self._flush_lock = asyncio.Lock()
        self._uri_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._purge_restore_lock = asyncio.Lock()
        # KV 持久化回调（由 Star 插件注入）
        self._kv_put = kv_put
        self._kv_get = kv_get
        self._kv_delete = kv_delete
        # 关联表管理器（connect_kb 后初始化）
        self._link_manager: MemoryLinkManager | None = None
        self._contact_index: ContactIndex | None = None
        # 后台提取缓冲表（connect_kb 后初始化；插件与后台整理共用）
        self.inbox: MaintenanceInbox | None = None
        self._last_active_memory_stats: dict[str, Any] = {}

    # ---------- public state accessors ----------
    @property
    def is_kb_connected(self) -> bool:
        """KB 是否已连接"""
        return self._kb_helper is not None

    @property
    def current_kb_name(self) -> str:
        """当前绑定的 KB 名称"""
        return self._kb_name

    @property
    def is_rebuilding(self) -> bool:
        """当前是否正在执行重建/迁移。"""
        return self._rebuild_lock.locked() or self._rebuilding

    @property
    def link_manager(self) -> MemoryLinkManager | None:
        """关联表管理器（KB 连接后可用）"""
        return self._link_manager

    async def observe_contact(self, event: AstrMessageEvent) -> bool:
        """从当前消息事件写入一条结构化接触事实。"""
        if not self._contact_index:
            return False
        if getattr(event, "event_kind", "message") == "agent_wakeup":
            return False
        try:
            parsed = UMOInfo.parse(event.unified_msg_origin)
            sender_id = str(event.get_sender_id() or "").strip()
            platform_id = parsed.platform_id or str(event.get_platform_id() or "")
            bot_id = str(event.get_self_id() or "").strip()
            if not parsed.is_valid or not sender_id or not platform_id:
                return False
            if bot_id and sender_id == bot_id:
                return False
            group = getattr(getattr(event, "message_obj", None), "group", None)
            group_id = str(event.get_group_id() or "").strip()
            item = ContactObservation(
                platform_id=platform_id,
                bot_id=bot_id[:128],
                user_id=build_user_id(platform_id, sender_id),
                umo=event.unified_msg_origin,
                session_type=parsed.session_type,
                group_id=group_id[:128],
                group_name=" ".join(
                    str(getattr(group, "group_name", "") or "").split()
                )[:120],
                sender_name=" ".join(str(event.get_sender_name() or "").split())[:120],
            )
            return await self._contact_index.observe(item)
        except Exception as e:
            logger.debug(f"[简单长期记忆] 接触事件记录失败: {e}")
            return False

    async def get_contact_summary(self, event: AstrMessageEvent) -> str:
        """返回当前用户的简短已知接触摘要。"""
        if not self._contact_index or not self.config.get("global_memory", True):
            return ""
        try:
            parsed = UMOInfo.parse(event.unified_msg_origin)
            sender_id = str(event.get_sender_id() or "").strip()
            if not parsed.is_valid or not sender_id:
                return ""
            records = await self._contact_index.list_user_records(
                platform_id=parsed.platform_id,
                bot_id=str(event.get_self_id() or ""),
                user_id=build_user_id(parsed.platform_id, sender_id),
                include_other_bots=bool(
                    self.config.get("share_contacts_across_bots", False)
                ),
                limit=4,
            )
        except Exception as e:
            logger.debug(f"[简单长期记忆] 接触摘要查询失败: {e}")
            return ""
        labels = []
        for record in records:
            if record["session_type"] == "group":
                label = record["group_name"] or record["group_id"] or "群聊"
            elif record["session_type"] == "private":
                label = "私聊"
            else:
                label = record["session_type"] or "其他会话"
            labels.append(html.escape(str(label)[:32], quote=False))
        labels = list(dict.fromkeys(labels))[:3]
        if not labels:
            return ""
        return (
            "<contact_history_info>\n"
            f"[接触记录] 当前用户曾在 {'、'.join(labels)} 与 Bot 有过对话。"
            "仅表示历史接触，不代表完整群成员关系；仅在相关时参考，不要主动复述。\n"
            "</contact_history_info>"
        )

    async def list_contact_records(
        self,
        event: AstrMessageEvent,
        *,
        scope: str,
        user_id: str = "",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """按已授权范围读取接触记录。"""
        if not self._contact_index:
            return []
        parsed = UMOInfo.parse(event.unified_msg_origin)
        if not parsed.is_valid:
            return []
        include_other_bots = bool(self.config.get("share_contacts_across_bots", False))
        bot_id = str(event.get_self_id() or "")
        if scope == "current_group":
            if not parsed.is_group:
                return []
            return await self._contact_index.list_group_records(
                platform_id=parsed.platform_id,
                bot_id=bot_id,
                umo=event.unified_msg_origin,
                include_other_bots=include_other_bots,
                limit=limit,
            )
        if scope == "self":
            sender_id = str(event.get_sender_id() or "").strip()
            target_user_id = build_user_id(parsed.platform_id, sender_id)
            umo = (
                ""
                if self.config.get("global_memory", True)
                else event.unified_msg_origin
            )
        elif scope == "user":
            target_user_id = user_id.strip()
            umo = ""
        else:
            raise ValueError(f"未知联系人范围: {scope}")
        if not target_user_id:
            return []
        return await self._contact_index.list_user_records(
            platform_id=parsed.platform_id,
            bot_id=bot_id,
            user_id=target_user_id,
            include_other_bots=include_other_bots,
            umo=umo,
            limit=limit,
        )

    @property
    def last_active_memory_stats(self) -> dict[str, Any]:
        """返回最近一次活跃记忆分页的向量加载统计。"""
        return dict(self._last_active_memory_stats)

    def initialize(self) -> None:
        """初始化记忆管理器（仅校验配置，不连接 KB）

        Raises:
            ValueError: 知识库未配置
        """
        kb_name_raw = self.config.get("kb_name", [])
        if isinstance(kb_name_raw, list):
            kb_name = (
                kb_name_raw[0]
                if kb_name_raw and isinstance(kb_name_raw[0], str)
                else ""
            )
        else:
            kb_name = kb_name_raw if isinstance(kb_name_raw, str) else ""
        if not kb_name:
            raise ValueError("记忆知识库未配置，请在插件设置中选择一个知识库")

        self._kb_name = kb_name

    async def connect_kb(self) -> None:
        """连接知识库（需在 KB 模块就绪后调用）

        Raises:
            ValueError: 知识库不存在
        """
        kb = await self.kb_mgr.get_kb_by_name(self._kb_name)
        if not kb:
            raise ValueError(f"知识库 '{self._kb_name}' 不存在，请先在知识库管理中创建")

        self._kb_helper = kb
        self._kb_health = KBReadiness(self.kb_mgr, kb, self._kb_name)
        try:
            await self._kb_health.ensure()
        except KBNotReadyError:
            logger.warning(
                "[简单长期记忆] 知识库尚未就绪: kb=%s, state=unusable",
                self._kb_name,
            )
        self._kb_helper = self._kb_health.helper
        logger.info(f"[简单长期记忆] 已连接知识库: {self._kb_name}")

        # 通过闭包动态读取当前 vec_db，核心替换 helper 或关闭连接后自动恢复
        async def _current_vec_db():
            return await self.ensure_kb_ready()

        self._link_manager = MemoryLinkManager(_current_vec_db)
        await self._link_manager.ensure_table()

        self._contact_index = ContactIndex(_current_vec_db)
        await self._contact_index.ensure_table()

        # 后台提取缓冲表：插件采集与 Scheduler/Runner 共用同一实例
        self.inbox = MaintenanceInbox(_current_vec_db)
        await self.inbox.ensure_table()

    async def cleanup_orphan_links(self) -> int:
        """在中断重建恢复完成后清理真正缺失端点的关联。"""
        if not self._link_manager:
            return 0
        removed = await self._link_manager.cleanup_orphan_links()
        if removed:
            logger.info(f"[简单长期记忆] 已清理 {removed} 条孤儿关联")
        return removed

    @property
    def vec_db(self):
        """获取向量数据库实例；连接失效时抛出 KBNotReadyError。"""
        if not self._kb_helper or not self._kb_health:
            raise RuntimeError("记忆管理器未初始化")
        vec_db = self._kb_health.current_vec_db()
        self._kb_helper = self._kb_health.helper
        return vec_db

    async def ensure_kb_ready(self) -> Any:
        """返回可用 vec_db；核心替换 helper 或连接失效时自动恢复。"""
        if not self._kb_helper or not self._kb_health:
            raise KBNotReadyError("记忆管理器未初始化")
        vec_db = await self._kb_health.ensure()
        self._kb_helper = self._kb_health.helper
        return vec_db

    def _build_user_filter(self, event: AstrMessageEvent) -> dict[str, Any]:
        """构建用户隔离的 metadata 过滤器

        Args:
            event: 消息事件

        Returns:
            metadata 过滤器字典
        """
        return {
            "user_id": build_user_id(event.get_platform_id(), event.get_sender_id()),
        }

    def _event_scope_ids(
        self, event: AstrMessageEvent, owner_sender_id: str | None = None
    ) -> tuple[UMOInfo, str, str]:
        parsed = UMOInfo.parse(event.unified_msg_origin)
        sender_id = owner_sender_id or event.get_sender_id()
        owner_user_id = build_user_id(parsed.platform_id, sender_id)
        owner_session_id = build_session_id(parsed.platform_id, parsed.session_id)
        return parsed, owner_user_id, owner_session_id

    def _build_owner_user_ids(
        self, platform_id: str, owner_sender_ids: list[str]
    ) -> list[str]:
        return [build_user_id(platform_id, sender_id) for sender_id in owner_sender_ids]

    def _current_owner_user_id(self, event: AstrMessageEvent) -> str:
        parsed = UMOInfo.parse(event.unified_msg_origin)
        return build_user_id(parsed.platform_id, event.get_sender_id())

    async def count_kb_memory_records_by_name(self, kb_name: str) -> int:
        """统计指定知识库中的插件记忆记录数。"""
        kb = await self.kb_mgr.get_kb_by_name(kb_name)
        if not kb:
            return 0
        return await kb.vec_db.count_documents(
            metadata_filter={"is_memory_record": True, "kb_id": kb.kb.kb_id}
        )

    async def kb_exists(self, kb_name: str) -> bool:
        """检查知识库是否存在。"""
        return bool(await self.kb_mgr.get_kb_by_name(kb_name))

    async def get_kb_id_by_name(self, kb_name: str | None) -> str:
        """按知识库名称获取稳定 KB ID。"""
        if not kb_name:
            return ""
        kb = await self.kb_mgr.get_kb_by_name(kb_name)
        return kb.kb.kb_id if kb else ""
