"""知识库连接就绪检查与失效恢复。

跟踪 KnowledgeBaseManager 中 kb_id/名称对应的现行 KBHelper，避免继续使用
被核心替换或已终止的旧对象；只在连接已失效时调用真实初始化能力重建。
"""

from __future__ import annotations

import asyncio
from typing import Any

from astrbot.api import logger


class KBNotReadyError(RuntimeError):
    """知识库连接不可用。"""


def _vec_db_is_usable(vec_db: Any) -> bool:
    """检查 vec_db 是否仍持有已初始化的 SQLite 连接。"""
    storage = getattr(vec_db, "document_storage", None)
    if storage is None:
        return False
    if hasattr(storage, "engine"):
        if getattr(storage, "engine", None) is None:
            return False
        if getattr(storage, "async_session_maker", None) is None:
            return False
    return callable(getattr(storage, "get_session", None))


class KBReadiness:
    """按 kb_id/名称解析管理器当前 helper，并按需恢复失效连接。"""

    def __init__(self, kb_mgr: Any, helper: Any, kb_name: str) -> None:
        self._kb_mgr = kb_mgr
        self._helper = helper
        self._kb_name = kb_name
        self._lock = asyncio.Lock()

    @property
    def helper(self) -> Any:
        """当前跟踪的 KBHelper。"""
        return self._helper

    def _manager_helper(self) -> Any | None:
        insts = getattr(self._kb_mgr, "kb_insts", None)
        if not isinstance(insts, dict):
            return self._helper
        kb_id = getattr(getattr(self._helper, "kb", None), "kb_id", "")
        if kb_id and kb_id in insts:
            return insts[kb_id]
        for candidate in insts.values():
            if getattr(getattr(candidate, "kb", None), "kb_name", "") == self._kb_name:
                return candidate
        return None

    def _current_helper(self) -> Any | None:
        helper = self._manager_helper()
        if helper is not None:
            self._helper = helper
        return helper

    def current_vec_db(self) -> Any:
        """同步返回可用 vec_db；连接失效时抛出 KBNotReadyError。"""
        helper = self._current_helper()
        vec_db = getattr(helper, "vec_db", None) if helper is not None else None
        if not _vec_db_is_usable(vec_db):
            raise KBNotReadyError(f"知识库连接不可用: {self._kb_name}")
        return vec_db

    async def ensure(self) -> Any:
        """返回可用 vec_db；失效时串行执行一次真实恢复。"""
        try:
            return self.current_vec_db()
        except KBNotReadyError:
            return await self._recover()

    async def _recover(self) -> Any:
        async with self._lock:
            try:
                return self.current_vec_db()
            except KBNotReadyError:
                pass

            previous = self._helper
            helper = self._current_helper()
            if helper is None:
                logger.warning(
                    "[简单长期记忆] 知识库不可用: kb=%s, state=manager_missing",
                    self._kb_name,
                )
                raise KBNotReadyError(f"知识库连接不可用: {self._kb_name}")

            replaced = helper is not previous
            vec_db = getattr(helper, "vec_db", None)
            try:
                if vec_db is None or not _vec_db_is_usable(vec_db):
                    await helper.initialize()
                    vec_db = getattr(helper, "vec_db", None)
                if not _vec_db_is_usable(vec_db):
                    if vec_db is None:
                        raise KBNotReadyError(f"知识库连接不可用: {self._kb_name}")
                    await vec_db.initialize()
            except Exception as e:
                logger.warning(
                    "[简单长期记忆] 知识库恢复失败: kb=%s, state=recover_failed, "
                    "error_type=%s",
                    self._kb_name,
                    type(e).__name__,
                )
                raise KBNotReadyError(f"知识库连接不可用: {self._kb_name}") from None

            vec_db = getattr(helper, "vec_db", None)
            if not _vec_db_is_usable(vec_db):
                logger.warning(
                    "[简单长期记忆] 知识库恢复后仍不可用: kb=%s, state=unusable",
                    self._kb_name,
                )
                raise KBNotReadyError(f"知识库连接不可用: {self._kb_name}")

            logger.info(
                "[简单长期记忆] 知识库连接已恢复: kb=%s, state=%s",
                self._kb_name,
                "replaced" if replaced else "reinitialized",
            )
            return vec_db
