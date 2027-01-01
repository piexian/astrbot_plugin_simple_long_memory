"""后台提取的轻量轮次缓冲表与纯规则对话块聚合。

maintenance_inbox 建在记忆 KB 的 doc.db 中（与接触记录、关联表同库），
按 (umo, conversation_id) 分组、相邻轮次时间窗口与字符上限切块，
不做任何 LLM 分段判断；游标即行状态，终态行由 purge 清理。
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from itertools import groupby
from operator import attrgetter
from typing import Any

from astrbot.api import logger

from ..core.protocol import UMOInfo
from .realtime_inbox import REALTIME_COLUMNS, RealtimeWindows, ensure_realtime_columns

INBOX_QUIET_MINUTES = 10
"""末块距当前不足该分钟数且未达字符上限时留待下周期合并。"""

INBOX_MAX_RETRIES = 3
"""提取输出无效的重试上限；上游拒绝的行不重试。"""

INBOX_RETENTION_DAYS = 14
"""已处理、跳过、上游拒绝和重试耗尽的行按该天数清理。"""

INBOX_USER_TEXT_MAX_CHARS = 2000
INBOX_ASSISTANT_BRIEF_MAX_CHARS = 300

STATUS_PENDING = "pending"
STATUS_SKIPPED = "skipped"
STATUS_PROCESSED = "processed"
STATUS_FAILED = "failed"
STATUS_UPSTREAM_REFUSED = "upstream_refused"

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS maintenance_inbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER,
    umo TEXT NOT NULL,
    platform_id TEXT NOT NULL DEFAULT '',
    session_type TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL DEFAULT '',
    conversation_id TEXT NOT NULL DEFAULT '',
    sender_id TEXT NOT NULL DEFAULT '',
    sender_name TEXT NOT NULL DEFAULT '',
    user_text TEXT NOT NULL DEFAULT '',
    assistant_brief TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    realtime_extracted INTEGER NOT NULL DEFAULT 0,
    retry_count INTEGER NOT NULL DEFAULT 0
)
"""

_CREATE_ROTATION_SQL = """
CREATE TABLE IF NOT EXISTS maintenance_inbox_rotation (
    umo TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    last_row_id INTEGER NOT NULL,
    PRIMARY KEY (umo, conversation_id)
)
"""

_CREATE_PENDING_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_maintenance_inbox_fetch
ON maintenance_inbox(status, umo, conversation_id, id)
"""

_CREATE_CREATED_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_maintenance_inbox_created
ON maintenance_inbox(status, created_at)
"""


@dataclass(frozen=True)
class InboxRecord:
    """一次正常收口的主 Agent 轮次。"""

    umo: str
    platform_id: str
    session_type: str
    session_id: str
    conversation_id: str
    sender_id: str
    sender_name: str
    user_text: str
    assistant_brief: str
    created_at: str = ""
    source_id: int | None = None


@dataclass
class ConversationBlock:
    """纯规则聚合产出的对话块，供整理师提取。"""

    conv_key: str  # f"{umo}:{conversation_id}"
    platform_id: str
    umo: str
    conversation_id: str
    session_type: str
    session_id: str
    text: str
    message_count: int
    char_count: int
    first_id: int
    last_id: int
    row_ids: list[int] = field(default_factory=list)
    sender_ids: list[str] = field(default_factory=list)
    user_chars: int = 0
    truncated: bool = False
    realtime_extracted: bool = False
    source_ids: list[int | None] = field(default_factory=list)  # 与 row_ids 按位置对应

    @property
    def key(self) -> str:
        position = [self.conv_key, self.first_id, self.last_id]
        return hashlib.sha256(json.dumps(position).encode()).hexdigest()


@dataclass(frozen=True)
class _InboxRow:
    """一行缓冲记录的内存表示。"""

    id: int
    source_id: int | None
    umo: str
    platform_id: str
    session_type: str
    session_id: str
    conversation_id: str
    sender_id: str
    sender_name: str
    user_text: str
    assistant_brief: str
    created_at: datetime
    realtime_extracted: bool
    retry_count: int
    last_served_id: int = 0


def _parse_created_at(raw: str) -> datetime:
    """解析存储时间戳；无时区时按 UTC 处理。"""
    try:
        parsed = datetime.fromisoformat(str(raw))
    except (TypeError, ValueError):
        return datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def render_turn_line(row: _InboxRow) -> str:
    """把一轮对话渲染为带时间戳与说话者标签的单行文本。"""
    stamp = row.created_at.strftime("%m-%d %H:%M")
    if row.sender_id:
        sender = f"用户(sender_id={row.sender_id}"
        if row.sender_name:
            sender += f", {row.sender_name}"
        sender += ")"
    else:
        sender = "用户"
    lines = [f"[{stamp}] {sender}: {row.user_text}"]
    if row.assistant_brief:
        lines.append(f"[{stamp}] 助手: {row.assistant_brief}")
    return "\n".join(lines)


class MaintenanceInbox:
    """轮次缓冲表 CRUD 与纯规则聚合，使用 KB 的 SQLite 文档库。"""

    def __init__(self, vec_db: Any) -> None:
        self._vec_db_source = vec_db
        self._initialized = False
        self._write_lock = asyncio.Lock()
        self.realtime = RealtimeWindows(
            self._ready_vec_db, self._write_lock, INBOX_MAX_RETRIES
        )

    async def _ready_vec_db(self) -> Any:
        source = self._vec_db_source
        vec_db = source() if callable(source) else source
        if inspect.isawaitable(vec_db):
            vec_db = await vec_db
        return vec_db

    @property
    def ready(self) -> bool:
        """表是否已就绪（KB 未连接时采集方应跳过写入）。"""
        return self._initialized

    async def ensure_table(self) -> bool:
        """幂等创建缓冲表与索引。"""
        if self._initialized:
            return True
        try:
            vec_db = await self._ready_vec_db()
            doc_storage = vec_db.document_storage
            async with (
                self._write_lock,
                doc_storage.get_session() as session,
                session.begin(),
            ):
                from sqlalchemy import text as sa_text

                await session.execute(sa_text(_CREATE_TABLE_SQL))
                columns = await session.execute(
                    sa_text("PRAGMA table_info(maintenance_inbox)")
                )
                if "source_id" not in {row.name for row in columns}:
                    await session.execute(
                        sa_text(
                            "ALTER TABLE maintenance_inbox ADD COLUMN source_id INTEGER"
                        )
                    )
                await ensure_realtime_columns(session)
                await session.execute(sa_text(_CREATE_ROTATION_SQL))
                await session.execute(sa_text(_CREATE_PENDING_INDEX_SQL))
                await session.execute(sa_text(_CREATE_CREATED_INDEX_SQL))
            self._initialized = True
            logger.debug("[简单长期记忆] 后台提取缓冲表就绪")
            return True
        except Exception as e:
            logger.warning(
                "[简单长期记忆] 后台提取缓冲表创建失败: %s", type(e).__name__
            )
            return False

    async def append(
        self, record: InboxRecord, *, snapshot: dict | None = None, nightly: bool = True
    ) -> int | None:
        """在同一行登记夜间来源与可选的实时快照。"""
        if not self._initialized:
            return None
        created_at = record.created_at or datetime.now(timezone.utc).isoformat()
        params = {
            "source_id": record.source_id,
            "umo": record.umo,
            "platform_id": record.platform_id,
            "session_type": record.session_type,
            "session_id": record.session_id,
            "conversation_id": record.conversation_id,
            "sender_id": record.sender_id,
            "sender_name": record.sender_name,
            "user_text": record.user_text,
            "assistant_brief": record.assistant_brief,
            "created_at": created_at,
            "status": STATUS_PENDING if nightly else "realtime_only",
            "snapshot": json.dumps(snapshot, ensure_ascii=False) if snapshot else None,
        }
        try:
            vec_db = await self._ready_vec_db()
            doc_storage = vec_db.document_storage
            async with (
                self._write_lock,
                doc_storage.get_session() as session,
                session.begin(),
            ):
                from sqlalchemy import text as sa_text

                result = await session.execute(
                    sa_text(
                        "INSERT INTO maintenance_inbox ("
                        "source_id, umo, platform_id, session_type, session_id, "
                        "conversation_id, sender_id, sender_name, "
                        "user_text, assistant_brief, created_at, status, realtime_snapshot"
                        ") VALUES ("
                        ":source_id, :umo, :platform_id, :session_type, :session_id, "
                        ":conversation_id, :sender_id, :sender_name, "
                        ":user_text, :assistant_brief, :created_at, :status, :snapshot"
                        ")"
                    ),
                    params,
                )
                row_id = int(result.lastrowid or 0)
            return row_id
        except Exception as e:
            logger.warning(f"[简单长期记忆] 轮次入缓冲失败: {type(e).__name__}")
            return None

    async def _mark_rows_status(self, row_ids: list[int], status: str) -> bool:
        """批量提交行状态（processed/skipped/failed）。"""
        ids = [int(i) for i in row_ids if int(i) > 0]
        if not ids or not self._initialized:
            return False
        placeholders = ", ".join(f":id_{n}" for n in range(len(ids)))
        params: dict[str, int | str] = {f"id_{n}": value for n, value in enumerate(ids)}
        changes = "status = :status"
        if status == STATUS_UPSTREAM_REFUSED:
            changes += ", realtime_snapshot = NULL, realtime_plan = NULL, realtime_batch = NULL"
        params["status"] = status
        return await self._execute_write(
            f"UPDATE maintenance_inbox SET {changes} "
            f"WHERE id IN ({placeholders}) AND status != 'upstream_refused'",
            params,
        )

    async def mark_rows(self, row_ids: list[int], status: str) -> bool:
        """提交无需再次送判的行终态。"""
        if status not in (STATUS_PROCESSED, STATUS_SKIPPED, STATUS_UPSTREAM_REFUSED):
            return False
        return await self._mark_rows_status(row_ids, status)

    async def mark_failed(self, row_ids: list[int]) -> bool:
        """真实处理失败：状态置 failed 并递增重试计数。"""
        ids = [int(i) for i in row_ids if int(i) > 0]
        if not ids or not self._initialized:
            return False
        placeholders = ", ".join(f":id_{n}" for n in range(len(ids)))
        params = {f"id_{n}": value for n, value in enumerate(ids)}
        return await self._execute_write(
            "UPDATE maintenance_inbox SET status = 'failed', "
            "retry_count = retry_count + 1 "
            f"WHERE id IN ({placeholders}) AND status != 'upstream_refused'",
            params,
        )

    async def collect_blocks(
        self,
        *,
        gap_minutes: int,
        max_chars: int,
        min_user_chars: int,
        max_blocks: int,
        quiet_minutes: int = INBOX_QUIET_MINUTES,
        max_retries: int = INBOX_MAX_RETRIES,
        commit: bool = True,
        now: datetime | None = None,
        processing_rows: set[int] | None = None,
    ) -> dict[str, Any]:
        """按 (umo, conversation_id) 分组做纯规则切块，返回对话块与统计。

        commit 为 False（dry-run）时不写任何行状态；普通短块与无效 UMO 行在
        commit 模式下直接标 skipped，字符上限切开的块仍交给闸门判定。
        runner 提供 processing_rows 时，选中行在提交短块状态前就纳入本次处理。
        """
        async with self._write_lock:
            rows = await self._fetch_rows(max_retries) if self._initialized else []
            if processing_rows is not None:
                occupied = self.realtime.occupied_night_rows()
                rows = [row for row in rows if row.id not in occupied]
            result, skipped_ids = self._plan_blocks(
                rows,
                gap_minutes,
                max_chars,
                min_user_chars,
                max_blocks,
                quiet_minutes,
                now,
            )
            if processing_rows is not None:
                for block in result["blocks"]:
                    processing_rows.update(block.row_ids)

        if (
            commit
            and skipped_ids
            and not await self.mark_rows(skipped_ids, STATUS_SKIPPED)
        ):
            raise RuntimeError("inbox skip failed")
        stats = result["stats"]
        logger.debug(
            "[简单长期记忆] 缓冲切块完成: fetched=%s, emitted=%s, short=%s, "
            "quiet=%s, invalid_umo=%s, cap=%s",
            stats["rows_fetched"],
            stats["blocks_emitted"],
            stats["blocks_skipped_short"],
            stats["blocks_held_quiet"],
            stats["invalid_umo_skipped"],
            stats["block_cap_reached"],
        )
        return result

    def _plan_blocks(
        self,
        rows: list[_InboxRow],
        gap_minutes: int,
        max_chars: int,
        min_user_chars: int,
        max_blocks: int,
        quiet_minutes: int,
        now: datetime | None,
    ) -> tuple[dict[str, Any], list[int]]:
        stats: dict[str, Any] = {
            "rows_fetched": len(rows),
            "invalid_umo_skipped": 0,
            "blocks_emitted": 0,
            "blocks_skipped_short": 0,
            "blocks_held_quiet": 0,
            "block_cap_reached": False,
        }
        result: dict[str, Any] = {"blocks": [], "stats": stats}
        if not rows:
            return result, []

        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        gap = timedelta(minutes=max(1, int(gap_minutes)))
        quiet = timedelta(minutes=max(0, int(quiet_minutes)))
        max_chars = max(64, int(max_chars))
        skipped_ids: list[int] = []

        sessions: deque[deque[list[_InboxRow]]] = deque()
        for (umo, _), group in groupby(rows, key=attrgetter("umo", "conversation_id")):
            group_rows = list(group)
            if not UMOInfo.parse(umo).is_valid:
                stats["invalid_umo_skipped"] += len(group_rows)
                skipped_ids.extend(row.id for row in group_rows)
                continue
            blocks = self._split_group(group_rows, gap, max_chars)
            size_split = self._size_split_blocks(blocks, gap)
            if (
                current - group_rows[-1].created_at < quiet
                and sum(len(render_turn_line(row)) for row in blocks[-1]) < max_chars
            ):
                blocks.pop()
                stats["blocks_held_quiet"] += 1

            eligible = deque()
            for index, block_rows in enumerate(blocks):
                if (
                    index not in size_split
                    and sum(len(row.user_text) for row in block_rows) < min_user_chars
                ):
                    stats["blocks_skipped_short"] += 1
                    skipped_ids.extend(row.id for row in block_rows)
                else:
                    eligible.append(block_rows)
            if eligible:
                cursor = group_rows[0].last_served_id
                eligible.rotate(-sum(block[0].id <= cursor for block in eligible))
                sessions.append(eligible)

        limit = max(1, int(max_blocks))
        while sessions and len(result["blocks"]) < limit:
            session_blocks = sessions.popleft()
            block_rows = session_blocks.popleft()
            result["blocks"].append(self._build_block(block_rows[0], block_rows))
            if session_blocks:
                sessions.append(session_blocks)
        stats["blocks_emitted"] = len(result["blocks"])
        stats["block_cap_reached"] = bool(sessions)

        return result, skipped_ids

    async def record_attempts(self, blocks: list[ConversationBlock]) -> None:
        """记录实际送判顺序；替换后的 rowid 决定该会话下次的轮转顺序。"""
        from sqlalchemy import text

        vec_db = await self._ready_vec_db()
        async with (
            self._write_lock,
            vec_db.document_storage.get_session() as session,
            session.begin(),
        ):
            await session.execute(
                text(
                    "INSERT OR REPLACE INTO maintenance_inbox_rotation "
                    "(umo, conversation_id, last_row_id) VALUES (:umo, :cid, :row)"
                ),
                [
                    {"umo": b.umo, "cid": b.conversation_id, "row": b.last_id}
                    for b in blocks
                ],
            )

    async def backlog(self) -> tuple[int, str | None]:
        """统计仍可提取的缓冲行及最早写入时间。"""
        from sqlalchemy import text

        vec_db = await self._ready_vec_db()
        async with vec_db.document_storage.get_session() as session:
            result = await session.execute(
                text(
                    "SELECT COUNT(*), MIN(created_at) FROM maintenance_inbox "
                    "WHERE status IN ('pending', 'failed') AND retry_count < :cap "
                    "AND (realtime_batch IS NULL OR realtime_attempts >= :cap)"
                ),
                {"cap": INBOX_MAX_RETRIES},
            )
            count, oldest = result.one()
        return count, _parse_created_at(oldest).isoformat() if oldest else None

    async def clear_all(self) -> int | None:
        """清空缓冲表，返回删除行数；失败返回 None。"""
        if not self._initialized:
            return 0
        try:
            vec_db = await self._ready_vec_db()
            doc_storage = vec_db.document_storage
            async with (
                self._write_lock,
                doc_storage.get_session() as session,
                session.begin(),
            ):
                from sqlalchemy import text as sa_text

                await session.execute(sa_text("DELETE FROM maintenance_inbox_rotation"))
                result = await session.execute(sa_text("DELETE FROM maintenance_inbox"))
                return max(0, result.rowcount or 0)
        except Exception as e:
            logger.warning(f"[简单长期记忆] 清空缓冲表失败: {type(e).__name__}")
            return None

    async def purge_terminal(
        self,
        retention_days: int = INBOX_RETENTION_DAYS,
        *,
        dry_run: bool = False,
    ) -> dict[str, int]:
        """清理超期终态行；pending 行不因超期删除。"""
        result = {"candidates": 0, "purged": 0}
        if not self._initialized:
            return result
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=max(0, int(retention_days)))
        ).isoformat()
        terminal_clause = (
            f"(status IN ('{STATUS_PROCESSED}', '{STATUS_SKIPPED}', '{STATUS_UPSTREAM_REFUSED}') "
            f"OR (status = '{STATUS_FAILED}' AND retry_count >= {INBOX_MAX_RETRIES}) "
            f"OR status = 'realtime_only') AND "
            f"(realtime_snapshot IS NULL OR realtime_attempts >= {INBOX_MAX_RETRIES})"
        )
        try:
            vec_db = await self._ready_vec_db()
            doc_storage = vec_db.document_storage
            async with doc_storage.get_session() as session:
                from sqlalchemy import text as sa_text

                count = (
                    await session.execute(
                        sa_text(
                            "SELECT COUNT(*) FROM maintenance_inbox "
                            f"WHERE ({terminal_clause}) AND created_at < :cutoff"
                        ),
                        {"cutoff": cutoff},
                    )
                ).scalar()
                result["candidates"] = int(count or 0)
                if dry_run or not result["candidates"]:
                    return result
            async with (
                self._write_lock,
                doc_storage.get_session() as session,
                session.begin(),
            ):
                from sqlalchemy import text as sa_text

                deleted = await session.execute(
                    sa_text(
                        "DELETE FROM maintenance_inbox "
                        f"WHERE ({terminal_clause}) AND created_at < :cutoff"
                    ),
                    {"cutoff": cutoff},
                )
                result["purged"] = max(0, deleted.rowcount or 0)
                await session.execute(
                    sa_text(
                        "DELETE FROM maintenance_inbox_rotation WHERE last_row_id NOT IN "
                        "(SELECT id FROM maintenance_inbox)"
                    )
                )
        except Exception as e:
            logger.warning(f"[简单长期记忆] 缓冲表清理失败: {type(e).__name__}")
        if result["purged"]:
            logger.info(
                "[简单长期记忆] 缓冲表清理完成: %s 行（候选 %s）",
                result["purged"],
                result["candidates"],
            )
        return result

    async def fetch_recent_rows_for_umo(
        self, umo: str, limit: int = 10, *, conversation_id: str = ""
    ) -> list[_InboxRow]:
        """只读取来源分支中可用于核验的近期缓冲行。"""
        if not self._initialized or not umo:
            return []
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            return []
        try:
            vec_db = await self._ready_vec_db()
            doc_storage = vec_db.document_storage
            async with doc_storage.get_session() as session:
                from sqlalchemy import text as sa_text

                rows = (
                    await session.execute(
                        sa_text(
                            "SELECT id, source_id, umo, platform_id, session_type, session_id, "
                            "conversation_id, sender_id, sender_name, user_text, "
                            "assistant_brief, created_at, realtime_extracted, "
                            "retry_count FROM maintenance_inbox "
                            "WHERE umo = :umo AND conversation_id = :cid "
                            "AND status NOT IN ('upstream_refused', 'realtime_only') "
                            "AND (realtime_batch IS NULL OR realtime_attempts >= :rt_cap) "
                            "ORDER BY id DESC LIMIT :limit"
                        ),
                        {
                            "umo": str(umo),
                            "cid": conversation_id,
                            "limit": max(1, int(limit)),
                            "rt_cap": INBOX_MAX_RETRIES,
                        },
                    )
                ).all()
                recent = [
                    _InboxRow(
                        id=int(row.id),
                        source_id=(
                            int(row.source_id) if row.source_id is not None else None
                        ),
                        umo=str(row.umo),
                        platform_id=str(row.platform_id),
                        session_type=str(row.session_type),
                        session_id=str(row.session_id),
                        conversation_id=str(row.conversation_id),
                        sender_id=str(row.sender_id),
                        sender_name=str(row.sender_name),
                        user_text=str(row.user_text),
                        assistant_brief=str(row.assistant_brief),
                        created_at=_parse_created_at(row.created_at),
                        realtime_extracted=bool(row.realtime_extracted),
                        retry_count=int(row.retry_count),
                    )
                    for row in rows
                ]
                recent.reverse()  # 恢复时间顺序
                return recent
        except Exception as e:
            logger.warning(f"[简单长期记忆] 缓冲表按 UMO 读取失败: {type(e).__name__}")
            return []

    async def status_counts(self) -> dict[str, int]:
        """按状态统计缓冲行数，查询失败时不返回空统计。"""
        if not self._initialized:
            raise RuntimeError("提取缓冲表尚未就绪")
        try:
            vec_db = await self._ready_vec_db()
            doc_storage = vec_db.document_storage
            async with doc_storage.get_session() as session:
                from sqlalchemy import text as sa_text

                rows = (
                    await session.execute(
                        sa_text(
                            "SELECT status, COUNT(*) FROM maintenance_inbox "
                            "GROUP BY status"
                        )
                    )
                ).all()
                return {str(status): int(count or 0) for status, count in rows}
        except Exception:
            raise RuntimeError("提取缓冲表状态统计失败") from None

    async def _fetch_rows(self, max_retries: int) -> list[_InboxRow]:
        """优先读取最久未送判的会话，每个会话内部仍按原始行序切块。"""
        try:
            vec_db = await self._ready_vec_db()
            doc_storage = vec_db.document_storage
            async with doc_storage.get_session() as session:
                from sqlalchemy import text as sa_text

                rows = (
                    await session.execute(
                        sa_text(
                            "SELECT id, source_id, umo, platform_id, session_type, session_id, "
                            "conversation_id, sender_id, sender_name, user_text, "
                            "assistant_brief, created_at, realtime_extracted, "
                            "retry_count, COALESCE(r.last_row_id, 0) AS last_served_id "
                            "FROM maintenance_inbox LEFT JOIN maintenance_inbox_rotation r "
                            "USING (umo, conversation_id) WHERE status IN ('pending', 'failed') "
                            "AND retry_count < :max_retries "
                            "AND (realtime_batch IS NULL OR realtime_attempts >= :rt_cap) "
                            "ORDER BY COALESCE(r.rowid, 0), umo, conversation_id, id"
                        ),
                        {
                            "max_retries": max(1, int(max_retries)),
                            "rt_cap": INBOX_MAX_RETRIES,
                        },
                    )
                ).all()
                return [
                    _InboxRow(
                        id=int(row.id),
                        source_id=(
                            int(row.source_id) if row.source_id is not None else None
                        ),
                        umo=str(row.umo),
                        platform_id=str(row.platform_id),
                        session_type=str(row.session_type),
                        session_id=str(row.session_id),
                        conversation_id=str(row.conversation_id),
                        sender_id=str(row.sender_id),
                        sender_name=str(row.sender_name),
                        user_text=str(row.user_text),
                        assistant_brief=str(row.assistant_brief),
                        created_at=_parse_created_at(row.created_at),
                        realtime_extracted=bool(row.realtime_extracted),
                        retry_count=int(row.retry_count),
                        last_served_id=int(row.last_served_id),
                    )
                    for row in rows
                ]
        except Exception as e:
            raise RuntimeError("inbox read failed") from e

    @staticmethod
    def _size_split_blocks(blocks: list[list[_InboxRow]], gap: timedelta) -> set[int]:
        """返回由字符上限切开的块索引，不放宽时间间隙短块过滤。"""
        size_split: set[int] = set()
        for index in range(1, len(blocks)):
            previous = blocks[index - 1][-1]
            first = blocks[index][0]
            if first.created_at - previous.created_at <= gap:
                size_split.update((index - 1, index))
        return size_split

    @staticmethod
    def _split_group(
        rows: list[_InboxRow], gap: timedelta, max_chars: int
    ) -> list[list[_InboxRow]]:
        """单组内按时间间隙与字符上限切块。"""
        blocks: list[list[_InboxRow]] = []
        current: list[_InboxRow] = []
        current_chars = 0
        prev: _InboxRow | None = None
        for row in rows:
            line_len = len(render_turn_line(row))
            beyond_gap = prev is not None and row.created_at - prev.created_at > gap
            if current and (beyond_gap or current_chars + line_len > max_chars):
                blocks.append(current)
                current = []
                current_chars = 0
            current.append(row)
            current_chars += line_len
            prev = row
        if current:
            blocks.append(current)
        return blocks

    @staticmethod
    def _build_block(head: _InboxRow, rows: list[_InboxRow]) -> ConversationBlock:
        sender_ids = list(dict.fromkeys(row.sender_id for row in rows if row.sender_id))
        return ConversationBlock(
            conv_key=f"{head.umo}:{head.conversation_id}",
            platform_id=head.platform_id,
            umo=head.umo,
            conversation_id=head.conversation_id,
            session_type=head.session_type,
            session_id=head.session_id,
            text="\n".join(render_turn_line(row) for row in rows),
            message_count=len(rows),
            char_count=sum(len(render_turn_line(row)) for row in rows),
            first_id=rows[0].id,
            last_id=rows[-1].id,
            row_ids=[row.id for row in rows],
            source_ids=[row.source_id for row in rows],
            sender_ids=sender_ids,
            user_chars=sum(len(row.user_text) for row in rows),
            truncated=False,
            realtime_extracted=any(row.realtime_extracted for row in rows),
        )

    async def source_ids_for_rows(self, row_ids: list[int]) -> list[int] | None:
        """按 Inbox 行读取已有原文 ID；缺失来源只返回其余有效 ID。"""
        ids = [int(row_id) for row_id in row_ids if int(row_id) > 0]
        if not ids:
            return []
        if not self._initialized:
            return None
        try:
            vec_db = await self._ready_vec_db()
            doc_storage = vec_db.document_storage
            placeholders = ", ".join(f":row_{index}" for index in range(len(ids)))
            async with doc_storage.get_session() as session:
                from sqlalchemy import text as sa_text

                rows = (
                    await session.execute(
                        sa_text(
                            "SELECT source_id FROM maintenance_inbox "
                            f"WHERE id IN ({placeholders}) ORDER BY id"
                        ),
                        {f"row_{index}": row_id for index, row_id in enumerate(ids)},
                    )
                ).all()
                return list(
                    dict.fromkeys(
                        int(row.source_id)
                        for row in rows
                        if row.source_id is not None
                        and not isinstance(row.source_id, bool)
                        and int(row.source_id) > 0
                    )
                )
        except Exception as e:
            logger.warning(
                "[简单长期记忆] 提取来源 ID 读取失败: error_type=%s",
                type(e).__name__,
            )
            return None

    async def export_all(self) -> list[dict[str, Any]] | None:
        """导出全部缓冲行（用于 KB 迁移）；失败返回 None。"""
        try:
            vec_db = await self._ready_vec_db()
            doc_storage = vec_db.document_storage
            async with doc_storage.get_session() as session:
                from sqlalchemy import text as sa_text

                rows = (
                    await session.execute(
                        sa_text(
                            "SELECT id, source_id, umo, platform_id, session_type, session_id, "
                            "conversation_id, sender_id, sender_name, user_text, "
                            "assistant_brief, created_at, status, "
                            "realtime_extracted, retry_count, realtime_snapshot, realtime_batch, "
                            "realtime_attempts, realtime_plan FROM maintenance_inbox ORDER BY id"
                        )
                    )
                ).mappings()
                return [dict(row) for row in rows]
        except Exception as e:
            logger.warning(f"[简单长期记忆] 导出缓冲表失败: {type(e).__name__}")
            return None

    async def import_all(self, records: list[dict[str, Any]]) -> int | None:
        """把缓冲行写入当前 KB，返回写入行数；失败返回 None。"""
        if not records:
            return 0
        try:
            vec_db = await self._ready_vec_db()
            doc_storage = vec_db.document_storage
            async with (
                self._write_lock,
                doc_storage.get_session() as session,
                session.begin(),
            ):
                from sqlalchemy import text as sa_text

                for rec in records:
                    await session.execute(
                        sa_text(
                            "INSERT INTO maintenance_inbox "
                            "(id, source_id, umo, platform_id, session_type, session_id, "
                            " conversation_id, sender_id, sender_name, user_text, "
                            " assistant_brief, created_at, status, "
                            " realtime_extracted, retry_count, realtime_snapshot, realtime_batch, "
                            " realtime_attempts, realtime_plan) "
                            "VALUES (:id, :source_id, :umo, :platform_id, :session_type, :session_id, "
                            ":conversation_id, :sender_id, :sender_name, :user_text, "
                            ":assistant_brief, :created_at, :status, "
                            ":realtime_extracted, :retry_count, :realtime_snapshot, :realtime_batch, "
                            ":realtime_attempts, :realtime_plan)"
                        ),
                        {
                            "id": None,
                            "source_id": None,
                            **dict.fromkeys(REALTIME_COLUMNS),
                            "realtime_attempts": 0,
                            **rec,
                        },
                    )
            return len(records)
        except Exception as e:
            logger.warning(f"[简单长期记忆] 导入缓冲表失败: {type(e).__name__}")
            return None

    async def _execute_write(self, statement: str, params: dict[str, Any]) -> bool:
        if not self._initialized:
            return False
        try:
            vec_db = await self._ready_vec_db()
            doc_storage = vec_db.document_storage
            async with (
                self._write_lock,
                doc_storage.get_session() as session,
                session.begin(),
            ):
                from sqlalchemy import text as sa_text

                await session.execute(sa_text(statement), params)
            return True
        except Exception as e:
            logger.warning(f"[简单长期记忆] 缓冲表状态更新失败: {type(e).__name__}")
            return False
