"""同一 KB 缓冲表上的实时提取窗口与写入进度。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4
from weakref import WeakValueDictionary

from sqlalchemy import text

REALTIME_COLUMNS = {
    "realtime_snapshot": "TEXT",
    "realtime_batch": "TEXT",
    "realtime_attempts": "INTEGER NOT NULL DEFAULT 0",
    "realtime_plan": "TEXT",
}


async def ensure_realtime_columns(session) -> None:
    columns = await session.execute(text("PRAGMA table_info(maintenance_inbox)"))
    existing = {row.name for row in columns}
    for name, definition in REALTIME_COLUMNS.items():
        if name not in existing:
            await session.execute(
                text(f"ALTER TABLE maintenance_inbox ADD COLUMN {name} {definition}")
            )
    await session.execute(
        text(
            "CREATE INDEX IF NOT EXISTS idx_inbox_realtime_window "
            "ON maintenance_inbox(umo, conversation_id, realtime_batch, id) "
            "WHERE realtime_snapshot IS NOT NULL"
        )
    )
    await session.execute(
        text(
            "CREATE INDEX IF NOT EXISTS idx_inbox_realtime_batch "
            "ON maintenance_inbox(realtime_batch, id) WHERE realtime_batch IS NOT NULL"
        )
    )


@dataclass
class RealtimeBatch:
    key: str
    snapshots: list[dict]
    plan: dict | None
    umo: str
    conversation_id: str
    source_ids: list[int | None] = field(default_factory=list)


class RealtimeWindows:
    _locks: WeakValueDictionary[tuple[str, str], asyncio.Lock] = WeakValueDictionary()

    def __init__(self, vec_db, write_lock: asyncio.Lock, max_attempts: int):
        self._vec_db = vec_db
        self._write_lock = write_lock
        self._max_attempts = max_attempts
        self._night_reads: dict[asyncio.Event, set[int]] = {}

    def lock(self, umo: str, cid: str) -> asyncio.Lock:
        return self._locks.setdefault((umo, cid), asyncio.Lock())

    @contextmanager
    def night_extraction(self) -> Iterator[set[int]]:
        """仅在 runner 处理选中的行期间，让重叠的实时子窗等待。"""
        done = asyncio.Event()
        rows: set[int] = set()
        self._night_reads[done] = rows
        try:
            yield rows
        finally:
            del self._night_reads[done]
            done.set()

    def occupied_night_rows(self) -> set[int]:
        return set().union(*self._night_reads.values())

    @asynccontextmanager
    async def _write(self):
        storage = (await self._vec_db()).document_storage
        async with self._write_lock, storage.get_session() as session, session.begin():
            yield session

    async def prepare(
        self,
        umo: str,
        cid: str,
        interval: int,
        split: Callable[[list[tuple[int, dict]]], Iterator[list[int]]],
    ) -> list[str]:
        """满额后固定最早一窗的各子批；上次未完成的子批不必重新凑满间隔。"""
        pending = (
            "umo = :umo AND conversation_id = :cid AND realtime_snapshot IS NOT NULL "
            "AND realtime_batch IS NULL AND status != 'upstream_refused'"
        )
        params = {"umo": umo, "cid": cid, "offset": interval - 1}
        async with self._write() as session:
            while True:
                end = await session.scalar(
                    text(
                        f"SELECT id FROM maintenance_inbox WHERE {pending} "
                        "ORDER BY id LIMIT 1 OFFSET :offset"
                    ),
                    params,
                )
                if end is None:
                    break
                rows = await session.execute(
                    text(
                        f"SELECT id, realtime_snapshot FROM maintenance_inbox WHERE {pending} "
                        "AND id <= :end ORDER BY id"
                    ),
                    {**params, "end": end},
                )
                window = [(row.id, json.loads(row.realtime_snapshot)) for row in rows]
                batches = list(split(window))
                if batches:
                    for ids in batches:
                        key = uuid4().hex
                        await session.execute(
                            text(
                                "UPDATE maintenance_inbox SET realtime_batch = :key WHERE id = :id"
                            ),
                            [{"key": key, "id": row_id} for row_id in ids],
                        )
                else:
                    # 整窗低于用户文本门槛，不记作已经调用过模型。
                    await session.execute(
                        text(
                            f"DELETE FROM maintenance_inbox WHERE {pending} "
                            "AND id <= :end AND status = 'realtime_only'"
                        ),
                        {**params, "end": end},
                    )
                    await session.execute(
                        text(
                            "UPDATE maintenance_inbox SET realtime_snapshot = NULL "
                            f"WHERE {pending} AND id <= :end"
                        ),
                        {**params, "end": end},
                    )
            keys = await session.scalars(
                text(
                    "SELECT realtime_batch FROM maintenance_inbox WHERE umo = :umo "
                    "AND conversation_id = :cid AND realtime_snapshot IS NOT NULL "
                    "AND realtime_batch IS NOT NULL AND realtime_attempts < :cap "
                    "AND status != 'upstream_refused' GROUP BY realtime_batch ORDER BY MIN(id)"
                ),
                {**params, "cap": self._max_attempts},
            )
            return list(keys)

    async def pending_batches(self) -> list[tuple[str, str, str]]:
        """按最早行顺序返回未结算且未耗尽重试的残留批次，不读取消息正文。"""
        storage = (await self._vec_db()).document_storage
        async with self._write_lock, storage.get_session() as session:
            rows = (
                await session.execute(
                    text(
                        "SELECT umo, conversation_id, realtime_batch FROM maintenance_inbox "
                        "WHERE realtime_snapshot IS NOT NULL "
                        "AND realtime_batch IS NOT NULL AND realtime_attempts < :cap "
                        "AND status != 'upstream_refused' "
                        "GROUP BY umo, conversation_id, realtime_batch ORDER BY MIN(id)"
                    ),
                    {"cap": self._max_attempts},
                )
            ).all()
        return [(row.umo, row.conversation_id, row.realtime_batch) for row in rows]

    async def load(self, key: str) -> RealtimeBatch | None:
        while True:
            storage = (await self._vec_db()).document_storage
            async with self._write_lock, storage.get_session() as session:
                rows = (
                    await session.execute(
                        text(
                            "SELECT id, source_id, umo, conversation_id, "
                            "realtime_snapshot, realtime_plan FROM maintenance_inbox "
                            "WHERE realtime_batch = :key AND status != 'upstream_refused' "
                            "AND realtime_snapshot IS NOT NULL ORDER BY id"
                        ),
                        {"key": key},
                    )
                ).all()
                if not rows:
                    return None
                ids = {row.id for row in rows}
                readers = [
                    done for done, active in self._night_reads.items() if ids & active
                ]
            if not readers:
                break
            await asyncio.gather(*(done.wait() for done in readers))
        umo, cid = rows[0].umo, rows[0].conversation_id
        if any(row.umo != umo or row.conversation_id != cid for row in rows):
            raise ValueError("realtime batch spans multiple conversations")
        plan = rows[0].realtime_plan
        return RealtimeBatch(
            key=key,
            snapshots=[json.loads(row.realtime_snapshot) for row in rows],
            plan=json.loads(plan) if plan else None,
            umo=umo,
            conversation_id=cid,
            source_ids=[
                int(row.source_id) if row.source_id is not None else None
                for row in rows
            ],
        )

    async def save_plan(self, key: str, plan: dict[str, Any]) -> None:
        async with self._write() as session:
            saved = await session.execute(
                text(
                    "UPDATE maintenance_inbox SET realtime_plan = :plan WHERE id = "
                    "(SELECT MIN(id) FROM maintenance_inbox WHERE realtime_batch = :key "
                    "AND status != 'upstream_refused' AND realtime_snapshot IS NOT NULL)"
                ),
                {"key": key, "plan": json.dumps(plan, ensure_ascii=False)},
            )
            if not saved.rowcount:
                raise RuntimeError("realtime batch no longer pending")

    async def failed(self, key: str) -> None:
        async with self._write() as session:
            await session.execute(
                text(
                    "UPDATE maintenance_inbox SET realtime_attempts = realtime_attempts + 1 "
                    "WHERE realtime_batch = :key AND status != 'upstream_refused'"
                ),
                {"key": key},
            )

    async def settle(self, key: str, *, refused: bool = False) -> None:
        async with self._write() as session:
            if not refused:
                await session.execute(
                    text(
                        "DELETE FROM maintenance_inbox WHERE realtime_batch = :key AND status = 'realtime_only'"
                    ),
                    {"key": key},
                )
            await session.execute(
                text(
                    "UPDATE maintenance_inbox SET realtime_extracted = 1, realtime_snapshot = NULL, "
                    "realtime_batch = NULL, realtime_plan = NULL, "
                    "status = CASE WHEN :refused THEN 'upstream_refused' ELSE status END "
                    "WHERE realtime_batch = :key AND status != 'upstream_refused'"
                ),
                {"key": key, "refused": refused},
            )
