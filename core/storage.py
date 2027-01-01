from __future__ import annotations

import asyncio
import base64
import binascii
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from sqlalchemy import Integer, Text, UniqueConstraint, event, text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

CURRENT_SCHEMA_VERSION: Final = 5
SCHEMA_VERSION: Final = CURRENT_SCHEMA_VERSION
SOURCE_TURN_RELATION: Final = "source_turn"
SQLITE_BUSY_TIMEOUT_MS: Final = 30_000
_STATE_JSON_MARKER: Final = "astrbot_plugin_simple_long_memory_state"
_STATE_JSON_VERSION: Final = 1


class Base(DeclarativeBase):
    pass


class SourceTurn(Base):
    __tablename__ = "source_turns"
    __table_args__ = {"sqlite_autoincrement": True}

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    umo: Mapped[str] = mapped_column(Text, nullable=False, default="")
    bot_id: Mapped[str] = mapped_column(Text, nullable=False, default="")
    platform_id: Mapped[str] = mapped_column(Text, nullable=False, default="")
    sender_id: Mapped[str] = mapped_column(Text, nullable=False, default="")
    sender_name: Mapped[str] = mapped_column(Text, nullable=False, default="")
    message_id: Mapped[str] = mapped_column(Text, nullable=False, default="")
    group_id: Mapped[str] = mapped_column(Text, nullable=False, default="")
    conversation_id: Mapped[str] = mapped_column(Text, nullable=False, default="")
    user_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    assistant_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="received")


class DeletedSourceTurn(Base):
    __tablename__ = "deleted_source_turns"

    source_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    deleted_at: Mapped[str] = mapped_column(Text, nullable=False)


class PluginState(Base):
    __tablename__ = "plugin_state"

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    value_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


class SourceMemoryLink(Base):
    __tablename__ = "source_memory_links"
    __table_args__ = (
        UniqueConstraint(
            "memory_uri",
            "memory_version",
            "source_id",
            "relation",
            name="uq_source_memory_links_identity",
        ),
    )

    memory_uri: Mapped[str] = mapped_column(Text, primary_key=True)
    source_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    memory_version: Mapped[int] = mapped_column(Integer, primary_key=True)
    relation: Mapped[str] = mapped_column(Text, primary_key=True)
    created_at: Mapped[str] = mapped_column(Text, nullable=False)


class LayerSummary(Base):
    __tablename__ = "layer_summaries"

    layer: Mapped[str] = mapped_column(Text, primary_key=True)
    subject_key: Mapped[str] = mapped_column(Text, primary_key=True)
    scope: Mapped[str] = mapped_column(Text, nullable=False, default="")
    owner_id: Mapped[str] = mapped_column(Text, nullable=False, default="")
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    source_uris_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    source_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    source_versions_json: Mapped[str] = mapped_column(
        Text, nullable=False, default="[]"
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False, default="")
    expires_at: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="active")


_REQUIRED_COLUMNS: Final[dict[str, str]] = {
    "umo": "TEXT NOT NULL DEFAULT ''",
    "bot_id": "TEXT NOT NULL DEFAULT ''",
    "platform_id": "TEXT NOT NULL DEFAULT ''",
    "sender_id": "TEXT NOT NULL DEFAULT ''",
    "sender_name": "TEXT NOT NULL DEFAULT ''",
    "message_id": "TEXT NOT NULL DEFAULT ''",
    "group_id": "TEXT NOT NULL DEFAULT ''",
    "conversation_id": "TEXT NOT NULL DEFAULT ''",
    "user_text": "TEXT NOT NULL DEFAULT ''",
    "assistant_text": "TEXT NOT NULL DEFAULT ''",
    "created_at": "TEXT NOT NULL DEFAULT ''",
    "status": "TEXT NOT NULL DEFAULT 'received'",
}


_MIGRATION_STATEMENTS = {
    "umo": text("ALTER TABLE source_turns ADD COLUMN umo TEXT NOT NULL DEFAULT ''"),
    "bot_id": text(
        "ALTER TABLE source_turns ADD COLUMN bot_id TEXT NOT NULL DEFAULT ''"
    ),
    "platform_id": text(
        "ALTER TABLE source_turns ADD COLUMN platform_id TEXT NOT NULL DEFAULT ''"
    ),
    "sender_id": text(
        "ALTER TABLE source_turns ADD COLUMN sender_id TEXT NOT NULL DEFAULT ''"
    ),
    "sender_name": text(
        "ALTER TABLE source_turns ADD COLUMN sender_name TEXT NOT NULL DEFAULT ''"
    ),
    "message_id": text(
        "ALTER TABLE source_turns ADD COLUMN message_id TEXT NOT NULL DEFAULT ''"
    ),
    "group_id": text(
        "ALTER TABLE source_turns ADD COLUMN group_id TEXT NOT NULL DEFAULT ''"
    ),
    "conversation_id": text(
        "ALTER TABLE source_turns ADD COLUMN conversation_id TEXT NOT NULL DEFAULT ''"
    ),
    "user_text": text(
        "ALTER TABLE source_turns ADD COLUMN user_text TEXT NOT NULL DEFAULT ''"
    ),
    "assistant_text": text(
        "ALTER TABLE source_turns ADD COLUMN assistant_text TEXT NOT NULL DEFAULT ''"
    ),
    "created_at": text(
        "ALTER TABLE source_turns ADD COLUMN created_at TEXT NOT NULL DEFAULT ''"
    ),
    "status": text(
        "ALTER TABLE source_turns ADD COLUMN status TEXT NOT NULL DEFAULT 'received'"
    ),
}


class PluginStore:
    """提供插件独立 SQLite 数据库的异步会话和串行写锁。"""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.write_lock = asyncio.Lock()
        self._initialize_lock = asyncio.Lock()
        self._engine: AsyncEngine | None = None
        self._session_factory: async_sessionmaker[AsyncSession] | None = None

    def _restrict_permissions(self) -> None:
        """限制插件目录和 SQLite 文件仅由当前账户访问。"""
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.path.parent, 0o700)
        if self.path.exists():
            os.chmod(self.path, 0o600)

    async def initialize(self) -> None:
        """创建或升级数据库，并拒绝无法识别的新版数据库。"""
        async with self._initialize_lock:
            if self._engine is not None:
                return

            self._restrict_permissions()
            engine = create_async_engine(
                URL.create(
                    "sqlite+aiosqlite",
                    database=str(self.path),
                ),
                connect_args={"timeout": SQLITE_BUSY_TIMEOUT_MS / 1000},
                pool_pre_ping=True,
            )
            self._configure_sqlite(engine)
            try:
                async with engine.begin() as connection:
                    await self._initialize_schema(connection)
                    self._restrict_permissions()
            except BaseException:
                await engine.dispose()
                raise

            self._engine = engine
            self._session_factory = async_sessionmaker(
                engine,
                class_=AsyncSession,
                expire_on_commit=False,
            )

    async def close(self) -> None:
        """释放数据库连接。"""
        async with self._initialize_lock:
            async with self.write_lock:
                engine = self._engine
                self._engine = None
                self._session_factory = None
                if engine is not None:
                    await engine.dispose()

    @asynccontextmanager
    async def get_session(self) -> AsyncIterator[AsyncSession]:
        """返回一个已初始化的异步 SQLAlchemy 会话上下文。"""
        session_factory = self._session_factory
        if session_factory is None:
            raise RuntimeError("PluginStore is not initialized")
        async with session_factory() as session:
            yield session

    @staticmethod
    def _configure_sqlite(engine: AsyncEngine) -> None:
        @event.listens_for(engine.sync_engine, "connect")
        def configure_sqlite_connection(connection, _record) -> None:
            cursor = connection.cursor()
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.execute("PRAGMA busy_timeout=30000")
            finally:
                cursor.close()

    async def _initialize_schema(self, connection) -> None:
        version_result = await connection.execute(text("PRAGMA user_version"))
        version = int(version_result.scalar_one() or 0)
        if version > CURRENT_SCHEMA_VERSION:
            raise RuntimeError("Unsupported plugin database schema version")
        if version < 0:
            raise RuntimeError("Invalid plugin database schema version")

        foreign_keys = await connection.execute(text("PRAGMA foreign_keys"))
        if int(foreign_keys.scalar_one() or 0) != 1:
            raise RuntimeError("SQLite foreign key enforcement is unavailable")
        busy_timeout = await connection.execute(text("PRAGMA busy_timeout"))
        if int(busy_timeout.scalar_one() or 0) != SQLITE_BUSY_TIMEOUT_MS:
            raise RuntimeError("SQLite busy timeout is unavailable")

        if version == 0:
            await self._migrate_from_version_zero(connection)
        elif version == 1:
            await self._migrate_from_version_one(connection)
        elif version == 2:
            await self._migrate_from_version_two(connection)
        elif version == 3:
            await self._migrate_from_version_three(connection)
        elif version == 4:
            await self._migrate_from_version_four(connection)
        else:
            await self._validate_current_schema(connection)
        await connection.execute(text("PRAGMA user_version=5"))

    async def _migrate_from_version_zero(self, connection) -> None:
        table_info = await connection.execute(text("PRAGMA table_info(source_turns)"))
        rows = list(table_info.fetchall())
        columns = {str(row[1]) for row in rows}
        if not columns:
            await connection.run_sync(Base.metadata.create_all)
        elif "id" not in columns:
            raise RuntimeError("Cannot upgrade an invalid source_turns table")
        else:
            self._validate_primary_key(rows)
            added_status = False
            for name in _REQUIRED_COLUMNS:
                if name not in columns:
                    await connection.execute(_MIGRATION_STATEMENTS[name])
                    added_status |= name == "status"
            if added_status:
                await connection.execute(
                    text(
                        "UPDATE source_turns "
                        "SET status = 'generated' "
                        "WHERE status = 'received' AND assistant_text <> ''"
                    )
                )
        await self._create_plugin_state_table(connection)
        await self._create_source_memory_links_table(connection)
        await self._validate_current_schema(connection)

    async def _migrate_from_version_one(self, connection) -> None:
        await self._validate_source_schema(connection)
        await self._create_plugin_state_table(connection)
        await self._create_source_memory_links_table(connection)
        await self._validate_current_schema(connection)

    async def _migrate_from_version_two(self, connection) -> None:
        await self._validate_source_schema(connection)
        await self._create_plugin_state_table(connection)
        await self._create_source_memory_links_table(connection)
        await self._validate_current_schema(connection)

    @staticmethod
    def _validate_primary_key(rows) -> None:
        primary_key_columns = [str(row[1]) for row in rows if int(row[5] or 0) > 0]
        if primary_key_columns != ["id"]:
            raise RuntimeError(
                "Plugin database source_turns.id must be the primary key"
            )

    async def _migrate_from_version_three(self, connection) -> None:
        await self._validate_source_schema(connection)
        await self._create_plugin_state_table(connection)
        await self._create_source_memory_links_table(connection)
        await self._create_deleted_source_turns_table(connection)
        await self._validate_current_schema(connection)

    async def _migrate_from_version_four(self, connection) -> None:
        await self._validate_source_schema(connection)
        await self._validate_plugin_state_schema(connection)
        await self._validate_source_memory_links_schema(connection)
        await self._create_deleted_source_turns_table(connection)
        await self._create_layer_summaries_table(connection)
        await self._validate_current_schema(connection)

    async def _validate_current_schema(self, connection) -> None:
        await self._validate_source_schema(connection)
        await self._validate_plugin_state_schema(connection)
        await self._validate_source_memory_links_schema(connection)
        await self._create_deleted_source_turns_table(connection)
        await self._create_layer_summaries_table(connection)
        await self._validate_layer_summaries_schema(connection)
        await self._create_indexes(connection)

    @staticmethod
    async def _validate_source_schema(connection) -> None:
        table_info = await connection.execute(text("PRAGMA table_info(source_turns)"))
        rows = list(table_info.fetchall())
        columns = {str(row[1]) for row in rows}
        required = {"id", *_REQUIRED_COLUMNS}
        missing = required - columns
        if missing:
            raise RuntimeError("Plugin database schema is missing required columns")
        PluginStore._validate_primary_key(rows)

    @staticmethod
    async def _create_plugin_state_table(connection) -> None:
        await connection.execute(
            text(
                "CREATE TABLE IF NOT EXISTS plugin_state ("
                '"key" TEXT PRIMARY KEY, '
                "value_json TEXT NOT NULL, "
                "updated_at TEXT NOT NULL"
                ")"
            )
        )

    @staticmethod
    async def _validate_plugin_state_schema(connection) -> None:
        table_info = await connection.execute(text("PRAGMA table_info(plugin_state)"))
        rows = table_info.fetchall()
        columns = {str(row[1]) for row in rows}
        missing = {"key", "value_json", "updated_at"} - columns
        if missing:
            raise RuntimeError("Plugin database is missing plugin_state columns")
        primary_keys = {str(row[1]) for row in rows if int(row[5] or 0) == 1}
        if primary_keys != {"key"}:
            raise RuntimeError("Plugin state key is not the primary key")

    @staticmethod
    async def _create_source_memory_links_table(connection) -> None:
        await connection.execute(
            text(
                "CREATE TABLE IF NOT EXISTS source_memory_links ("
                "memory_uri TEXT NOT NULL, "
                "source_id INTEGER NOT NULL, "
                "memory_version INTEGER NOT NULL, "
                "relation TEXT NOT NULL, "
                "created_at TEXT NOT NULL, "
                "UNIQUE (memory_uri, memory_version, source_id, relation)"
                ")"
            )
        )

    @staticmethod
    async def _create_deleted_source_turns_table(connection) -> None:
        await connection.execute(
            text(
                "CREATE TABLE IF NOT EXISTS deleted_source_turns ("
                "source_id INTEGER PRIMARY KEY, "
                "deleted_at TEXT NOT NULL"
                ")"
            )
        )

    @staticmethod
    async def _create_layer_summaries_table(connection) -> None:
        await connection.execute(
            text(
                "CREATE TABLE IF NOT EXISTS layer_summaries ("
                "layer TEXT NOT NULL, "
                "subject_key TEXT NOT NULL, "
                "scope TEXT NOT NULL DEFAULT '', "
                "owner_id TEXT NOT NULL DEFAULT '', "
                "summary TEXT NOT NULL DEFAULT '', "
                "source_uris_json TEXT NOT NULL DEFAULT '[]', "
                "source_ids_json TEXT NOT NULL DEFAULT '[]', "
                "source_versions_json TEXT NOT NULL DEFAULT '[]', "
                "version INTEGER NOT NULL DEFAULT 1, "
                "updated_at TEXT NOT NULL DEFAULT '', "
                "expires_at TEXT NOT NULL DEFAULT '', "
                "status TEXT NOT NULL DEFAULT 'active', "
                "PRIMARY KEY (layer, subject_key)"
                ")"
            )
        )

    @staticmethod
    async def _validate_layer_summaries_schema(connection) -> None:
        table_info = await connection.execute(
            text("PRAGMA table_info(layer_summaries)")
        )
        rows = table_info.fetchall()
        columns = {str(row[1]) for row in rows}
        required = {
            "layer",
            "subject_key",
            "scope",
            "owner_id",
            "summary",
            "source_uris_json",
            "source_ids_json",
            "source_versions_json",
            "version",
            "updated_at",
            "expires_at",
            "status",
        }
        if required - columns:
            raise RuntimeError("Plugin database is missing layer_summaries columns")
        primary_keys = {str(row[1]) for row in rows if int(row[5] or 0) in (1, 2)}
        if primary_keys != {"layer", "subject_key"}:
            raise RuntimeError("Layer summary identity is not the primary key")

    @staticmethod
    async def _validate_source_memory_links_schema(connection) -> None:
        table_info = await connection.execute(
            text("PRAGMA table_info(source_memory_links)")
        )
        columns = {str(row[1]) for row in table_info.fetchall()}
        required = {
            "memory_uri",
            "source_id",
            "memory_version",
            "relation",
            "created_at",
        }
        if required - columns:
            raise RuntimeError("Plugin database is missing source_memory_links columns")
        await connection.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS "
                "idx_source_memory_links_unique "
                "ON source_memory_links "
                "(memory_uri, memory_version, source_id, relation)"
            )
        )

    @staticmethod
    async def _create_indexes(connection) -> None:
        await connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS "
                "idx_source_turns_umo_created_at "
                "ON source_turns (umo, created_at)"
            )
        )
        await connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS "
                "idx_source_turns_message_id "
                "ON source_turns (message_id)"
            )
        )
        duplicate_result = await connection.execute(
            text(
                "SELECT 1 FROM source_turns "
                "WHERE message_id <> '' "
                "GROUP BY platform_id, bot_id, message_id, umo, sender_id "
                "HAVING COUNT(*) > 1 LIMIT 1"
            )
        )
        if duplicate_result.scalar_one_or_none() is not None:
            return
        await connection.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS "
                "idx_source_turns_message_identity "
                "ON source_turns (platform_id, bot_id, message_id, umo, sender_id) "
                "WHERE message_id <> ''"
            )
        )
        await connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS idx_source_memory_links_memory "
                "ON source_memory_links (memory_uri, memory_version)"
            )
        )
        await connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS idx_source_memory_links_source "
                "ON source_memory_links (source_id)"
            )
        )
        await connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS idx_source_memory_links_memory "
                "ON source_memory_links (memory_uri, memory_version)"
            )
        )
        await connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS idx_source_memory_links_source "
                "ON source_memory_links (source_id)"
            )
        )
        await connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS idx_layer_summaries_expiry "
                "ON layer_summaries (expires_at)"
            )
        )
        await connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS idx_layer_summaries_status "
                "ON layer_summaries (layer, status)"
            )
        )


class LayerSummaryStore:
    """保存分层摘要及其来源快照。"""

    def __init__(self, store: PluginStore) -> None:
        self.store = store

    async def upsert(
        self,
        record: dict[str, Any] | None = None,
        *,
        layer: str | None = None,
        subject_key: str | None = None,
        scope: str | None = None,
        owner_id: str | None = None,
        summary: str | None = None,
        source_uris: Any = None,
        source_ids: Any = None,
        source_versions: Any = None,
        source_uris_json: Any = None,
        source_ids_json: Any = None,
        source_versions_json: Any = None,
        version: int | None = None,
        updated_at: str | None = None,
        expires_at: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        """按层和主体幂等写入摘要，返回数据库行。"""
        values = dict(record or {})
        for name, value in {
            "layer": layer,
            "subject_key": subject_key,
            "scope": scope,
            "owner_id": owner_id,
            "summary": summary,
            "source_uris": source_uris,
            "source_ids": source_ids,
            "source_versions": source_versions,
            "source_uris_json": source_uris_json,
            "source_ids_json": source_ids_json,
            "source_versions_json": source_versions_json,
            "version": version,
            "updated_at": updated_at,
            "expires_at": expires_at,
            "status": status,
        }.items():
            if value is not None:
                values[name] = value

        normalized_layer = _require_summary_text(values.get("layer"), "layer")
        normalized_subject = _require_summary_text(
            values.get("subject_key"), "subject_key"
        )
        normalized_version = values.get("version", 1)
        if (
            isinstance(normalized_version, bool)
            or not isinstance(normalized_version, int)
            or normalized_version < 1
        ):
            raise ValueError("version must be a positive integer")
        payload = {
            "layer": normalized_layer,
            "subject_key": normalized_subject,
            "scope": str(values.get("scope") or ""),
            "owner_id": str(values.get("owner_id") or ""),
            "summary": str(values.get("summary") or ""),
            "source_uris_json": _encode_summary_json(
                values.get("source_uris")
                if values.get("source_uris") is not None
                else values.get("source_uris_json", [])
            ),
            "source_ids_json": _encode_summary_json(
                values.get("source_ids")
                if values.get("source_ids") is not None
                else values.get("source_ids_json", [])
            ),
            "source_versions_json": _encode_summary_json(
                values.get("source_versions")
                if values.get("source_versions") is not None
                else values.get("source_versions_json", [])
            ),
            "version": normalized_version,
            "updated_at": str(
                values.get("updated_at") or datetime.now(timezone.utc).isoformat()
            ),
            "expires_at": str(values.get("expires_at") or ""),
            "status": str(values.get("status") or "active"),
        }
        async with self.store.write_lock:
            async with self.store.get_session() as session:
                async with session.begin():
                    await session.execute(
                        text(
                            "INSERT INTO layer_summaries ("
                            "layer, subject_key, scope, owner_id, summary, "
                            "source_uris_json, source_ids_json, source_versions_json, "
                            "version, updated_at, expires_at, status"
                            ") VALUES ("
                            ":layer, :subject_key, :scope, :owner_id, :summary, "
                            ":source_uris_json, :source_ids_json, :source_versions_json, "
                            ":version, :updated_at, :expires_at, :status"
                            ") ON CONFLICT(layer, subject_key) DO UPDATE SET "
                            "scope = excluded.scope, owner_id = excluded.owner_id, "
                            "summary = excluded.summary, "
                            "source_uris_json = excluded.source_uris_json, "
                            "source_ids_json = excluded.source_ids_json, "
                            "source_versions_json = excluded.source_versions_json, "
                            "version = excluded.version, updated_at = excluded.updated_at, "
                            "expires_at = excluded.expires_at, status = excluded.status"
                        ),
                        payload,
                    )
        return await self.get(normalized_layer, normalized_subject)  # type: ignore[return-value]

    async def get(self, layer: str, subject_key: str) -> dict[str, Any] | None:
        """读取一个层摘要。"""
        layer = _require_summary_text(layer, "layer")
        subject_key = _require_summary_text(subject_key, "subject_key")
        async with self.store.get_session() as session:
            row = await session.execute(
                text(
                    "SELECT layer, subject_key, scope, owner_id, summary, "
                    "source_uris_json, source_ids_json, source_versions_json, "
                    "version, updated_at, expires_at, status "
                    "FROM layer_summaries WHERE layer = :layer "
                    "AND subject_key = :subject_key"
                ),
                {"layer": layer, "subject_key": subject_key},
            )
            result = row.mappings().first()
            return dict(result) if result is not None else None

    async def list(
        self,
        layer: str | None = None,
        *,
        scope: str | None = None,
        owner_id: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        """按可选范围列出层摘要。"""
        conditions = ["1 = 1"]
        params: dict[str, Any] = {}
        for name, value in (
            ("layer", layer),
            ("scope", scope),
            ("owner_id", owner_id),
            ("status", status),
        ):
            if value is not None:
                conditions.append(f"{name} = :{name}")
                params[name] = _require_summary_text(value, name)
        async with self.store.get_session() as session:
            rows = await session.execute(
                text(
                    "SELECT layer, subject_key, scope, owner_id, summary, "
                    "source_uris_json, source_ids_json, source_versions_json, "
                    "version, updated_at, expires_at, status "
                    "FROM layer_summaries WHERE "
                    + " AND ".join(conditions)
                    + " ORDER BY layer, subject_key"
                ),
                params,
            )
            return [dict(row) for row in rows.mappings()]

    async def list_summaries(
        self,
        layer: str | None = None,
        *,
        scope: str | None = None,
        owner_id: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        """列出层摘要的显式别名。"""
        return await self.list(
            layer=layer,
            scope=scope,
            owner_id=owner_id,
            status=status,
        )

    async def delete(self, layer: str, subject_key: str) -> bool:
        """幂等删除一个层摘要。"""
        layer = _require_summary_text(layer, "layer")
        subject_key = _require_summary_text(subject_key, "subject_key")
        async with self.store.write_lock:
            async with self.store.get_session() as session:
                async with session.begin():
                    result = await session.execute(
                        text(
                            "DELETE FROM layer_summaries WHERE layer = :layer "
                            "AND subject_key = :subject_key"
                        ),
                        {"layer": layer, "subject_key": subject_key},
                    )
                    return bool(int(getattr(result, "rowcount", 0) or 0))

    async def clear_expired(self, now: str | None = None) -> int:
        """删除 expires_at 不晚于指定时间的摘要。"""
        now = now or datetime.now(timezone.utc).isoformat()
        async with self.store.write_lock:
            async with self.store.get_session() as session:
                async with session.begin():
                    result = await session.execute(
                        text(
                            "DELETE FROM layer_summaries WHERE expires_at != '' "
                            "AND expires_at <= :now"
                        ),
                        {"now": now},
                    )
                    return max(0, int(getattr(result, "rowcount", 0) or 0))


def _require_summary_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _encode_summary_json(value: Any) -> str:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("summary source JSON is invalid") from exc
    else:
        parsed = value
    return json.dumps(
        parsed if parsed is not None else [], ensure_ascii=False, separators=(",", ":")
    )


class SourceLinkStore:
    """保存记忆 URI 与原文行之间的版本化关系。"""

    def __init__(self, store: PluginStore) -> None:
        self.store = store

    async def link(
        self,
        memory_uri: str,
        source_id: int,
        memory_version: int = 1,
        relation: str = SOURCE_TURN_RELATION,
    ) -> bool:
        memory_uri = _require_link_text(memory_uri, "memory_uri")
        source_id = _require_positive_int(source_id, "source_id")
        memory_version = _require_positive_int(memory_version, "memory_version")
        relation = _require_link_text(relation, "relation")
        created_at = datetime.now(timezone.utc).isoformat()
        async with self.store.write_lock:
            async with self.store.get_session() as session:
                async with session.begin():
                    await session.execute(
                        text(
                            "INSERT OR IGNORE INTO source_memory_links "
                            "(memory_uri, source_id, memory_version, relation, created_at) "
                            "VALUES (:memory_uri, :source_id, :memory_version, "
                            ":relation, :created_at)"
                        ),
                        {
                            "memory_uri": memory_uri,
                            "source_id": source_id,
                            "memory_version": memory_version,
                            "relation": relation,
                            "created_at": created_at,
                        },
                    )
        return True

    async def list_sources(
        self,
        memory_uri: str,
        memory_version: int | None = None,
        relation: str | None = None,
    ) -> list[dict[str, Any]]:
        memory_uri = _require_link_text(memory_uri, "memory_uri")
        params: dict[str, Any] = {"memory_uri": memory_uri}
        where = ["memory_uri = :memory_uri"]
        if memory_version is not None:
            params["memory_version"] = _require_positive_int(
                memory_version, "memory_version"
            )
            where.append("memory_version = :memory_version")
        if relation is not None:
            params["relation"] = _require_link_text(relation, "relation")
            where.append("relation = :relation")
        async with self.store.write_lock:
            async with self.store.get_session() as session:
                rows = (
                    await session.execute(
                        text(
                            "SELECT memory_uri, source_id, memory_version, relation, "
                            "created_at FROM source_memory_links WHERE "
                            + " AND ".join(where)
                            + " ORDER BY memory_version, source_id, relation"
                        ),
                        params,
                    )
                ).mappings()
                return [dict(row) for row in rows]

    async def list_source_ids(
        self, memory_uri: str, memory_version: int | None = None
    ) -> list[int]:
        rows = await self.list_sources(memory_uri, memory_version=memory_version)
        return list(dict.fromkeys(int(row["source_id"]) for row in rows))

    async def copy_links(
        self,
        source_uri: str,
        target_uri: str,
        source_version: int | None = None,
        target_version: int | None = None,
        *,
        relation: str | None = None,
    ) -> int:
        source_uri = _require_link_text(source_uri, "source_uri")
        target_uri = _require_link_text(target_uri, "target_uri")
        if target_version is None:
            target_version = 1
        target_version = _require_positive_int(target_version, "target_version")
        params: dict[str, Any] = {"source_uri": source_uri}
        where = ["memory_uri = :source_uri"]
        if source_version is not None:
            params["source_version"] = _require_positive_int(
                source_version, "source_version"
            )
            where.append("memory_version = :source_version")
        if relation is not None:
            params["relation"] = _require_link_text(relation, "relation")
            where.append("relation = :relation")
        created_at = datetime.now(timezone.utc).isoformat()
        async with self.store.write_lock:
            async with self.store.get_session() as session:
                async with session.begin():
                    rows = (
                        await session.execute(
                            text(
                                "SELECT source_id, relation FROM source_memory_links "
                                "WHERE " + " AND ".join(where)
                            ),
                            params,
                        )
                    ).all()
                    if not rows:
                        return 0
                    await session.execute(
                        text(
                            "INSERT OR IGNORE INTO source_memory_links "
                            "(memory_uri, source_id, memory_version, relation, created_at) "
                            "VALUES (:target_uri, :source_id, :target_version, "
                            ":relation, :created_at)"
                        ),
                        [
                            {
                                "target_uri": target_uri,
                                "source_id": int(row.source_id),
                                "target_version": target_version,
                                "relation": str(row.relation),
                                "created_at": created_at,
                            }
                            for row in rows
                        ],
                    )
                    return len(rows)

    async def delete_links_by_source_ids(
        self, source_ids: list[int] | tuple[int, ...] | set[int]
    ) -> int:
        """按来源行 ID 删除全部版本和关系的来源链接。"""
        normalized = list(
            dict.fromkeys(
                _require_positive_int(source_id, "source_id")
                for source_id in source_ids
            )
        )
        if not normalized:
            return 0
        placeholders = ", ".join(f":source_{index}" for index in range(len(normalized)))
        async with self.store.write_lock:
            async with self.store.get_session() as session:
                async with session.begin():
                    result = await session.execute(
                        text(
                            "DELETE FROM source_memory_links WHERE source_id IN ("
                            + placeholders
                            + ")"
                        ),
                        {
                            f"source_{index}": source_id
                            for index, source_id in enumerate(normalized)
                        },
                    )
                    return max(0, int(getattr(result, "rowcount", 0) or 0))

    async def deleted_source_ids(
        self, source_ids: list[int] | tuple[int, ...] | set[int]
    ) -> set[int]:
        """返回已被不可恢复删除的来源行 ID。"""
        normalized = list(
            dict.fromkeys(
                _require_positive_int(source_id, "source_id")
                for source_id in source_ids
            )
        )
        if not normalized:
            return set()
        placeholders = ", ".join(f":source_{index}" for index in range(len(normalized)))
        async with self.store.get_session() as session:
            rows = await session.execute(
                text(
                    "SELECT source_id FROM deleted_source_turns WHERE source_id IN ("
                    + placeholders
                    + ")"
                ),
                {
                    f"source_{index}": source_id
                    for index, source_id in enumerate(normalized)
                },
            )
            return {int(row[0]) for row in rows}

    async def source_ids_exist(
        self, source_ids: list[int] | tuple[int, ...] | set[int]
    ) -> set[int]:
        """返回仍存在于原文归档表中的来源行 ID。"""
        normalized = list(
            dict.fromkeys(
                _require_positive_int(source_id, "source_id")
                for source_id in source_ids
            )
        )
        if not normalized:
            return set()
        placeholders = ", ".join(f":source_{index}" for index in range(len(normalized)))
        async with self.store.get_session() as session:
            rows = await session.execute(
                text("SELECT id FROM source_turns WHERE id IN (" + placeholders + ")"),
                {
                    f"source_{index}": source_id
                    for index, source_id in enumerate(normalized)
                },
            )
            return {int(row[0]) for row in rows}

    async def delete_links(
        self,
        memory_uri: str | list[str] | tuple[str, ...] | set[str],
        memory_version: int | None = None,
        relation: str | None = None,
    ) -> int:
        if isinstance(memory_uri, str):
            uris = [_require_link_text(memory_uri, "memory_uri")]
        else:
            uris = [_require_link_text(uri, "memory_uri") for uri in memory_uri]
        if not uris:
            return 0
        params: dict[str, Any] = {f"uri_{index}": uri for index, uri in enumerate(uris)}
        placeholders = ", ".join(f":uri_{index}" for index in range(len(uris)))
        where = [f"memory_uri IN ({placeholders})"]
        if memory_version is not None:
            params["memory_version"] = _require_positive_int(
                memory_version, "memory_version"
            )
            where.append("memory_version = :memory_version")
        if relation is not None:
            params["relation"] = _require_link_text(relation, "relation")
            where.append("relation = :relation")
        async with self.store.write_lock:
            async with self.store.get_session() as session:
                async with session.begin():
                    result = await session.execute(
                        text(
                            "DELETE FROM source_memory_links WHERE "
                            + " AND ".join(where)
                        ),
                        params,
                    )
                    return max(0, int(getattr(result, "rowcount", 0) or 0))


class MemorySourceStore(SourceLinkStore):
    """记忆侧使用的原文来源存储接口，保留 SourceLinkStore 的 API。"""


def _require_link_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _encode_state_node(value: Any) -> list[Any]:
    if value is None:
        return ["none", None]
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, int):
        return ["int", value]
    if isinstance(value, float):
        return ["float", value]
    if isinstance(value, str):
        return ["str", value]
    if isinstance(value, bytes):
        encoded = base64.b64encode(value).decode("ascii")
        return ["bytes", encoded]
    if isinstance(value, list):
        return ["list", [_encode_state_node(item) for item in value]]
    if isinstance(value, dict):
        return [
            "dict",
            [
                [_encode_state_node(key), _encode_state_node(item)]
                for key, item in value.items()
            ],
        ]
    raise TypeError(f"Unsupported plugin state value type: {type(value).__name__}")


def _decode_state_node(node: Any) -> Any:
    if not isinstance(node, list) or len(node) != 2 or not isinstance(node[0], str):
        raise ValueError("Invalid plugin state value marker")

    kind, payload = node
    if kind == "none":
        if payload is not None:
            raise ValueError("Invalid plugin state None marker")
        return None
    if kind == "bool":
        if not isinstance(payload, bool):
            raise ValueError("Invalid plugin state bool marker")
        return payload
    if kind == "int":
        if isinstance(payload, bool) or not isinstance(payload, int):
            raise ValueError("Invalid plugin state int marker")
        return payload
    if kind == "float":
        if isinstance(payload, bool) or not isinstance(payload, float):
            raise ValueError("Invalid plugin state float marker")
        return payload
    if kind == "str":
        if not isinstance(payload, str):
            raise ValueError("Invalid plugin state str marker")
        return payload
    if kind == "bytes":
        if not isinstance(payload, str):
            raise ValueError("Invalid plugin state bytes marker")
        try:
            return base64.b64decode(payload.encode("ascii"), validate=True)
        except (binascii.Error, UnicodeEncodeError) as exc:
            raise ValueError("Invalid plugin state bytes encoding") from exc
    if kind == "list":
        if not isinstance(payload, list):
            raise ValueError("Invalid plugin state list marker")
        return [_decode_state_node(item) for item in payload]
    if kind == "dict":
        if not isinstance(payload, list):
            raise ValueError("Invalid plugin state dict marker")
        result: dict[Any, Any] = {}
        for pair in payload:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("Invalid plugin state dict entry")
            key = _decode_state_node(pair[0])
            try:
                result[key] = _decode_state_node(pair[1])
            except TypeError as exc:
                raise ValueError("Invalid plugin state dict key") from exc
        return result
    raise ValueError(f"Unknown plugin state value marker: {kind}")


def _encode_state_value(value: Any) -> str:
    document = {
        _STATE_JSON_MARKER: _STATE_JSON_VERSION,
        "value": _encode_state_node(value),
    }
    return json.dumps(
        document, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"Unsupported JSON constant: {value}")


def _decode_state_value(value_json: str) -> Any:
    try:
        document = json.loads(value_json, parse_constant=_reject_json_constant)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid plugin state JSON") from exc
    if not isinstance(document, dict) or set(document) != {
        _STATE_JSON_MARKER,
        "value",
    }:
        raise ValueError("Invalid plugin state JSON envelope")
    if document[_STATE_JSON_MARKER] != _STATE_JSON_VERSION:
        raise ValueError("Unsupported plugin state JSON version")
    return _decode_state_node(document["value"])


class PluginStateStore:
    """把插件业务状态保存到 PluginStore 的 plugin_state 表。"""

    def __init__(self, store: PluginStore) -> None:
        self.store = store

    async def get(self, key: str, default: Any) -> Any:
        async with self.store.get_session() as session:
            row = await session.get(PluginState, key)
        if row is None:
            return default
        return _decode_state_value(row.value_json)

    async def put(self, key: str, value: Any) -> None:
        value_json = _encode_state_value(value)
        updated_at = datetime.now(timezone.utc).isoformat()
        async with self.store.write_lock:
            async with self.store.get_session() as session:
                async with session.begin():
                    row = await session.get(PluginState, key)
                    if row is None:
                        session.add(
                            PluginState(
                                key=key,
                                value_json=value_json,
                                updated_at=updated_at,
                            )
                        )
                    else:
                        row.value_json = value_json
                        row.updated_at = updated_at

    async def delete(self, key: str) -> None:
        async with self.store.write_lock:
            async with self.store.get_session() as session:
                async with session.begin():
                    row = await session.get(PluginState, key)
                    if row is not None:
                        await session.delete(row)
