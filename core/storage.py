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

from sqlalchemy import Integer, Text, event, text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

CURRENT_SCHEMA_VERSION: Final = 2
SCHEMA_VERSION: Final = CURRENT_SCHEMA_VERSION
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


class PluginState(Base):
    __tablename__ = "plugin_state"

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    value_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(Text, nullable=False)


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
        else:
            await self._validate_current_schema(connection)
        await connection.execute(text("PRAGMA user_version=1"))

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
        await self._validate_current_schema(connection)

    async def _migrate_from_version_one(self, connection) -> None:
        await self._validate_source_schema(connection)
        await self._create_plugin_state_table(connection)
        await self._validate_current_schema(connection)

    @staticmethod
    def _validate_primary_key(rows) -> None:
        primary_key_columns = [str(row[1]) for row in rows if int(row[5] or 0) > 0]
        if primary_key_columns != ["id"]:
            raise RuntimeError(
                "Plugin database source_turns.id must be the primary key"
            )
    async def _validate_current_schema(self, connection) -> None:
        await self._validate_source_schema(connection)
        await self._validate_plugin_state_schema(connection)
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
        self._validate_primary_key(rows)
            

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

