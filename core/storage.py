from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Final

from sqlalchemy import Integer, Text, event, text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

CURRENT_SCHEMA_VERSION: Final = 1
SCHEMA_VERSION: Final = CURRENT_SCHEMA_VERSION
SQLITE_BUSY_TIMEOUT_MS: Final = 30_000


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
                cursor.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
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
        await self._validate_current_schema(connection)
        await self._create_indexes(connection)

    @staticmethod
    def _validate_primary_key(rows) -> None:
        primary_key_columns = [str(row[1]) for row in rows if int(row[5] or 0) > 0]
        if primary_key_columns != ["id"]:
            raise RuntimeError(
                "Plugin database source_turns.id must be the primary key"
            )

    async def _validate_current_schema(self, connection) -> None:
        table_info = await connection.execute(text("PRAGMA table_info(source_turns)"))
        rows = list(table_info.fetchall())
        columns = {str(row[1]) for row in rows}
        required = {"id", *_REQUIRED_COLUMNS}
        missing = required - columns
        if missing:
            raise RuntimeError("Plugin database schema is missing required columns")
        self._validate_primary_key(rows)
        await self._create_indexes(connection)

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
                "HAVING COUNT(*) > 1 "
                "UNION ALL "
                "SELECT 1 FROM source_turns "
                "WHERE message_id = '' "
                "GROUP BY platform_id, bot_id, umo, sender_id, created_at, user_text "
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
                "CREATE UNIQUE INDEX IF NOT EXISTS "
                "idx_source_turns_without_message_id "
                "ON source_turns (platform_id, bot_id, umo, sender_id, created_at, user_text) "
                "WHERE message_id = ''"
            )
        )
