from __future__ import annotations

import asyncio
import os
import sqlite3
from datetime import datetime, timezone
from stat import S_IMODE

import pytest
from astrbot.core.agent.message import Message
from astrbot.core.message.components import Image, Json, Plain, Poke
from astrbot_plugin_simple_long_memory.core.archive import (
    SOURCE_ID_EXTRA,
    MessageArchive,
)
from astrbot_plugin_simple_long_memory.core.storage import (
    CURRENT_SCHEMA_VERSION,
    PluginStore,
    SourceTurn,
)
from real_stack import real_message_event
from sqlalchemy import select, text


def _event(
    *,
    sender_id: str = "sender-1",
    sender_name: str = "显示名",
    message_id: str = "message-1",
    message_str: str = "可见文字",
    created_at: datetime = datetime(2026, 1, 2, tzinfo=timezone.utc),
    group_id: str = "",
):
    umo = (
        f"webchat:GroupMessage:{group_id or 'group-1'}"
        if group_id
        else "webchat:FriendMessage:sender-1"
    )
    event = real_message_event(
        umo=umo,
        sender_id=sender_id,
        sender_name=sender_name,
        message_str=message_str,
        group_id=group_id,
    )
    event.message_obj.message_id = message_id
    event.message_obj.message = [Plain(message_str)]
    event.created_at = created_at.timestamp()
    return event


async def _rows(store: PluginStore) -> list[SourceTurn]:
    async with store.get_session() as session:
        result = await session.execute(select(SourceTurn).order_by(SourceTurn.id))
        return list(result.scalars())


@pytest.mark.asyncio
async def test_store_migrates_legacy_schema_and_rejects_newer_schema(tmp_path):
    path = tmp_path / "nested" / "archive.db"
    path.parent.mkdir()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE source_turns ("
            "id INTEGER PRIMARY KEY, umo TEXT, assistant_text TEXT)"
        )
        connection.execute(
            "INSERT INTO source_turns (id, umo, assistant_text) VALUES (?, ?, ?)",
            (1, "legacy-umo", "旧回复"),
        )
        connection.execute(
            "INSERT INTO source_turns (id, umo, assistant_text) VALUES (?, ?, ?)",
            (2, "legacy-umo", "旧回复"),
        )

    store = PluginStore(path)
    await store.initialize()
    if os.name == "posix":
        assert S_IMODE(path.stat().st_mode) == 0o600
        assert S_IMODE(path.parent.stat().st_mode) == 0o700
    try:
        async with store.get_session() as session:
            version = await session.scalar(text("PRAGMA user_version"))
            columns = await session.execute(text("PRAGMA table_info(source_turns)"))
            column_names = {row[1] for row in columns}
            foreign_keys = await session.scalar(text("PRAGMA foreign_keys"))
            busy_timeout = await session.scalar(text("PRAGMA busy_timeout"))
            migrated = await session.get(SourceTurn, 1)
            assert migrated is not None
            assert migrated.status == "generated"
            assert migrated.created_at == ""
        assert version == CURRENT_SCHEMA_VERSION
        assert column_names >= {
            "umo",
            "platform_id",
            "sender_id",
            "group_id",
            "created_at",
        }
        assert foreign_keys == 1
        assert busy_timeout == 30_000
    finally:
        await store.close()

    newer_path = tmp_path / "newer.db"
    with sqlite3.connect(newer_path) as connection:
        connection.execute("PRAGMA user_version=999")
    with pytest.raises(RuntimeError):
        await PluginStore(newer_path).initialize()

    malformed_path = tmp_path / "malformed.db"
    with sqlite3.connect(malformed_path) as connection:
        connection.execute("CREATE TABLE source_turns (id INTEGER, umo TEXT)")
    with pytest.raises(RuntimeError, match="primary key"):
        await PluginStore(malformed_path).initialize()


@pytest.mark.asyncio
async def test_receive_extracts_visible_text_and_deduplicates_only_same_event(tmp_path):
    store = PluginStore(tmp_path / "archive.db")
    await store.initialize()
    try:
        archive = MessageArchive(store)
        event = _event(message_str="前文")
        event.message_obj.message = [
            Plain("前文"),
            Image.fromURL("https://secret.example/image.png"),
            Poke(),
            Json({"kind": "card"}),
            Plain("后文"),
        ]

        first_id = await archive.receive(event)
        second_id = await archive.receive(event)
        redelivery = _event(message_id="message-1")
        redelivery_id = await archive.receive(redelivery)
        other_event = _event(message_id="message-2")
        other_id = await archive.receive(other_event)
        no_id = _event(message_id="", message_str="无 ID")
        no_id_redelivery = _event(message_id="", message_str="无 ID")
        object.__setattr__(no_id.message_obj, "raw_message", {"event_id": "no-id-1"})
        object.__setattr__(
            no_id_redelivery.message_obj, "raw_message", {"event_id": "no-id-1"}
        )
        no_id_first = await archive.receive(no_id)
        no_id_second = await archive.receive(no_id_redelivery)

        assert first_id is not None
        assert second_id == first_id
        assert redelivery_id == first_id
        assert other_id is not None and other_id != first_id
        assert no_id_first is not None
        assert no_id_second == no_id_first
        rows = await _rows(store)
        assert len(rows) == 3
        assert rows[0].user_text == "前文 [图片] [消息段:poke] [消息段:json] 后文"
        assert "secret.example" not in rows[0].user_text
        assert rows[0].message_id == "message-1"
        assert rows[0].platform_id == "webchat"
        assert rows[0].sender_id == "sender-1"
        assert rows[0].sender_name == "显示名"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_concurrent_archives_share_unique_source_row(tmp_path):
    path = tmp_path / "concurrent.db"
    store_a = PluginStore(path)
    store_b = PluginStore(path)
    await store_a.initialize()
    await store_b.initialize()
    try:
        event_a = _event(message_id="concurrent-1")
        event_b = _event(message_id="concurrent-1")
        first_id, second_id = await asyncio.gather(
            MessageArchive(store_a).receive(event_a),
            MessageArchive(store_b).receive(event_b),
        )
        assert first_id is not None
        assert second_id == first_id
        assert len(await _rows(store_a)) == 1
    finally:
        await store_a.close()
        await store_b.close()


@pytest.mark.asyncio
async def test_receive_rejects_bot_echo(tmp_path):
    store = PluginStore(tmp_path / "archive.db")
    await store.initialize()
    try:
        archive = MessageArchive(store)
        event = _event(sender_id="bot")
        assert await archive.receive(event) is None
        assert await _rows(store) == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_receive_skips_no_save_tool_and_command_content(tmp_path):
    store = PluginStore(tmp_path / "archive.db")
    await store.initialize()
    try:
        archive = MessageArchive(store)
        hidden = Plain("不得保存")
        object.__setattr__(hidden, "_no_save", True)
        event = _event()
        event.message_obj.message = [
            Plain("保留"),
            hidden,
            Message(role="tool", content="工具结果"),
        ]
        row_id = await archive.receive(event)
        assert row_id is not None
        assert (await _rows(store))[0].user_text == "保留"

        normal_event = _event(message_id="normal-1")
        normal_event.is_at_or_wake_command = True
        assert await archive.receive(normal_event) is not None

        command_event = _event(message_id="command-1")
        command_event.set_extra("_consumed_wake_prefix", "/")
        assert await archive.receive(command_event) is None
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_bind_validates_identity_and_cid(tmp_path):
    store = PluginStore(tmp_path / "archive.db")
    await store.initialize()
    try:
        archive = MessageArchive(store)
        event = _event(group_id="group-9")
        row_id = await archive.receive(event)
        assert row_id is not None

        with pytest.raises(ValueError):
            await archive.bind(event, "")
        await archive.bind(event, "conversation-1")
        await archive.bind(event, "conversation-1")
        with pytest.raises(ValueError):
            await archive.bind(event, "conversation-2")

        conflicting_event = _event(sender_id="different-sender")
        conflicting_event.set_extra(SOURCE_ID_EXTRA, row_id)
        with pytest.raises(ValueError):
            await archive.bind(conflicting_event, "conversation-3")

        row = (await _rows(store))[0]
        assert row.umo == event.unified_msg_origin
        assert row.group_id == "group-9"
        assert row.conversation_id == "conversation-1"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_finish_preserves_terminal_status_and_does_not_fake_sent(tmp_path):
    store = PluginStore(tmp_path / "archive.db")
    await store.initialize()
    try:
        archive = MessageArchive(store)
        cancelled_event = _event(message_id="cancelled-1")
        await archive.receive(cancelled_event)
        await archive.finish(cancelled_event, "generated", "中间文本")
        await archive.finish(cancelled_event, "cancelled", "未发送的回复")
        await archive.finish(cancelled_event, "sent", "不应覆盖")
        cancelled = (await _rows(store))[0]
        assert cancelled.status == "cancelled"
        assert cancelled.assistant_text == ""

        sent_event = _event(message_id="sent-1")
        await archive.receive(sent_event)
        await archive.finish(sent_event, "sent", "实际发送")
        await archive.finish(sent_event, "error", "错误正文")
        sent = (await _rows(store))[1]
        assert sent.status == "sent"

        max_steps_event = _event(message_id="max-steps-1")
        await archive.receive(max_steps_event)
        await archive.finish(max_steps_event, "generated", "中间回复")
        await archive.finish(max_steps_event, "max_steps", "步数耗尽")
        await archive.finish(max_steps_event, "sent", "步数耗尽后发送")
        max_steps = (await _rows(store))[2]
        assert max_steps.status == "sent"
        assert max_steps.assistant_text == "步数耗尽后发送"

        with pytest.raises(ValueError):
            await archive.finish(sent_event, "unknown", "不应写入")
        sent = (await _rows(store))[1]
        assert sent.assistant_text == "实际发送"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_purge_before_removes_old_rows_and_reopens_database(tmp_path):
    path = tmp_path / "archive.db"
    store = PluginStore(path)
    await store.initialize()
    try:
        archive = MessageArchive(store)
        old_event = _event(
            message_id="old", created_at=datetime(2025, 1, 1, tzinfo=timezone.utc)
        )
        new_event = _event(
            message_id="new", created_at=datetime(2026, 1, 1, tzinfo=timezone.utc)
        )
        await archive.receive(old_event)
        await archive.receive(new_event)
        unknown_id = await archive.receive(_event(message_id="unknown"))
        assert unknown_id is not None
        async with store.get_session() as session:
            async with session.begin():
                unknown = await session.get(SourceTurn, unknown_id)
                assert unknown is not None
                unknown.created_at = ""
        assert (
            await archive.purge_before(datetime(2025, 12, 1, tzinfo=timezone.utc)) == 1
        )
    finally:
        await store.close()

    reopened = PluginStore(path)
    await reopened.initialize()
    try:
        rows = await _rows(reopened)
        assert [row.message_id for row in rows] == ["new", "unknown"]
    finally:
        await reopened.close()
