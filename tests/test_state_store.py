from __future__ import annotations

import json
import sqlite3
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from astrbot.api.star import Star
from astrbot_plugin_simple_long_memory import main as plugin_main
from astrbot_plugin_simple_long_memory.core.storage import (
    CURRENT_SCHEMA_VERSION,
    LayerSummaryStore,
    PluginState,
    PluginStateStore,
    PluginStore,
    SourceLinkStore,
    SourceTurn,
)
from astrbot_plugin_simple_long_memory.main import MemoryPlugin
from real_stack import RealStackTestCase
from sqlalchemy import text


@pytest.mark.asyncio
async def test_schema_v2_migrates_to_v5_without_losing_source_turns(tmp_path):
    path = tmp_path / "memory.db"
    store = PluginStore(path)
    await store.initialize()
    try:
        async with store.get_session() as session:
            async with session.begin():
                row = SourceTurn(
                    umo="webchat:FriendMessage:user-1",
                    bot_id="bot-1",
                    platform_id="webchat",
                    sender_id="user-1",
                    sender_name="用户",
                    message_id="message-1",
                    user_text="原文",
                    created_at="2026-01-01T00:00:00+00:00",
                )
                session.add(row)
                await session.flush()
                source_id = row.id
    finally:
        await store.close()

    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE plugin_state")
        connection.execute("DROP TABLE source_memory_links")
        connection.execute("PRAGMA user_version=2")

    reopened = PluginStore(path)
    await reopened.initialize()
    try:
        async with reopened.get_session() as session:
            version = await session.scalar(text("PRAGMA user_version"))
            source = await session.get(SourceTurn, source_id)
            state_columns = await session.execute(
                text("PRAGMA table_info(plugin_state)")
            )
        assert version == CURRENT_SCHEMA_VERSION == 5
        assert source is not None
        assert source.id == source_id
        assert source.user_text == "原文"
        assert {row[1] for row in state_columns} == {
            "key",
            "value_json",
            "updated_at",
        }
    finally:
        await reopened.close()


@pytest.mark.asyncio
async def test_schema_v4_migrates_to_v5_and_layer_summary_store_is_idempotent(tmp_path):
    path = tmp_path / "memory.db"
    store = PluginStore(path)
    await store.initialize()
    await store.close()
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE layer_summaries")
        connection.execute("PRAGMA user_version=4")

    reopened = PluginStore(path)
    await reopened.initialize()
    try:
        async with reopened.get_session() as session:
            version = await session.scalar(text("PRAGMA user_version"))
            columns = await session.execute(text("PRAGMA table_info(layer_summaries)"))
        assert version == CURRENT_SCHEMA_VERSION == 5
        assert {row[1] for row in columns} == {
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

        summaries = LayerSummaryStore(reopened)
        payload = {
            "layer": "l2_scene",
            "subject_key": "qq:private:u1:c1",
            "scope": "conversation",
            "owner_id": "qq:private:u1",
            "summary": "第一次摘要",
            "source_uris": ["facts://memory-1"],
            "source_ids": [11, 12],
            "source_versions": [1],
            "version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "expires_at": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
            "status": "active",
        }
        first = await summaries.upsert(payload)
        second = await summaries.upsert({**payload, "summary": "第二次摘要"})
        assert first["version"] == second["version"] == 1
        assert second["summary"] == "第二次摘要"
        assert json.loads(second["source_ids_json"]) == [11, 12]
        assert len(await summaries.list(layer="l2_scene")) == 1
        assert await summaries.get("l2_scene", "missing") is None

        expired = {
            **payload,
            "subject_key": "qq:private:u1:c2",
            "expires_at": "2000-01-01T00:00:00+00:00",
        }
        await summaries.upsert(expired)
        assert await summaries.clear_expired("2026-01-01T00:00:00+00:00") == 1
        assert await summaries.delete("l2_scene", "qq:private:u1:c1") is True
        assert await summaries.delete("l2_scene", "qq:private:u1:c1") is False
    finally:
        await reopened.close()


@pytest.mark.asyncio
async def test_source_link_store_is_idempotent_and_copies_versions(tmp_path):
    store = PluginStore(tmp_path / "memory.db")
    await store.initialize()
    try:
        links = SourceLinkStore(store)
        assert await links.link("facts://memory", 11, 1) is True
        assert await links.link("facts://memory", 11, 1) is True
        assert await links.link("facts://memory", 12, 2, "update") is True

        assert [
            (row["source_id"], row["memory_version"], row["relation"])
            for row in await links.list_sources("facts://memory")
        ] == [(11, 1, "source_turn"), (12, 2, "update")]

        await links.copy_links("facts://memory", "facts://merged", target_version=1)
        copied = await links.list_sources("facts://merged")
        assert {(row["source_id"], row["relation"]) for row in copied} == {
            (11, "source_turn"),
            (12, "update"),
        }
        assert await links.delete_links("facts://merged") == 2
        assert await links.list_sources("facts://merged") == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_state_store_round_trips_supported_values_and_reports_bad_data(tmp_path):
    path = tmp_path / "memory.db"
    store = PluginStore(path)
    await store.initialize()
    state = PluginStateStore(store)
    try:
        values = {
            "int": 7,
            "float": 1.25,
            "str": "文本",
            "bytes": b"\x00\xff",
            "bool": True,
            "dict": {"nested": [False, None, "值".encode()]},
            "list": [1, "two", 3.0],
            "none": None,
        }
        for key, value in values.items():
            await state.put(key, value)
        for key, value in values.items():
            assert await state.get(key, "default") == value
        assert await state.get("missing", 42) == 42

        await state.delete("str")
        assert await state.get("str", "deleted") == "deleted"

        async with store.get_session() as session:
            async with session.begin():
                row = await session.get(PluginState, "bytes")
                assert row is not None
                row.value_json = "not-json"
        with pytest.raises(ValueError, match="Invalid plugin state"):
            await state.get("bytes", None)
        with pytest.raises(TypeError, match="Unsupported plugin state value type"):
            await state.put("unsupported", object())
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_state_store_reopens_with_persisted_value_and_rejects_newer_schema(
    tmp_path,
):
    path = tmp_path / "memory.db"
    store = PluginStore(path)
    await store.initialize()
    await PluginStateStore(store).put("after_restart", {"ok": True})
    await store.close()

    reopened = PluginStore(path)
    await reopened.initialize()
    try:
        assert await PluginStateStore(reopened).get("after_restart", None) == {
            "ok": True
        }
    finally:
        await reopened.close()

    newer_path = tmp_path / "newer.db"
    with sqlite3.connect(newer_path) as connection:
        connection.execute(f"PRAGMA user_version={CURRENT_SCHEMA_VERSION + 1}")
    with pytest.raises(
        RuntimeError, match="Unsupported plugin database schema version"
    ):
        await PluginStore(newer_path).initialize()


class PluginStateMigrationTests(RealStackTestCase):
    async def test_migrates_once_keeps_state_writes_out_of_legacy_kv_and_reopens(self):
        await self.start_stack(with_decision=False)
        data_dir = tempfile.TemporaryDirectory()
        self.addCleanup(data_dir.cleanup)
        data_patch = patch.object(
            plugin_main.StarTools,
            "get_data_dir",
            return_value=Path(data_dir.name),
        )
        data_patch.start()
        self.addCleanup(data_patch.stop)

        plugin_id = f"test/{uuid.uuid4().hex}"
        plugin = MemoryPlugin(self.context, dict(self.config))
        plugin.plugin_id = plugin_id
        await Star.put_kv_data(plugin, "rebuild_status", "legacy")
        await plugin.initialize()
        self.addAsyncCleanup(plugin.terminate)

        assert await plugin.get_kv_data("rebuild_status", None) == "legacy"
        await plugin.put_kv_data("rebuild_status", "self-owned")
        await Star.put_kv_data(plugin, "rebuild_status", "legacy-updated")
        assert (
            await Star.get_kv_data(plugin, "rebuild_status", None) == "legacy-updated"
        )

        store = plugin._archive_store
        assert store is not None
        async with store.get_session() as session:
            marker = await session.get(
                PluginState, plugin_main.PLUGIN_STATE_MIGRATION_MARKER
            )
        assert marker is not None

        await plugin.terminate()
        restarted = MemoryPlugin(self.context, dict(self.config))
        restarted.plugin_id = plugin_id
        await restarted.initialize()
        self.addAsyncCleanup(restarted.terminate)

        assert await restarted.get_kv_data("rebuild_status", None) == "self-owned"
        assert (
            await Star.get_kv_data(restarted, "rebuild_status", None)
            == "legacy-updated"
        )
