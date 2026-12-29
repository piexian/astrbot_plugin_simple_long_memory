"""后台整理调度与 FAISS 向量读取回归测试。"""

from datetime import datetime

import faiss
import numpy as np
import pytest
from astrbot_plugin_simple_long_memory.core.manager import MemoryManager
from astrbot_plugin_simple_long_memory.maintenance.scheduler import (
    MaintenanceScheduler,
    _is_in_maintenance_window,
    _next_run,
    _parse_maintenance_window,
)
from real_stack import EMBED_DIM, RealStackTestCase, make_memory_meta


@pytest.mark.parametrize("second", [0, 1])
def test_cron_at_or_after_boundary_advances_to_next_day(second):
    base = datetime.fromisoformat(f"2026-08-19T03:00:{second:02d}+08:00")
    next_run = _next_run("0 3 * * *", after=base, tz_str="Asia/Shanghai")

    assert next_run > base
    assert next_run.isoformat() == "2026-08-20T03:00:00+08:00"


def test_parse_maintenance_window():
    assert _parse_maintenance_window("02:00-06:00") == (120, 360)
    assert _parse_maintenance_window("03:00") == (180, 180)


@pytest.mark.parametrize(
    ("clock", "window", "inside"),
    [
        ("03:00", "02:00-06:00", True),
        ("07:00", "02:00-06:00", False),
        ("00:30", "23:00-02:00", True),
    ],
)
def test_regular_and_overnight_maintenance_windows(clock, window, inside):
    now = datetime.fromisoformat(f"2026-08-19T{clock}:00+08:00")
    assert _is_in_maintenance_window(now, window) is inside


@pytest.fixture
def id_map():
    index = faiss.IndexIDMap(faiss.IndexFlatL2(3))
    index.add_with_ids(
        np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        np.asarray([101, 303], dtype=np.int64),
    )
    return index, MemoryManager._prepare_faiss_index(index)


def test_id_map_resolves_external_document_id_to_internal_position(id_map):
    index, prepared = id_map
    vector, status, detail = MemoryManager._reconstruct_faiss_vector(
        index, 303, prepared
    )

    assert status == "ok", detail
    assert vector == [4.0, 5.0, 6.0]


def test_missing_id_is_reported_without_silent_failure(id_map):
    index, prepared = id_map
    vector, status, detail = MemoryManager._reconstruct_faiss_vector(
        index, 999, prepared
    )

    assert vector is None
    assert status == "id_not_found"
    assert "999" in detail


class ActiveMemoryVectorLoadTests(RealStackTestCase):
    async def test_active_memory_fetch_loads_id_map_vectors_and_counts_missing(self):
        await self.start_stack(with_decision=False)
        await self.mgr.vec_db.insert(
            "with vector",
            make_memory_meta("facts://with-vector"),
            "doc-with-vector",
        )
        # 只写 SQLite 文档不写 FAISS 向量，模拟索引与文档不同步
        await self.mgr.vec_db.document_storage.insert_document(
            "doc-without-vector",
            "without vector",
            make_memory_meta("facts://without-vector"),
        )

        memories = await self.mgr.get_all_active_memories(limit=10)
        vectors = {memory["uri"]: memory["vector"] for memory in memories}
        self.assertEqual(
            set(vectors), {"facts://with-vector", "facts://without-vector"}
        )
        self.assertEqual(len(vectors["facts://with-vector"]), EMBED_DIM)
        self.assertIsNone(vectors["facts://without-vector"])

        stats = self.mgr.last_active_memory_stats
        self.assertEqual(stats["vectors_loaded"], 1)
        self.assertEqual(stats["vectors_missing"], 1)
        self.assertEqual(stats["missing_by_reason"], {"id_not_found": 1})


class SchedulerStartTests(RealStackTestCase):
    async def test_invalid_purge_cron_warns_and_keeps_maintenance_cycle(self):
        await self.start_stack(with_decision=False)
        scheduler = MaintenanceScheduler(
            context=self.context,
            memory_mgr=self.mgr,
            config={"maintenance_enabled": True, "auto_purge_cron": "invalid-cron"},
        )
        self.addAsyncCleanup(scheduler.stop)
        with self.assertLogs("astrbot", "INFO") as captured:
            await scheduler.start()
        self.assertEqual(len(scheduler._loop_tasks), 1)
        self.assertEqual(
            (
                [r.levelname for r in captured.records],
                "memory_purge" in captured.output[0],
                "整理周期已启动" in captured.output[1],
            ),
            (["WARNING", "INFO"], True, True),
        )
