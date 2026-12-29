"""嵌套插件配置与平面键视图的真实 AstrBotConfig 回归测试。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from astrbot.core.config.astrbot_config import AstrBotConfig
from astrbot_plugin_simple_long_memory.core.config import build_flat_config_view
from real_stack import plugin_main

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((PROJECT_ROOT / "_conf_schema.json").read_text(encoding="utf-8"))

NESTED_CONFIG = {
    "kb_name": ["memory-kb"],
    "auto_memorize": False,
    "recall": {"use_reranker": False},
    "extraction": {"extraction_interval": 30},
    "maintenance": {
        "enabled": True,
        "window": "03:00-07:00",
        "max_llm_calls": 30,
    },
}


def _write_config(directory: str | Path, payload: dict) -> Path:
    path = Path(directory) / "plugin_config.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_flat_view_ignores_legacy_keys():
    flat = build_flat_config_view(
        {
            "recall": {"links": {"linked_memories_max": 0}},
            "maintenance": {"organizer": {"organizer_enabled": False}},
            "maintenance_enabled": True,
        }
    )
    assert flat == {"linked_memories_max": 0, "maintenance_organizer_enabled": False}


def test_organizer_merge_batch_key_drives_sampling():
    # merge 采样读独立的 organizer_merge_batch_size，巡检批量不受影响
    from astrbot_plugin_simple_long_memory.maintenance.agents.organizer import (
        OrganizerAgent,
    )

    def memories(count):
        return [
            {
                "uri": f"facts://m{i}",
                "vector": [1.0, 0.0],
                "metadata": {"memory_scope": "group"},
            }
            for i in range(count)
        ]

    organizer = OrganizerAgent(
        context=None,
        memory_mgr=None,
        llm=None,
        config={"maintenance_organizer_merge_batch_size": 2},
    )
    sampled = asyncio.run(organizer._screen_merge_candidates(memories(5)))
    # 采样 2 条后只剩 1 个同作用域候选对
    assert len(sampled) == 1

    organizer = OrganizerAgent(context=None, memory_mgr=None, llm=None, config={})
    sampled = asyncio.run(organizer._screen_merge_candidates(memories(5)))
    # 缺省 200 不采样：5 条全保留，候选对 C(5,2)=10
    assert len(sampled) == 10


def test_plugin_init_builds_flat_view_from_nested_config(tmp_path):
    path = _write_config(tmp_path, NESTED_CONFIG)
    cfg = AstrBotConfig(config_path=str(path), schema=SCHEMA)
    plugin = plugin_main.MemoryPlugin(None, cfg)
    flat = plugin._flat_config
    assert plugin._config_store is cfg
    assert flat.get("kb_name") == ["memory-kb"]
    assert flat.get("maintenance_enabled") is True
    assert flat.get("maintenance_window") == "03:00-07:00"
    assert flat.get("maintenance_max_llm_calls") == 30
    assert "maintenance" not in flat


def test_config_and_flat_view_are_one_mutable_source(tmp_path):
    path = _write_config(tmp_path, NESTED_CONFIG)
    cfg = AstrBotConfig(config_path=str(path), schema=SCHEMA)
    plugin = plugin_main.MemoryPlugin(None, cfg)
    # self.config 与 _flat_config 是同一对象，不存在会漂移的双源
    assert plugin._flat_config is plugin.config
    # 修改 self.config 后别名同步，MemoryManager 等消费者看到同一来源
    plugin.config["maintenance_enabled"] = False
    plugin.config["maintenance_window"] = "05:00-06:00"
    assert not plugin._flat_config.get("maintenance_enabled")
    assert plugin._flat_config.get("maintenance_window") == "05:00-06:00"
