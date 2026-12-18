"""嵌套插件配置与平面键视图的真实 AstrBotConfig 回归测试。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import tempfile
import unittest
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


def _write_config(directory: str, payload: dict) -> Path:
    path = Path(directory) / "plugin_config.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RealConfigFlatViewTests(unittest.TestCase):
    """用真实 AstrBotConfig + 插件 schema 验证嵌套配置与平面视图。"""

    def test_flat_view_ignores_legacy_keys(self):
        flat = build_flat_config_view(
            {
                "recall": {"links": {"linked_memories_max": 0}},
                "maintenance": {"organizer": {"organizer_enabled": False}},
                "maintenance_enabled": True,
            }
        )
        self.assertEqual(
            flat,
            {"linked_memories_max": 0, "maintenance_organizer_enabled": False},
        )

    def test_steady_state_reload_does_not_rewrite_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write_config(directory, NESTED_CONFIG)
            AstrBotConfig(config_path=str(path), schema=SCHEMA)

            digest = _file_digest(path)
            for _ in range(2):
                AstrBotConfig(config_path=str(path), schema=SCHEMA)
                self.assertEqual(_file_digest(path), digest)

    def test_fresh_install_defaults_reach_flat_view(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write_config(directory, {"kb_name": []})
            cfg = AstrBotConfig(config_path=str(path), schema=SCHEMA)
            maintenance = cfg["maintenance"]
            self.assertFalse(maintenance["enabled"])
            self.assertEqual(maintenance["llm_timeout"], 120)
            organizer = maintenance["organizer"]
            self.assertEqual(organizer["organizer_model_id"], "")
            self.assertEqual(organizer["organizer_batch_size"], 30)
            self.assertEqual(organizer["organizer_merge_batch_size"], 200)
            analyst = maintenance["analyst"]
            self.assertEqual(analyst["analyst_max_merges"], 5)
            self.assertEqual(analyst["analyst_batch_size"], 200)
            reviewer = maintenance["reviewer"]
            self.assertEqual(reviewer["reviewer_prompt_extra"], "")
            self.assertEqual(reviewer["verification_max_per_cycle"], 2)
            self.assertEqual(reviewer["verification_confidence_threshold"], 0.6)

            flat = build_flat_config_view(cfg)
            self.assertEqual(flat["maintenance_llm_timeout"], 120)
            self.assertEqual(flat["maintenance_verification_max_per_cycle"], 2)
            self.assertEqual(flat["maintenance_verification_confidence_threshold"], 0.6)
            self.assertEqual(flat["maintenance_analyst_max_merges"], 5)
            self.assertEqual(flat["maintenance_organizer_model_id"], "")

    def test_organizer_merge_batch_key_drives_sampling(self):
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
        self.assertEqual(len(sampled), 1)

        organizer = OrganizerAgent(context=None, memory_mgr=None, llm=None, config={})
        sampled = asyncio.run(organizer._screen_merge_candidates(memories(5)))
        # 缺省 200 不采样：5 条全保留，候选对 C(5,2)=10
        self.assertEqual(len(sampled), 10)


class PluginInitConfigTests(unittest.TestCase):
    """真实 AstrBotConfig 直接进入插件构造函数的生产配置路径。"""

    def test_plugin_init_builds_flat_view_from_nested_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write_config(directory, NESTED_CONFIG)
            cfg = AstrBotConfig(config_path=str(path), schema=SCHEMA)
            plugin = plugin_main.MemoryPlugin(None, cfg)
            flat = plugin._flat_config
            self.assertIs(plugin._config_store, cfg)
            self.assertEqual(flat.get("kb_name"), ["memory-kb"])
            self.assertIs(flat.get("maintenance_enabled"), True)
            self.assertEqual(flat.get("maintenance_window"), "03:00-07:00")
            self.assertEqual(flat.get("maintenance_max_llm_calls"), 30)
            self.assertNotIn("maintenance", flat)

    def test_config_and_flat_view_are_one_mutable_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write_config(directory, NESTED_CONFIG)
            cfg = AstrBotConfig(config_path=str(path), schema=SCHEMA)
            plugin = plugin_main.MemoryPlugin(None, cfg)
            # self.config 与 _flat_config 是同一对象，不存在会漂移的双源
            self.assertIs(plugin._flat_config, plugin.config)
            # 修改 self.config 后别名同步，MemoryManager 等消费者看到同一来源
            plugin.config["maintenance_enabled"] = False
            plugin.config["maintenance_window"] = "05:00-06:00"
            self.assertFalse(plugin._flat_config.get("maintenance_enabled"))
            self.assertEqual(
                plugin._flat_config.get("maintenance_window"), "05:00-06:00"
            )


if __name__ == "__main__":
    unittest.main()
