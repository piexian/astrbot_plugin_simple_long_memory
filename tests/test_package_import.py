"""生产加载边界：仓库根不在 sys.path 时插件必须仍能作为包导入。

AstrBot 把插件当 `data.plugins.<目录名>` 导入，只有父目录在 sys.path 上；
测试里仓库根也进了 sys.path，绝对导入的兜底分支会掩盖包内相对导入的错误，
因此这里用独立解释器复现真实加载条件。
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "astrbot_plugin_simple_long_memory"


class PackageImportBoundaryTests(unittest.TestCase):
    def test_imports_as_package_without_project_root_on_path(self):
        with tempfile.TemporaryDirectory() as workdir:
            package_link = Path(workdir) / PACKAGE_NAME
            package_link.symlink_to(PROJECT_ROOT, target_is_directory=True)
            script = (
                "import sys\n"
                "from pathlib import Path\n"
                f"project_root = {str(PROJECT_ROOT)!r}\n"
                f"workdir = {workdir!r}\n"
                "sys.path = [workdir, *[\n"
                "    item for item in sys.path\n"
                "    if item not in ('', project_root, workdir)\n"
                "]]\n"
                "assert project_root not in sys.path\n"
                f"import {PACKAGE_NAME}.main as plugin_main\n"
                "assert Path(plugin_main.__file__).resolve().parent == Path(project_root)\n"
                "print(plugin_main.MemoryPlugin.__name__)\n"
            )
            result = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=180,
                cwd=workdir,
            )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        self.assertIn("MemoryPlugin", result.stdout)

    def test_entry_registers_memory_handlers(self):
        import yaml
        from astrbot.core.provider.register import llm_tools
        from astrbot.core.star.filter.button_action import ButtonActionFilter
        from astrbot.core.star.filter.command import CommandFilter
        from astrbot.core.star.filter.command_group import CommandGroupFilter
        from astrbot.core.star.filter.ui_action import UIActionFilter
        from astrbot.core.star.star_handler import star_handlers_registry
        from real_stack import MemoryPlugin

        self.assertEqual(list(PROJECT_ROOT.glob("*.py")), [PROJECT_ROOT / "main.py"])
        module = MemoryPlugin.__module__
        handlers = star_handlers_registry.get_handlers_by_module_name(module)
        filters = [item for h in handlers for item in h.event_filters]
        views = yaml.safe_load((PROJECT_ROOT / "metadata.yaml").read_text("utf-8"))[
            "views"
        ]
        commands = "list search show add edit restore deprecate stats test run forget clear rebuild review"
        buttons = "list_page toggle_deprecated confirm cancel review_approve review_reject review_detail review_next"
        tools = "contacts recall store update forget admin_query admin_mutate admin_ops"
        self.assertCountEqual(
            [f.group_name for f in filters if isinstance(f, CommandGroupFilter)],
            ["memory"],
        )
        self.assertCountEqual(
            [f.command_name for f in filters if isinstance(f, CommandFilter)],
            commands.split(),
        )
        self.assertCountEqual(
            [f.action_id for f in filters if isinstance(f, UIActionFilter)],
            {action for view in views for action in view["actions"]},
        )
        self.assertCountEqual(
            [f.action_id for f in filters if isinstance(f, ButtonActionFilter)],
            [f"simple_long_memory:{name}" for name in buttons.split()],
        )
        self.assertCountEqual(
            [
                t.name
                for t in llm_tools.func_list
                if getattr(t.handler, "__module__", None) == module
            ],
            [f"memory_{name}" for name in tools.split()],
        )
