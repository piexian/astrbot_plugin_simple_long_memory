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
PACKAGE_NAME = PROJECT_ROOT.name


class PackageImportBoundaryTests(unittest.TestCase):
    def test_imports_as_package_without_project_root_on_path(self):
        script = (
            "import sys\n"
            f"project_root = {str(PROJECT_ROOT)!r}\n"
            f"sys.path.insert(0, {str(PROJECT_ROOT.parent)!r})\n"
            "sys.path = [item for item in sys.path if item not in ('', project_root)]\n"
            f"assert project_root not in sys.path\n"
            f"import {PACKAGE_NAME}.main as plugin_main\n"
            "print(plugin_main.MemoryPlugin.__name__)\n"
        )
        with tempfile.TemporaryDirectory() as workdir:
            result = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=180,
                cwd=workdir,
            )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        self.assertIn("MemoryPlugin", result.stdout)


if __name__ == "__main__":
    unittest.main()
