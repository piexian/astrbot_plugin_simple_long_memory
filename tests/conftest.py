"""Pytest 环境引导：始终将 AstrBot 数据目录隔离到临时目录并设置搜索路径。"""

from __future__ import annotations

import atexit
import importlib.machinery
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

_tmp_astrbot_root = tempfile.mkdtemp(prefix="astrbot-test-")
os.environ["ASTRBOT_ROOT"] = _tmp_astrbot_root
atexit.register(shutil.rmtree, _tmp_astrbot_root, True)

_PACKAGE_NAME = "astrbot_plugin_simple_long_memory"
_TESTS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _TESTS_DIR.parent


def _bind_plugin_package(project_root: Path) -> None:
    """将固定插件包名绑定到当前 worktree。"""
    project_path = str(project_root)
    existing = sys.modules.get(_PACKAGE_NAME)
    if existing is not None and list(getattr(existing, "__path__", ())) == [
        project_path
    ]:
        return

    for module_name in tuple(sys.modules):
        if module_name == _PACKAGE_NAME or module_name.startswith(f"{_PACKAGE_NAME}."):
            del sys.modules[module_name]

    spec = importlib.machinery.ModuleSpec(
        _PACKAGE_NAME,
        loader=None,
        is_package=True,
    )
    spec.submodule_search_locations = [project_path]
    sys.modules[_PACKAGE_NAME] = importlib.util.module_from_spec(spec)


_bind_plugin_package(_PROJECT_ROOT)
_tests_path = str(_TESTS_DIR)
if _tests_path not in sys.path:
    sys.path.insert(0, _tests_path)


@pytest.fixture(autouse=True)
def _isolate_kb_storage(monkeypatch):
    """每个用例独立知识库目录，同用例内 restart 复用，结束后自动还原。"""
    from astrbot.core.knowledge_base import kb_mgr

    kb_root = tempfile.mkdtemp(dir=_tmp_astrbot_root, prefix="kb-")
    monkeypatch.setattr(kb_mgr, "DB_PATH", Path(kb_root) / "kb.db")
    monkeypatch.setattr(kb_mgr, "FILES_PATH", kb_root)
