import pytest
from astrbot_plugin_simple_long_memory.core.protocol import (
    format_memory_for_injection,
    format_memory_for_user,
)


def _memory(index: int) -> dict:
    return {
        "text": f"memory: 记忆 {index}",
        "metadata": {
            "uri": f"facts://memory-{index}",
            "created_at": "2026-07-10T00:00:00+00:00",
        },
    }


@pytest.mark.parametrize(
    ("page", "total", "message"), [(1, 0, "暂无记忆"), (3, 20, "当前分页不存在")]
)
def test_empty_page_message(page, total, message):
    assert format_memory_for_user([], page=page, total=total) == message


def test_user_formatting_pagination_boundaries():
    last_page = format_memory_for_user(
        [_memory(index) for index in range(11, 21)], page=2, total=20
    )
    assert "查看下一页" not in last_page

    first_page = format_memory_for_user(
        [_memory(index) for index in range(1, 11)], page=1, total=20, all_mode=True
    )
    assert "提示: /memory list --all 2 查看下一页" in first_page


def test_injection_uses_configured_timezone_and_update_state():
    result = format_memory_for_injection(
        [
            {
                "text": "memory: 用户喜欢茶",
                "metadata": {
                    "domain": "preferences",
                    "memory_scope": "personal",
                    "owner_user_id": "telegram_alice",
                    "owner_user_ids": ["telegram_alice", "telegram_bob"],
                    "visibility": "group",
                    "_is_linked": True,
                    "_linked_relation_types": ["related"],
                    "created_at": "2026-08-18T16:30:00+00:00",
                    "updated_at": "2026-08-18T17:00:00+00:00",
                    "updated_by": "organizer",
                    "version": 2,
                },
            }
        ],
        timezone_name="Asia/Shanghai",
        viewer_user_id="telegram_alice",
    )

    assert "owner: current user; associated users: telegram_bob" in result
    assert "created: 2026-08-19 00:30 Asia/Shanghai" in result
    assert "updated: 2026-08-19 01:00 Asia/Shanghai by organizer" in result
    assert "relation: related" in result


def test_injection_marks_curated_merge():
    result = format_memory_for_injection(
        [
            {
                "text": "memory: 合并后的事实",
                "metadata": {
                    "domain": "facts",
                    "memory_scope": "global",
                    "merged_from": ["facts://a", "facts://b"],
                    "curated_at": "2026-08-18T16:30:00+00:00",
                    "created_at": "2026-08-18T16:30:00+00:00",
                },
            }
        ],
        timezone_name="Asia/Shanghai",
    )

    assert "curated: merged 2 records on 2026-08-19 00:30 Asia/Shanghai" in result
