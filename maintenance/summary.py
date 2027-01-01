"""按来源会话生成并保存 L2 场景摘要。"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, cast

from astrbot.api import logger

from ..core.protocol import MemoryScope, UMOInfo
from ..core.storage import LayerSummaryStore
from .llm import MaintenanceLLM

L2_SCENE_LAYER = "l2_scene"
L3_PERSONA_LAYER = "l3_persona"
SUMMARY_OUTPUT_MAX_CHARS = 1000
_DOCUMENT_PAGE_SIZE = 100

_SUMMARY_SYSTEM_PROMPT = (
    "你是长期记忆库的场景摘要员。根据同一 UMO 和 conversation_id 的有效 L1 记忆，"
    "生成一个简洁、事实性、可供后续显式注入的场景摘要。只输出 JSON，格式必须是 "
    '{"summary":"..."}。不要输出 JSON 之外的文字，不要添加没有来源支持的内容。'
)

_PERSONA_SYSTEM_PROMPT = (
    "你是长期记忆库的个人画像整理员。根据同一 owner_user_id 的有效个人 L1 记忆，"
    "生成一个简洁、事实性、可供后续显式注入的个人画像摘要。只输出 JSON，格式必须是 "
    '{"summary":"..."}。不要输出 JSON 之外的文字，不要添加没有来源支持的内容。'
)


@dataclass
class _SummaryItem:
    uri: str
    version: int
    content: str
    source_ids: list[int] = field(default_factory=list)


@dataclass
class _SummaryGroup:
    umo: str
    conversation_id: str
    items: list[_SummaryItem] = field(default_factory=list)

    @property
    def subject_key(self) -> str:
        return f"{self.umo}:{self.conversation_id}"


class SummaryGenerator:
    """读取有效 L1 记忆，按来源会话生成 L2 场景摘要。"""

    _SOURCE_READ_LABEL = "L2 场景摘要"
    _REQUIRE_ALL_SOURCES = False

    def __init__(
        self,
        memory_mgr: Any,
        llm: MaintenanceLLM,
        config: dict[str, Any],
        summary_store: LayerSummaryStore,
    ) -> None:
        self._memory_mgr = memory_mgr
        self._llm = llm
        self._config = config
        self._summary_store = summary_store
        self._source_ids_cache: dict[tuple[str, int], list[int] | None] = {}
        self._source_store = getattr(memory_mgr, "_source_store", None)

    async def generate(self, *, dry_run: bool = False) -> dict[str, Any]:
        """生成所有有效来源会话摘要，dry_run 时不修改摘要表。"""
        result: dict[str, Any] = {
            "layer": L2_SCENE_LAYER,
            "dry_run": dry_run,
            "groups": 0,
            "generated": 0,
            "updated": 0,
            "failed": 0,
            "skipped_budget": 0,
            "deleted": 0,
            "expired": 0,
            "source_read_failed": False,
        }
        self._source_read_failed = False
        if not bool(self._config.get("maintenance_summaries_enabled", False)):
            result["enabled"] = False
            return result
        result["enabled"] = True

        if not dry_run:
            result["expired"] = await self._summary_store.clear_expired()
        groups = await self._load_groups()
        result["groups"] = len(groups)
        result["source_read_failed"] = self._source_read_failed

        existing = await self._summary_store.list(layer=L2_SCENE_LAYER)
        if not dry_run and not self._source_read_failed:
            valid_subjects = set(groups)
            for row in existing:
                if row["subject_key"] not in valid_subjects:
                    if await self._summary_store.delete(
                        str(row["layer"]), str(row["subject_key"])
                    ):
                        result["deleted"] += 1

        max_items = self._positive_config("maintenance_summary_max_items", 20)
        max_chars = self._positive_config("maintenance_summary_max_chars", 6000)
        for subject_key in sorted(groups):
            group = groups[subject_key]
            items = group.items[:max_items]
            prompt = self._build_prompt(items, max_chars)
            if not prompt:
                result["failed"] += 1
                continue
            if self._llm.remaining_calls <= 0:
                result["skipped_budget"] += 1
                continue
            try:
                response = await self._llm.chat_json(
                    _SUMMARY_SYSTEM_PROMPT,
                    prompt,
                    model_id=str(self._config.get("maintenance_model_id") or ""),
                )
            except Exception as exc:
                result["failed"] += 1
                logger.warning(
                    "[简单长期记忆] L2 场景摘要生成失败: error_type=%s",
                    type(exc).__name__,
                )
                continue
            summary = self._normalize_summary(response)
            if not summary:
                result["failed"] += 1
                continue

            old = await self._summary_store.get(L2_SCENE_LAYER, subject_key)
            old_version = self._stored_version(old)
            expires_at = (
                datetime.now(timezone.utc)
                + timedelta(
                    days=self._positive_config("maintenance_summary_retention_days", 30)
                )
            ).isoformat()
            payload = {
                "layer": L2_SCENE_LAYER,
                "subject_key": subject_key,
                "scope": MemoryScope.CONVERSATION,
                "owner_id": group.umo,
                "summary": summary,
                "source_uris": [item.uri for item in items],
                "source_ids": list(
                    dict.fromkeys(
                        source_id for item in items for source_id in item.source_ids
                    )
                ),
                "source_versions": [item.version for item in items],
                "version": old_version + 1,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "expires_at": expires_at,
                "status": "active",
            }
            if not dry_run:
                await self._summary_store.upsert(payload)
            result["generated"] += 1
            if old is not None:
                result["updated"] += 1

        return result

    async def run(self, *, dry_run: bool = False) -> dict[str, Any]:
        """兼容维护阶段调用方的别名。"""
        return await self.generate(dry_run=dry_run)

    async def _load_groups(self) -> dict[str, _SummaryGroup]:
        groups: dict[str, _SummaryGroup] = {}
        offset = 0
        while True:
            docs = await self._memory_mgr.vec_db.document_storage.get_documents(
                metadata_filters={"is_memory_record": True, "deprecated": False},
                offset=offset,
                limit=_DOCUMENT_PAGE_SIZE,
            )
            if not docs:
                break
            for doc in docs:
                item = await self._to_item(doc)
                if item is None:
                    continue
                raw_meta = doc.get("metadata", {})
                metadata = self._parse_metadata(raw_meta)
                umo = str(metadata.get("umo") or "").strip()
                conversation_id = str(
                    metadata.get("source_conversation_id") or ""
                ).strip()
                group = groups.setdefault(
                    f"{umo}:{conversation_id}",
                    _SummaryGroup(umo=umo, conversation_id=conversation_id),
                )
                group.items.append(item)
            if len(docs) < _DOCUMENT_PAGE_SIZE:
                break
            offset += len(docs)
        for group in groups.values():
            group.items.sort(key=lambda item: (item.uri, item.version))
        return groups

    async def _to_item(self, doc: dict[str, Any]) -> _SummaryItem | None:
        metadata = self._parse_metadata(doc.get("metadata", {}))
        umo = str(metadata.get("umo") or "").strip()
        conversation_id = str(metadata.get("source_conversation_id") or "").strip()
        if not umo or not UMOInfo.parse(umo).is_valid or not conversation_id:
            return None
        uri = str(metadata.get("uri") or "").strip()
        if not uri:
            return None
        try:
            version = int(metadata.get("version", 1))
        except (TypeError, ValueError):
            return None
        if version < 1:
            return None
        content = str(
            metadata.get("memory_content")
            or doc.get("text")
            or doc.get("content")
            or ""
        ).strip()
        if not content:
            return None
        source_ids = await self._source_ids(uri, version)
        if source_ids is None:
            return None
        return _SummaryItem(
            uri=uri,
            version=version,
            content=content,
            source_ids=source_ids,
        )

    async def _source_ids(self, uri: str, version: int) -> list[int] | None:
        """读取仍然有效的 source_memory_links；来源存储缺失时保留空列表兼容旧库。"""
        if self._source_store is None:
            return []
        list_sources = getattr(self._source_store, "list_sources", None)
        if not callable(list_sources):
            return []
        list_sources = cast(
            Callable[..., Awaitable[list[dict[str, Any]]]], list_sources
        )
        key = (uri, version)
        if key in self._source_ids_cache:
            return self._source_ids_cache[key]
        try:
            rows = await list_sources(uri, memory_version=version)
            ids = list(
                dict.fromkeys(
                    int(row["source_id"])
                    for row in rows
                    if isinstance(row, dict)
                    and isinstance(row.get("source_id"), int)
                    and not isinstance(row.get("source_id"), bool)
                    and int(row["source_id"]) > 0
                )
            )
            if not ids:
                self._source_ids_cache[key] = None
                return None
            source_ids_exist = getattr(self._source_store, "source_ids_exist", None)
            if callable(source_ids_exist):
                source_ids_exist = cast(
                    Callable[..., Awaitable[set[int]]], source_ids_exist
                )
                existing = await source_ids_exist(ids)
                if self._REQUIRE_ALL_SOURCES and len(existing) != len(ids):
                    result = None
                else:
                    ids = [source_id for source_id in ids if source_id in existing]
                    result = ids or None
            else:
                result = ids
        except Exception as exc:
            self._source_read_failed = True
            logger.warning(
                "[简单长期记忆] %s 来源读取失败: error_type=%s",
                self._SOURCE_READ_LABEL,
                type(exc).__name__,
            )
            result = None
        self._source_ids_cache[key] = result
        return result

    @staticmethod
    def _parse_metadata(raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except (TypeError, ValueError):
                return {}
            return parsed if isinstance(parsed, dict) else {}
        return {}

    @staticmethod
    def _normalize_summary(response: Any) -> str:
        if not isinstance(response, dict):
            return ""
        summary = response.get("summary")
        if not isinstance(summary, str):
            return ""
        return summary.strip()[:SUMMARY_OUTPUT_MAX_CHARS]

    @staticmethod
    def _stored_version(row: dict[str, Any] | None) -> int:
        if not row:
            return 0
        try:
            version = int(row.get("version", 0))
        except (TypeError, ValueError):
            return 0
        return max(0, version)

    def _positive_config(self, name: str, default: int) -> int:
        try:
            value = int(self._config.get(name, default))
        except (TypeError, ValueError):
            value = default
        return max(1, value)

    @staticmethod
    def _build_prompt(items: list[_SummaryItem], max_chars: int) -> str:
        lines: list[str] = []
        used = 0
        for item in items:
            prefix = f"[uri={item.uri}, version={item.version}] "
            remaining = max_chars - used
            if remaining <= 0:
                break
            line = (prefix + item.content)[:remaining]
            lines.append(line)
            used += len(line) + (1 if lines else 0)
        return "\n".join(lines)[:max_chars]


@dataclass
class _PersonaSummaryGroup:
    owner_user_id: str
    items: list[_SummaryItem] = field(default_factory=list)


class PersonaSummaryGenerator(SummaryGenerator):
    """读取有效个人 L1 记忆，按 owner_user_id 生成 L3 个人画像。"""

    _SOURCE_READ_LABEL = "L3 个人画像"
    _REQUIRE_ALL_SOURCES = True

    async def generate(self, *, dry_run: bool = False) -> dict[str, Any]:
        """生成所有有效个人画像，dry_run 时不修改摘要表。"""
        result: dict[str, Any] = {
            "layer": L3_PERSONA_LAYER,
            "dry_run": dry_run,
            "owners": 0,
            "generated": 0,
            "updated": 0,
            "failed": 0,
            "skipped_budget": 0,
            "deleted": 0,
            "source_read_failed": False,
        }
        self._source_read_failed = False
        self._invalid_source_owners: set[str] = set()
        if not bool(self._config.get("maintenance_persona_summaries_enabled", False)):
            result["enabled"] = False
            return result
        result["enabled"] = True

        groups = await self._load_persona_groups()
        result["owners"] = len(groups)
        result["source_read_failed"] = self._source_read_failed

        existing = await self._summary_store.list(layer=L3_PERSONA_LAYER)
        if not dry_run and not self._source_read_failed:
            valid_owners = set(groups)
            for row in existing:
                owner_id = str(row["subject_key"])
                if (
                    owner_id not in valid_owners
                    or owner_id in self._invalid_source_owners
                ) and await self._summary_store.delete(str(row["layer"]), owner_id):
                    result["deleted"] += 1

        max_items = self._positive_config("maintenance_persona_summary_max_items", 20)
        max_chars = self._positive_config("maintenance_persona_summary_max_chars", 6000)
        for owner_id in sorted(groups):
            if owner_id in self._invalid_source_owners:
                continue
            items = groups[owner_id].items[:max_items]
            prompt = self._build_prompt(items, max_chars)
            if not prompt:
                result["failed"] += 1
                continue
            if self._llm.remaining_calls <= 0:
                result["skipped_budget"] += 1
                continue
            try:
                response = await self._llm.chat_json(
                    _PERSONA_SYSTEM_PROMPT,
                    prompt,
                    model_id=str(self._config.get("maintenance_model_id") or ""),
                )
            except Exception as exc:
                result["failed"] += 1
                logger.warning(
                    "[简单长期记忆] L3 个人画像生成失败: error_type=%s",
                    type(exc).__name__,
                )
                continue
            summary = self._normalize_summary(response)
            if not summary:
                result["failed"] += 1
                continue

            old = await self._summary_store.get(L3_PERSONA_LAYER, owner_id)
            old_version = self._stored_version(old)
            payload = {
                "layer": L3_PERSONA_LAYER,
                "subject_key": owner_id,
                "scope": MemoryScope.PERSONAL,
                "owner_id": owner_id,
                "summary": summary,
                "source_uris": [item.uri for item in items],
                "source_ids": list(
                    dict.fromkeys(
                        source_id for item in items for source_id in item.source_ids
                    )
                ),
                "source_versions": [item.version for item in items],
                "version": old_version + 1,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "expires_at": "",
                "status": "active",
            }
            if not dry_run:
                await self._summary_store.upsert(payload)
            result["generated"] += 1
            if old is not None:
                result["updated"] += 1

        return result

    async def _load_persona_groups(self) -> dict[str, _PersonaSummaryGroup]:
        groups: dict[str, _PersonaSummaryGroup] = {}
        offset = 0
        while True:
            docs = await self._memory_mgr.vec_db.document_storage.get_documents(
                metadata_filters={
                    "is_memory_record": True,
                    "deprecated": False,
                    "memory_scope": MemoryScope.PERSONAL,
                },
                offset=offset,
                limit=_DOCUMENT_PAGE_SIZE,
            )
            if not docs:
                break
            for doc in docs:
                metadata = self._parse_metadata(doc.get("metadata", {}))
                if (
                    metadata.get("is_memory_record") is not True
                    or bool(metadata.get("deprecated", False))
                    or metadata.get("memory_scope") != MemoryScope.PERSONAL
                ):
                    continue
                owner_id = str(metadata.get("owner_user_id") or "").strip()
                if not owner_id:
                    continue
                item = await self._to_persona_item(doc)
                if item is None:
                    self._invalid_source_owners.add(owner_id)
                    continue
                group = groups.setdefault(
                    owner_id, _PersonaSummaryGroup(owner_user_id=owner_id)
                )
                group.items.append(item)
            if len(docs) < _DOCUMENT_PAGE_SIZE:
                break
            offset += len(docs)
        for group in groups.values():
            group.items.sort(key=lambda item: (item.uri, item.version))
        return groups

    async def _to_persona_item(self, doc: dict[str, Any]) -> _SummaryItem | None:
        metadata = self._parse_metadata(doc.get("metadata", {}))
        uri = str(metadata.get("uri") or "").strip()
        if not uri:
            return None
        try:
            version = int(metadata.get("version", 1))
        except (TypeError, ValueError):
            return None
        if version < 1:
            return None
        content = str(
            metadata.get("memory_content")
            or doc.get("text")
            or doc.get("content")
            or ""
        ).strip()
        if not content:
            return None
        source_ids = await self._source_ids(uri, version)
        if source_ids is None:
            return None
        return _SummaryItem(
            uri=uri,
            version=version,
            content=content,
            source_ids=source_ids,
        )
