"""记住上游拒绝的存量记忆和候选对，仅保存无正文指纹。"""

from __future__ import annotations

import hashlib
import json
from typing import Any

REFUSALS_KEY = "maintenance_refused_candidates"


class RefusedCandidates:
    def __init__(self, kv_get: Any = None, kv_put: Any = None) -> None:
        self._get = kv_get
        self._put = kv_put
        self._keys: set[str] = set()
        self._loaded = False

    async def load(self) -> None:
        if not self._loaded and self._get:
            keys = await self._get(REFUSALS_KEY, [])
            if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
                raise ValueError("invalid refusal fingerprints")
            self._keys.update(keys)
        self._loaded = True

    @staticmethod
    def signature(*memories: dict[str, Any]) -> str:
        values = sorted((m["uri"], m["content"]) for m in memories)
        payload = json.dumps(values, ensure_ascii=False).encode()
        return hashlib.sha256(payload).hexdigest()

    def contains(self, *memories: dict[str, Any]) -> bool:
        return bool(self._keys) and self.signature(*memories) in self._keys

    async def remember(self, signatures: list[str]) -> None:
        self._keys.update(signatures)
        if self._put:
            await self._put(REFUSALS_KEY, sorted(self._keys))
