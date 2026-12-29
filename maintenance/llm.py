"""后台整理唯一 LLM 入口。

所有后台整理 Agent 只能经由本模块调用模型，不直接访问 provider。
硬约束（对齐 Memento LLMClient）：
  - 仅后台整理模块可调用
  - 候选对先经向量预筛，再交 LLM 裁决
  - pair-hash 磁盘缓存，同对同模型在缓存有效期内不重判
  - 三态裁决：link / merge / none / None（不可用/解析失败保持现状）
"""

from __future__ import annotations

import asyncio
import hashlib
import heapq
import json
import os
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from astrbot.api import logger

from .decision_provider import (
    DecisionProviderConfigError,
    UpstreamRefused,
    ask_decision,
    is_upstream_refusal,
)


@dataclass
class LLMVerdict:
    """LLM 对一对候选的裁决。

    verdict:
      "link"  —— 两条记忆语义相关，应建边
      "merge" —— 两条记忆几乎同一件事，应融合（fused_text 给出合成文本）
      "none"  —— 不相关或重复度不够，什么都不做
      None    —— LLM 不可用 / 解析失败 / 超时（调用方保守地不做改动）
    """

    verdict: str | None
    reason: str = ""
    weight: float = 0.0  # link 时建议的边权
    fused_text: str = ""  # merge 时合成的文本


class MaintenanceLLM:
    """后台整理专用 LLM 客户端，带磁盘缓存和调用统计。"""

    def __init__(
        self,
        context: Any,
        cache_dir: str | os.PathLike | None = None,
        cache_enabled: bool = True,
        default_model_id: str = "",
        max_calls_per_cycle: int = 50,
        llm_timeout: int = 120,
    ) -> None:
        self._context = context
        self._default_model_id = default_model_id
        self._max_calls_per_cycle = max_calls_per_cycle
        self._llm_timeout = llm_timeout
        self._cache_enabled = cache_enabled
        self._calls = 0
        self._cache_hits = 0
        self._errors = 0

        # 缓存目录：默认用 AstrBot 数据目录
        if cache_dir is None:
            try:
                from astrbot.api.util import get_astrbot_data_path

                cache_dir = (
                    Path(get_astrbot_data_path())
                    / "plugin_data"
                    / "simple_long_memory"
                    / "llm_cache"
                )
            except Exception:
                cache_dir = Path("data") / "llm_cache"
        self._cache_dir = Path(cache_dir)

    @property
    def available(self) -> bool:
        """LLM 是否可用（有 context 即可，具体模型调用时确定）。"""
        return self._context is not None

    @property
    def calls(self) -> int:
        return self._calls

    @property
    def cache_hits(self) -> int:
        return self._cache_hits

    @property
    def errors(self) -> int:
        return self._errors

    def record_invalid_output(self) -> None:
        """每个未满足输出契约的模型响应计一次错误。"""
        self._errors += 1

    @property
    def remaining_calls(self) -> int:
        return max(0, self._max_calls_per_cycle - self._calls)

    @contextmanager
    def call_ceiling(self, ceiling: int) -> Iterator[None]:
        """阶段内所有模型入口共用较小的调用上限，退出后恢复周期上限。"""
        previous = self._max_calls_per_cycle
        self._max_calls_per_cycle = min(previous, max(0, ceiling))
        try:
            yield
        finally:
            self._max_calls_per_cycle = previous

    def reset_cycle_stats(self) -> None:
        """每个整理周期开始时重置统计。"""
        self._calls = 0
        self._cache_hits = 0
        self._errors = 0

    def reserve_calls(self, count: int) -> bool:
        """为外部 Agent 回合（tool_loop_agent）预留预算额度。

        保守按 max_steps+1 预留：额度不足返回 False（不启动核验），
        成功即扣减剩余额度，外部模型调用因此不会绕过周期总上限。
        """
        count = int(count)
        if count <= 0 or self._calls + count > self._max_calls_per_cycle:
            return False
        self._calls += count
        return True

    # ─── 缓存 ───────────────────────────────────────────────

    def _cache_key(self, text_a: str, text_b: str, task: str, model_id: str) -> str:
        """规范化对称文本对 + 模型 + 任务 → sha256。"""
        a = re.sub(r"\s+", " ", text_a).strip().lower()
        b = re.sub(r"\s+", " ", text_b).strip().lower()
        if a > b:
            a, b = b, a
        payload = {"model": model_id, "task": task, "a": a, "b": b}
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def op_review_cache_key(self, op: dict[str, Any], model_id: str) -> str:
        """单条操作审核的缓存 key（规范化操作 JSON + 模型）。"""
        raw = json.dumps(
            {"model": model_id, "task": "review_op", "op": op},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self._cache_dir / f"{key}.json"

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        if not self._cache_enabled:
            return None
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            path.unlink(missing_ok=True)
            return None

    def _cache_put(self, key: str, data: dict[str, Any]) -> None:
        if not self._cache_enabled:
            return
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._cache_path(key).write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as e:
            logger.debug("[简单长期记忆] LLM 缓存写入失败: %s", type(e).__name__)

    def prune_cache(self, max_age_days: int = 30, max_files: int = 5000) -> int:
        """按修改时间删除过期和超量的缓存文件，返回删除数。"""
        cutoff = time.time() - max_age_days * 86400
        kept: list[tuple[float, str]] = []
        removed = 0
        try:
            with os.scandir(self._cache_dir) as entries:
                for entry in entries:
                    if not entry.name.endswith(".json"):
                        continue
                    try:
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        mtime = entry.stat(follow_symlinks=False).st_mtime
                        path = entry.path
                        if mtime >= cutoff:
                            # 小顶堆只保留最新的 max_files 条，避免一次载入整个目录。
                            heapq.heappush(kept, (mtime, path))
                            if len(kept) <= max_files:
                                continue
                            _, path = heapq.heappop(kept)
                        os.unlink(path)
                        removed += 1
                    except OSError as exc:
                        logger.debug(
                            "[简单长期记忆] LLM 缓存文件清理失败: %s",
                            type(exc).__name__,
                        )
        except FileNotFoundError:
            return removed
        except OSError as exc:
            logger.debug("[简单长期记忆] LLM 缓存目录扫描失败: %s", type(exc).__name__)
        return removed

    # ─── JSON 解析 ──────────────────────────────────────────

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any] | None:
        """从 LLM 输出提取 JSON。"""
        candidate = raw.strip()
        # 尝试提取 ```json ... ``` 块
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL)
        if m:
            candidate = m.group(1)
        else:
            # 尝试提取第一个 { 到最后一个 }
            start = candidate.find("{")
            end = candidate.rfind("}")
            if 0 <= start < end:
                candidate = candidate[start : end + 1]
        try:
            return json.loads(candidate)
        except Exception:
            return None

    @staticmethod
    def _extract_provider_id(provider: Any) -> str:
        """从 Provider 实例提取 provider ID，兼容公开 meta() 与配置字典。"""
        if provider is None:
            return ""
        meta_fn = getattr(provider, "meta", None)
        if callable(meta_fn):
            try:
                meta = meta_fn()
                provider_id = getattr(meta, "id", "")
                if isinstance(provider_id, str) and provider_id:
                    return provider_id
            except Exception:
                pass
        provider_config = getattr(provider, "provider_config", None)
        if isinstance(provider_config, dict):
            provider_id = provider_config.get("id", "")
            if isinstance(provider_id, str) and provider_id:
                return provider_id
        for attr in ("provider_id", "id"):
            value = getattr(provider, attr, "")
            if isinstance(value, str) and value:
                return value
        return ""

    def _resolve_default_provider(self) -> str:
        """回退到 AstrBot 全局默认 provider（maintenance_model_id 留空时）。"""
        provider_manager = getattr(self._context, "provider_manager", None)
        inst_map = getattr(provider_manager, "inst_map", None)
        known_ids = inst_map if isinstance(inst_map, dict) and inst_map else None

        def _usable(candidate: Any) -> str:
            if not isinstance(candidate, str) or not candidate:
                return ""
            if known_ids is not None and candidate not in known_ids:
                return ""
            return candidate

        # 优先读取实时配置，避免控制台热切换默认模型后仍命中启动时缓存的旧模型 ID
        try:
            get_config = getattr(self._context, "get_config", None)
            config = (
                get_config()
                if callable(get_config)
                else getattr(self._context, "astrbot_config", None)
            )
            if isinstance(config, dict):
                agent = config.get("agent")
                if isinstance(agent, dict) and agent.get("runtime") in (
                    None,
                    "",
                    "astrbot",
                ):
                    agent_cfg = agent.get("config")
                    model_cfg = (
                        agent_cfg.get("model") if isinstance(agent_cfg, dict) else None
                    )
                    default_id = _usable(
                        model_cfg.get("provider_id", "")
                        if isinstance(model_cfg, dict)
                        else ""
                    )
                    if default_id:
                        return default_id
        except Exception:
            pass

        try:
            default_id = _usable(
                getattr(provider_manager, "default_chat_provider_id", "")
            )
            if default_id:
                return default_id
        except Exception:
            pass

        # 回退到当前默认实例或第一个可用 chat provider
        try:
            curr_id = self._extract_provider_id(
                getattr(provider_manager, "curr_provider_inst", None)
            )
            if curr_id:
                return curr_id
        except Exception:
            pass

        try:
            insts = getattr(provider_manager, "provider_insts", None)
            if not insts:
                get_all = getattr(self._context, "get_all_providers", None)
                insts = get_all() if callable(get_all) else None
            if isinstance(insts, (list, tuple)) and insts:
                return self._extract_provider_id(insts[0])
        except Exception:
            pass
        return ""

    def _resolve_model_id(self, model_id: str = "") -> str:
        """解析实际使用的 provider ID（缓存 key 和 LLM 调用共用）。"""
        resolved = model_id or self._default_model_id
        if not resolved:
            resolved = self._resolve_default_provider()
        return resolved

    # ─── 核心调用 ───────────────────────────────────────────
    async def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
        model_id: str = "",
        *,
        raise_on_refusal: bool = False,
    ) -> str | None:
        """调用 LLM，返回原始文本。失败返回 None。"""
        if self._calls >= self._max_calls_per_cycle:
            logger.warning(
                f"[简单长期记忆] 本周期 LLM 调用已达上限 {self._max_calls_per_cycle}，跳过"
            )
            return None
        provider_id = self._resolve_model_id(model_id)
        if not provider_id:
            self._errors += 1
            logger.debug(
                "[简单长期记忆] 未配置整理模型且无可用默认 provider，跳过 LLM 调用"
            )
            return None

        # 在调用前计数，确保失败也计入限额
        self._calls += 1
        logger.debug(
            "[简单长期记忆] LLM 调用开始: call=%s/%s, system_chars=%s, prompt_chars=%s",
            self._calls,
            self._max_calls_per_cycle,
            len(system_prompt),
            len(user_prompt),
        )
        try:
            timeout = self._llm_timeout
            response = await asyncio.wait_for(
                self._context.llm_generate(
                    chat_provider_id=provider_id,
                    prompt=f"{system_prompt}\n\n{user_prompt}",
                    request_max_retries=1,
                ),
                timeout=timeout,
            )
            return getattr(response, "completion_text", "") or ""
        except TimeoutError:
            self._errors += 1
            logger.warning("[简单长期记忆] LLM 调用超时")
            return None
        except Exception as e:
            self._errors += 1
            if raise_on_refusal and is_upstream_refusal(e):
                raise UpstreamRefused from None
            logger.warning("[简单长期记忆] LLM 调用失败: %s", type(e).__name__)
            return None

    # ─── 任务接口 ───────────────────────────────────────────

    async def ask_decisions(
        self,
        questions: Any,
        state: Any,
        *,
        provider_id: str | None = None,
        timeout_seconds: int = 30,
    ) -> Any:
        """受控 Decision 问答：配置错误和上游拒绝原样传递，技术失败返回 None。

        与 _chat 相同的硬约束：调用前计数（失败也计入限额）、超时与
        错误统计；不落磁盘缓存，日志不记录问题与状态内容。
        """
        if self._calls >= self._max_calls_per_cycle:
            logger.warning(
                f"[简单长期记忆] 本周期 LLM 调用已达上限 "
                f"{self._max_calls_per_cycle}，跳过 Decision 问答"
            )
            return None
        decision_service = getattr(self._context, "decision", None)
        if decision_service is None:
            if provider_id:
                raise DecisionProviderConfigError("service_unavailable")
            logger.debug("[简单长期记忆] 上下文无 Decision 服务，跳过 Decision 问答")
            return None
        # 在调用前计数，确保失败也计入限额
        self._calls += 1
        try:
            return await asyncio.wait_for(
                ask_decision(decision_service, questions, state, provider_id),
                timeout=timeout_seconds,
            )
        except (DecisionProviderConfigError, UpstreamRefused):
            self._errors += 1
            raise
        except TimeoutError:
            self._errors += 1
            logger.warning("[简单长期记忆] Decision 问答超时")
            return None
        except Exception as e:
            self._errors += 1
            logger.warning(f"[简单长期记忆] Decision 问答失败: {type(e).__name__}")
            return None

    async def chat_json(
        self, system_prompt: str, user_prompt: str, model_id: str = ""
    ) -> dict[str, Any] | None:
        """通用 JSON 对话：失败/超预算/解析失败均返回 None（不落磁盘缓存）。

        预算计数由 _chat 内部完成，此处不重复计数。
        """
        raw = await self._chat(
            system_prompt, user_prompt, model_id, raise_on_refusal=True
        )
        if raw is None:
            return None
        parsed = self._parse_json(raw)
        if not isinstance(parsed, dict):
            self.record_invalid_output()
            return None
        return parsed

    async def judge_relation(
        self,
        text_a: str,
        text_b: str,
        cosine: float = 0.0,
        model_id: str = "",
    ) -> LLMVerdict:
        """裁决两条记忆是 link / merge / none。

        候选对在调用前已做余弦预筛（由调用方负责），这里 LLM 只看文本。
        """
        resolved_id = self._resolve_model_id(model_id)
        key = self._cache_key(
            text_a, text_b, task="judge_relation", model_id=resolved_id
        )
        cached = self._cache_get(key)
        if cached is not None:
            self._cache_hits += 1
            return LLMVerdict(
                verdict=cached.get("verdict"),
                reason=cached.get("reason", ""),
                weight=float(cached.get("weight", 0.0)),
                fused_text=cached.get("fused_text", ""),
            )

        system = (
            "你是记忆库的离线整理员。给你两条记忆，判断它们的关系，只回 JSON。"
            "字段：verdict（'link'/'merge'/'none'）、reason（<=30字）、"
            "weight（0~1，link 时建议边权）、fused_text（merge 时合成一条简洁文本）。"
            "link=语义相关应建边；merge=几乎同一件事应合并；none=都不。"
        )
        user = (
            f"记忆A：\n{text_a}\n\n"
            f"记忆B：\n{text_b}\n\n"
            f"（向量余弦 {cosine:.3f}）\n"
            "只回 JSON。"
        )
        raw = await self._chat(system, user, model_id, raise_on_refusal=True)
        if raw is None:
            return LLMVerdict(verdict=None, reason="LLM unavailable")

        parsed = self._parse_json(raw)
        if parsed is None:
            return LLMVerdict(verdict=None, reason="parse failed")

        verdict = LLMVerdict(
            verdict=parsed.get("verdict"),
            reason=parsed.get("reason", ""),
            weight=float(parsed.get("weight", 0.0) or 0.0),
            fused_text=parsed.get("fused_text", ""),
        )
        # 规范化 verdict
        if verdict.verdict not in {"link", "merge", "none"}:
            verdict.verdict = "none"
        self._cache_put(
            key,
            {
                "verdict": verdict.verdict,
                "reason": verdict.reason,
                "weight": verdict.weight,
                "fused_text": verdict.fused_text,
            },
        )
        return verdict

    def stats(self) -> dict[str, Any]:
        """本周期统计。"""
        return {
            "calls": self._calls,
            "cache_hits": self._cache_hits,
            "errors": self._errors,
            "remaining": self.remaining_calls,
        }
