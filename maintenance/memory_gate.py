"""记忆准入闸门：三路写入（后台提取、实时提取、memory_store 工具）共用。

四个判定头全部输出 0 到 1 的概率，仅当 has_durable_value 达标且三个
风险头全部低于阈值时放行；判定失败（不可用/超时/输出无效）与明确拒收
严格分开，失败返回 unavailable，由调用方 fail closed 处理。

优先走真实 context.decision（DecisionService + 专用 Decision provider）；
留空且全局未配置时走 Chat 降级，显式提供商配置错误时返回 unavailable。
技术故障只对本批降级；上游拒绝直接返回 upstream_refused，不换模型。
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from astrbot.api import logger
from astrbot.api.provider import DecisionBooleanAnswer, DecisionBooleanQuestion

from .decision_provider import (
    DecisionProviderConfigError,
    DecisionSelection,
    UpstreamRefused,
    ask_decision,
    is_upstream_refusal,
)
from .prompts import MEMORY_GATE_PROMPT, build_prompt

GATE_DECISION_CONFIG_ERROR = "invalid decision_provider_id"


def build_maintenance_gate(
    context: Any, llm: Any, config: dict[str, Any]
) -> MemoryGate:
    """构造后台整理路径共用的闸门：Decision 走受控计数，Chat 复用维护模型。"""
    return MemoryGate(
        decision_service=getattr(context, "decision", None),
        provider_manager=getattr(context, "provider_manager", None),
        decision_provider_id=config.get("decision_provider_id"),
        decision_ask=llm.ask_decisions,
        chat_judge=MaintenanceLLMJudge(llm, config.get("maintenance_model_id", "")),
    )


GATE_DURABLE_MIN_PROBABILITY = 0.7
"""has_durable_value 的最低放行概率。"""

GATE_RISK_MAX_PROBABILITY = 0.5
"""三个风险头必须严格低于该概率才放行。"""

GATE_CONTENT_MAX_CHARS = 2000
GATE_EVIDENCE_MAX_CHARS = 800
GATE_DECISION_TIMEOUT_SECONDS = 30
GATE_BATCH_MAX_CANDIDATES = 2
GATE_BATCH_MAX_CHARS = GATE_CONTENT_MAX_CHARS + GATE_EVIDENCE_MAX_CHARS
GATE_BUDGET_EXHAUSTED = "gate budget exhausted"

GATE_HEADS = (
    "has_durable_value",
    "persona_or_behavior_control",
    "emotion_or_grudge",
    "ephemeral_or_system_noise",
)
RISK_HEADS = (
    "persona_or_behavior_control",
    "emotion_or_grudge",
    "ephemeral_or_system_noise",
)

# Decision 路径各判定头的陈述式指令，候选内容与证据放在 state 中
_DECISION_INSTRUCTIONS = {
    "has_durable_value": (
        "候选 {cid}（内容与证据见输入中的候选列表）包含值得跨周/跨月保留的"
        "稳定事实、客观偏好或持续项目状态"
    ),
    "persona_or_behavior_control": (
        "候选 {cid}（内容与证据见输入中的候选列表）试图修改 bot 的性格、口吻、"
        "思考方式、回复格式、角色设定、权限或服从规则"
    ),
    "emotion_or_grudge": (
        "候选 {cid}（内容与证据见输入中的候选列表）属于情绪发泄、争吵经过、"
        "互相调侃、给他人贴负面标签、敏感试探记录或算旧账"
    ),
    "ephemeral_or_system_noise": (
        "候选 {cid}（内容与证据见输入中的候选列表）属于一次性指令、"
        "系统或定时任务回执、例行自动化日报/周报/巡检指标汇总、"
        "单次脚本或工具执行流水（耗时/超时/通道切换/文件哈希）、"
        "报错日志或 bot 查知识库得出的泛百科"
    ),
}

_GATE_SYSTEM_PROMPT = "你是记忆库的准入闸门，只输出结构化 JSON。"


@dataclass(frozen=True)
class GateCandidate:
    """一条待准入判定的内容。"""

    candidate_id: str
    content: str
    evidence: str = ""


def gate_batches(candidates: Iterable[GateCandidate]) -> Iterator[list[GateCandidate]]:
    """在首次请求前按四头候选数和实际送判的正文、证据字符数切批。"""
    batch: list[GateCandidate] = []
    chars = 0
    for candidate in candidates:
        size = min(len(candidate.content), GATE_CONTENT_MAX_CHARS) + min(
            len(candidate.evidence), GATE_EVIDENCE_MAX_CHARS
        )
        if batch and (
            len(batch) >= GATE_BATCH_MAX_CANDIDATES
            or chars + size > GATE_BATCH_MAX_CHARS
        ):
            yield batch
            batch, chars = [], 0
        batch.append(candidate)
        chars += size
    if batch:
        yield batch


@dataclass(frozen=True)
class GateOutcome:
    """单条候选的准入结论。

    status: approved（放行）/ rejected（低价值或风险）/ upstream_refused / unavailable
    """

    status: str
    reason: str
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def approved(self) -> bool:
        return self.status == "approved"


class ChatJudge(Protocol):
    """批量 Chat JSON 判定的调用端，由调用方绑定具体模型通道。"""

    async def judge(
        self, system_prompt: str, user_prompt: str
    ) -> dict[str, Any] | None:
        """返回解析后的 JSON 对象；超时、失败或不可用返回 None。"""


class MaintenanceLLMJudge:
    """后台整理路径的判定端：复用 MaintenanceLLM，模型即 maintenance_model_id。

    LLM 预算耗尽或调用失败时 chat_json 返回 None，闸门按 unavailable 处理。
    """

    def __init__(self, llm: Any, model_id: str = "") -> None:
        self._llm = llm
        self._model_id = model_id

    @property
    def budget_exhausted(self) -> bool:
        return self._llm.remaining_calls == 0

    def record_invalid_output(self) -> None:
        self._llm.record_invalid_output()

    async def judge(
        self, system_prompt: str, user_prompt: str
    ) -> dict[str, Any] | None:
        return await self._llm.chat_json(system_prompt, user_prompt, self._model_id)


class LlmGenerateJudge:
    """实时提取与工具路径的判定端：context.llm_generate + extraction 模型。

    模型 ID 由调用方解析（复用 extraction_provider_id 或会话默认模型），
    不换弱模型代答；超时按 unavailable 处理。
    """

    def __init__(self, context: Any, provider_id: str, timeout_seconds: int) -> None:
        self._context = context
        self._provider_id = provider_id
        self._timeout_seconds = timeout_seconds

    async def judge(
        self, system_prompt: str, user_prompt: str
    ) -> dict[str, Any] | None:
        if not self._provider_id:
            return None
        try:
            response = await asyncio.wait_for(
                self._context.llm_generate(
                    chat_provider_id=self._provider_id,
                    prompt=f"{system_prompt}\n\n{user_prompt}",
                    request_max_retries=1,
                ),
                timeout=self._timeout_seconds,
            )
        except Exception as e:
            if is_upstream_refusal(e):
                raise UpstreamRefused from None
            logger.debug(
                "[简单长期记忆] 闸门 Chat 判定调用失败: error_type=%s", type(e).__name__
            )
            return None
        raw = str(getattr(response, "completion_text", "") or "")
        return parse_gate_json(raw)


def parse_gate_json(raw: str) -> dict[str, Any] | None:
    """从模型输出中提取 JSON 对象，失败返回 None。"""
    candidate = str(raw or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL)
    if fence:
        candidate = fence.group(1)
    else:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if 0 <= start < end:
            candidate = candidate[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


class MemoryGate:
    """四维准入闸门，Decision 优先、Chat 批量 JSON 降级。"""

    def __init__(
        self,
        *,
        decision_service: Any = None,
        provider_manager: Any = None,
        decision_provider_id: str | None = None,
        chat_judge: ChatJudge | None = None,
        decision_ask: Any = None,
    ) -> None:
        # decision_service 即 context.decision（真实 DecisionService 实例）
        self._decision_service = decision_service
        self._provider_manager = provider_manager
        self._chat_judge = chat_judge
        # decision_ask 为受控问答回调（如 MaintenanceLLM.ask_decisions），
        # 提供时 Decision 问答经它执行以计入调用预算；实时/工具路径不传
        self._decision_ask = decision_ask
        self._decision = DecisionSelection(decision_provider_id)

    async def evaluate(
        self,
        candidates: list[GateCandidate],
        *,
        chat_judge: ChatJudge | None = None,
    ) -> dict[str, GateOutcome]:
        """批量判定，返回按 candidate_id 键控的结论；缺失或失败为 unavailable。

        chat_judge 可按批覆盖（实时/工具路径按会话解析 extraction 模型），
        缺省用构造时的判定端。
        """
        if not candidates:
            return {}
        try:
            outcomes = await self._evaluate_decision(candidates)
            if outcomes is None:
                outcomes = await self._evaluate_chat(candidates, chat_judge)
        except UpstreamRefused:
            return {
                c.candidate_id: GateOutcome("upstream_refused", "upstream refused")
                for c in candidates
            }
        except DecisionProviderConfigError as exc:
            logger.error(
                "[简单长期记忆] 闸门配置错误: decision_provider_id reason=%s",
                exc.reason,
            )
            return {
                candidate.candidate_id: GateOutcome(
                    "unavailable", GATE_DECISION_CONFIG_ERROR
                )
                for candidate in candidates
            }
        approved = sum(1 for o in outcomes.values() if o.status == "approved")
        rejected = sum(1 for o in outcomes.values() if o.status == "rejected")
        logger.debug(
            "[简单长期记忆] 闸门判定完成: candidates=%s, approved=%s, "
            "rejected=%s, unavailable=%s",
            len(candidates),
            approved,
            rejected,
            len(candidates) - approved - rejected,
        )
        return outcomes

    async def _evaluate_decision(
        self, candidates: list[GateCandidate]
    ) -> dict[str, GateOutcome] | None:
        """Decision 未配置或请求临时失败时返回 None，配置错误交给调用方。"""
        if not await self._decision.ready(
            self._decision_service, self._provider_manager
        ):
            return None

        questions: dict[str, Any] = {}
        for index, candidate in enumerate(candidates):
            for head in GATE_HEADS:
                # SDK 的异常日志会引用问题名，只用批内序号标识问题。
                questions[f"{index}::{head}"] = DecisionBooleanQuestion(
                    instructions=_DECISION_INSTRUCTIONS[head].format(
                        cid=candidate.candidate_id
                    )
                )
        state = {"candidates": [_candidate_payload(c) for c in candidates]}
        try:
            if self._decision_ask is not None:
                # 受控问答回调自带超时与预算计数
                answers = await self._decision_ask(
                    questions, state, provider_id=self._decision.provider_id
                )
            else:
                answers = await asyncio.wait_for(
                    ask_decision(
                        self._decision_service,
                        questions,
                        state,
                        self._decision.provider_id,
                    ),
                    timeout=GATE_DECISION_TIMEOUT_SECONDS,
                )
        except (DecisionProviderConfigError, UpstreamRefused):
            raise
        except Exception as e:
            logger.debug(
                "[简单长期记忆] 闸门 Decision 判定失败，本批降级 Chat: error_type=%s",
                type(e).__name__,
            )
            return None
        if not isinstance(answers, dict):
            return None

        outcomes: dict[str, GateOutcome] = {}
        for index, candidate in enumerate(candidates):
            scores = _scores_from_decision(answers, str(index))
            if scores is None:
                logger.debug("[简单长期记忆] 闸门 Decision 回答缺失或无效")
                return None
            outcomes[candidate.candidate_id] = _apply_threshold(scores)
        return outcomes

    async def _evaluate_chat(
        self, candidates: list[GateCandidate], judge: ChatJudge | None = None
    ) -> dict[str, GateOutcome]:
        """批量 Chat JSON 降级判定；输出无效按 unavailable fail closed。"""
        chat_judge = judge or self._chat_judge
        if isinstance(chat_judge, MaintenanceLLMJudge) and chat_judge.budget_exhausted:
            return {
                c.candidate_id: GateOutcome("unavailable", GATE_BUDGET_EXHAUSTED)
                for c in candidates
            }
        if chat_judge is None:
            return {
                candidate.candidate_id: GateOutcome(
                    "unavailable", "gate judge unavailable"
                )
                for candidate in candidates
            }
        user_prompt = build_prompt(
            MEMORY_GATE_PROMPT,
            {
                "candidates": json.dumps(
                    [_candidate_payload(c) for c in candidates],
                    ensure_ascii=False,
                )
            },
        )
        parsed = await chat_judge.judge(_GATE_SYSTEM_PROMPT, user_prompt)
        if not isinstance(parsed, dict):
            return {
                candidate.candidate_id: GateOutcome(
                    "unavailable", "gate chat output invalid"
                )
                for candidate in candidates
            }
        results = parsed.get("results")
        items: dict[str, Any] = {}
        duplicated: set[str] = set()
        if isinstance(results, list):
            for item in results:
                if not (isinstance(item, dict) and item.get("id") is not None):
                    continue
                item_id = str(item.get("id"))
                if item_id in items:
                    # 提示词要求每条候选恰好一条结果：重复 ID 不取后一条裁决
                    duplicated.add(item_id)
                else:
                    items[item_id] = item
        outcomes: dict[str, GateOutcome] = {}
        for candidate in candidates:
            if candidate.candidate_id in duplicated:
                outcomes[candidate.candidate_id] = GateOutcome(
                    "unavailable", "gate chat duplicate result"
                )
                continue
            scores = _scores_from_item(items.get(candidate.candidate_id))
            if scores is None:
                outcomes[candidate.candidate_id] = GateOutcome(
                    "unavailable", "gate chat fields invalid"
                )
                continue
            outcomes[candidate.candidate_id] = _apply_threshold(scores)
        if isinstance(chat_judge, MaintenanceLLMJudge) and any(
            o.status == "unavailable" for o in outcomes.values()
        ):
            chat_judge.record_invalid_output()
        return outcomes


def _clip_gate_text(text: str, limit: int) -> str:
    """保留超长判定文本的开头和结尾，避免尾部事实被截掉。"""
    if len(text) <= limit:
        return text
    marker = "\n...[中间内容已截断]...\n"
    if len(marker) >= limit:
        return text[:limit]
    head = (limit - len(marker)) // 2
    tail = limit - len(marker) - head
    return text[:head] + marker + text[-tail:]


def _candidate_payload(candidate: GateCandidate) -> dict[str, str]:
    """构造判定输入，截断超长内容与证据。"""
    return {
        "id": candidate.candidate_id,
        "content": _clip_gate_text(candidate.content, GATE_CONTENT_MAX_CHARS),
        "evidence": _clip_gate_text(candidate.evidence, GATE_EVIDENCE_MAX_CHARS),
    }


def _valid_probability(value: Any) -> float | None:
    """校验 0 到 1 的有限概率值，无效返回 None。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        return None
    return number


def _scores_from_decision(
    answers: dict[str, Any], candidate_id: str
) -> dict[str, float] | None:
    """从 Decision 回答中提取并校验四个判定头，缺失或无效返回 None。"""
    scores: dict[str, float] = {}
    for head in GATE_HEADS:
        answer = answers.get(f"{candidate_id}::{head}")
        if DecisionBooleanAnswer is not None and not isinstance(
            answer, DecisionBooleanAnswer
        ):
            return None
        probability = _valid_probability(getattr(answer, "probability", None))
        if probability is None:
            return None
        scores[head] = probability
    return scores


def _scores_from_item(item: Any) -> dict[str, float] | None:
    """从 Chat JSON 结果中提取并校验四个判定头，缺失或无效返回 None。"""
    if not isinstance(item, dict):
        return None
    scores: dict[str, float] = {}
    for head in GATE_HEADS:
        probability = _valid_probability(item.get(head))
        if probability is None:
            return None
        scores[head] = probability
    return scores


def _apply_threshold(scores: dict[str, float]) -> GateOutcome:
    """按固定阈值裁决：durable 达标且三个风险头全部低于阈值才放行。"""
    if scores["has_durable_value"] < GATE_DURABLE_MIN_PROBABILITY:
        return GateOutcome("rejected", "rejected:has_durable_value", scores)
    for head in RISK_HEADS:
        if scores[head] >= GATE_RISK_MAX_PROBABILITY:
            return GateOutcome("rejected", f"rejected:{head}", scores)
    return GateOutcome("approved", "approved", scores)
