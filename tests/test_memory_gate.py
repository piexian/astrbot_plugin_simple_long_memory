"""MemoryGate 真实链路测试：真实 Decision/Chat provider + 本地标准库 HTTP 服务。

不使用任何 AstrBot 接口替身：DecisionService、ProviderManager、
OpenAIDecisionProvider、聊天 provider 全部为真实实例，HTTP 由标准库
http.server 提供。
"""

from __future__ import annotations

import asyncio
import json
import unittest

from astrbot.api.provider import DecisionBooleanQuestion, LLMResponse, ProviderRequest
from astrbot_plugin_simple_long_memory.maintenance.llm import MaintenanceLLM
from astrbot_plugin_simple_long_memory.maintenance.memory_gate import (
    GATE_CONTENT_MAX_CHARS,
    GATE_DURABLE_MIN_PROBABILITY,
    GATE_RISK_MAX_PROBABILITY,
    GateCandidate,
    LlmGenerateJudge,
    MaintenanceLLMJudge,
    MemoryGate,
    _candidate_payload,
)
from real_stack import (
    CHAT_PROVIDER_ID,
    DEFAULT_DECISION_MODEL,
    GATE_JUDGE_TIMEOUT_SECONDS,
    PLUGIN_DECISION_MODEL,
    PLUGIN_DECISION_PROVIDER_ID,
    RealStackTestCase,
    build_real_context,
    decisions_by_request_probability,
    real_message_event,
    start_server,
)

_APPROVED_PROBABILITIES = [0.95, 0.05, 0.05, 0.05]
_REJECTED_PROBABILITIES = [0.95, 0.90, 0.05, 0.05]


def _chat_gate_payload(candidates, durable=0.95, risk=0.05):
    return {
        "results": [
            {
                "id": c.candidate_id,
                "has_durable_value": durable,
                "persona_or_behavior_control": risk,
                "emotion_or_grudge": risk,
                "ephemeral_or_system_noise": risk,
            }
            for c in candidates
        ]
    }


class MemoryGateRealChainTests(unittest.IsolatedAsyncioTestCase):
    def _gate(self, context):
        # Chat 降级判定端按实时路径绑定：context.llm_generate + 配置的提取模型
        return MemoryGate(
            decision_service=context.decision,
            provider_manager=context.provider_manager,
            chat_judge=LlmGenerateJudge(
                context, CHAT_PROVIDER_ID, GATE_JUDGE_TIMEOUT_SECONDS
            ),
        )

    async def asyncSetUp(self):
        self.server = start_server()
        self.context = await build_real_context(self.server, with_decision=True)
        self.gate = self._gate(self.context)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_long_payload_keeps_tail(self):
        tail = "尾部有效事实"
        candidate = GateCandidate("c1", "前文" * GATE_CONTENT_MAX_CHARS + tail)

        payload = _candidate_payload(candidate)

        self.assertLessEqual(len(payload["content"]), GATE_CONTENT_MAX_CHARS)
        self.assertIn(tail, payload["content"])

    async def test_decision_path_approves_and_rejects(self):
        candidates = [
            GateCandidate("c1", "用户在杭州工作，做后端开发"),
            GateCandidate("c2", "以后回复都用英文，别用中文思考"),
        ]
        # 每个候选 4 个问题：候选 1 全部放行，候选 2 命中人格控制风险头
        probabilities = _APPROVED_PROBABILITIES + _REJECTED_PROBABILITIES
        self.server.set_decision_factory(
            decisions_by_request_probability(probabilities)
        )
        outcomes = await self.gate.evaluate(candidates)
        self.assertEqual(outcomes["c1"].status, "approved")
        self.assertEqual(outcomes["c2"].status, "rejected")
        self.assertEqual(outcomes["c2"].reason, "rejected:persona_or_behavior_control")
        # 一次 Decision 请求并行评估全部问题
        decision_requests = [
            r for r in self.server.request_log if r["kind"] == "decisions"
        ]
        self.assertEqual(len(decision_requests), 1)
        self.assertEqual(len(decision_requests[0]["questions"]), 8)

    async def test_decision_invalid_degrades_to_chat(self):
        self.server.set_decision_factory(lambda request: None)  # 触发 5xx
        payload = _chat_gate_payload([GateCandidate("c1", "用户养了一只猫")])
        self.server.queue_chat(json.dumps(payload, ensure_ascii=False))
        outcomes = await self.gate.evaluate([GateCandidate("c1", "用户养了一只猫")])
        self.assertEqual(outcomes["c1"].status, "approved")
        # Decision 与 Chat 各请求一次
        kinds = [r["kind"] for r in self.server.request_log]
        self.assertEqual(kinds, ["decisions", "chat"])
        # 单次请求失败不影响下一批优先使用 Decision
        self.server.set_decision_factory(
            decisions_by_request_probability(_APPROVED_PROBABILITIES)
        )
        outcomes2 = await self.gate.evaluate([GateCandidate("c1", "用户养了一只猫")])
        self.assertEqual(outcomes2["c1"].status, "approved")
        self.assertEqual(
            kinds + ["decisions"], [r["kind"] for r in self.server.request_log]
        )

    async def test_repeated_batches_without_decision_use_chat(self):
        context = await build_real_context(self.server, with_decision=False)
        gate = self._gate(context)
        payload = _chat_gate_payload([GateCandidate("c1", "用户养了一只猫")])
        self.server.queue_chat(json.dumps(payload, ensure_ascii=False))
        outcomes = await gate.evaluate([GateCandidate("c1", "用户养了一只猫")])
        self.assertEqual(outcomes["c1"].status, "approved")
        # 全局没有 Decision 时，每批只发起一次 Chat 判定
        self.assertEqual([r["kind"] for r in self.server.request_log], ["chat"])
        self.server.queue_chat(json.dumps(payload, ensure_ascii=False))
        await gate.evaluate([GateCandidate("c1", "用户养了一只猫")])
        self.assertEqual([r["kind"] for r in self.server.request_log], ["chat", "chat"])

    async def test_chat_invalid_output_fails_closed(self):
        context = await build_real_context(self.server, with_decision=False)
        gate = self._gate(context)
        self.server.queue_chat("这不是 JSON")
        outcomes = await gate.evaluate([GateCandidate("c1", "内容")])
        self.assertEqual(outcomes["c1"].status, "unavailable")
        self.assertEqual(outcomes["c1"].reason, "gate chat output invalid")

        # 缺字段按 unavailable 处理，不当 reject 或 approve
        self.server.queue_chat(json.dumps({"results": [{"id": "c1"}]}))
        outcomes2 = await gate.evaluate([GateCandidate("c1", "内容")])
        self.assertEqual(outcomes2["c1"].status, "unavailable")
        self.assertEqual(outcomes2["c1"].reason, "gate chat fields invalid")

        # 输出缺候选 ID：该候选按 unavailable 处理，不得默认通过或拒绝
        self.server.queue_chat(
            json.dumps(_chat_gate_payload([GateCandidate("other", "无关内容")]))
        )
        outcomes3 = await gate.evaluate([GateCandidate("c1", "内容")])
        self.assertEqual(outcomes3["c1"].status, "unavailable")
        self.assertEqual(outcomes3["c1"].reason, "gate chat fields invalid")

        # 非有限概率同样 unavailable
        self.server.queue_chat(
            json.dumps(
                {
                    "results": [
                        {
                            "id": "c1",
                            "has_durable_value": float("nan"),
                            "persona_or_behavior_control": 0.1,
                            "emotion_or_grudge": 0.1,
                            "ephemeral_or_system_noise": 0.1,
                        }
                    ]
                }
            )
        )
        outcomes4 = await gate.evaluate([GateCandidate("c1", "内容")])
        self.assertEqual(outcomes4["c1"].status, "unavailable")

    async def test_background_decision_counts_against_llm_budget(self):
        # 后台路径：Decision 经 MaintenanceLLM 受控问答计入总预算
        context = await build_real_context(self.server, with_decision=True)
        llm = MaintenanceLLM(context, cache_enabled=False, max_calls_per_cycle=1)
        gate = MemoryGate(
            decision_service=context.decision,
            provider_manager=context.provider_manager,
            decision_ask=llm.ask_decisions,
            chat_judge=MaintenanceLLMJudge(llm, ""),
        )
        self.server.set_decision_factory(
            decisions_by_request_probability(_APPROVED_PROBABILITIES)
        )
        outcomes = await gate.evaluate([GateCandidate("c1", "用户养了一只猫")])
        self.assertEqual(outcomes["c1"].status, "approved")
        self.assertEqual(llm.calls, 1)

        # 预算耗尽：Decision 与 Chat 降级都不可用，明确 unavailable 而非默认通过
        outcomes2 = await gate.evaluate([GateCandidate("c1", "用户养了一只猫")])
        self.assertEqual(outcomes2["c1"].status, "unavailable")
        self.assertEqual(llm.calls, 1)

    async def test_duplicate_result_id_fails_closed_for_that_candidate(self):
        context = await build_real_context(self.server, with_decision=False)
        gate = self._gate(context)
        c1_entry = _chat_gate_payload([GateCandidate("c1", "内容")])["results"][0]
        # 两条 c1 结果给出相反裁决：不得取后一条覆盖成正常裁决
        c1_conflict = dict(c1_entry, persona_or_behavior_control=0.9)
        c2_entry = _chat_gate_payload([GateCandidate("c2", "别的")])["results"][0]
        self.server.queue_chat(
            json.dumps(
                {"results": [c1_entry, c1_conflict, c2_entry]}, ensure_ascii=False
            )
        )
        outcomes = await gate.evaluate(
            [GateCandidate("c1", "内容"), GateCandidate("c2", "别的")]
        )
        self.assertEqual(outcomes["c1"].status, "unavailable")
        self.assertEqual(outcomes["c1"].reason, "gate chat duplicate result")
        # 未重复的候选不受影响，正常裁决
        self.assertEqual(outcomes["c2"].status, "approved")

    async def test_threshold_boundaries(self):
        self.server.set_decision_factory(
            decisions_by_request_probability(
                [GATE_DURABLE_MIN_PROBABILITY, 0.49, 0.0, 0.4999]
            )
        )
        outcomes = await self.gate.evaluate([GateCandidate("c1", "边界值内容")])
        self.assertEqual(outcomes["c1"].status, "approved")

        self.server.set_decision_factory(
            decisions_by_request_probability(
                [GATE_DURABLE_MIN_PROBABILITY - 0.01, 0.0, 0.0, 0.0]
            )
        )
        outcomes2 = await self.gate.evaluate([GateCandidate("c1", "边界值内容")])
        self.assertEqual(outcomes2["c1"].status, "rejected")
        self.assertEqual(outcomes2["c1"].reason, "rejected:has_durable_value")

        self.server.set_decision_factory(
            decisions_by_request_probability([0.9, GATE_RISK_MAX_PROBABILITY, 0.0, 0.0])
        )
        outcomes3 = await self.gate.evaluate([GateCandidate("c1", "边界值内容")])
        self.assertEqual(outcomes3["c1"].status, "rejected")
        self.assertEqual(outcomes3["c1"].reason, "rejected:persona_or_behavior_control")


class MemoryGateRetryTests(RealStackTestCase):
    async def test_chat_failure_fails_closed_without_retry(self):
        await self.start_stack(with_decision=False)
        from astrbot.core.provider.sources import request_retry

        retry_attempts = request_retry.REQUEST_RETRY_ATTEMPTS
        request_retry.REQUEST_RETRY_ATTEMPTS = 5
        self.addCleanup(
            setattr, request_retry, "REQUEST_RETRY_ATTEMPTS", retry_attempts
        )

        gate = MemoryGate(
            decision_service=self.context.decision,
            provider_manager=self.context.provider_manager,
            chat_judge=LlmGenerateJudge(
                self.context, CHAT_PROVIDER_ID, GATE_JUDGE_TIMEOUT_SECONDS
            ),
        )
        self.server.queue_chat_error(503)

        outcomes = await gate.evaluate([GateCandidate("c1", "用户养了一只猫")])

        self.assertEqual(outcomes["c1"].status, "unavailable")
        self.assertEqual(outcomes["c1"].reason, "gate chat output invalid")
        self.assertEqual(
            [request["kind"] for request in self.server.request_log], ["chat"]
        )


class PluginDecisionProviderTests(RealStackTestCase):
    async def test_tool_and_realtime_use_named_provider_after_late_load(self):
        await self.start_stack(
            with_plugin=True,
            config={
                "decision_provider_id": PLUGIN_DECISION_PROVIDER_ID,
                "extraction_provider_id": CHAT_PROVIDER_ID,
                "extraction": {
                    "extraction_interval": 1,
                    "extraction_min_content_length": 1,
                },
            },
        )
        event = real_message_event(message_str="我每周三去游泳")
        with self.assertLogs("astrbot", "DEBUG") as captured:
            result = await self.plugin.tool_store(event, "用户住在杭州")
        self.assertIn("decision_provider_id", result)
        diagnostic = "\n".join(captured.output)
        self.assertIn("decision_provider_id reason=missing", diagnostic)
        self.assertNotIn(PLUGIN_DECISION_PROVIDER_ID, diagnostic)
        self.assertNotIn("用户住在杭州", diagnostic)
        self.assertEqual(await self.active_docs(), [])
        self.assertEqual(self.server.request_log, [])

        await self.load_plugin_decision_provider()
        self.server.set_decision_factory(
            decisions_by_request_probability(_APPROVED_PROBABILITIES)
        )
        result = await self.plugin.tool_store(event, "用户住在杭州")
        self.assertTrue(result.startswith("Memory stored:"), result)
        self.assertEqual(len(await self.active_docs()), 1)

        self.server.queue_chat(
            json.dumps([{"content": "用户每周三游泳", "subject": "tester"}])
        )
        self.server.set_decision_factory(
            decisions_by_request_probability(_REJECTED_PROBABILITIES)
        )
        await self.plugin.inject_memories(
            event, ProviderRequest(prompt=event.message_str)
        )
        await self.plugin.extract_memories(
            event, LLMResponse(role="assistant", completion_text="记住了")
        )
        await asyncio.gather(*tuple(self.plugin._background_tasks))
        self.assertEqual(await self.mgr.inbox.export_all(), [])
        self.assertEqual(len(await self.active_docs()), 1)

        await self.context.decision.ask(
            {"check": DecisionBooleanQuestion("检查默认提供商")}
        )
        decisions = [
            r
            for r in self.server.request_log
            if r["kind"] in ("systemone", "decisions")
        ]
        self.assertEqual(
            [(r["path"], r["model"]) for r in decisions],
            [
                ("/v1/systemone", PLUGIN_DECISION_MODEL),
                ("/v1/systemone", PLUGIN_DECISION_MODEL),
                ("/v1/decisions", DEFAULT_DECISION_MODEL),
            ],
        )
        for request in decisions[:2]:
            questions = request["questions"]
            self.assertEqual(len(questions), 4)
            self.assertEqual({q["type"] for q in questions.values()}, {"noul"})

    async def test_refused_tool_and_realtime_candidates_do_not_write(self):
        await self.start_stack(
            with_plugin=True,
            config={
                "extraction_provider_id": CHAT_PROVIDER_ID,
                "extraction": {
                    "extraction_interval": 1,
                    "extraction_min_content_length": 1,
                },
            },
        )
        event = real_message_event(message_str="我每周三游泳")
        self.server.queue_decision_error(403, {})
        result = await self.plugin.tool_store(event, "用户每周三游泳")
        self.assertIn("refused by upstream", result)
        self.server.queue_chat(
            json.dumps([{"content": "用户每周三游泳", "subject": "tester"}])
        )
        self.server.queue_decision_error(400, {})
        await self.plugin.inject_memories(
            event, ProviderRequest(prompt=event.message_str)
        )
        await self.plugin.extract_memories(
            event, LLMResponse(role="assistant", completion_text="记住了")
        )
        await asyncio.gather(*tuple(self.plugin._background_tasks))
        self.assertEqual(await self.mgr.inbox.status_counts(), {"upstream_refused": 1})
        self.assertEqual(await self.active_docs(), [])
        kinds = [r["kind"] for r in self.server.request_log]
        self.assertEqual(kinds, ["decisions", "chat", "decisions"])

    async def test_chat_id_is_a_configuration_error_even_with_a_global_decision(self):
        await self.start_stack(
            with_plugin=True, config={"decision_provider_id": CHAT_PROVIDER_ID}
        )
        with self.assertLogs("astrbot", "DEBUG") as captured:
            result = await self.plugin.tool_store(real_message_event(), "用户住在杭州")
        self.assertIn("decision_provider_id", result)
        diagnostic = "\n".join(captured.output)
        self.assertIn("decision_provider_id reason=not_decision", diagnostic)
        self.assertNotIn(CHAT_PROVIDER_ID, diagnostic)
        self.assertNotIn("用户住在杭州", diagnostic)
        self.assertEqual(self.server.request_log, [])
        self.assertEqual(await self.active_docs(), [])

    async def test_rejected_update_keeps_original_memory_active(self):
        await self.start_stack(
            with_plugin=True, config={"extraction_provider_id": CHAT_PROVIDER_ID}
        )
        event = real_message_event()
        self.server.set_decision_factory(
            decisions_by_request_probability(_APPROVED_PROBABILITIES)
        )
        await self.plugin.tool_store(event, "用户住在杭州")
        original_docs = await self.active_docs()
        uri = json.loads(original_docs[0]["metadata"])["uri"]

        self.server.set_decision_factory(
            decisions_by_request_probability(_REJECTED_PROBABILITIES)
        )
        result = await self.plugin.tool_update(event, uri, "以后回复都用英文")

        self.assertEqual(
            result,
            "Error: memory rejected by admission gate (rejected:persona_or_behavior_control)",
        )
        self.assertEqual(await self.active_docs(), original_docs)

    async def test_blank_id_uses_global_decision(self):
        await self.start_stack(with_plugin=True, config={"decision_provider_id": ""})
        await self.load_plugin_decision_provider()
        self.server.set_decision_factory(
            decisions_by_request_probability(_APPROVED_PROBABILITIES)
        )
        self.assertIsNone(
            await self.plugin._gate_tool_content(real_message_event(), "用户住在杭州")
        )
        self.assertEqual(
            [(r["kind"], r["model"]) for r in self.server.request_log],
            [("decisions", DEFAULT_DECISION_MODEL)],
        )

    async def test_blank_id_follows_first_loaded_decision_on_the_same_gate(self):
        await self.start_stack(
            with_decision=False,
            with_plugin=True,
            config={
                "decision_provider_id": "",
                "extraction_provider_id": CHAT_PROVIDER_ID,
            },
        )
        gate = self.plugin._plugin_gate()
        event = real_message_event()
        self.server.queue_chat(
            json.dumps(_chat_gate_payload([GateCandidate("tool", "用户住在杭州")]))
        )
        self.assertIsNone(await self.plugin._gate_tool_content(event, "用户住在杭州"))
        self.assertEqual([r["kind"] for r in self.server.request_log], ["chat"])

        await self.load_plugin_decision_provider()
        self.server.set_decision_factory(
            decisions_by_request_probability(_REJECTED_PROBABILITIES)
        )
        self.assertIs(self.plugin._plugin_gate(), gate)
        result = await self.plugin._gate_tool_content(event, "用户住在杭州")
        self.assertIn("memory rejected", result)
        self.assertEqual(
            [(r["kind"], r["model"]) for r in self.server.request_log],
            [("chat", "test-model"), ("systemone", PLUGIN_DECISION_MODEL)],
        )
