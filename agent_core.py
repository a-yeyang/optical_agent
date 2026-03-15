"""
agent_core.py - 智能体核心模块

实现三种故障诊断方法：
  Baseline 1 — Pure LLM:          仅告警日志
  Baseline 2 — LLM + RAG:         告警日志 + 运维知识
  Ours       — Agent (ReAct):     告警日志 + 运维知识 + 拓扑工具

使用 OpenAI 兼容 API（DashScope / Qwen）。
"""

import json
import os
import re
import time
import logging
from typing import Dict, List, Optional, Any

from openai import OpenAI
from dotenv import load_dotenv

from simulator import OpticalNetworkSimulator, NSFNET_NODE_NAMES
from knowledge_base import KnowledgeBase
from agent_tools import ScenarioToolkit

load_dotenv()
logger = logging.getLogger(__name__)

# 节点名称 → ID 反向映射（用于解析 LLM 输出中的城市名）
_NAME_TO_ID: Dict[str, int] = {}
for _nid, _name in NSFNET_NODE_NAMES.items():
    _NAME_TO_ID[_name.lower()] = _nid
    _parts = _name.split("-", 1)
    if len(_parts) == 2:
        _NAME_TO_ID[_parts[1].lower()] = _nid

# ---------------------------------------------------------------------------
# Prompt 模板
# ---------------------------------------------------------------------------

ANSWER_FORMAT_INSTRUCTION = """
When you have determined the root cause, you MUST output your answer as a JSON code block:
```json
{
  "root_cause_type": "fiber_cut" or "node_failure",
  "fault_location": [node_id_a, node_id_b] (for fiber_cut) or [node_id] (for node_failure),
  "confidence": 0.0-1.0,
  "reasoning": "brief explanation"
}
```
""".strip()

PURE_LLM_SYSTEM = f"""You are an optical network engineer. \
Analyze alarm logs and identify the root cause of the network fault.

{ANSWER_FORMAT_INSTRUCTION}"""

RAG_SYSTEM = f"""You are an optical network engineer with access to operations-manual knowledge. \
Use the provided reference knowledge to help analyze alarm logs and identify the root cause.

{ANSWER_FORMAT_INSTRUCTION}"""

AGENT_SYSTEM = f"""You are an expert optical network fault diagnosis agent. \
You have diagnostic tools to investigate network topology and alarm details.

Investigation strategy:
1. Start with get_alarm_summary or get_critical_alarms for an overview.
2. For nodes with Critical alarms, use get_topology_neighbors to find their neighbors.
3. Use check_link_status to test if mutual LOS exists between adjacent nodes (fiber cut indicator).
4. If a POWER-FAIL alarm exists, check whether all neighbors of that node have LOS (node failure indicator).
5. Narrow down and provide your final answer.

{ANSWER_FORMAT_INSTRUCTION}"""

MAX_AGENT_ITERATIONS = 10


# ---------------------------------------------------------------------------
# 核心 Agent 类
# ---------------------------------------------------------------------------

class RCAAgent:
    """Root Cause Analysis Agent — 支持三种诊断模式"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "qwen-plus",
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ):
        if api_key is None:
            api_key = os.getenv("DASHSCOPE_API_KEY", "")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    # ---- LLM 调用 --------------------------------------------------------

    def _call_llm(
        self,
        messages: List[Dict],
        tools: Optional[List[Dict]] = None,
        temperature: float = 0.1,
    ):
        """调用 LLM，自动重试（最多 3 次）。"""
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        last_err = None
        for attempt in range(3):
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as e:
                last_err = e
                wait = 2 ** attempt
                logger.warning(
                    "LLM call failed (attempt %d): %s — retrying in %ds",
                    attempt + 1, e, wait,
                )
                time.sleep(wait)
        raise RuntimeError(f"LLM call failed after 3 attempts: {last_err}")

    # ---- 方法 1: Pure LLM ------------------------------------------------

    def run_pure_llm(self, alarms_text: str) -> Dict:
        t0 = time.time()
        messages = [
            {"role": "system", "content": PURE_LLM_SYSTEM},
            {"role": "user", "content": f"Alarm Logs:\n{alarms_text}"},
        ]
        resp = self._call_llm(messages)
        answer = resp.choices[0].message.content or ""
        return {
            "answer": answer,
            "steps": 0,
            "total_tokens": resp.usage.total_tokens if resp.usage else 0,
            "latency": time.time() - t0,
        }

    # ---- 方法 2: LLM + RAG -----------------------------------------------

    def run_llm_rag(self, alarms_text: str, knowledge: str) -> Dict:
        t0 = time.time()
        user_content = (
            f"Reference Knowledge:\n{knowledge}\n\n"
            f"Alarm Logs:\n{alarms_text}"
        )
        messages = [
            {"role": "system", "content": RAG_SYSTEM},
            {"role": "user", "content": user_content},
        ]
        resp = self._call_llm(messages)
        answer = resp.choices[0].message.content or ""
        return {
            "answer": answer,
            "steps": 0,
            "total_tokens": resp.usage.total_tokens if resp.usage else 0,
            "latency": time.time() - t0,
        }

    # ---- 方法 3: Agent (ReAct with function-calling) ----------------------

    def run_agent(
        self,
        alarms_text: str,
        knowledge: str,
        toolkit: ScenarioToolkit,
    ) -> Dict:
        t0 = time.time()
        tool_defs = toolkit.get_tool_definitions()

        system_content = (
            f"{AGENT_SYSTEM}\n\nReference Knowledge:\n{knowledge}"
        )
        messages: List[Any] = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": f"Alarm Logs:\n{alarms_text}"},
        ]

        steps = 0
        total_tokens = 0

        for _iteration in range(MAX_AGENT_ITERATIONS):
            resp = self._call_llm(messages, tools=tool_defs)
            msg = resp.choices[0].message
            total_tokens += resp.usage.total_tokens if resp.usage else 0

            if msg.tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                })
                for tc in msg.tool_calls:
                    result = toolkit.execute_tool(
                        tc.function.name, tc.function.arguments
                    )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })
                steps += 1
            else:
                return {
                    "answer": msg.content or "",
                    "steps": steps,
                    "total_tokens": total_tokens,
                    "latency": time.time() - t0,
                }

        # 超过最大迭代次数，强制输出
        force_messages = messages + [
            {
                "role": "user",
                "content": (
                    "You have used all investigation steps. "
                    "Based on the evidence so far, provide your final answer now."
                ),
            }
        ]
        resp = self._call_llm(force_messages)
        total_tokens += resp.usage.total_tokens if resp.usage else 0
        return {
            "answer": resp.choices[0].message.content or "",
            "steps": steps,
            "total_tokens": total_tokens,
            "latency": time.time() - t0,
        }

    # ---- 结果解析 ---------------------------------------------------------

    @staticmethod
    def parse_prediction(answer: str) -> Dict:
        """从 LLM 回复中提取预测的根因。"""
        # 尝试提取 JSON 块
        for pattern in [
            r"```json\s*(\{.*?\})\s*```",
            r"```\s*(\{.*?\})\s*```",
            r"(\{[^{}]*\"root_cause_type\"[^{}]*\})",
        ]:
            m = re.search(pattern, answer, re.DOTALL)
            if m:
                try:
                    data = json.loads(m.group(1))
                    loc = data.get("fault_location", [])
                    if not isinstance(loc, list):
                        loc = [loc]
                    parsed_loc = []
                    for item in loc:
                        if isinstance(item, int):
                            parsed_loc.append(item)
                        elif isinstance(item, float):
                            parsed_loc.append(int(item))
                        elif isinstance(item, str):
                            item_lower = item.strip().lower()
                            if item_lower in _NAME_TO_ID:
                                parsed_loc.append(_NAME_TO_ID[item_lower])
                            else:
                                matched = False
                                for name, nid in _NAME_TO_ID.items():
                                    if item_lower in name or name in item_lower:
                                        parsed_loc.append(nid)
                                        matched = True
                                        break
                                if not matched:
                                    digits = re.findall(r"\d+", item)
                                    if digits:
                                        parsed_loc.append(int(digits[0]))
                    return {
                        "predicted_type": data.get("root_cause_type", "unknown"),
                        "predicted_location": parsed_loc,
                        "confidence": float(data.get("confidence", 0)),
                        "reasoning": data.get("reasoning", ""),
                    }
                except (json.JSONDecodeError, ValueError, TypeError):
                    continue

        # Fallback: 正则抽取
        predicted_type = "unknown"
        if re.search(r"fiber.?cut", answer, re.IGNORECASE):
            predicted_type = "fiber_cut"
        elif re.search(r"node.?failure", answer, re.IGNORECASE):
            predicted_type = "node_failure"

        node_ids = [int(x) for x in re.findall(r"Node-(\d+)", answer)]
        seen = []
        for nid in node_ids:
            if nid not in seen:
                seen.append(nid)
        limit = 2 if predicted_type == "fiber_cut" else 1
        return {
            "predicted_type": predicted_type,
            "predicted_location": seen[:limit],
            "confidence": 0.0,
            "reasoning": "",
        }

    # ---- 准确率判定 -------------------------------------------------------

    @staticmethod
    def check_accuracy(prediction: Dict, ground_truth: Dict) -> bool:
        """判断预测是否与 ground truth 匹配。"""
        if prediction["predicted_type"] != ground_truth["root_cause_type"]:
            return False

        pred_set = set(prediction["predicted_location"])
        if ground_truth["root_cause_type"] == "fiber_cut":
            gt_set = set(ground_truth["fault_edge"])
            return pred_set == gt_set
        else:
            return ground_truth["fault_node"] in pred_set


# ---------------------------------------------------------------------------
# 自测
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cases = [
        (
            '```json\n{"root_cause_type":"fiber_cut","fault_location":[7,8],'
            '"confidence":0.95,"reasoning":"test"}\n```',
            {"root_cause_type": "fiber_cut", "fault_edge": [7, 8]},
        ),
        (
            '```json\n{"root_cause_type":"fiber_cut",'
            '"fault_location":["Node-7","Node-8"],'
            '"confidence":0.98,"reasoning":"test"}\n```',
            {"root_cause_type": "fiber_cut", "fault_edge": [7, 8]},
        ),
        (
            '```json\n{"root_cause_type":"node_failure",'
            '"fault_location":[6],"confidence":0.90,"reasoning":"test"}\n```',
            {"root_cause_type": "node_failure", "fault_node": 6},
        ),
        (
            "The root cause is a fiber_cut between Node-3 and Node-10.",
            {"root_cause_type": "fiber_cut", "fault_edge": [3, 10]},
        ),
    ]
    for i, (answer, gt) in enumerate(cases):
        pred = RCAAgent.parse_prediction(answer)
        ok = RCAAgent.check_accuracy(pred, gt)
        print(f"Case {i}: loc={pred['predicted_location']} "
              f"conf={pred['confidence']} correct={ok}")
