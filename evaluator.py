"""
evaluator.py - 评测与主函数

加载 simulator.py 生成的测试场景，分别用三种方法跑一遍，
计算 Accuracy / Avg Steps / Token Cost，将结果保存为 CSV。

用法:
    python evaluator.py                          # 默认跑全部 100 场景 × 3 方法
    python evaluator.py --num 10                  # 只跑前 10 个场景（快速调试）
    python evaluator.py --methods agent            # 只跑 agent 方法
    python evaluator.py --resume                   # 从上次中断处继续
"""

import argparse
import json
import os
import random
import sys
import time
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

from simulator import OpticalNetworkSimulator, NSFNET_NODE_NAMES
from knowledge_base import KnowledgeBase
from agent_tools import ScenarioToolkit
from agent_core import RCAAgent

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

METHODS = ["pure_llm", "llm_rag", "agent"]
RESULTS_DIR = Path("results")
DETAILED_CSV = RESULTS_DIR / "detailed_results.csv"
SUMMARY_CSV = RESULTS_DIR / "summary_results.csv"
TRACES_DIR = RESULTS_DIR / "traces"

# ---------------------------------------------------------------------------
# 评测器
# ---------------------------------------------------------------------------


class Evaluator:
    """端到端评测管线"""

    def __init__(
        self,
        dataset_path: str = "test_scenarios.json",
        api_key: str = None,
        model: str = "qwen-plus",
    ):
        logger.info("Loading dataset: %s", dataset_path)
        with open(dataset_path, "r", encoding="utf-8") as f:
            self.dataset = json.load(f)

        self.scenarios = self.dataset["scenarios"]
        self.topology = self._rebuild_topology()
        self.kb = KnowledgeBase()
        self.agent = RCAAgent(api_key=api_key, model=model)

        RESULTS_DIR.mkdir(exist_ok=True)
        TRACES_DIR.mkdir(exist_ok=True)

    def _rebuild_topology(self):
        """从数据集元信息重建 NetworkX 拓扑。"""
        sim = OpticalNetworkSimulator(seed=42)
        return sim.topology

    # ---- 噪声注入 ---------------------------------------------------------

    def _inject_noise(
        self, alarms: List[Dict], scenario_id: int
    ) -> List[Dict]:
        """
        向告警列表中注入噪声，模拟真实网络中的并发告警和瞬态事件。

        设计原则:
          - 噪声 LOS+OPR-ABNORMAL 对在简化文本中与真实告警完全相同
          - 只有通过 Agent 工具查询完整描述时才能区分（缺少方向信息）
          - 这模拟了真实网络中光模块瞬态抖动或其他非相关告警
        """
        rng = random.Random(scenario_id * 31 + 7)
        noisy = list(alarms)

        alarming_nodes = {a["node_id"] for a in alarms}
        all_nodes = list(range(14))
        quiet_nodes = [n for n in all_nodes if n not in alarming_nodes]

        if alarms:
            t0 = datetime.fromisoformat(alarms[0]["timestamp"])
        else:
            t0 = datetime(2026, 3, 15, 10, 0, 0)

        aid = 9000

        # 1) 干扰性 LOS + OPR-ABNORMAL 对（在非故障节点上）
        #    简化格式下与真实告警无法区分，制造多个 "嫌疑节点"
        num_noise_pairs = rng.randint(2, 3)
        for _ in range(num_noise_pairs):
            pool = quiet_nodes if quiet_nodes else all_nodes
            node = rng.choice(pool)
            if node in quiet_nodes:
                quiet_nodes.remove(node)
            delay1 = rng.randint(0, 100)
            delay2 = rng.randint(60, 250)
            noisy.append({
                "alarm_id": aid,
                "timestamp": (
                    t0 + timedelta(milliseconds=delay1)
                ).isoformat(timespec="milliseconds"),
                "node_id": node,
                "node_name": NSFNET_NODE_NAMES[node],
                "alarm_type": "LOS",
                "severity": "Critical",
                "description": (
                    "Loss of Signal detected on optical interface"
                ),
                "related_lightpath_ids": [],
            })
            aid += 1
            noisy.append({
                "alarm_id": aid,
                "timestamp": (
                    t0 + timedelta(milliseconds=delay2)
                ).isoformat(timespec="milliseconds"),
                "node_id": node,
                "node_name": NSFNET_NODE_NAMES[node],
                "alarm_type": "OPR-ABNORMAL",
                "severity": "Major",
                "description": "Optical power abnormal on interface",
                "related_lightpath_ids": [],
            })
            aid += 1

        # 2) 背景性能告警
        bg_types = [
            ("BER-TH-CROSS", "Warning",
             "Bit Error Rate threshold crossing"),
            ("LASER-BIAS-HIGH", "Warning",
             "Laser bias current approaching limit"),
            ("TEMP-HIGH", "Warning",
             "Module temperature exceeding threshold"),
        ]
        for i in range(rng.randint(2, 3)):
            node = rng.choice(all_nodes)
            at = bg_types[i % len(bg_types)]
            noisy.append({
                "alarm_id": aid,
                "timestamp": (
                    t0 + timedelta(milliseconds=rng.randint(0, 2000))
                ).isoformat(timespec="milliseconds"),
                "node_id": node,
                "node_name": NSFNET_NODE_NAMES[node],
                "alarm_type": at[0],
                "severity": at[1],
                "description": at[2],
                "related_lightpath_ids": [],
            })
            aid += 1

        noisy.sort(key=lambda a: a["timestamp"])
        return noisy

    # ---- 单场景评测 -------------------------------------------------------

    def evaluate_scenario(
        self, scenario: Dict, method: str
    ) -> Dict:
        """对单个场景执行指定方法，返回结果记录。"""
        sid = scenario["scenario_id"]
        alarms_raw = scenario["alarms"]
        gt = scenario["ground_truth"]

        noisy_alarms = self._inject_noise(alarms_raw, sid)

        alarms_text = OpticalNetworkSimulator.format_alarms_for_llm(
            noisy_alarms
        )

        knowledge = self.kb.query_manual(alarms_text, top_k=3)

        try:
            if method == "pure_llm":
                result = self.agent.run_pure_llm(alarms_text)
            elif method == "llm_rag":
                result = self.agent.run_llm_rag(alarms_text, knowledge)
            elif method == "agent":
                toolkit = ScenarioToolkit(self.topology, noisy_alarms)
                result = self.agent.run_agent(alarms_text, knowledge, toolkit)
            else:
                raise ValueError(f"Unknown method: {method}")
        except Exception as e:
            logger.error("Scenario %d / %s failed: %s", sid, method, e)
            result = {
                "answer": f"ERROR: {e}",
                "steps": 0,
                "total_tokens": 0,
                "latency": 0,
            }

        prediction = RCAAgent.parse_prediction(result["answer"])
        correct = RCAAgent.check_accuracy(prediction, gt)

        # 保存 trace（agent 方法的完整回答，用于论文案例分析）
        trace_path = TRACES_DIR / f"s{sid}_{method}.txt"
        trace_path.write_text(result["answer"], encoding="utf-8")

        return {
            "scenario_id": sid,
            "fault_type": scenario["fault_type"],
            "ground_truth": gt["description"],
            "method": method,
            "predicted_type": prediction["predicted_type"],
            "predicted_location": str(prediction["predicted_location"]),
            "correct": correct,
            "confidence": prediction["confidence"],
            "num_steps": result["steps"],
            "total_tokens": result["total_tokens"],
            "latency_sec": round(result["latency"], 2),
        }

    # ---- 全量评测 ---------------------------------------------------------

    def run_evaluation(
        self,
        num_scenarios: int = 100,
        methods: List[str] = None,
        resume: bool = False,
        delay: float = 1.0,
    ) -> pd.DataFrame:
        """
        运行完整评测流程。

        Args:
            num_scenarios: 评测场景数
            methods:       要跑的方法列表
            resume:        是否从已有结果中断处继续
            delay:         API 调用间隔秒数（防限流）
        """
        if methods is None:
            methods = METHODS

        scenarios = self.scenarios[:num_scenarios]

        # 加载已有结果（用于断点续跑）
        existing_records: List[Dict] = []
        done_keys: set = set()
        if resume and DETAILED_CSV.exists():
            existing_df = pd.read_csv(DETAILED_CSV)
            existing_records = existing_df.to_dict("records")
            done_keys = {
                (r["scenario_id"], r["method"]) for r in existing_records
            }
            logger.info("Resuming: %d records already completed", len(done_keys))

        records = list(existing_records)

        total_tasks = sum(
            1
            for s in scenarios
            for m in methods
            if (s["scenario_id"], m) not in done_keys
        )

        if total_tasks == 0:
            logger.info("All tasks already completed.")
            return pd.DataFrame(records)

        logger.info(
            "Running %d tasks (%d scenarios x %d methods, %d skipped)",
            total_tasks,
            len(scenarios),
            len(methods),
            len(done_keys),
        )

        pbar = tqdm(total=total_tasks, desc="Evaluating", unit="task")

        for scenario in scenarios:
            for method in methods:
                key = (scenario["scenario_id"], method)
                if key in done_keys:
                    continue

                record = self.evaluate_scenario(scenario, method)
                records.append(record)

                # 实时写入中间结果
                pd.DataFrame(records).to_csv(DETAILED_CSV, index=False)

                status = "OK" if record["correct"] else "WRONG"
                pbar.set_postfix_str(
                    f"S{record['scenario_id']}/{method} {status}"
                )
                pbar.update(1)

                time.sleep(delay)

        pbar.close()
        df = pd.DataFrame(records)
        df.to_csv(DETAILED_CSV, index=False)
        logger.info("Detailed results saved to %s", DETAILED_CSV)
        return df

    # ---- 指标汇总 ---------------------------------------------------------

    @staticmethod
    def compute_summary(df: pd.DataFrame) -> pd.DataFrame:
        """按方法聚合指标，生成论文可用的汇总表。"""
        rows = []
        for method in METHODS:
            mdf = df[df["method"] == method]
            if mdf.empty:
                continue

            fc_df = mdf[mdf["fault_type"] == "fiber_cut"]
            nf_df = mdf[mdf["fault_type"] == "node_failure"]

            rows.append({
                "Method": method,
                "Overall Acc (%)": round(mdf["correct"].mean() * 100, 1),
                "Fiber-Cut Acc (%)": (
                    round(fc_df["correct"].mean() * 100, 1) if len(fc_df) else "-"
                ),
                "Node-Fail Acc (%)": (
                    round(nf_df["correct"].mean() * 100, 1) if len(nf_df) else "-"
                ),
                "Avg Steps": round(mdf["num_steps"].mean(), 2),
                "Avg Tokens": int(mdf["total_tokens"].mean()),
                "Avg Latency (s)": round(mdf["latency_sec"].mean(), 2),
                "Scenarios": len(mdf),
            })

        summary = pd.DataFrame(rows)
        summary.to_csv(SUMMARY_CSV, index=False)
        return summary

    @staticmethod
    def print_summary(summary: pd.DataFrame):
        """打印格式化的汇总表。"""
        print("\n" + "=" * 80)
        print("  EVALUATION RESULTS SUMMARY")
        print("=" * 80)
        print(summary.to_string(index=False))
        print("=" * 80)


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Optical Network RCA Evaluation"
    )
    parser.add_argument(
        "--dataset", default="test_scenarios.json",
        help="Path to test scenario JSON",
    )
    parser.add_argument(
        "--num", type=int, default=100,
        help="Number of scenarios to evaluate (default: 100)",
    )
    parser.add_argument(
        "--methods", nargs="+", default=METHODS, choices=METHODS,
        help="Methods to evaluate",
    )
    parser.add_argument(
        "--model", default="qwen-plus",
        help="LLM model name (default: qwen-plus)",
    )
    parser.add_argument(
        "--delay", type=float, default=1.0,
        help="Delay between API calls in seconds (default: 1.0)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from existing partial results",
    )
    parser.add_argument(
        "--api-key", default=None,
        help="API key (defaults to DASHSCOPE_API_KEY env var)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Optical Network RCA - Evaluation Pipeline")
    print("=" * 60)
    print(f"  Dataset   : {args.dataset}")
    print(f"  Scenarios : {args.num}")
    print(f"  Methods   : {', '.join(args.methods)}")
    print(f"  Model     : {args.model}")
    print(f"  Resume    : {args.resume}")
    print("=" * 60)

    evaluator = Evaluator(
        dataset_path=args.dataset,
        api_key=args.api_key,
        model=args.model,
    )

    df = evaluator.run_evaluation(
        num_scenarios=args.num,
        methods=args.methods,
        resume=args.resume,
        delay=args.delay,
    )

    if not df.empty:
        summary = Evaluator.compute_summary(df)
        Evaluator.print_summary(summary)
        print(f"\nDetailed results: {DETAILED_CSV}")
        print(f"Summary results:  {SUMMARY_CSV}")
        print(f"LLM traces:       {TRACES_DIR}/")


if __name__ == "__main__":
    main()
