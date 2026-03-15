"""
simulator.py - 光网络故障仿真模块

构建 NSFNET 14 节点光网络拓扑，在拓扑上随机建立光通道 (Lightpath)，
注入随机故障（光纤断裂 / 节点宕机），生成带时间戳的级联告警风暴日志，
最终输出包含 100 个不同故障场景的 JSON 测试集。
"""

import json
import random
import networkx as nx
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional, Any
from pathlib import Path

# ---------------------------------------------------------------------------
# NSFNET 14 节点拓扑常量
# ---------------------------------------------------------------------------

NSFNET_NODE_NAMES: Dict[int, str] = {
    0: "WA-Seattle",
    1: "CA-PaloAlto",
    2: "CA-SanDiego",
    3: "UT-SaltLakeCity",
    4: "CO-Boulder",
    5: "TX-Houston",
    6: "NE-Lincoln",
    7: "IL-Champaign",
    8: "PA-Pittsburgh",
    9: "GA-Atlanta",
    10: "MI-AnnArbor",
    11: "NY-Ithaca",
    12: "NJ-Princeton",
    13: "DC-CollegePark",
}

NSFNET_EDGES: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (0, 7),
    (1, 2), (1, 3),
    (2, 5),
    (3, 4), (3, 10),
    (4, 5), (4, 6),
    (5, 9), (5, 13),
    (6, 7),
    (7, 8),
    (8, 9), (8, 11), (8, 12),
    (10, 11), (10, 13),
    (11, 12),
    (12, 13),
]

# ---------------------------------------------------------------------------
# 仿真器
# ---------------------------------------------------------------------------


class OpticalNetworkSimulator:
    """光网络故障仿真器

    职责:
      1. 构建 NSFNET 14 节点拓扑
      2. 在拓扑上生成随机光通道 (Lightpath)
      3. 注入故障 → 生成级联告警
      4. 组装为可评测的 JSON 数据集
    """

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.topology = self._build_nsfnet()

    # ---- 拓扑构建 --------------------------------------------------------

    def _build_nsfnet(self) -> nx.Graph:
        """构建 NSFNET 14 节点光网络拓扑，边权为随机光纤距离 (km)。"""
        G = nx.Graph()
        for nid, name in NSFNET_NODE_NAMES.items():
            G.add_node(nid, name=name)
        for u, v in NSFNET_EDGES:
            G.add_edge(u, v, distance_km=self.rng.randint(500, 3000))
        return G

    # ---- 光通道生成 -------------------------------------------------------

    def generate_lightpaths(self, num_lightpaths: int = 40) -> List[Dict]:
        """在拓扑上随机建立光通道，采用最短路径路由。"""
        nodes = list(self.topology.nodes())
        lightpaths: List[Dict] = []
        for lp_id in range(num_lightpaths):
            src, dst = self.rng.sample(nodes, 2)
            path = nx.shortest_path(
                self.topology, src, dst, weight="distance_km"
            )
            edges = [(path[i], path[i + 1]) for i in range(len(path) - 1)]
            lightpaths.append({
                "lightpath_id": lp_id,
                "source": src,
                "destination": dst,
                "path_nodes": path,
                "path_edges": edges,
                "wavelength": f"λ{(lp_id % 40) + 1}",
                "bandwidth": self.rng.choice(["10G", "40G", "100G"]),
            })
        return lightpaths

    # ---- 受影响光通道查找 --------------------------------------------------

    @staticmethod
    def _affected_by_edge(
        lightpaths: List[Dict], fault_edge: Tuple[int, int]
    ) -> List[Dict]:
        """返回所有经过 fault_edge 的光通道。"""
        u, v = fault_edge
        return [
            lp for lp in lightpaths
            if any(
                (e[0] == u and e[1] == v) or (e[0] == v and e[1] == u)
                for e in lp["path_edges"]
            )
        ]

    @staticmethod
    def _affected_by_node(
        lightpaths: List[Dict], fault_node: int
    ) -> List[Dict]:
        """返回所有经过 fault_node 的光通道。"""
        return [lp for lp in lightpaths if fault_node in lp["path_nodes"]]

    # ---- 告警生成辅助 -----------------------------------------------------

    def _make_alarm(
        self,
        alarm_id: int,
        base_time: datetime,
        delay_ms: int,
        node_id: int,
        alarm_type: str,
        severity: str,
        description: str,
        lp_ids: List[int],
    ) -> Dict:
        return {
            "alarm_id": alarm_id,
            "timestamp": (
                base_time + timedelta(milliseconds=delay_ms)
            ).isoformat(timespec="milliseconds"),
            "node_id": node_id,
            "node_name": NSFNET_NODE_NAMES[node_id],
            "alarm_type": alarm_type,
            "severity": severity,
            "description": description,
            "related_lightpath_ids": lp_ids,
        }

    # ---- 光纤断裂告警 -----------------------------------------------------

    def _fiber_cut_alarms(
        self,
        fault_edge: Tuple[int, int],
        affected_lps: List[Dict],
        base_time: datetime,
    ) -> List[Dict]:
        """
        光纤断裂的级联告警传播模型:
          Phase 1  (0-50 ms)   : 断裂点两端节点 → LOS (Loss of Signal)
          Phase 2  (50-200 ms) : 同两端节点 → OPR-ABNORMAL (光功率异常)
          Phase 3  (100-500 ms): 受影响光通道下游节点 → AIS (告警指示信号)
          Phase 4  (500-1500 ms): 受影响光通道终端节点 → R-LOF (远端帧丢失)
        """
        u, v = fault_edge
        alarms: List[Dict] = []
        aid = 0

        def related(node: int) -> List[int]:
            return [
                lp["lightpath_id"]
                for lp in affected_lps
                if node in lp["path_nodes"]
            ]

        # Phase 1: LOS — 断裂两端
        for node, remote in [(u, v), (v, u)]:
            alarms.append(self._make_alarm(
                aid, base_time, self.rng.randint(0, 50),
                node, "LOS", "Critical",
                f"Loss of Signal on port toward Node-{remote} "
                f"({NSFNET_NODE_NAMES[remote]})",
                related(node),
            ))
            aid += 1

        # Phase 2: OPR-ABNORMAL — 光功率异常
        for node, remote in [(u, v), (v, u)]:
            alarms.append(self._make_alarm(
                aid, base_time, self.rng.randint(50, 200),
                node, "OPR-ABNORMAL", "Major",
                f"Optical power abnormal on link toward Node-{remote} "
                f"({NSFNET_NODE_NAMES[remote]})",
                related(node),
            ))
            aid += 1

        # Phase 3: AIS — 下游传播
        for lp in affected_lps:
            path = lp["path_nodes"]
            for i in range(len(path) - 1):
                e = (path[i], path[i + 1])
                if {e[0], e[1]} == {u, v}:
                    # 断裂点之后的节点（跳过已在 Phase 1 处理的邻接节点）
                    downstream = path[i + 2:]
                    for j, node in enumerate(downstream):
                        alarms.append(self._make_alarm(
                            aid, base_time,
                            self.rng.randint(100 + j * 50, 500 + j * 100),
                            node, "AIS", "Major",
                            f"Alarm Indication Signal from upstream, "
                            f"lightpath LP-{lp['lightpath_id']}",
                            [lp["lightpath_id"]],
                        ))
                        aid += 1
                    break

        # Phase 4: R-LOF — 远端帧丢失（目的节点）
        for lp in affected_lps:
            dst = lp["destination"]
            if dst not in (u, v):
                alarms.append(self._make_alarm(
                    aid, base_time, self.rng.randint(500, 1500),
                    dst, "R-LOF", "Minor",
                    f"Remote Loss of Frame on lightpath LP-{lp['lightpath_id']}",
                    [lp["lightpath_id"]],
                ))
                aid += 1

        alarms.sort(key=lambda a: a["timestamp"])
        return alarms

    # ---- 节点宕机告警 -----------------------------------------------------

    def _node_failure_alarms(
        self,
        fault_node: int,
        affected_lps: List[Dict],
        base_time: datetime,
    ) -> List[Dict]:
        """
        节点宕机的级联告警传播模型:
          Phase 1  (0 ms)      : 故障节点 → POWER-FAIL
          Phase 2  (10-100 ms) : 所有邻居节点 → LOS
          Phase 3  (100-500 ms): 受影响光通道下游节点 → AIS
        """
        alarms: List[Dict] = []
        aid = 0
        all_lp_ids = [lp["lightpath_id"] for lp in affected_lps]

        # Phase 1: POWER-FAIL
        alarms.append(self._make_alarm(
            aid, base_time, 0,
            fault_node, "POWER-FAIL", "Critical",
            f"Equipment power failure at Node-{fault_node} "
            f"({NSFNET_NODE_NAMES[fault_node]})",
            all_lp_ids,
        ))
        aid += 1

        # Phase 2: 邻居节点 LOS
        for nb in self.topology.neighbors(fault_node):
            rel = [
                lp["lightpath_id"]
                for lp in affected_lps
                if nb in lp["path_nodes"]
            ]
            alarms.append(self._make_alarm(
                aid, base_time, self.rng.randint(10, 100),
                nb, "LOS", "Critical",
                f"Loss of Signal on port toward Node-{fault_node} "
                f"({NSFNET_NODE_NAMES[fault_node]})",
                rel,
            ))
            aid += 1

        # Phase 3: 下游 AIS
        for lp in affected_lps:
            path = lp["path_nodes"]
            if fault_node not in path:
                continue
            idx = path.index(fault_node)
            downstream = path[idx + 2:]
            for j, node in enumerate(downstream):
                alarms.append(self._make_alarm(
                    aid, base_time,
                    self.rng.randint(100 + j * 50, 500 + j * 100),
                    node, "AIS", "Major",
                    f"Alarm Indication Signal from upstream, "
                    f"lightpath LP-{lp['lightpath_id']}",
                    [lp["lightpath_id"]],
                ))
                aid += 1

        alarms.sort(key=lambda a: a["timestamp"])
        return alarms

    # ---- 故障目标选择 -----------------------------------------------------

    def _pick_fiber_cut(self, lightpaths: List[Dict]) -> Tuple[int, int]:
        """随机选择一条被光通道覆盖的边作为断裂点。"""
        edges = list(NSFNET_EDGES)
        self.rng.shuffle(edges)
        for e in edges:
            if self._affected_by_edge(lightpaths, e):
                return (min(e), max(e))
        return (min(edges[0]), max(edges[0]))

    def _pick_node_failure(self, lightpaths: List[Dict]) -> int:
        """随机选择一个被光通道覆盖的节点作为宕机目标。"""
        nodes = list(self.topology.nodes())
        self.rng.shuffle(nodes)
        for n in nodes:
            if self._affected_by_node(lightpaths, n):
                return n
        return nodes[0]

    # ---- 场景组装 ---------------------------------------------------------

    def generate_scenario(
        self,
        scenario_id: int,
        lightpaths: List[Dict],
        fault_type: str = "fiber_cut",
        base_time: Optional[datetime] = None,
    ) -> Dict:
        """生成单个故障场景（含告警与 ground truth）。"""
        if base_time is None:
            base_time = datetime(2026, 3, 15, 10, 0, 0) + timedelta(
                minutes=scenario_id
            )

        if fault_type == "fiber_cut":
            edge = self._pick_fiber_cut(lightpaths)
            affected = self._affected_by_edge(lightpaths, edge)
            alarms = self._fiber_cut_alarms(edge, affected, base_time)
            ground_truth = {
                "root_cause_type": "fiber_cut",
                "fault_edge": list(edge),
                "description": (
                    f"Fiber cut between Node-{edge[0]} "
                    f"({NSFNET_NODE_NAMES[edge[0]]}) and Node-{edge[1]} "
                    f"({NSFNET_NODE_NAMES[edge[1]]})"
                ),
            }
        else:
            node = self._pick_node_failure(lightpaths)
            affected = self._affected_by_node(lightpaths, node)
            alarms = self._node_failure_alarms(node, affected, base_time)
            ground_truth = {
                "root_cause_type": "node_failure",
                "fault_node": node,
                "description": (
                    f"Node failure at Node-{node} "
                    f"({NSFNET_NODE_NAMES[node]})"
                ),
            }

        return {
            "scenario_id": scenario_id,
            "fault_type": fault_type,
            "ground_truth": ground_truth,
            "num_affected_lightpaths": len(affected),
            "affected_lightpath_ids": [
                lp["lightpath_id"] for lp in affected
            ],
            "alarms": alarms,
            "num_alarms": len(alarms),
            "lightpaths": lightpaths,
        }

    # ---- 数据集生成 -------------------------------------------------------

    def generate_test_dataset(
        self,
        num_scenarios: int = 100,
        num_lightpaths: int = 40,
        fiber_cut_ratio: float = 0.8,
    ) -> Dict:
        """
        生成完整测试数据集。

        Args:
            num_scenarios:    场景总数
            num_lightpaths:   每个场景的光通道条数
            fiber_cut_ratio:  光纤断裂故障占比（其余为节点宕机）
        """
        num_fc = int(num_scenarios * fiber_cut_ratio)
        scenarios: List[Dict] = []

        for i in range(num_scenarios):
            lps = self.generate_lightpaths(num_lightpaths)
            ft = "fiber_cut" if i < num_fc else "node_failure"
            scenarios.append(self.generate_scenario(i, lps, ft))

        return {
            "metadata": {
                "topology_name": "NSFNET-14",
                "num_nodes": self.topology.number_of_nodes(),
                "num_edges": self.topology.number_of_edges(),
                "num_scenarios": num_scenarios,
                "num_lightpaths_per_scenario": num_lightpaths,
                "fiber_cut_scenarios": num_fc,
                "node_failure_scenarios": num_scenarios - num_fc,
                "generated_at": datetime.now().isoformat(),
            },
            "topology": {
                "nodes": [
                    {"id": n, "name": NSFNET_NODE_NAMES[n]}
                    for n in self.topology.nodes()
                ],
                "edges": [
                    {
                        "source": u,
                        "target": v,
                        "distance_km": d["distance_km"],
                    }
                    for u, v, d in self.topology.edges(data=True)
                ],
            },
            "scenarios": scenarios,
        }

    # ---- 工具方法 ---------------------------------------------------------

    @staticmethod
    def format_alarms_as_text(alarms: List[Dict]) -> str:
        """将告警列表格式化为运维人员可读的文本（含完整描述，工具返回用）。"""
        lines = []
        for a in alarms:
            lines.append(
                f"[{a['timestamp']}] Node-{a['node_id']} "
                f"({a['node_name']}) | {a['severity']} | "
                f"{a['alarm_type']} | {a['description']}"
            )
        return "\n".join(lines)

    @staticmethod
    def format_alarms_for_llm(alarms: List[Dict]) -> str:
        """
        简化告警文本（隐去拓扑方向信息），用于 LLM prompt 输入。

        真实 NMS 告警只显示本节点端口事件，不会直接暴露对端节点。
        运维人员需要主动查询 NMS 拓扑数据库才能得知端口对端信息。
        """
        import re as _re
        lines = []
        for a in alarms:
            desc = a["description"]
            desc = _re.sub(
                r"( on port| on link) toward Node-\d+ \([^)]+\)", "", desc
            )
            desc = _re.sub(
                r" at Node-\d+ \([^)]+\)", "", desc
            )
            lines.append(
                f"[{a['timestamp']}] Node-{a['node_id']} "
                f"({a['node_name']}) | {a['severity']} | "
                f"{a['alarm_type']} | {desc}"
            )
        return "\n".join(lines)

    @staticmethod
    def save_dataset(dataset: Dict, filepath: str = "test_scenarios.json"):
        """将数据集保存为 JSON 文件。"""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)
        meta = dataset["metadata"]
        total_alarms = sum(
            s["num_alarms"] for s in dataset["scenarios"]
        )
        print(f"数据集已保存: {filepath}")
        print(
            f"  场景总数: {meta['num_scenarios']}  "
            f"(光纤断裂: {meta['fiber_cut_scenarios']}, "
            f"节点宕机: {meta['node_failure_scenarios']})"
        )
        print(f"  总告警数: {total_alarms}")


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  光网络故障仿真器 — NSFNET 14 节点拓扑")
    print("=" * 60)

    sim = OpticalNetworkSimulator(seed=42)
    topo = sim.topology
    print(
        f"\n拓扑: {topo.number_of_nodes()} 节点, "
        f"{topo.number_of_edges()} 条光纤链路"
    )

    print("\n正在生成 100 个故障场景 ...")
    dataset = sim.generate_test_dataset(
        num_scenarios=100,
        num_lightpaths=40,
        fiber_cut_ratio=0.8,
    )
    sim.save_dataset(dataset, "test_scenarios.json")

    # 打印一个示例场景
    s = dataset["scenarios"][0]
    print(f"\n{'─' * 50}")
    print(f"示例场景 #{s['scenario_id']}")
    print(f"  故障类型  : {s['fault_type']}")
    print(f"  根因      : {s['ground_truth']['description']}")
    print(f"  受影响光通道: {s['num_affected_lightpaths']} 条")
    print(f"  告警总数  : {s['num_alarms']}")
    print(f"\n  前 5 条告警:")
    print(
        "  "
        + sim.format_alarms_as_text(s["alarms"][:5]).replace("\n", "\n  ")
    )


if __name__ == "__main__":
    main()
