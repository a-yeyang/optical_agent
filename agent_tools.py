"""
agent_tools.py - 智能体工具模块

封装供 LLM 调用的拓扑探测与告警查询函数，配合 OpenAI function-calling 协议。
每个 ScenarioToolkit 实例绑定一个具体的故障场景数据。
"""

import json
from typing import Dict, List, Any
from collections import Counter, defaultdict
import networkx as nx

from simulator import NSFNET_NODE_NAMES

# ---------------------------------------------------------------------------
# 工具定义 (OpenAI function-calling 格式)
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: List[Dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_alarm_summary",
            "description": (
                "Get a high-level summary of the current alarm storm: "
                "which nodes have alarms, alarm type distribution, and severity counts."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_node_alarms",
            "description": (
                "Check all alarms reported by a specific node. "
                "Returns alarm type, severity, timestamp, and description for each alarm."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {
                        "type": "integer",
                        "description": "The node ID to check (0-13)",
                    }
                },
                "required": ["node_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_topology_neighbors",
            "description": (
                "Get the physical neighbors of a node in the NSFNET topology. "
                "Returns the list of directly connected nodes (i.e., nodes linked by fiber)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {
                        "type": "integer",
                        "description": "The node ID to query (0-13)",
                    }
                },
                "required": ["node_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_link_status",
            "description": (
                "Check whether both endpoints of a specific fiber link have alarms. "
                "Helps determine if a fiber cut occurred on this link."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "node_a": {
                        "type": "integer",
                        "description": "First endpoint node ID",
                    },
                    "node_b": {
                        "type": "integer",
                        "description": "Second endpoint node ID",
                    },
                },
                "required": ["node_a", "node_b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_critical_alarms",
            "description": (
                "Get only the Critical-severity alarms (LOS, POWER-FAIL). "
                "These are the most relevant for root cause identification."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


class ScenarioToolkit:
    """
    场景专属工具包。

    封装当前故障场景的告警数据和拓扑信息，
    供 Agent 在 ReAct 循环中通过 function-calling 调用。
    """

    def __init__(self, topology: nx.Graph, alarms: List[Dict]):
        self.topology = topology
        self.alarms = alarms
        self._alarms_by_node: Dict[int, List[Dict]] = defaultdict(list)
        for a in alarms:
            self._alarms_by_node[a["node_id"]].append(a)

    # ---- 工具实现 ---------------------------------------------------------

    def get_alarm_summary(self) -> str:
        nodes_with_alarms = sorted(self._alarms_by_node.keys())
        type_counts = Counter(a["alarm_type"] for a in self.alarms)
        severity_counts = Counter(a["severity"] for a in self.alarms)

        lines = [
            f"Total alarms: {len(self.alarms)}",
            f"Nodes with alarms: {', '.join(f'Node-{n} ({NSFNET_NODE_NAMES[n]})' for n in nodes_with_alarms)}",
            f"Alarm types: {dict(type_counts)}",
            f"Severity distribution: {dict(severity_counts)}",
        ]

        lines.append("\nPer-node alarm counts:")
        for nid in nodes_with_alarms:
            node_types = Counter(
                a["alarm_type"] for a in self._alarms_by_node[nid]
            )
            lines.append(
                f"  Node-{nid} ({NSFNET_NODE_NAMES[nid]}): {dict(node_types)}"
            )
        return "\n".join(lines)

    def check_node_alarms(self, node_id: int) -> str:
        if node_id not in NSFNET_NODE_NAMES:
            return f"Error: Node-{node_id} does not exist. Valid range: 0-13."
        node_alarms = self._alarms_by_node.get(node_id, [])
        if not node_alarms:
            return f"Node-{node_id} ({NSFNET_NODE_NAMES[node_id]}): No alarms."
        lines = [
            f"Node-{node_id} ({NSFNET_NODE_NAMES[node_id]}) - "
            f"{len(node_alarms)} alarm(s):"
        ]
        for a in sorted(node_alarms, key=lambda x: x["timestamp"]):
            lines.append(
                f"  [{a['timestamp']}] {a['alarm_type']} | "
                f"{a['severity']} | {a['description']}"
            )
        return "\n".join(lines)

    def get_topology_neighbors(self, node_id: int) -> str:
        if node_id not in NSFNET_NODE_NAMES:
            return f"Error: Node-{node_id} does not exist. Valid range: 0-13."
        neighbors = sorted(self.topology.neighbors(node_id))
        nb_strs = [f"Node-{n} ({NSFNET_NODE_NAMES[n]})" for n in neighbors]
        return (
            f"Node-{node_id} ({NSFNET_NODE_NAMES[node_id]}) has "
            f"{len(neighbors)} neighbor(s): {', '.join(nb_strs)}"
        )

    def check_link_status(self, node_a: int, node_b: int) -> str:
        for nid in (node_a, node_b):
            if nid not in NSFNET_NODE_NAMES:
                return f"Error: Node-{nid} does not exist."
        if not self.topology.has_edge(node_a, node_b):
            return (
                f"No direct fiber link between Node-{node_a} and Node-{node_b}."
            )

        a_alarms = self._alarms_by_node.get(node_a, [])
        b_alarms = self._alarms_by_node.get(node_b, [])

        a_has_los = any(a["alarm_type"] == "LOS" for a in a_alarms)
        b_has_los = any(a["alarm_type"] == "LOS" for a in b_alarms)

        a_points_to_b = any(
            f"Node-{node_b}" in a["description"]
            for a in a_alarms
            if a["alarm_type"] == "LOS"
        )
        b_points_to_a = any(
            f"Node-{node_a}" in a["description"]
            for a in b_alarms
            if a["alarm_type"] == "LOS"
        )

        lines = [
            f"Link status: Node-{node_a} ({NSFNET_NODE_NAMES[node_a]}) "
            f"<-> Node-{node_b} ({NSFNET_NODE_NAMES[node_b]})",
            f"  Node-{node_a} has LOS: {a_has_los}"
            + (f" (pointing at Node-{node_b}: {a_points_to_b})" if a_has_los else ""),
            f"  Node-{node_b} has LOS: {b_has_los}"
            + (f" (pointing at Node-{node_a}: {b_points_to_a})" if b_has_los else ""),
        ]

        if a_points_to_b and b_points_to_a:
            lines.append(
                "  ** MUTUAL LOS DETECTED -- high probability of fiber cut on this link! **"
            )
        return "\n".join(lines)

    def get_critical_alarms(self) -> str:
        critical = [
            a for a in self.alarms if a["severity"] == "Critical"
        ]
        if not critical:
            return "No Critical-severity alarms found."
        lines = [f"Critical alarms ({len(critical)}):\n"]
        for a in sorted(critical, key=lambda x: x["timestamp"]):
            lines.append(
                f"  [{a['timestamp']}] Node-{a['node_id']} "
                f"({a['node_name']}) | {a['alarm_type']} | {a['description']}"
            )
        return "\n".join(lines)

    # ---- 工具调度 ---------------------------------------------------------

    def execute_tool(self, tool_name: str, arguments_json: str) -> str:
        """解析 function-calling 参数并执行对应工具。"""
        try:
            args = json.loads(arguments_json) if arguments_json else {}
        except json.JSONDecodeError:
            return f"Error: Invalid JSON arguments: {arguments_json}"

        dispatch = {
            "get_alarm_summary": lambda: self.get_alarm_summary(),
            "check_node_alarms": lambda: self.check_node_alarms(args["node_id"]),
            "get_topology_neighbors": lambda: self.get_topology_neighbors(args["node_id"]),
            "check_link_status": lambda: self.check_link_status(args["node_a"], args["node_b"]),
            "get_critical_alarms": lambda: self.get_critical_alarms(),
        }

        fn = dispatch.get(tool_name)
        if fn is None:
            return f"Error: Unknown tool '{tool_name}'."
        try:
            return fn()
        except KeyError as e:
            return f"Error: Missing required argument {e} for tool '{tool_name}'."
        except Exception as e:
            return f"Error executing '{tool_name}': {e}"

    @staticmethod
    def get_tool_definitions() -> List[Dict]:
        return TOOL_DEFINITIONS


# ---------------------------------------------------------------------------
# 自测
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json as _json
    from simulator import OpticalNetworkSimulator

    sim = OpticalNetworkSimulator(seed=42)
    lps = sim.generate_lightpaths(40)
    scenario = sim.generate_scenario(0, lps, "fiber_cut")

    toolkit = ScenarioToolkit(sim.topology, scenario["alarms"])

    print("=== Alarm Summary ===")
    print(toolkit.get_alarm_summary())
    print("\n=== Critical Alarms ===")
    print(toolkit.get_critical_alarms())
    print("\n=== Check Node 7 ===")
    print(toolkit.check_node_alarms(7))
    print("\n=== Neighbors of Node 7 ===")
    print(toolkit.get_topology_neighbors(7))
    print("\n=== Link Status 7-8 ===")
    print(toolkit.check_link_status(7, 8))
