"""
knowledge_base.py - 运维知识库 (RAG) 模块

硬编码光通信故障处理规则文本，使用 TF-IDF 实现轻量级文本检索函数
query_manual(query_str)，为 LLM 提供领域知识增强。
"""

from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# 光网络运维知识条目
# ---------------------------------------------------------------------------

KNOWLEDGE_ENTRIES: List[dict] = [
    {
        "id": "KB-001",
        "title": "LOS Alarm Diagnosis",
        "content": (
            "LOS (Loss of Signal) is the most critical alarm in optical networks. "
            "It indicates a complete loss of the incoming optical signal at a receiver port. "
            "Common causes: (1) Fiber cut between the reporting node and the upstream node; "
            "(2) Upstream transmitter failure; (3) Connector contamination or damage. "
            "Diagnosis rule: If TWO adjacent nodes both report LOS alarms pointing at each other, "
            "it strongly indicates a fiber cut on the link between them."
        ),
    },
    {
        "id": "KB-002",
        "title": "AIS Alarm Interpretation",
        "content": (
            "AIS (Alarm Indication Signal) is a DOWNSTREAM-propagated maintenance signal. "
            "When a node detects a fault (e.g., LOS), it inserts AIS into the outgoing signal "
            "to inform downstream nodes. AIS is NOT a root cause — it is a secondary alarm. "
            "Diagnosis rule: Trace the AIS backward toward its source to find the original "
            "LOS or equipment failure that triggered it. The node reporting the earliest LOS "
            "is closest to the actual fault location."
        ),
    },
    {
        "id": "KB-003",
        "title": "OPR-ABNORMAL Alarm Diagnosis",
        "content": (
            "OPR-ABNORMAL (Optical Power Received Abnormal) indicates the received optical "
            "power has deviated significantly from normal levels. This alarm often co-occurs "
            "with LOS during a fiber cut event. It may also appear independently due to fiber "
            "bending, dirty connectors, or gradual fiber degradation. When OPR-ABNORMAL and "
            "LOS appear together on the same node, it confirms a severe signal interruption "
            "on that port rather than a gradual degradation."
        ),
    },
    {
        "id": "KB-004",
        "title": "R-LOF Alarm Interpretation",
        "content": (
            "R-LOF (Remote Loss of Frame) indicates that the far-end node has lost frame "
            "synchronization. In the context of a fiber cut, R-LOF typically appears at "
            "lightpath destination nodes as a tertiary alarm, arriving after AIS. "
            "R-LOF is a downstream cascading alarm and should NOT be treated as a root cause. "
            "Always look for the corresponding LOS alarms at upstream nodes."
        ),
    },
    {
        "id": "KB-005",
        "title": "POWER-FAIL Alarm Diagnosis",
        "content": (
            "POWER-FAIL indicates a complete equipment power failure at a node. "
            "When a node experiences POWER-FAIL, ALL its connected links lose signal, "
            "causing LOS alarms at ALL neighbor nodes simultaneously. "
            "Diagnosis rule: If a single node reports POWER-FAIL and all its physical "
            "neighbors report LOS alarms pointing toward that node, the root cause is "
            "a node equipment failure (not a fiber cut)."
        ),
    },
    {
        "id": "KB-006",
        "title": "Fiber Cut Fault Pattern",
        "content": (
            "A fiber cut is a physical break in an optical fiber link. "
            "Characteristic alarm pattern: (1) Both endpoint nodes of the cut link report "
            "LOS + OPR-ABNORMAL within milliseconds; (2) All lightpaths traversing the cut "
            "link are disrupted; (3) Downstream nodes along affected lightpaths report AIS; "
            "(4) Destination nodes may report R-LOF. "
            "Key differentiator from node failure: Only TWO nodes show LOS, and they point "
            "at each other — rather than multiple nodes all pointing at one central node."
        ),
    },
    {
        "id": "KB-007",
        "title": "Node Failure Fault Pattern",
        "content": (
            "A node failure (equipment outage) causes all ports on the failed node to go dark. "
            "Characteristic alarm pattern: (1) The failed node reports POWER-FAIL; "
            "(2) ALL physical neighbors report LOS on their ports facing the failed node; "
            "(3) Downstream AIS alarms propagate along all affected lightpaths. "
            "Key differentiator from fiber cut: Multiple nodes (all neighbors of the failed "
            "node) show LOS alarms, all pointing toward the same central node."
        ),
    },
    {
        "id": "KB-008",
        "title": "Alarm Storm Triage Procedure",
        "content": (
            "During an alarm storm (many alarms arriving simultaneously), follow this "
            "triage procedure: (1) Filter for Critical-severity alarms first (LOS, POWER-FAIL); "
            "(2) Identify nodes with the earliest timestamps — they are closest to the fault; "
            "(3) Ignore AIS and R-LOF during initial triage as they are cascading effects; "
            "(4) Check if the Critical alarms form a pattern: mutual LOS between two neighbors "
            "suggests fiber cut; multiple LOS pointing at one node suggests node failure."
        ),
    },
    {
        "id": "KB-009",
        "title": "Topology-Based Fault Localization",
        "content": (
            "Network topology is essential for fault localization. Key principles: "
            "(1) In a fiber cut, the two nodes at the endpoints of the cut link are the ONLY "
            "nodes that generate primary LOS alarms — all others are cascading; "
            "(2) Checking neighbor relationships helps confirm: if Node-A has LOS pointing at "
            "Node-B and Node-B has LOS pointing at Node-A, the fiber between A and B is cut; "
            "(3) Counting the number of nodes reporting LOS helps distinguish fiber cut (2 nodes) "
            "from node failure (multiple neighbor nodes, typically 2-4)."
        ),
    },
    {
        "id": "KB-010",
        "title": "Cascading Alarm Identification",
        "content": (
            "Cascading alarms are secondary or tertiary alarms triggered by a root cause event. "
            "In optical networks, the cascade sequence is: "
            "Root cause event → LOS (at fault point) → OPR-ABNORMAL (same nodes) → "
            "AIS (downstream nodes) → R-LOF (far-end destination nodes). "
            "To find the root cause, work backward: R-LOF ← AIS ← LOS. "
            "The nodes reporting LOS (not AIS or R-LOF) are at or adjacent to the fault."
        ),
    },
    {
        "id": "KB-011",
        "title": "Alarm Timestamp Analysis",
        "content": (
            "Alarm timestamps provide important diagnostic clues. In a fault event: "
            "(1) LOS alarms at the fault point appear first (within 0-50ms of the event); "
            "(2) OPR-ABNORMAL follows at the same nodes (50-200ms); "
            "(3) AIS reaches downstream nodes with increasing delay (100-500ms); "
            "(4) R-LOF at far-end nodes arrives last (500-1500ms). "
            "The earliest alarms are always the most relevant to root cause identification."
        ),
    },
    {
        "id": "KB-012",
        "title": "DWDM Fault Impact Analysis",
        "content": (
            "In DWDM (Dense Wavelength Division Multiplexing) optical networks, a single "
            "fiber carries multiple wavelength channels (lightpaths). A fiber cut disrupts ALL "
            "wavelengths/lightpaths on that fiber simultaneously. This means a single fiber cut "
            "can generate alarms related to many different lightpaths, all sharing the same "
            "root cause. Grouping alarms by the link they reference (rather than by lightpath) "
            "helps cut through the noise of an alarm storm."
        ),
    },
]


class KnowledgeBase:
    """基于 TF-IDF 的轻量级运维知识检索引擎"""

    def __init__(self):
        self._docs = [e["content"] for e in KNOWLEDGE_ENTRIES]
        self._titles = [e["title"] for e in KNOWLEDGE_ENTRIES]
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._tfidf_matrix = self._vectorizer.fit_transform(self._docs)

    def query_manual(self, query_str: str, top_k: int = 3) -> str:
        """
        检索与查询最相关的 top_k 条知识，返回拼接后的文本。

        Args:
            query_str: 查询文本（可以是告警描述或问题）
            top_k:     返回条目数

        Returns:
            格式化的知识文本（可直接嵌入 LLM prompt）
        """
        query_vec = self._vectorizer.transform([query_str])
        scores = cosine_similarity(query_vec, self._tfidf_matrix).flatten()
        ranked_idx = scores.argsort()[::-1][:top_k]

        parts: List[str] = []
        for rank, idx in enumerate(ranked_idx, 1):
            parts.append(
                f"[{rank}] {self._titles[idx]}\n{self._docs[idx]}"
            )
        return "\n\n".join(parts)

    def query_manual_with_scores(
        self, query_str: str, top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """带相似度分数的检索（用于调试和分析）。"""
        query_vec = self._vectorizer.transform([query_str])
        scores = cosine_similarity(query_vec, self._tfidf_matrix).flatten()
        ranked_idx = scores.argsort()[::-1][:top_k]
        return [
            (f"{self._titles[idx]}: {self._docs[idx]}", float(scores[idx]))
            for idx in ranked_idx
        ]


# ---------------------------------------------------------------------------
# 自测
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    kb = KnowledgeBase()
    test_queries = [
        "LOS alarm detected on multiple nodes",
        "Node power failure with neighbor alarms",
        "How to identify the root cause in alarm storm",
    ]
    for q in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {q}")
        print("-" * 60)
        print(kb.query_manual(q, top_k=2))
