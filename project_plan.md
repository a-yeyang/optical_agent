【角色设定】
你现在是一位顶级的 Python 资深工程师和 AI 学术研究员。我们的目标是开发一套完整的代码框架，用于发表 2026 年 CCF-B 类学术会议（如 CIKM 或 EMNLP）的论文。

【论文选题背景】
题目暂定：《Topology-Aware LLM Agents for Zero-Shot Root Cause Analysis in Optical Networks》。
痛点：光网络发生光纤断裂等故障时，会引发海量级联告警。传统 AI 需大量标注数据。
创新点：我们提出一个拓扑感知智能体（Agent），它不需要训练（Zero-shot），通过调用“拓扑探测工具（Tools）”和查询“运维知识库（RAG）”，自动推理出根因故障节点。

【实验设计与数据来源】
我们没有物理设备和真实企业数据（为避免版权和涉密问题），因此必须通过代码严谨地仿真数据。

数据生成逻辑：使用 NetworkX 库构建经典光网络拓扑（如 14 节点的 NSFNET）。在拓扑上随机生成 N 条光束路径（Lightpaths）。当我们模拟断开一条边（光纤断裂）时，所有经过该边的 Lightpaths 都会中断，其两端节点会产生告警日志（如 "LOS - Loss of Signal"）。这就是我们的测试集。

实验设置（要跑的基线 Baseline）：

Baseline 1 (Pure LLM)：直接把一堆杂乱的告警日志喂给 LLM，问它哪里坏了。

Baseline 2 (LLM + RAG)：LLM 结合检索到的运维手册知识，但不给网络拓扑图。

Ours (Agent: LLM + RAG + Topology Tools)：LLM 既有手册知识，又能主动调用代码函数（如 get_neighbors(node)）去梳理告警来源。

评估指标 (Metrics)：故障根因定位的准确率 (Accuracy)、平均排查步数 (Average Steps)、API 调用开销。

【系统模块架构需求】
请按模块化、高内聚低耦合的原则编写 Python 代码。项目结构如下：

simulator.py (环境与数据模块)

功能：生成 NSFNET 拓扑，建立业务路径，注入随机故障（断纤/节点宕机），并生成附带时间戳和节点 ID 的“告警风暴”日志。

输出：一个包含 100 个不同故障场景及其对应告警日志的 JSON 测试集。

knowledge_base.py (RAG 模块)

功能：模拟一个极简的本地向量库。我们不需要真正解析复杂的 PDF，为了确保代码稳定运行，直接在代码里硬编码（Hardcode）几段光通信故障处理规则的文本（例如：“LOS 告警通常意味着上游光功率丢失”），使用轻量级的本地 embedding（或 TF-IDF）实现文本检索函数 query_manual(query_str)。

agent_tools.py (工具模块)

功能：封装供 LLM 调用的函数。例如：check_node_alarms(node_id)（检查某节点当前告警）、get_topology_neighbors(node_id)（获取节点的物理邻居）。

agent_core.py (智能体大脑)

功能：使用 OpenAI API (或兼容的 DeepSeek/通义千问 API)。实现一个简单的 ReAct（Reasoning and Acting）循环。让大模型思考、调用工具、观察结果、得出结论。

evaluator.py (评测与主函数)

功能：加载 simulator.py 生成的 100 个测试场景，分别用三种 Baseline 方法跑一遍，计算 Accuracy 并将结果保存为 CSV，方便后续画论文图表。

【开发步骤指引（极其重要）】
为了保证代码质量，绝对不要一次性输出所有代码。请严格按照以下顺序与我交互：

Step 1: 首先只编写 simulator.py，确保网络图和告警逻辑符合通信常识（光纤断裂会导致两端节点及下游产生告警）。写完后停下来，让我测试。

Step 2: 测试通过后，再编写 agent_tools.py 和 knowledge_base.py。

Step 3: 最后编写 agent_core.py 和 evaluator.py。

现在，请确认你是否理解了我们的学术目标和代码架构。如果理解，请直接开始 Step 1 的代码编写，给出 simulator.py 的完整代码，并告诉我需要 pip install 哪些依赖。


qwen大模型Key:  sk-fddb6ed215fb4e7c91fb379374ea3ae2

