"""
`illustrated_agents` —— 《图解 AI Agent》中文注释版核心教学框架（TinyAgent）。

架构理解（Agent = Model + Harness）：
- `LLM` / `Response`（llm.py）：模型推理接口封装，连接本地 Ollama / llama.cpp 或云端 OpenAI 兼容端点。
- `Memory` 及其子类（memory.py）：管理上下文窗口预算（全量对话、截断、摘要压缩、RAG 长期记忆与多模态图像消息）。
- `Tools` / `NativeTools` / `Skills`（tools.py）与 `MCPTools`（mcp.py）：把外部动作与领域规程（SKILL.md）暴露给模型，并在执行侧落实人在回路审批。
- `ReAct` / `NativeReAct` / `PlanAndSolve` / `Reflexion`（planning.py）：驱动“推理 → 行动 → 观察”多步自主循环与自我纠错。
- `Trajectory` / `Step`（trajectory.py）：完整记录中间步骤与 Token 消耗，支撑轨迹级评估与排障。
- `TinyAgent`（agent.py）：不足百行的核心 Harness 调度器，将上述模块组装为可运行的完整 Agent。
"""

from .agent import TinyAgent
from .llm import LLM, Response
from .memory import Memory
from .planning import ReAct, NativeReAct
from .tools import Tools, NativeTools, Skills
from .display import Display
from .trajectory import Trajectory, Step

__all__ = [
    "TinyAgent",
    "LLM",
    "Response",
    "Memory",
    "ReAct",
    "NativeReAct",
    "Tools",
    "NativeTools",
    "Skills",
    "Display",
    "Trajectory",
    "Step",
]
