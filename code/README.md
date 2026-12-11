# `TinyAgent` 中文注释配套代码库（`code/`）

本目录收录《图解 AI Agent》（`ai-agent-book`）全书配套的轻量级纯 Python 教学框架 **`TinyAgent`（`illustrated_agents`）** 及 **16 个按章拆解的中文注释 Jupyter Notebook**。

在设计上，我们特意避开了重型黑盒框架的多层封装，仅用标准库与清晰的模块化边界将 **`Agent = Model + Harness`** 逐章落地为可直接阅读、单步调试的 Python 代码，并为全部核心模块与 Notebook 补充了中文架构导读与行内注释。

---

## 一、核心模块与章节架构映射

```text
code/
├── pyproject.toml                         # 零核心依赖 Python 包配置（支持 pip install -e ./code）
├── src/illustrated_agents/                # TinyAgent 核心框架源码（含完整中文架构注释）
│   ├── agent.py                           # 核心 Harness 循环：组装上下文 → 模型推理 → 终止判定 → 工具执行与结果回填
│   ├── llm.py                             # 模型接口层：基于标准库请求 OpenAI 兼容端点，分离正文、思考链与工具调用
│   ├── trajectory.py                      # 轨迹记录器：留存每一步 THOUGHT / ACTION / OBSERVATION 与 Token 开销
│   ├── memory.py                          # 记忆与上下文工程：全量对话、截断、LLM 摘要压缩、向量 RAG 与多模态图像记忆
│   ├── tools.py                           # 工具与渐进式披露：Prompt 工具、原生 JSON Schema 反射、SKILL.md 按需激活、人工审批护栏
│   ├── mcp.py                             # MCP 客户端适配：通过 stdio 连接 MCP Server 动态发现并桥接外部工具
│   ├── planning.py                        # 规划与反思：Prompt ReAct、NativeReAct、PlanAndSolve 任务清单、Reflexion 周期纠偏
│   ├── toolbox.py                         # 内置工具集：工作区路径安全沙箱（防路径穿越）、文件读写检索、Python 子进程执行
│   ├── display.py & cli.py                # 终端交互界面：分层高亮展示思考、工具调用与观察结果的本地命令行编程助手
│   └── chapters/                          # 第 1～10 章渐进式快照（ch1.py .. ch10.py），直观对比每章新增能力
└── chapter01/ .. chapter10/               # 全书 16 个中文注释实战 Jupyter Notebooks（支持本地与 Google Colab 一键运行）
```

---

## 二、快速运行指南

### 1. 本地安装与启动终端编程 Agent

```bash
# 在仓库根目录以可编辑模式安装（含终端高亮与 MCP 扩展）
pip install -e "./code[terminal,mcp]"

# 先在本地通过 Ollama 拉取支持原生推理与原生工具调用的模型（如 Gemma 4 E4B），或接入任意 OpenAI 兼容服务
ollama pull gemma4:e4b

# 启动第 10 章完整形态的本地交互式终端编程 Agent
tinyagent --model gemma4:e4b --api_base http://localhost:11434/v1
```

若使用云端 OpenAI 兼容接口（如 OpenRouter）：

```bash
tinyagent --model google/gemma-4-31b-it --api_base https://openrouter.ai/api/v1 --api_key "$OPENROUTER_API_KEY"
```

### 2. 按章运行实战 Jupyter Notebook

| 章节 | Notebook 路径 | 核心动手实验内容 | Colab 直达 |
| :--- | :--- | :--- | :---: |
| **第 1 章** | [`chapter01/chapter01.ipynb`](./chapter01/chapter01.ipynb) | 从零搭建最小 `TinyAgent` 控制循环骨架 | [Colab ↗](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter01/chapter01.ipynb) |
| **第 2 章** | [`chapter02/chapter02.ipynb`](./chapter02/chapter02.ipynb) | 封装 OpenAI 兼容 `LLM` 客户端与 `Trajectory` 轨迹记录 | [Colab ↗](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter02/chapter02.ipynb) |
| **第 3 章** | [`chapter03/chapter03.ipynb`](./chapter03/chapter03.ipynb) | 思维链（CoT）、自洽性投票、Best-of-N 与原生推理对比 | [Colab ↗](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter03/chapter03.ipynb) |
| **第 4 章** | [`chapter04/chapter04.ipynb`](./chapter04/chapter04.ipynb)<br>[`chapter04/chapter04_short_term_memory.ipynb`](./chapter04/chapter04_short_term_memory.ipynb)<br>[`chapter04/chapter04_long_term_memory.ipynb`](./chapter04/chapter04_long_term_memory.ipynb) | 对话记忆挂载、滑动截断（`TrimmingMemory`）、LLM 摘要压缩（`SummarizationMemory`）与向量检索长期记忆（`RAGMemory`） | [Colab ↗](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter04/chapter04.ipynb) |
| **第 5 章** | [`chapter05/chapter05.ipynb`](./chapter05/chapter05.ipynb)<br>[`chapter05/chapter05_native_tool_calling.ipynb`](./chapter05/chapter05_native_tool_calling.ipynb)<br>[`chapter05/chapter05_mcp.ipynb`](./chapter05/chapter05_mcp.ipynb)<br>[`chapter05/chapter05_skills.ipynb`](./chapter05/chapter05_skills.ipynb) | Prompt JSON 工具解析、函数签名反射与原生工具调用、FastMCP 服务端/客户端通信、`SKILL.md` 渐进式披露加载 | [Colab ↗](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter05/chapter05.ipynb) |
| **第 6 章** | [`chapter06/chapter06.ipynb`](./chapter06/chapter06.ipynb)<br>[`chapter06/chapter06_native_react.ipynb`](./chapter06/chapter06_native_react.ipynb) | Prompt 版 ReAct 循环与基于原生推理+原生工具调用的 `NativeReAct` | [Colab ↗](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter06/chapter06_native_react.ipynb) |
| **第 7 章** | [`chapter07/chapter07.ipynb`](./chapter07/chapter07.ipynb) | 构建 `Evaluator`：精确匹配、程序化校验与 `LLM-as-a-Judge` 自动评测 | [Colab ↗](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter07/chapter07.ipynb) |
| **第 8 章** | [`chapter08/chapter08.ipynb`](./chapter08/chapter08.ipynb) | Agent-as-Tool 模式：编排器 Agent 调度数学与日期专职 Subagent | [Colab ↗](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter08/chapter08.ipynb) |
| **第 9 章** | [`chapter09/chapter09.ipynb`](./chapter09/chapter09.ipynb) | 多模态图像 Base64 编码与视觉感知 `TinyAgent` | [Colab ↗](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter09/chapter09.ipynb) |
| **第 10 章** | [`chapter10/chapter10.ipynb`](./chapter10/chapter10.ipynb) | 工作区文件读写检索、代码执行工具、人在回路审批与终端编程 Agent | [Colab ↗](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter10/chapter10.ipynb) |

---

## 三、参考与致谢

本目录代码基于 *An Illustrated Guide to AI Agents* 配套开源代码库（MIT License）重构整理，补充了中文架构拆解说明、行内注释与全套中文实验 Notebook。
