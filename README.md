<div align="center">

<img src="site/assets/cover-zh.png" alt="图解 AI Agent 封面" width="210" />

# 图解 AI Agent（`ai-agent-book`）

**从大语言模型到自主系统：AI Agent 底层原理、系统架构拆解与 `TinyAgent` 代码实现**

<p>
  <a href="https://xiongxuechun.github.io/ai-agent-book/"><img src="https://img.shields.io/badge/在线阅读站-中文排版与图谱工作台-9E3B24?style=flat-square" alt="在线阅读站" /></a>
  <a href="./chapters/README.md"><img src="https://img.shields.io/badge/全书章节-12篇中文Markdown-2B547E?style=flat-square" alt="全书章节 Markdown" /></a>
  <a href="./code/README.md"><img src="https://img.shields.io/badge/配套源码-TinyAgent中文注释与16个Notebook-1F6F50?style=flat-square" alt="TinyAgent 与 16 个 Notebook" /></a>
  <a href="./glossary.md"><img src="https://img.shields.io/badge/术语规范-核心术语与缩写速查表-5C5850?style=flat-square" alt="核心术语表" /></a>
</p>

<p>
  <a href="https://xiongxuechun.github.io/ai-agent-book/"><b>进入在线阅读站 ↗</b></a>
  &nbsp;·&nbsp;
  <a href="./chapters/01-introduction.md">从第 1 章开始阅读</a>
  &nbsp;·&nbsp;
  <a href="./chapters/README.md">全书章节目录</a>
  &nbsp;·&nbsp;
  <a href="./code/README.md">配套中文注释代码库</a>
  &nbsp;·&nbsp;
  <a href="./glossary.md">核心术语表</a>
</p>

</div>

---

## 项目概览：为什么做这套架构拆解与工程重构

大语言模型（LLM）本身是一个**无状态的文本生成函数**：给定一段输入 Token 序列，按概率自回归预测后续 Token。两次请求之间，它既不会主动保存状态，也无法直接读写本地文件、查询数据库或运行单元测试。

真正让模型具备自主推进复杂任务能力的，是围绕模型搭建的外围运行系统——**Agent Harness**：

> **`Agent = Model（推理大脑） + Agent Harness（记忆与上下文工程 · 工具与协议 · 规划反思循环 · 评估与权限边界）`**

本项目围绕这一核心工程主线，将 AI Agent 从底层原理到生产落地完整梳理为一套**图文与代码闭环的知识库**：

1. **系统化章节文档与在线阅读站**：完整覆盖从基础 LLM、推理大模型到专用代码 Agent 的 10 个核心技术章节（含前言与后记共 12 篇文档，配 329 幅原理解析图），支持 GitHub Markdown 直读与无干扰在线书卷式阅读。
2. **8 幅自绘中文系统架构图谱**：严格对齐各章技术脉络与统一术语规范，提炼全书关键机制（训练时 vs 测试时计算、记忆与上下文工程四步链路、MCP 与 Skills 三层渐进式披露、ReAct 控制闭环、`pass@k` 与 `pass^k` 可靠性评估、多 Agent 与多模态/代码 Agent 架构）。
3. **自托管中文架构注释版 `TinyAgent` 与 16 个实战 Notebook（[`code/`](./code/README.md)）**：摆脱重型黑盒框架依赖，用标准库纯 Python 逐章实现 `LLM`、`Memory`、`Tools`、`MCPClient`、`Skills`、`ReAct / NativeReAct`、自动评估器与本地终端代码 Agent，并为全部源码与实验 Notebook 补充了完整的中文架构拆解与行内注释。

<div align="center">
  <img src="site/assets/readme/01-book-anatomy.png" alt="AI Agent 与 Agent Harness 全局系统架构图" width="880" />
</div>

---

## 核心技术脉络与架构图解（第 1–10 章）

### 一、推理大脑的演进（第 1–3 章）：从预测下一个 Token 到测试时计算

> **阅读入口**：[第 1 章：引言](./chapters/01-introduction.md) · [第 2 章：大语言模型](./chapters/02-large-language-models.md) · [第 3 章：推理型大语言模型](./chapters/03-reasoning-llms.md) ｜ **配套代码**：[`ch1.py`](./code/src/illustrated_agents/chapters/ch1.py) · [`ch2.py`](./code/src/illustrated_agents/chapters/ch2.py) · [`chapter03.ipynb`](./code/chapter03/chapter03.ipynb)

并非所有业务场景都需要自治 Agent。**第 1 章**首先界定了**能动性（Agency）的连续光谱**：当执行步骤固定可预期时，确定性代码或预设工作流成本更低、稳定性更高；只有当任务路径依赖外部环境的动态反馈、模型必须自主决定下一步动作与终止时机时，才需要引入完整的 `Agent = Model + Agent Harness` 架构。

**第 2 章**剖析大语言模型的内部构造与训练流水线：文本经分词器映射为 Token，在 Transformer 解码器中通过自注意力机制建立上下文关联；工程上为降低长上下文推理的显存带宽瓶颈，注意力架构从标准多头注意力逐步演进至 **KV Cache**、**分组查询注意力（GQA）/ 多查询注意力（MQA）**、**多头潜在注意力（MLA）** 与 **DeepSeek 稀疏注意力（DSA）**，并结合 **混合专家模型（MoE）** 在扩大总参数容量的同时控制单 Token 激活开销；模型能力则经由预训练与后训练（监督微调 `SFT`、强化学习 `RL` / `RLVR` / `GRPO`）逐步成型。

**第 3 章**聚焦支撑复杂 Agent 决策的核心跃迁——算力投入重心从**训练时计算（Train-Time Compute）**转向**测试时计算（Test-Time Compute）**，并归纳为两条清晰的技术路径：

<div align="center">
  <img src="site/assets/readme/02-reasoning-scaling.png" alt="训练时计算向测试时计算的范式转移：基于验证器的搜索与修改提议分布" width="880" />
</div>

- **路径一：基于验证器的搜索（不改模型权重）**：通过思维链（`CoT`）、草稿链（`CoD`）或最少到最多提示（`LtM`）采样多条候选推理路径，再借助**自洽性（Self-Consistency）多数投票**，或引入**结果奖励模型（ORM）/ 过程奖励模型（PRM）**执行 **Best-of-N 采样**择优。
- **路径二：修改提议分布（将推理内化进权重）**：先用高质量推理轨迹做 `SFT`（如 `s1`），再通过**基于可验证奖励的强化学习（RLVR）**与 **GRPO**（如 `DeepSeek-R1-Zero` / `DeepSeek-R1`），仅凭数学答案或单测通过率等客观信号，驱动模型自主涌现出长思维链拆解、假设回溯与自我核查能力。

---

### 二、记忆与上下文工程（第 4 章）：管理有限的注意力预算

> **阅读入口**：[第 4 章：记忆与上下文工程](./chapters/04-memory.md) ｜ **配套代码**：[`memory.py`](./code/src/illustrated_agents/memory.py) · [`chapter04.ipynb`](./code/chapter04/chapter04.ipynb) · [`short_term_memory.ipynb`](./code/chapter04/chapter04_short_term_memory.ipynb) · [`long_term_memory.ipynb`](./code/chapter04/chapter04_long_term_memory.ipynb)

模型每次推理只能看到当前上下文窗口内的 Token。随着多轮对话、检索片段与工具返回日志不断累加，一味堆砌上下文不仅推高推理成本，更会稀释关键指令的注意力权重，触发“中间迷失”与上下文退化。**第 4 章**将 Agent 记忆拆解为**短期记忆**与**长期记忆**，并系统提炼了**上下文工程（Context Engineering）**的四步优化链路：

<div align="center">
  <img src="site/assets/readme/03-memory-context.png" alt="Agent 短期与长期记忆体系及上下文工程四步优化链路" width="880" />
</div>

- **短期记忆（对话记忆）**：直接驻留在当前上下文窗口中。面对长程交互，工程上通过**截断（Trimming，滑动保留最近 $N$ 轮）**与**摘要压缩（Summarization，调用 LLM 将早期对话滚动提炼为结构化状态摘要）**控制窗口体积。
- **长期记忆（持久化检索与 Agentic RAG）**：跨会话留存情景记忆、语义记忆与程序性记忆。从基于分块嵌入与余弦相似度的基础 **RAG**（以及引入艾宾浩斯遗忘曲线衰减的 `MemoryBank`），进一步演进至由 Agent 自主决定检索时机与改写查询的 **Agentic RAG**——典型代表包括模仿卡片盒笔记法构建双链记忆网络的 **`A-MEM`**，以及在推理链中途按需发起检索的 **`Search-o1`**。
- **上下文工程四步法与“上下文即规范”**：围绕 **追踪与存储 → 筛选（利用最大边缘相关性 MMR 兼顾相关与多样） → 压缩 → 排序（核心规范置于窗口首尾）** 精细编排输入，并通过结构化规范文档（如 `PLAN.md`）约束长程任务状态。

---

### 三、工具使用、工具学习与协议（第 5 章）：连接语言推理与外部环境

> **阅读入口**：[第 5 章：工具使用、工具学习与协议](./chapters/05-tool-use.md) ｜ **配套代码**：[`tools.py`](./code/src/illustrated_agents/tools.py) · [`mcp.py`](./code/src/illustrated_agents/mcp.py) · [`chapter05_native_tool_calling.ipynb`](./code/chapter05/chapter05_native_tool_calling.ipynb) · [`chapter05_mcp.ipynb`](./code/chapter05/chapter05_mcp.ipynb) · [`chapter05_skills.ipynb`](./code/chapter05/chapter05_skills.ipynb)

工具是 Agent 感知并改变外部环境的唯一通道。需要明确一个关键工程边界：**大模型本身并不执行任何代码或 API**——它只是依据工具定义（JSON Schema）输出结构化的调用意图，真正执行函数、隔离异常并将观察结果写回上下文的始终是 **Agent Harness**。

围绕完整的五阶段工具流水线（**工具创建 → 工具定义 → 工具选择 → 工具调用 → 工具输出处理**）与三类**工具学习**范式（上下文学习 `ICL`、如 `Toolformer` 的监督微调 `SFT`、以及如 `ToolRL` / `Search-R1` 的强化学习 `RL`），**第 5 章**重点拆解了解决“异构工具接入碎片化”与“海量工具定义撑爆上下文”的两大核心架构机制：

<div align="center">
  <img src="site/assets/readme/04-tools-mcp-skills.png" alt="模型上下文协议（MCP）架构与 Skills 三层渐进式披露机制" width="880" />
</div>

- **模型上下文协议（MCP）**：通过 **MCP Host（Agent 宿主）— MCP Client（一对一连接层）— MCP Server（外部服务封装）** 三层标准架构，统一暴露 `Tools`、`Resources` 与 `Prompts`，消除应用与数据源之间的重复适配代码。
- **Skills（技能扩展包）与三层渐进式披露（Progressive Disclosure）**：将特定领域的程序性知识封装为包含 `SKILL.md` 与绑定资源的独立目录：
  1. **第 1 层（元数据常驻）**：启动时仅向系统上下文注入 YAML 头部的 `name` 与 `description`；
  2. **第 2 层（指令按需加载）**：仅当模型判定任务匹配并激活该技能时，才读取完整 `SKILL.md` 规程；
  3. **第 3 层（挂载绑定资源）**：执行过程中再按需调用目录下的附属脚本与细分参考模板，以极低上下文开销挂载数十项专业能力。

---

### 四、规划与反思（第 6 章）：ReAct 自主闭环与持续自我改进

> **阅读入口**：[第 6 章：规划与反思](./chapters/06-planning-and-reflection.md) ｜ **配套代码**：[`agent.py`](./code/src/illustrated_agents/agent.py) · [`planning.py`](./code/src/illustrated_agents/planning.py) · [`chapter06.ipynb`](./code/chapter06/chapter06.ipynb) · [`chapter06_native_react.ipynb`](./code/chapter06/chapter06_native_react.ipynb)

面对无法一步到位的复杂目标，Agent 需要兼具全局拆解与动态应变能力。**第 6 章**从**任务拆解**（隐式 `CoT` 推理，以及先制定全局步骤清单再逐步执行的显式规划如 `Plan-and-Solve`）推进到**行动序列规划**的核心骨架——**ReAct（推理 + 行动交替循环）**，并进一步覆盖**持续自我改进机制**（单轮迭代打磨的 `Self-Refine`、将失败轨迹转化为语言经验存入记忆的 `Reflexion`，以及测试阶段强化学习 `TTRL` 与自博弈进化的 `R-Zero`）：

<div align="center">
  <img src="site/assets/readme/05-react-tinyagent.png" alt="TinyAgent 核心 ReAct 自主循环与环境反馈闭环" width="880" />
</div>

在本仓库 [`code/src/illustrated_agents/agent.py`](./code/src/illustrated_agents/agent.py) 中，驱动整个 `TinyAgent` 的单步控制循环浓缩为不到 20 行清晰的 Python 代码：

```python
def _step(self) -> str | None:
    # 1. 组装当前记忆消息（含 System 指令、历史轨迹与激活的 Skills），连同工具 Schema 送入 LLM
    response = self.llm.generate(
        self.memory.get_messages(), tools=self.tools.schemas
    )
    self.memory.add("assistant", response.content, tool_call=response.tool_call)

    # 2. 终止判定：若模型未发起工具调用，说明已得出最终结论，退出循环返回答案
    if self.tools.is_done(response):
        return response.content

    # 3. 行动与观察：由 Harness 执行工具，将真实环境反馈写回记忆，驱动下一轮推理
    result = self.tools.execute(response)
    role, observation = self.tools.observation(result)
    self.memory.add(role, observation)
    return None
```

---

### 五、评估 Agent（第 7 章）：轨迹评估与生产级可靠性度量

> **阅读入口**：[第 7 章：评估 Agent](./chapters/07-evaluating-agents.md) ｜ **配套代码**：[`ch7.py`](./code/src/illustrated_agents/chapters/ch7.py) · [`chapter07.ipynb`](./code/chapter07/chapter07.ipynb)

单步准确率 95% 的系统连续执行 10 步，全程无误的概率仅约 $0.95^{10} \approx 59.9\%$；此外，Agent 完全可能在选错工具、越权操作或空耗十倍 Token 后侥幸猜对最终文本。**第 7 章**在梳理主流公开基准（软件工程 `SWE-bench`、函数调用 `BFCL`、真实桌面环境 `OSWorld`、通用助手 `GAIA`）的基础上，建立起面向生产的完整评估框架：

<div align="center">
  <img src="site/assets/readme/06-evaluation-reliability.png" alt="结果评估与轨迹评估对比，以及 pass@k 与 pass^k 可靠性指标" width="880" />
</div>

- **结果评估（Outcome）与轨迹评估（Trajectory Evaluation）并重**：对可客观验证的任务优先使用精确匹配与程序化校验（单元测试、JSON 结构断言）；对开放式输出引入配合明确**评分量表（Rubric）**的 **`LLM-as-a-Judge`**；同时对中间轨迹的工具选型、参数合法性、步骤冗余度与 Token 开销进行全链路审查。
- **区分能力上限 `pass@k` 与生产交付可靠性 `pass^k`**：`pass@k` 统计 $k$ 次尝试中**至少成功 1 次**的概率，适合衡量搜索采样潜能；而 **`pass^k`** 要求 $k$ 次独立运行**全部成功**——单次成功率 70% 的 Agent 在 $\text{pass}^5$ 下仅剩 $16.8\%$，直观暴露线上交付的一致性短板，并配合安全性红队测试构成上线准入护栏。

---

### 六、专用 Agent 系统实战（第 8–10 章）：多 Agent 协作、多模态理解与代码 Agent

> **阅读入口**：[第 8 章：多 Agent 系统](./chapters/08-multi-agent-systems.md) · [第 9 章：多模态理解](./chapters/09-multi-modal-understanding.md) · [第 10 章：代码 Agent 与代码大模型](./chapters/10-code-agents-and-code-llms.md) ｜ **配套代码**：[`chapter08.ipynb`](./code/chapter08/chapter08.ipynb) · [`ch9.py`](./code/src/illustrated_agents/chapters/ch9.py) · [`cli.py`](./code/src/illustrated_agents/cli.py) · [`chapter10.ipynb`](./code/chapter10/chapter10.ipynb)

第二部分将前七章的基础模块组合落地，深入剖析三类最具代表性的专用 Agent 系统：

<div align="center">
  <img src="site/assets/readme/08-multiagent-code.png" alt="多 Agent 系统与 A2A 协议、多模态编码与三类连接器、代码 Agent 与代码大模型" width="880" />
</div>

1. **多 Agent 系统（MAS）与跨系统协议（第 8 章）**
   - **四类编排拓扑与上下文隔离**：对比集中式、去中心化、层级式与联邦式拓扑，剖析 `CAMEL` 角色扮演与 `MetaGPT` 标准化软件流水线；在工程实践中通过 `Agent-as-Tool` 将专项检索或计算委派给拥有独立窗口的 **Subagent（子 Agent）**，仅将精简结论回传编排器以保护主窗口信噪比。
   - **A2A 协议与深度研究 Agent**：拆解基于 **Agent Card** 实现异构 Agent 能力发现与任务协同的 **A2A（Agent2Agent）协议**（与纵向连接工具的 `MCP` 互补），并延伸至具备心智理论（`ToM`）的社会模拟沙盒及 `AI 联合科学家`、`Agent Laboratory` 等深度科研系统。
2. **多模态理解（第 9 章）**
   - 系统拆解非文本模态如何接入大模型：先由**模态编码器**提取表征（图像 `ViT` / `CLIP`、音频 `wav2vec 2.0` / `Whisper` / `CLAP`、视频 `ViViT` / `TimeSformer`、多模态联合空间 `ImageBind`），再经由三类**模态连接器**——**投影式连接器（MLP 线性映射）**、**查询式连接器（Q-Former 固定数量查询向量提炼）**或**融合式连接器（Transformer 内部交叉注意力层）**对齐至预训练 LLM，赋予 `TinyAgent` 真实图像理解能力。
3. **代码 Agent 与代码大模型（第 10 章）**
   - **代码工具链与长轨迹上下文管理**：详解文件读写、隔离沙箱执行器、命令行交互、**Computer Use**、基于语法树的 AST 代码检索（如 `ast-grep`）与 SQL 数据分析工具；剖析面向 Prompt 前缀缓存的静态前缀设计、提供全局符号索引的 **Repo Map** 与长程上下文压缩，并引入写文件/执行代码前的**人在回路（Human-in-the-Loop）人工审批护栏**。
   - **工程基准对比与代码大模型训练**：对比 `SWE-bench` 上自主循环代码 Agent 与固定三阶段流水线 **`Agentless`（定位 → 修复 → 验证）** 的权衡取舍，拆解底层代码大模型“高配比代码预训练 → SFT → 基于单测可验证奖励的 RLVR + 合成数据飞轮”的完整训练路径，最终将全书组件组装为可直接运行的本地终端编程助手 `tinyagent`。

---

## 自托管中文注释配套代码库：`TinyAgent`（[`code/`](./code/README.md)）

为了方便边读边调试，本仓库 [`code/`](./code/README.md) 目录完整托管了中文架构注释版 `illustrated_agents` 源码与全部 **16 个中文实验 Jupyter Notebook**（所有站内代码面板、章节链接与 Colab 按钮均直连本仓库，无需跨仓跳转）：

<div align="center">
  <img src="site/assets/readme/07-tinyagent-codebase.png" alt="TinyAgent 核心模块架构与全书章节演进关系" width="880" />
</div>

```bash
# 克隆本仓库并安装中文注释版 TinyAgent（含终端界面与 MCP 扩展）
git clone https://github.com/xiongxuechun/ai-agent-book.git
cd ai-agent-book
pip install -e "./code[terminal,mcp]"

# 方式 A：使用本地 Ollama 运行支持原生推理与工具调用的 Gemma 4
ollama pull gemma4:e4b
tinyagent --model gemma4:e4b --api_base http://localhost:11434/v1

# 方式 B：在本地启动纯静态在线阅读站（零构建依赖）
python3 -m http.server 8000 --directory site
```

---

## 在线书卷阅读与配套代码工作台

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <a href="https://xiongxuechun.github.io/ai-agent-book/">
        <img src="site/assets/companion/preview_reader_bilingual.png" alt="在线书卷式阅读界面" />
      </a>
      <br />
      <b>暖纸书卷排版 · 图谱索引与全文检索</b>
    </td>
    <td width="50%" align="center">
      <a href="https://xiongxuechun.github.io/ai-agent-book/#05-tool-use">
        <img src="site/assets/companion/preview_reader_workbench.png" alt="本仓中文注释源码与实验 Notebook 工作台" />
      </a>
      <br />
      <b>内嵌中文注释源码与 16 个实验 Notebook</b>
    </td>
  </tr>
</table>

---

## 全书章节与配套代码总目录

### 第一部分：解构 AI Agent

| 章节 | 核心原理与工程要点 | 在线阅读站 | Markdown 直读 | 本仓中文源码与实战 Notebook |
| :--- | :--- | :---: | :---: | :--- |
| **前言** | 阅读路线、模型运行环境准备、配套实验说明 | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#00-preface) | [00-preface.md](./chapters/00-preface.md) | — |
| **第 1 章：引言** | AI Agent 定义、能动性光谱、`Model + Agent Harness` 架构边界 | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#01-introduction) | [01-introduction.md](./chapters/01-introduction.md) | 27 图 · [`ch1.py`](./code/src/illustrated_agents/chapters/ch1.py) · [`chapter01.ipynb`](./code/chapter01/chapter01.ipynb) |
| **第 2 章：大语言模型** | Token 与对话模板、Transformer、KV Cache / GQA / MLA / DSA / MoE、预训练与后训练 | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#02-large-language-models) | [02-large-language-models.md](./chapters/02-large-language-models.md) | 45 图 · [`llm.py`](./code/src/illustrated_agents/llm.py) · [`chapter02.ipynb`](./code/chapter02/chapter02.ipynb) |
| **第 3 章：推理型大语言模型** | 训练时 vs 测试时计算、验证器搜索（CoT / ORM / PRM / Best-of-N）、RLVR 与 DeepSeek-R1 | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#03-reasoning-llms) | [03-reasoning-llms.md](./chapters/03-reasoning-llms.md) | 50 图 · [`chapter03.ipynb`](./code/chapter03/chapter03.ipynb) |
| **第 4 章：记忆与上下文工程** | 短期记忆（截断 / 摘要压缩）、长期记忆（RAG / MemoryBank / A-MEM / Search-o1）、上下文工程四步链路 | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#04-memory) | [04-memory.md](./chapters/04-memory.md) | 34 图 · [`memory.py`](./code/src/illustrated_agents/memory.py) · [3 个 Notebook](./code/chapter04/) |
| **第 5 章：工具使用、工具学习与协议** | 五阶段工具流水线、工具学习（ICL / SFT / RL）、**MCP 协议**、**Skills 三层渐进式披露** | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#05-tool-use) | [05-tool-use.md](./chapters/05-tool-use.md) | 34 图 · [`tools.py`](./code/src/illustrated_agents/tools.py) · [`mcp.py`](./code/src/illustrated_agents/mcp.py) · [4 个 Notebook](./code/chapter05/) |
| **第 6 章：规划与反思** | 任务拆解（Plan-and-Solve）、**ReAct / NativeReAct 循环**、Self-Refine / Reflexion、TTRL 与 R-Zero | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#06-planning-and-reflection) | [06-planning-and-reflection.md](./chapters/06-planning-and-reflection.md) | 26 图 · [`planning.py`](./code/src/illustrated_agents/planning.py) · [2 个 Notebook](./code/chapter06/) |
| **第 7 章：评估 Agent** | 公开基准（SWE-bench / BFCL / OSWorld / GAIA）、结果评估与 `LLM-as-a-Judge`、轨迹评估、`pass@k` 与 `pass^k` | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#07-evaluating-agents) | [07-evaluating-agents.md](./chapters/07-evaluating-agents.md) | 12 图 · [`ch7.py`](./code/src/illustrated_agents/chapters/ch7.py) · [`chapter07.ipynb`](./code/chapter07/chapter07.ipynb) |

### 第二部分：专用 Agent 与结语

| 章节 | 核心原理与工程要点 | 在线阅读站 | Markdown 直读 | 本仓中文源码与实战 Notebook |
| :--- | :--- | :---: | :---: | :--- |
| **第 8 章：多 Agent 系统** | 四类编排拓扑、Subagent 上下文隔离、CAMEL / MetaGPT、**A2A 协议**、Agent 社会与深度研究 Agent | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#08-multi-agent-systems) | [08-multi-agent-systems.md](./chapters/08-multi-agent-systems.md) | 22 图 · [`chapter08.ipynb`](./code/chapter08/chapter08.ipynb) |
| **第 9 章：多模态理解** | 图像/音频/视频编码器（ViT / CLIP / Whisper / ImageBind）、投影式 / 查询式 Q-Former / 融合式连接器 | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#09-multi-modal-understanding) | [09-multi-modal-understanding.md](./chapters/09-multi-modal-understanding.md) | 50 图 · [`ch9.py`](./code/src/illustrated_agents/chapters/ch9.py) · [`chapter09.ipynb`](./code/chapter09/chapter09.ipynb) |
| **第 10 章：代码 Agent 与代码大模型** | 沙箱与 AST 检索、Computer Use、前缀缓存与 **Repo Map**、**SWE-bench** vs **Agentless**、代码大模型 RLVR、终端 CLI | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#10-code-agents-and-code-llms) | [10-code-agents-and-code-llms.md](./chapters/10-code-agents-and-code-llms.md) | 20 图 · [`cli.py`](./code/src/illustrated_agents/cli.py) · [`chapter10.ipynb`](./code/chapter10/chapter10.ipynb) |
| **后记** | 全书核心架构回顾与未来演进展望 | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#11-afterword) | [11-afterword.md](./chapters/11-afterword.md) | — |

---

## 仓库目录结构

```text
ai-agent-book/
├── chapters/                           # 全书 12 篇中文 Markdown 章节（支持 GitHub 直接图文阅读）
├── code/                               # 自托管中文架构注释版 TinyAgent 框架与 16 个实战 Notebook
│   ├── pyproject.toml                  # Python 包配置（支持 pip install -e ./code）
│   ├── src/illustrated_agents/         # 核心模块源码（agent / llm / memory / tools / mcp / planning / cli）
│   └── chapter01/ .. chapter10/        # 按章组织的 16 个中文注释 Jupyter Notebooks
├── site/                               # 纯静态在线阅读站（书卷纸感排版、图谱灯箱、全文检索与代码工作台）
│   ├── index.html & style.css & app.js # 前端阅读界面与交互逻辑
│   ├── data/book_data.js               # 结构化章节与配套代码数据
│   └── assets/                         # 中文版封面、8 幅自绘中文架构图与 329 幅原理解析图
├── glossary.md                         # AI Agent 核心专业术语与缩写规范表
└── .github/workflows/deploy-pages.yml  # GitHub Pages 自动部署配置
```

---

## 参考与致谢

- 本项目的章节脉络、原理解析图与基础代码结构参考自 O'Reilly 图书 ***An Illustrated Guide to AI Agents***（作者：**Maarten Grootendorst** & **Jay Alammar**）及其开源配套仓库（MIT License），并结合 Maarten Grootendorst 的延伸长文 [*A Visual Guide to Agent Harnesses*](https://newsletter.maartengrootendorst.com/) 进行了系统梳理、中文架构图重绘、在线阅读器重构以及 `TinyAgent` 全量中文注释改写。
- 本仓库仅供个人技术研究与工程交流参考；若内容对你有帮助，推荐阅读并支持原著正版图书。
