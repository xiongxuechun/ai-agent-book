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

## 项目概览

大语言模型（LLM）本身是一个**无状态的文本生成函数**：给定一段输入 Token（词元）序列，按概率自回归预测后续 Token。两次调用之间，模型既不会主动保存对话状态，也无法直接读写本地文件、查询数据库或运行单元测试。

要把语言模型变成能够持续推进复杂任务的系统，核心在于围绕模型搭建一套运行时控制外壳，即 **Agent Harness**：

> **`Agent = Model（大语言模型 / 推理大模型） + Agent Harness（记忆与上下文工程 · 工具与协议 · 规划反思循环 · 评估与安全护栏）`**

本项目围绕这一核心工程主线，将 AI Agent 从基础模型机制到生产系统落地整理为一套**图文与代码闭环的技术仓库**：

1. **系统化章节文档与在线阅读站**：完整覆盖从基础 LLM、推理大模型到多模态与编程 Agent 的 10 个核心技术章节（含前言与后记共 12 篇文档，配 329 幅原理解析图），支持 GitHub Markdown 直读与在线书卷式阅读。
2. **8 幅自绘中文系统架构图**：严格对齐各章内容与专业术语规范，梳理训练时计算与测试时计算、记忆与上下文工程四步流程、`MCP` 与 `Skills` 三层渐进式披露、`ReAct` 控制循环、`pass@k` 与 `pass^k` 可靠性评估，以及多 Agent 与编程 Agent 架构。
3. **自托管中文注释版 `TinyAgent` 与 16 个实战 Notebook（[`code/`](./code/README.md)）**：不依赖重型黑盒框架，仅用 Python 标准库逐章实现 `LLM`、`Memory`、`Tools`、`MCPClient`、`Skills`、`ReAct / NativeReAct`、自动评估器与终端编程 Agent，并为全部源码和实验 Notebook 补充了中文架构说明与行内注释。

<div align="center">
  <img src="site/assets/readme/01-book-anatomy.png" alt="AI Agent 与 Agent Harness 全局系统架构图" width="880" />
</div>

---

## 核心技术脉络与章节导读（第 1–10 章）

### 一、大语言模型与推理大模型（第 1–3 章）：从自回归解码到测试时计算

> **阅读入口**：[第 1 章：引言](./chapters/01-introduction.md) · [第 2 章：大语言模型](./chapters/02-large-language-models.md) · [第 3 章：推理大模型](./chapters/03-reasoning-llms.md) ｜ **配套代码**：[`ch1.py`](./code/src/illustrated_agents/chapters/ch1.py) · [`ch2.py`](./code/src/illustrated_agents/chapters/ch2.py) · [`chapter03.ipynb`](./code/chapter03/chapter03.ipynb)

并非所有业务场景都需要引入自主 Agent。**第 1 章**首先界定了**能动性（Agency）**与**自主性（Autonomy）**的连续光谱：当任务步骤固定可预期时，确定性代码或预设工作流开销更低、行为更稳健；只有当执行路径依赖外部环境的动态反馈，需要系统自行判断下一步动作与停止条件时，才适合采用完整的 `Agent = Model + Agent Harness` 架构。

**第 2 章**拆解大语言模型的底层结构与训练流程。文本经分词器转换为 Token ID，在 Transformer 解码器中通过自注意力机制建模上下文依赖。为了缓解长上下文推理时的显存占用与带宽瓶颈，工程上依次发展出键值缓存（`KV Cache`）、分组查询注意力（`GQA`）/ 多查询注意力（`MQA`）、多头潜在注意力（`MLA`）与 DeepSeek 稀疏注意力（`DSA`），并结合混合专家模型（`MoE`）在扩大总参数容量的同时控制单步推理开销。模型能力则经由大规模预训练与后训练（监督微调 `SFT`、强化学习 `RLHF` / `GRPO`）逐步构建。

**第 3 章**讲解支撑复杂决策的关键转变：算力扩展重心从**训练时计算（Train-Time Compute）**延伸至**测试时计算（Test-Time Compute）**，主要包含两条技术路径：

<div align="center">
  <img src="site/assets/readme/02-reasoning-scaling.png" alt="训练时计算向测试时计算的演进：基于验证器的搜索与优化候选采样分布" width="880" />
</div>

- **路径一：基于验证器的搜索（不更新模型权重）**：通过思维链（`CoT`）、草稿链（`CoD`）或由少到多提示（`LtM`）采样多条候选推理路径，再利用**自洽性（Self-Consistency）**多数投票，或借助**结果监督奖励模型（`ORM`）/ 过程监督奖励模型（`PRM`）**执行 `Best-of-N` 采样择优。
- **路径二：优化模型候选采样分布（后训练内化推理能力）**：先使用高质量推理轨迹做 `SFT`（如 `s1`），再通过**基于可验证奖励的强化学习（`RLVR`）**与**组相对策略优化（`GRPO`）**（如 `DeepSeek-R1-Zero` 与 `DeepSeek-R1`）重塑模型的输出概率分布。无需人工逐步标注思考过程，仅凭数学答案校验或单元测试通过率等确定性奖励信号，即可让模型习得长思维链拆解、路径回溯与自我检查能力。

---

### 二、记忆与上下文工程（第 4 章）：管理有限的上下文窗口

> **阅读入口**：[第 4 章：记忆与上下文工程](./chapters/04-memory.md) ｜ **配套代码**：[`memory.py`](./code/src/illustrated_agents/memory.py) · [`chapter04.ipynb`](./code/chapter04/chapter04.ipynb) · [`short_term_memory.ipynb`](./code/chapter04/chapter04_short_term_memory.ipynb) · [`long_term_memory.ipynb`](./code/chapter04/chapter04_long_term_memory.ipynb)

模型每次推理只能访问当前上下文窗口内的信息。随着多轮对话、检索文档与工具输出不断累积，把全量历史原样塞进窗口不仅会推高延迟和费用，还会稀释关键约束的注意力权重，引发“中间迷失”（Lost in the Middle）现象。**第 4 章**将记忆系统划分为**短期记忆**与**长期记忆**，并梳理了**上下文工程（Context Engineering）**的四步优化流程：

<div align="center">
  <img src="site/assets/readme/03-memory-context.png" alt="Agent 短期与长期记忆体系及上下文工程四步优化链路" width="880" />
</div>

- **短期记忆（对话记忆）**：保存在当前上下文窗口内。长程任务中常采用两种降载策略：一是**截断（Trimming）**，按滑动窗口仅保留最近 $N$ 轮交互；二是**摘要压缩（Summarization）**，调用 LLM 将早期对话滚动提炼为结构化状态摘要。
- **长期记忆（持久化检索与 `Agentic RAG`）**：跨会话保存情景记忆、语义记忆与程序性记忆。工程形态从基于向量余弦相似度召回的基础检索增强生成（`RAG`，以及引入遗忘曲线衰减机制的 `MemoryBank`），进一步演进为 **`Agentic RAG`（智能体检索增强生成）**，代表方案包括借鉴卡片盒笔记法构建双链记忆网络的 `A-MEM`，以及在推理链中途按需发起检索的 `Search-o1`。
- **上下文工程四步流程与“上下文即规范”**：围绕 **追踪与存储 → 筛选（利用最大边际相关性 `MMR` 兼顾查询相关度与结果多样性） → 上下文压缩 → 排序（将核心指令与约束置于窗口首尾）** 组织输入，并通过 `PLAN.md` 等结构化文档持久化任务状态。

---

### 三、工具使用、工具学习与协议（第 5 章）：连接语言推理与外部环境

> **阅读入口**：[第 5 章：工具使用、工具学习与协议](./chapters/05-tool-use.md) ｜ **配套代码**：[`tools.py`](./code/src/illustrated_agents/tools.py) · [`mcp.py`](./code/src/illustrated_agents/mcp.py) · [`chapter05_native_tool_calling.ipynb`](./code/chapter05/chapter05_native_tool_calling.ipynb) · [`chapter05_mcp.ipynb`](./code/chapter05/chapter05_mcp.ipynb) · [`chapter05_skills.ipynb`](./code/chapter05/chapter05_skills.ipynb)

工具是 Agent 读取外部状态并执行操作的接口。工程上需要明确一条关键边界：**大模型本身并不执行函数或网络请求**。模型只是根据工具的 JSON Schema 定义生成结构化的调用参数，真正校验参数、在沙箱中执行函数并将返回结果写回上下文的始终是外围的 `Harness`。

围绕完整的五阶段工具流水线（**工具创建 → 工具定义 → 工具选择 → 工具调用 → 工具输出处理**）与三类**工具学习**方法（上下文学习 `ICL`、`Toolformer` 式的 `SFT`，以及 `ToolRL` / `Search-R1` 式的强化学习），**第 5 章**重点剖析了解决“异构服务重复适配”与“大量工具定义挤占上下文”的两项标准机制：

<div align="center">
  <img src="site/assets/readme/04-tools-mcp-skills.png" alt="模型上下文协议（MCP）架构与 Skills 三层渐进式披露机制" width="880" />
</div>

- **模型上下文协议（`MCP`）**：通过 **`MCP Host`（宿主应用）、`MCP Client`（一对一协议客户端）与 `MCP Server`（外部工具与数据源服务）** 三层架构，按统一协议暴露 `Tools`、`Resources` 与 `Prompts`，避免每个应用为每套外部系统重复编写适配代码。
- **`Skills`（技能包）与三层渐进式披露（Progressive Disclosure）**：将特定领域的程序性规程封装为包含 `SKILL.md` 与附属资源的本地目录：
  1. **第 1 层（元数据常驻）**：会话启动时仅向系统上下文注入 YAML 头部的 `name` 与 `description`；
  2. **第 2 层（主体指令按需加载）**：当模型判断当前任务匹配并激活该技能时，才读取完整的 `SKILL.md` 操作规范；
  3. **第 3 层（按需挂载附属资源）**：执行过程中再按需调用目录下的脚本（`scripts/`）与参考文档（`references/`），以很小的初始上下文开销挂载数十项专业能力。

---

### 四、规划与反思（第 6 章）：ReAct 循环与持续自我改进

> **阅读入口**：[第 6 章：规划与反思](./chapters/06-planning-and-reflection.md) ｜ **配套代码**：[`agent.py`](./code/src/illustrated_agents/agent.py) · [`planning.py`](./code/src/illustrated_agents/planning.py) · [`chapter06.ipynb`](./code/chapter06/chapter06.ipynb) · [`chapter06_native_react.ipynb`](./code/chapter06/chapter06_native_react.ipynb)

面对多步骤复杂任务，Agent 既需要拆解全局目标，也需要根据执行反馈动态调整后续动作。**第 6 章**从**任务拆解**（隐式 `CoT` 推导，以及先生成全局计划再逐步执行的显式规划如 `LtM`、`Plan-and-Solve`）推进到**行动序列规划**的核心范式 **`ReAct`（推理与行动交替循环）**，并介绍了**反思与自我改进机制**（单轮迭代修改的 `Self-Refine`、将报错与失败分析写入记忆指导后续尝试的 `Reflexion`，以及测试阶段强化学习 `TTRL` 与自博弈训练 `R-Zero`）：

<div align="center">
  <img src="site/assets/readme/05-react-tinyagent.png" alt="TinyAgent 核心 ReAct 自主循环与环境反馈闭环" width="880" />
</div>

在本仓库 [`code/src/illustrated_agents/agent.py`](./code/src/illustrated_agents/agent.py) 中，驱动整个 `TinyAgent` 的单步控制循环不到 20 行 Python 代码即可表达清楚：

```python
def _step(self) -> str | None:
    # 1. 组装当前记忆消息（含 System Prompt、历史轨迹与已激活的 Skills），连同工具 Schema 传入 LLM
    response = self.llm.generate(
        self.memory.get_messages(), tools=self.tools.schemas
    )
    self.memory.add("assistant", response.content, tool_call=response.tool_call)

    # 2. 终止判定：若模型未发起工具调用，说明已得出最终结论，退出循环并返回结果
    if self.tools.is_done(response):
        return response.content

    # 3. 行动与观察：由 Harness 执行工具调用，将环境反馈写回记忆，进入下一轮推理
    result = self.tools.execute(response)
    role, observation = self.tools.observation(result)
    self.memory.add(role, observation)
    return None
```

---

### 五、评估 Agent（第 7 章）：轨迹评估与生产级可靠性指标

> **阅读入口**：[第 7 章：评估 Agent](./chapters/07-evaluating-agents.md) ｜ **配套代码**：[`ch7.py`](./code/src/illustrated_agents/chapters/ch7.py) · [`chapter07.ipynb`](./code/chapter07/chapter07.ipynb)

单步成功率为 95% 的系统连续执行 10 步，全程不出错的概率约为 $0.95^{10} \approx 59.9\%$。同时，Agent 可能在选错工具、传错参数或消耗十倍 Token 之后碰巧蒙对最终答案。**第 7 章**结合主流公开基准测试（软件工程 `SWE-bench`、函数调用 `BFCL`、真实操作系统环境 `OSWorld`、通用助手 `GAIA`），梳理了完整的工程评估方法：

<div align="center">
  <img src="site/assets/readme/06-evaluation-reliability.png" alt="结果评估与轨迹评估对比，以及 pass@k 与 pass^k 可靠性指标" width="880" />
</div>

- **结果评估与轨迹评估结合**：对客观任务优先采用精确匹配与程序化校验（单元测试、JSON 解析校验）；对开放式生成任务引入配合**评分量表（Rubric）**的 **`LLM-as-a-Judge`**（以高能力大模型充当评估者）；同时对中间轨迹的工具选型、参数合法性、步骤效率与 Token 开销进行全过程审查。
- **区分能力上限指标 `pass@k` 与可靠性指标 `pass^k`**：`pass@k` 统计 $k$ 次独立尝试中**至少成功 1 次**的概率，反映采样搜索的能力上限；面向生产环境的 **`pass^k`** 则要求连续 $k$ 次独立运行**全部成功**。单次成功率 70% 的系统在 `pass^5` 下仅为 $0.7^5 \approx 16.8\%$，配合安全红队测试可直接衡量系统能否稳定上线。

---

### 六、专用 Agent 系统（第 8–10 章）：多 Agent 系统、多模态理解与编程 Agent

> **阅读入口**：[第 8 章：多 Agent 系统](./chapters/08-multi-agent-systems.md) · [第 9 章：多模态理解](./chapters/09-multi-modal-understanding.md) · [第 10 章：编程 Agent 与代码大模型](./chapters/10-code-agents-and-code-llms.md) ｜ **配套代码**：[`chapter08.ipynb`](./code/chapter08/chapter08.ipynb) · [`ch9.py`](./code/src/illustrated_agents/chapters/ch9.py) · [`cli.py`](./code/src/illustrated_agents/cli.py) · [`chapter10.ipynb`](./code/chapter10/chapter10.ipynb)

全书第二部分将前七章的基础模块组合起来，深入三类典型的专用 Agent 系统：

<div align="center">
  <img src="site/assets/readme/08-multiagent-code.png" alt="多 Agent 系统与 A2A 协议、多模态编码与三类连接器、编程 Agent 与代码大模型" width="880" />
</div>

1. **多 Agent 系统（`MAS`）与跨系统协议（第 8 章）**
   - **编排拓扑与上下文隔离**：对比集中式、去中心化、层级式与联邦式四类拓扑，分析 `CAMEL` 角色协作与 `MetaGPT` 标准化开发流水线。工程上常采用 `Agent-as-Tool` 模式，将耗时检索或独立计算委派给拥有独立上下文窗口的 **`Subagent`（子 Agent）**，仅将精简结论返回主控 Agent，避免检索噪声污染主决策上下文。
   - **`A2A` 协议与深度研究系统**：拆解通过 `Agent Card` 发现异构 Agent 能力并协同任务状态的 **`A2A`（Agent2Agent 协议）**，与纵向连接工具的 `MCP` 形成互补；并介绍结合心智理论（`ToM`）的社会模拟实验，以及 **AI 协同科学家（AI Co-Scientist）**、`Agent Laboratory` 等深度科研系统。
2. **多模态理解（第 9 章）**
   - 拆解图像、音频与视频输入接入语言模型的两阶段架构：先由**模态编码器**提取特征（图像 `ViT` / `CLIP`、音频 `wav2vec 2.0` / `Whisper` / `CLAP`、视频 `ViViT` / `TimeSformer`、多模态联合特征空间 `ImageBind`），再通过三类**模态连接器**，即**投影式连接器（MLP 线性投影）**、**查询式连接器（`Q-Former` 查询向量重采样）**或**融合式连接器（Transformer 交叉注意力层）**映射至预训练 LLM 表示空间，并为 `TinyAgent` 接入图像理解能力。
3. **编程 Agent 与代码大模型（第 10 章）**
   - **代码工具链与长轨迹上下文管理**：涵盖文件读写、沙箱代码解释器、命令行执行、操作图形界面的 **`Computer Use`**、基于抽象语法树（`AST`）的结构化代码检索（如 `ast-grep`）与 SQL 数据分析工具；详解面向前缀缓存（Prefix Caching）的静态前缀排布、提供全局代码结构索引的 **`Repo Map`** 与上下文压缩，并在写入文件或执行命令前加入**人在回路（Human-in-the-Loop）**审批护栏。
   - **软件工程评测与代码大模型训练**：对比 `SWE-bench` 上开放式循环编程 Agent 与固定三阶段流水线 **`Agentless`（定位 → 修复 → 验证）** 的取舍，梳理代码大模型“高配比代码预训练 → `SFT` → 基于单元测试可验证奖励的 `RLVR` + 合成数据迭代”的训练流程，最终将全书模块整合为本地终端编程助手 `tinyagent`。

---

## 自托管中文注释配套代码库：`TinyAgent`（[`code/`](./code/README.md)）

本仓库 [`code/`](./code/README.md) 目录完整托管了补充中文架构说明与行内注释的 `illustrated_agents` 源码及 **16 个中文实验 Jupyter Notebook**。在线阅读站底部工作台、各章 Markdown 与 Colab 运行链接均直接指向本仓库：

<div align="center">
  <img src="site/assets/readme/07-tinyagent-codebase.png" alt="TinyAgent 核心模块架构与全书章节演进关系" width="880" />
</div>

```bash
# 克隆仓库并安装中文注释版 TinyAgent（含终端界面与 MCP 扩展）
git clone https://github.com/xiongxuechun/ai-agent-book.git
cd ai-agent-book
pip install -e "./code[terminal,mcp]"

# 方式 A：通过本地 Ollama 运行支持原生推理与原生工具调用的 Gemma 4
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
| **前言** | 阅读路线、运行环境准备、配套实验说明 | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#00-preface) | [00-preface.md](./chapters/00-preface.md) | — |
| **第 1 章：引言** | AI Agent 定义、能动性与自主性、`Model + Agent Harness` 架构边界 | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#01-introduction) | [01-introduction.md](./chapters/01-introduction.md) | 27 图 · [`ch1.py`](./code/src/illustrated_agents/chapters/ch1.py) · [`chapter01.ipynb`](./code/chapter01/chapter01.ipynb) |
| **第 2 章：大语言模型** | Token 与对话模板、Transformer、`KV Cache` / `GQA` / `MLA` / `DSA` / `MoE`、预训练与后训练 | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#02-large-language-models) | [02-large-language-models.md](./chapters/02-large-language-models.md) | 45 图 · [`llm.py`](./code/src/illustrated_agents/llm.py) · [`chapter02.ipynb`](./code/chapter02/chapter02.ipynb) |
| **第 3 章：推理大模型** | 训练时与测试时计算、验证器搜索（`CoT` / `ORM` / `PRM` / `Best-of-N`）、`RLVR` 与 `DeepSeek-R1` | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#03-reasoning-llms) | [03-reasoning-llms.md](./chapters/03-reasoning-llms.md) | 50 图 · [`chapter03.ipynb`](./code/chapter03/chapter03.ipynb) |
| **第 4 章：记忆与上下文工程** | 短期记忆（截断 / 摘要压缩）、长期记忆（`RAG` / `MemoryBank` / `A-MEM` / `Search-o1`）、上下文工程四步流程 | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#04-memory) | [04-memory.md](./chapters/04-memory.md) | 34 图 · [`memory.py`](./code/src/illustrated_agents/memory.py) · [3 个 Notebook](./code/chapter04/) |
| **第 5 章：工具使用、工具学习与协议** | 五阶段工具流水线、工具学习（`ICL` / `SFT` / `RL`）、**`MCP` 协议**、**`Skills` 三层渐进式披露** | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#05-tool-use) | [05-tool-use.md](./chapters/05-tool-use.md) | 34 图 · [`tools.py`](./code/src/illustrated_agents/tools.py) · [`mcp.py`](./code/src/illustrated_agents/mcp.py) · [4 个 Notebook](./code/chapter05/) |
| **第 6 章：规划与反思** | 任务拆解（`LtM` / `Plan-and-Solve`）、**`ReAct` / `NativeReAct` 循环**、`Self-Refine` / `Reflexion`、`TTRL` 与 `R-Zero` | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#06-planning-and-reflection) | [06-planning-and-reflection.md](./chapters/06-planning-and-reflection.md) | 26 图 · [`planning.py`](./code/src/illustrated_agents/planning.py) · [2 个 Notebook](./code/chapter06/) |
| **第 7 章：评估 Agent** | 公开基准（`SWE-bench` / `BFCL` / `OSWorld` / `GAIA`）、结果评估与 `LLM-as-a-Judge`、轨迹评估、`pass@k` 与 `pass^k` | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#07-evaluating-agents) | [07-evaluating-agents.md](./chapters/07-evaluating-agents.md) | 12 图 · [`ch7.py`](./code/src/illustrated_agents/chapters/ch7.py) · [`chapter07.ipynb`](./code/chapter07/chapter07.ipynb) |

### 第二部分：专用 Agent 与结语

| 章节 | 核心原理与工程要点 | 在线阅读站 | Markdown 直读 | 本仓中文源码与实战 Notebook |
| :--- | :--- | :---: | :---: | :--- |
| **第 8 章：多 Agent 系统** | 四类编排拓扑、`Subagent` 上下文隔离、`CAMEL` / `MetaGPT`、**`A2A` 协议**、Agent 社会与深度研究系统 | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#08-multi-agent-systems) | [08-multi-agent-systems.md](./chapters/08-multi-agent-systems.md) | 22 图 · [`chapter08.ipynb`](./code/chapter08/chapter08.ipynb) |
| **第 9 章：多模态理解** | 图像/音频/视频编码器（`ViT` / `CLIP` / `Whisper` / `ImageBind`）、投影式 / 查询式 `Q-Former` / 融合式连接器 | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#09-multi-modal-understanding) | [09-multi-modal-understanding.md](./chapters/09-multi-modal-understanding.md) | 50 图 · [`ch9.py`](./code/src/illustrated_agents/chapters/ch9.py) · [`chapter09.ipynb`](./code/chapter09/chapter09.ipynb) |
| **第 10 章：编程 Agent 与代码大模型** | 沙箱与 `AST` 检索、`Computer Use`、前缀缓存与 **`Repo Map`**、**`SWE-bench`** 与 **`Agentless`**、代码大模型 `RLVR`、终端 CLI | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#10-code-agents-and-code-llms) | [10-code-agents-and-code-llms.md](./chapters/10-code-agents-and-code-llms.md) | 20 图 · [`cli.py`](./code/src/illustrated_agents/cli.py) · [`chapter10.ipynb`](./code/chapter10/chapter10.ipynb) |
| **后记** | 全书核心架构回顾与技术演进展望 | [阅读 ↗](https://xiongxuechun.github.io/ai-agent-book/#11-afterword) | [11-afterword.md](./chapters/11-afterword.md) | — |

---

## 仓库目录结构

```text
ai-agent-book/
├── chapters/                           # 全书 12 篇中文 Markdown 章节（支持 GitHub 直接图文阅读）
├── code/                               # 自托管中文注释版 TinyAgent 框架与 16 个实战 Notebook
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
