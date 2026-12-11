<div align="center">

<img src="site/assets/cover.png" alt="An Illustrated Guide to AI Agents" width="196" />

# 图解 AI Agent (`ai-agent-book`)

**《An Illustrated Guide to AI Agents》在线中英双语精读 & 中文 Markdown 全书**

*从文字到动作，从大语言模型到智能体：用 329 幅架构图解与约 600 行纯 Python 拆解 AI Agent 的底层原理*

<p>
  <a href="https://xiongxuechun.github.io/ai-agent-book/"><img src="https://img.shields.io/badge/在线阅读-交互式双语精读站-0969da?style=flat-square" alt="在线双语精读站" /></a>
  <a href="./chapters/README.md"><img src="https://img.shields.io/badge/GitHub直读-全书12章Markdown-1f883d?style=flat-square" alt="全书 12 章 Markdown" /></a>
  <a href="./chapters/README.md"><img src="https://img.shields.io/badge/架构图解-329幅高清原图-8250df?style=flat-square" alt="329 幅架构图解" /></a>
  <a href="https://xiongxuechun.github.io/ai-agent-book/#05-tool-use"><img src="https://img.shields.io/badge/代码实战-TinyAgent与16个Notebook-bf8700?style=flat-square" alt="16 个实战 Notebook" /></a>
</p>

<h3>
  <a href="https://xiongxuechun.github.io/ai-agent-book/">进入在线双语精读站 ↗</a>
  &nbsp;·&nbsp;
  <a href="./chapters/01-introduction.md">从第 1 章开始阅读</a>
  &nbsp;·&nbsp;
  <a href="./chapters/README.md">全书章节目录</a>
  &nbsp;·&nbsp;
  <a href="./glossary.md">核心术语表</a>
</h3>

</div>

---

## 这本书讲什么：从大语言模型到智能体

大语言模型（LLM）本质上是一个**无状态的文本输入、文本输出系统**：它读入一串 Token，预测并生成下一串 Token。两次调用之间它既不会改变自身权重，也不会记住刚才发生过什么，更无法直接读写文件、查询数据库或运行测试。

要把一个只会聊天的大模型变成能够自主推进复杂任务的智能体（Agent），核心在于围绕模型搭建一套完整的运行外壳（**Agent Harness**）：

> **Agent = Model（模型权重） + Harness（记忆 · 工具 · 规划循环 · 校验与环境边界）**

Maarten Grootendorst 与 Jay Alammar（《图解大模型》*Hands-On Large Language Models* 作者组合）在新作 ***An Illustrated Guide to AI Agents*** 中，用 **329 幅层层递进的原创示意图** 和一个从零手写的教学级框架 **`TinyAgent`**，把现代 AI Agent 拆解为 10 个核心技术章节：

<div align="center">
  <img src="site/assets/readme/01-book-anatomy.png" alt="全书 10 章 AI Agent 核心架构解剖图" width="860" />
</div>

全书沿着一条清晰的工程脉络展开：**先讲透作为“大脑”的大语言模型与推理型大模型（第 1–3 章），再逐块装上记忆与上下文工程（第 4 章）、工具与开放协议（第 5 章）、规划与反思循环（第 6 章）以及轨迹级评估闭环（第 7 章），最后延伸至多智能体协作、多模态视觉感知与沙箱代码智能体（第 8–10 章）。**

---

## 核心内容与章节导览

### 一、基石与推理大脑（第 1–3 章）：从预测下一个 Token 到“慢思考”推理

> **直达章节**：[第 1 章：引言](./chapters/01-introduction.md) · [第 2 章：大语言模型](./chapters/02-large-language-models.md) · [第 3 章：推理型大语言模型](./chapters/03-reasoning-llms.md)

并非所有任务都需要自治智能体。**第 1 章**首先界定了**能动性（Agency）的连续光谱**：如果任务步骤完全固定，确定性代码与预设工作流更便宜、也更稳定；只有当执行路径无法预先写死、模型必须根据环境反馈动态决定下一步时，才真正进入 Agent 的领地。围绕模型构建上下文、执行工具、管理状态与实施安全护栏的外围系统，就是 **Harness**。

**第 2 章**拆解大模型如何运转与训练：分词器将文本切分为 Token ID，Transformer 通过自注意力机制（从标准多头注意力 MHA 演进到节省 KV Cache 显存的 **GQA 分组查询注意力**与 **MLA 多头潜在注意力**）并行建模上下文，再历经**预训练 → 监督微调（SFT）→ 偏好对齐（RLHF / DPO / GRPO）**三阶段后训练，习得遵循指令的能力。

**第 3 章**聚焦支撑现代 Agent 复杂决策的关键跃迁——**推理型大语言模型（Reasoning LLMs）**。传统自回归模型无论面对简单问答还是复杂排障，生成每个 Token 消耗的前向算力几乎固定；推理型大模型则将算力投入从**训练时扩展（Train-Time Scaling）**延伸到**测试时计算扩展（Test-Time Scaling）**：

<div align="center">
  <img src="site/assets/readme/02-reasoning-scaling.png" alt="传统自回归大模型与推理型大模型的范式对比" width="860" />
</div>

- **用推理换准确度**：模型在给出最终结论前，先在 `<think> ... </think>` 轨迹中显式展开思维链（CoT），自主完成问题拆解、中间假设验证与错误路径回溯。
- **验证器与可验证奖励强化学习（RLVR）**：借助结果奖励模型（ORM）、过程奖励模型（PRM）或代码单测/数学答案等确定性检验器，以 **DeepSeek-R1-Zero（基于 GRPO 算法）** 为代表的训练范式无需人工逐步标注推理过程，就能让模型在强化学习中自然涌现出自我核查与长程推理能力。

---

### 二、记忆与上下文工程（第 4 章）：把上下文当作稀缺预算来管理

> **直达章节**：[第 4 章：记忆与上下文工程](./chapters/04-memory.md)（含 [在线双语精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#04-memory)）

模型只看得见当前上下文窗口里的内容。指令、历史对话、检索文档和几万行的工具输出都在争抢同一块窗口；把所有内容一股脑塞进去，不仅推高延迟和费用，还会导致关键约束被噪声淹没，引发**上下文腐烂（Context Rot）**。**上下文工程（Context Engineering）**解决的核心问题，就是决定在每一步推理时让模型看见什么、不看见什么。

本书参照人类认知机制，将智能体记忆划分为协同工作的四个层次，并配套给出了完整的工程实现：

<div align="center">
  <img src="site/assets/readme/03-memory-context.png" alt="智能体四层记忆体系与上下文压缩机制" width="860" />
</div>

- **工作记忆（Working Memory）与上下文压缩（Compaction）**：对应当前活跃的上下文窗口。当长程任务逼近窗口阈值时，系统保留最近若干轮完整交互以维持当前现场感，同时将早期冗长历史提炼为高密度摘要，或者把大块工具日志落盘、仅向模型返回末尾关键行与文件路径。
- **情景记忆（Episodic Memory）与语义记忆（Semantic Memory）**：跨会话的交互轨迹与经验沉淀为情景记忆；外部领域知识则通过分块嵌入、**向量语义检索 + BM25 关键词混合检索 + 重排（Reranking）**，以及捕获实体关系的**知识图谱（Knowledge Graphs）**按需注入上下文。
- **程序性记忆（Procedural Memory）**：沉淀在模型权重、系统提示词与项目规则文件（如 `AGENTS.md`）中的行为准则，决定智能体“做事的方式”。

---

### 三、工具使用、MCP 协议与 Agent Skills（第 5 章）：给大模型装上双手

> **直达章节**：[第 5 章：工具使用、工具学习与协议](./chapters/05-tool-use.md)（含 [在线双语精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#05-tool-use)）

工具连接了语言推理与真实外部世界。**需要注意的是，大模型本身从不直接执行函数**——它只是根据工具的名称、功能描述与类型化参数定义（JSON Schema），输出一段结构化的调用请求；真正校验参数、控制权限、在沙箱中执行函数并将结果回填进下一轮消息的，是外围的 Harness。

随着工具数量增长，工程上很快会遇到两个棘手问题：**第一，每个应用都要为每套数据源重写胶水代码（$N \times M$ 适配困境）；第二，几十上百个工具的 Schema 定义在第一轮用户输入前就会吃掉上万 Token 的上下文预算。** 第 5 章详细剖析了应对这两大难题的行业标准：

<div align="center">
  <img src="site/assets/readme/04-tools-mcp-skills.png" alt="MCP 模型上下文协议与 Agent Skills 渐进式披露机制" width="860" />
</div>

- **原生工具学习（Tool Learning）**：回顾 Toolformer 自监督工具调用与 Gorilla 面向海量 API 文档的微调方法，理解现代大模型如何原生输出精准的函数调用。
- **MCP（Model Context Protocol，模型上下文协议）**：如同 AI 应用连接外部世界的统一接口标准。通过 **MCP Host / Client / Server** 三层架构，将工具（Tools）、结构化资源（Resources）与提示模板（Prompts）解耦，一次实现即可被任意兼容客户端复用。
- **Agent Skills（渐进式披露能力包）**：将特定领域的标准作业流程（`SKILL.md`）、确定性脚本（`scripts/`）与参考文档封装为本地目录。会话启动时**仅加载约 30 Token 的 YAML 名称与简介**；只有当任务真正命中该技能时，智能体才按需读取完整操作指南与配套脚本，使海量专业能力与干净上下文得以兼得。

---

### 四、规划与反思循环（第 6 章）：ReAct 推理行动闭环与自我纠错

> **直达章节**：[第 6 章：规划与反思](./chapters/06-planning-and-reflection.md)（含 [在线双语精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#06-planning-and-reflection)）

没有反馈回路的系统，只会把自己的第一次猜测直接交付出去。面对多步骤复杂目标，第 6 章系统梳理了让智能体“先想清楚再动手、做错了能自己改”的核心范式：

- **任务拆解与搜索规划**：从零样本/少样本计划生成（Plan-and-Solve），到在每一步展开多个候选分支、结合评估器做广度或深度搜索的**思维树（Tree of Thoughts, ToT）**。
- **ReAct（Reason + Act）主循环**：现代生产级 Agent 最核心的运行骨架。它不要求模型一口气算出终局答案，而是让**推理（判断当前缺什么信息、下一步该做什么） → 行动（发起工具调用） → 观察（读取工具返回的真实结果）**交替循环，每一步都以环境的真实反馈校准下一步判断。
- **自我反思（Self-Refine & Reflexion）与原生交错推理**：将报错堆栈、测试失败或评审意见转化为语言反馈写入短期记忆，驱动模型针对性修正；并进一步探讨在 `<think>` 推理块内部原生交错调用工具的前沿后训练方法（包括测试时强化学习 TTRL）。

在配套的 `TinyAgent` 中，这套完整的 ReAct 单步执行逻辑不到 20 行 Python 代码即可看清全貌：

<div align="center">
  <img src="site/assets/readme/05-react-tinyagent.png" alt="TinyAgent 核心 ReAct 循环逐步拆解" width="860" />
</div>

```python
def _step(self) -> str | None:
    # 1. 组装当前记忆与可用工具 Schema，交由大模型推理下一步决策
    response = self.llm.generate(
        self.memory.get_messages(), tools=self.tools.schemas
    )
    self.memory.add("assistant", response.content, tool_call=response.tool_call)

    # 2. 若模型判断任务已完成且无需继续调用工具，直接返回最终结果
    if self.tools.is_done(response):
        return response.content

    # 3. 否则由 Harness 执行工具，并将环境观察结果写回记忆，进入下一轮循环
    result = self.tools.execute(response)
    role, observation = self.tools.observation(result)
    self.memory.add(role, observation)
    return None
```

---

### 五、评估 Agent（第 7 章）：全轨迹评测与生产级可靠性度量

> **直达章节**：[第 7 章：评估 Agent](./chapters/07-evaluating-agents.md)（含 [在线双语精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#07-evaluating-agents)）

如果一个智能体每一步有 95% 的成功率，连续执行 10 步不出差错的概率大约只剩 $0.95^{10} \approx 60\%$。微小偏差会在多步循环中不断累积放大；与此同时，智能体还可能“猜对了最终答案，却选错了工具、传错了参数或浪费了十倍 Token”。因此，评估智能体绝不能只看最后那句输出。

<div align="center">
  <img src="site/assets/readme/06-evaluation-reliability.png" alt="轨迹级评估流水线与 pass@k / pass^k 可靠性指标对比" width="860" />
</div>

- **轨迹级评估（Trajectory Evaluation）**：同时审视**最终结果**与**中间完整执行轨迹**——工具选择是否恰当、参数结构是否合法、是否陷入死循环、调用延迟与 Token 成本是否在预算之内。
- **代码校验优先，模型裁判兜底**：能用确定性代码检查的（JSON 解析、精确匹配、单元测试、引用核验），一律优先用代码，既快又准且零方差；针对开放式回答与推理合理性，再引入 **LLM-as-a-Judge（大模型裁判）**，并通过成对比较位置交换、明确评分量表（Rubric）消解模型偏爱长文和特定位置的固有偏差。
- **区分能力上限（`pass@k`）与交付稳定性（`pass^k`）**：`pass@k` 衡量尝试 $k$ 次至少成功 1 次的概率，反映模型探索解空间的**上限**；而面向真实生产业务的 **`pass^k`** 要求 $k$ 次独立运行**全部成功**（单次成功率 70% 时，$\text{pass}^5 \approx 16.8\%$），直接揭示系统能否稳定上线交付。本章还系统解读了 **BFCL**（函数调用基准）与 **GAIA**（通用助手基准）的设计思路。

---

### 六、专用智能体进阶（第 8–10 章）：多 Agent 协同、多模态感知与代码智能体

> **直达章节**：[第 8 章：多 Agent 系统](./chapters/08-multi-agent-systems.md) · [第 9 章：多模态理解](./chapters/09-multi-modal-understanding.md) · [第 10 章：代码 Agent 与代码大模型](./chapters/10-code-agents-and-code-llms.md)

全书第二部分将第一部分的通用原子模块组合起来，深入三大高价值落地方向：

<div align="center">
  <img src="site/assets/readme/08-multiagent-code.png" alt="第 8-10 章多智能体 MCP+A2A 协同栈、多模态感知与沙箱代码智能体" width="860" />
</div>

1. **多 Agent 系统与 A2A 协议（第 8 章）**
   - **子智能体上下文隔离**：让一个探索子智能体在独立上下文中翻阅 25 个文件（消耗 4 万 Token），最后只把 200 Token 的结论摘要回传给主智能体，既防止单一窗口过载，又避免检索噪声污染主决策链。
   - **编排模式与跨智能体协议**：拆解主从监督者（Supervisor）、顺序流水线、动态路由、多角色扮演（CAMEL）与多方辩论模式；详解 Google 提出的 **A2A（Agent2Agent）协议**与 **Agent Card** 能力发现机制，阐明**纵向用 MCP 连接工具、横向用 A2A 协同异构同伴**的现代架构分工。
2. **多模态理解：给智能体装上眼睛（第 9 章）**
   - 看不见界面和图表的智能体只能盲猜。本章从 **Vision Transformer（ViT）** 图像分块编码与 **CLIP** 图文对比学习讲起，剖析视觉编码器如何通过投影层与大语言模型对齐（如 LLaVA、Qwen-VL 架构），进而实现多模态思维链（MCoT）、复杂图表文档解析以及面向屏幕界面的视觉定位。
3. **代码 Agent 与代码大模型（第 10 章）**
   - 代码既是软件工程的直接交付物，也是智能体最强大、最通用的行动媒介。本章深入代码大模型的预训练特性（如 **FIM 中间填充**与 **AST 抽象语法树**结构感知）、隔离沙箱构建，以及让模型直接编写简短 Python 脚本一次性串联多次工具调用的 **CodeAct 范式**。
   - 对比拆解真实软件工程基准 **SWE-bench** 上的两类代表性路线——赋予完整终端自由度的自主循环智能体（如 `SWE-agent`）与极简三阶段定位修复流水线（**`Agentless`**），延伸至操控桌面与浏览器的 **Computer Use**，并在章末动手将 `TinyAgent` 组装成可在终端交互运行的本地编程助手。

---

## 从零手写 `TinyAgent`：贯穿全书的实战代码主线

不同于一上来就封装多层抽象的重型框架教程，本书配套代码从第 1 章仅几十行的最小请求骨架起步，随着章节推进，把模型推理、长短期记忆、函数调用、MCP 客户端/服务端、Skills 按需加载、ReAct 循环、轨迹评估、子智能体以及多模态与终端 CLI 逐块拼装进同一个约 600 行纯 Python 的轻量框架 **`TinyAgent`**：

<div align="center">
  <img src="site/assets/readme/07-tinyagent-codebase.png" alt="TinyAgent 六大核心模块与全书章节对应关系" width="860" />
</div>

所有章节的代码实现与 **16 个配套实战 Notebook** 均已内嵌至在线阅读站底部代码工作台及各章 Markdown 末尾，支持一键跳转 Google Colab 运行。

---

## 全书章节索引（在线双语精读 + GitHub Markdown）

本项目提供**在线交互式双语精读站**与 **GitHub 原生中文 Markdown** 两种阅读入口，共享全部 **329 幅高清原图**与配套代码：

<table>
  <tr>
    <td width="50%" align="center">
      <a href="https://xiongxuechun.github.io/ai-agent-book/">
        <img src="site/assets/companion/preview_reader_bilingual.png" alt="在线中英双语对照阅读模式" />
      </a>
      <br />
      <b>在线双语精读站（4 种语言模式 + 全文搜索）</b>
      <br />
      <sub>支持「中文 / 上下双语 / 左右对照 / EN」无刷新切换、图解灯箱放大、按章图谱索引与 <code>⌘K</code> 全书即时检索</sub>
    </td>
    <td width="50%" align="center">
      <a href="https://xiongxuechun.github.io/ai-agent-book/#05-tool-use">
        <img src="site/assets/companion/preview_reader_workbench.png" alt="配套源码与 Notebook 工作台" />
      </a>
      <br />
      <b>配套代码与 Notebook 工作台</b>
      <br />
      <sub>内嵌全书 <code>TinyAgent</code> 模块源码与 16 个实验 Notebook，支持深浅主题切换、宽屏阅读与一键打开 Colab</sub>
    </td>
  </tr>
</table>

### 第一部分：解构 AI Agent（*The Anatomy of an AI Agent*）

| 章节 | 核心主题与关键技术点 | 在线双语精读 | GitHub Markdown | 原图与配套代码 |
| :--- | :--- | :---: | :---: | :--- |
| **前言** | 全书阅读路线、硬件与 API 环境准备、配套代码结构 | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#00-preface) | [Markdown](./chapters/00-preface.md) | — |
| **第 1 章：引言** | Agent 定义、能动性（Agency）光谱、`Model + Harness` 架构、上下文工程初探 | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#01-introduction) | [Markdown](./chapters/01-introduction.md) | 27 图 · `ch1.py` · `chapter01.ipynb` |
| **第 2 章：大语言模型** | Token 分词、自回归采样、注意力机制（MHA / GQA / MLA）、KV Cache、SFT 与 RLHF / DPO / GRPO | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#02-large-language-models) | [Markdown](./chapters/02-large-language-models.md) | 45 图 · `ch2.py` · `chapter02.ipynb` |
| **第 3 章：推理型大语言模型** | 训练时 vs 测试时计算扩展、CoT 思维链、ORM / PRM 验证器、DeepSeek-R1-Zero 与 RLVR | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#03-reasoning-llms) | [Markdown](./chapters/03-reasoning-llms.md) | 50 图 · `chapter03.ipynb` |
| **第 4 章：记忆与上下文工程** | 工作 / 情景 / 语义 / 程序性四类记忆、滑窗与上下文压缩、混合检索 RAG 与知识图谱、对抗 Context Rot | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#04-memory) | [Markdown](./chapters/04-memory.md) | 34 图 · `ch4.py` · 3 个实战 Notebook |
| **第 5 章：工具使用、工具学习与协议** | JSON Schema 函数调用、Toolformer / Gorilla 工具微调、**MCP 协议架构**、**Agent Skills 渐进式加载** | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#05-tool-use) | [Markdown](./chapters/05-tool-use.md) | 34 图 · `ch5*.py` · 4 个实战 Notebook |
| **第 6 章：规划与反思** | 任务拆解、思维树（ToT）、**ReAct 推理行动循环**、Reflexion 语言反馈纠错、原生推理+工具交错训练与 TTRL | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#06-planning-and-reflection) | [Markdown](./chapters/06-planning-and-reflection.md) | 26 图 · `ch6.py` · 2 个实战 Notebook |
| **第 7 章：评估 Agent** | 轨迹级评估（Trajectory Eval）、确定性校验、**LLM-as-a-Judge** 偏差消解、`pass@k` 与 `pass^k`、BFCL / GAIA | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#07-evaluating-agents) | [Markdown](./chapters/07-evaluating-agents.md) | 12 图 · `ch7.py` · `chapter07.ipynb` |

### 第二部分：专用 Agent（*Specialized Agents*）与结语

| 章节 | 核心主题与关键技术点 | 在线双语精读 | GitHub Markdown | 原图与配套代码 |
| :--- | :--- | :---: | :---: | :--- |
| **第 8 章：多 Agent 系统** | 子智能体上下文隔离、监督 / 顺序 / 路由 / 辩论编排、CAMEL、**A2A 协议与 Agent Card**、**MCP + A2A 协同栈** | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#08-multi-agent-systems) | [Markdown](./chapters/08-multi-agent-systems.md) | 22 图 · `chapter08.ipynb` |
| **第 9 章：多模态理解** | ViT 视觉编码器、CLIP 对比对齐、多模态投影层（LLaVA / Qwen-VL）、多模态思维链（MCoT）与视觉定位 | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#09-multi-modal-understanding) | [Markdown](./chapters/09-multi-modal-understanding.md) | 50 图 · `ch9.py` · `chapter09.ipynb` |
| **第 10 章：代码 Agent 与代码大模型** | FIM 中间填充、AST 语法树、**CodeAct**、隔离沙箱、**Computer Use**、**SWE-bench** 与 Agentless、终端 CLI Agent | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#10-code-agents-and-code-llms) | [Markdown](./chapters/10-code-agents-and-code-llms.md) | 20 图 · `ch10.py` · `chapter10.ipynb` |
| **后记** | 全书技术脉络回顾与未来演进方向 | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#11-afterword) | [Markdown](./chapters/11-afterword.md) | — |

---

## 仓库结构与本地运行

```text
ai-agent-book/
├── chapters/                           # 全书 12 章中文 Markdown（可在 GitHub 直接图文混排阅读）
│   ├── README.md                       # Markdown 章节总目录
│   ├── 00-preface.md                   # 前言
│   ├── 01-introduction.md              # 第 1 章：引言
│   ├── ...                             # 第 2～9 章
│   ├── 10-code-agents-and-code-llms.md # 第 10 章：代码 Agent 与代码大模型
│   └── 11-afterword.md                 # 后记
├── site/                               # 在线交互式双语精读站（纯静态、零构建依赖）
│   ├── index.html                      # 阅读器入口页面
│   ├── style.css                       # 排版与深浅主题样式
│   ├── app.js                          # 双语切换、全文检索、图谱灯箱与代码工作台逻辑
│   ├── data/book_data.js               # 全书双语结构化数据与 16 个配套 Notebook
│   └── assets/                         # 329 幅原书高清图解与 README 中文架构图
├── glossary.md                         # AI Agent 核心术语与缩写速查表
└── .github/workflows/deploy-pages.yml  # GitHub Pages 自动部署工作流
```

`site/` 为零构建依赖的纯静态站点，克隆仓库后使用任意本地 HTTP 服务即可离线开启完整双语阅读与代码工作台：

```bash
git clone https://github.com/xiongxuechun/ai-agent-book.git
cd ai-agent-book
python3 -m http.server 8000 --directory site
```

启动后在浏览器访问 `http://localhost:8000` 即可。

---

## 参考与致谢

- **原书**：*An Illustrated Guide to AI Agents: Concepts and Code for Building Agents with LLMs, Tools, and Memory*，作者 **Maarten Grootendorst** & **Jay Alammar**（O'Reilly Media）。
- **延伸阅读**：Maarten Grootendorst，[*A Visual Guide to Agent Harnesses*](https://newsletter.maartengrootendorst.com/)（Exploring Language Models）。
- **官方配套代码库**：[HandsOnLLM/An-Illustrated-Guide-To-AI-Agents](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents)（MIT License）。
- 本仓库仅供个人技术学习与交流参考，如本书对你有帮助，欢迎支持购买原版正版图书。
