> [← 第 7 章 评估 Agent](./07-evaluating-agents.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#08-multi-agent-systems) · [术语表](../glossary.md) · [第 9 章 多模态理解 →](./09-multi-modal-understanding.md)

> *第二部分：专用 Agent*

# 第 8 章 多 Agent 系统

前文讨论的都是独立运行的单 Agent：作为单一实体，自主完成规划、执行与反思。这类单 Agent 系统独自承担达成初始目标的全部职责，除人类外不与其他智能系统交互。尽管单 Agent 本身已相当强大，但让多个 Agent 围绕共同目标协同工作，能释放出更大的系统潜力。这就是多 Agent 系统（Multi-Agent System，MAS）：系统可包含一个或多个环境，供众多特性各异的 Agent 在其中彼此交互。

在这类系统中，每个 Agent 都具备一定的自主性，但各自的工具集、目标（或子目标）乃至角色设定可能各不相同。尽管存在这些差异，各 Agent 仍需发挥所长、通力协作以达成共同目标。面对需要兼顾多重复杂依赖的棘手任务，MAS 往往游刃有余。

假设你要构建一个辅助探索特定课题的 Agentic 研究系统。若只靠单个 Agent，就不得不在搜索网页、解析论文与图表、阅读评析论文、汇总研究结论等多项差异巨大的任务之间来回切换。这些环节完全可以拆交给各司其职的专职 Agent，由此组成包含搜索 Agent、数据处理 Agent、论文评析 Agent 与摘要 Agent 等模块的系统。

本章将探讨 MAS 的组织架构与多样化的内部通信机制，并介绍构建 MAS 的通用框架，以及多 Agent 在社会模拟场景中的交互方式。

## 多 Agent 系统概述

不同于单 Agent 系统，MAS 由多个 Agent 组成；各实体通过协作、协调乃至适度竞争来共同达成目标（见图 8-1）。尽管总体目标一致，每个 Agent 仍可拥有各自的具体子目标。例如，搜索 Agent 与摘要 Agent 角色分工不同，但服务于同一个最终目标。

![单 Agent 与多 Agent 行为模式的对比](../site/assets/agai_0801.png)

***图 8-1.** 单 Agent 与多 Agent 行为模式的对比*

多个 Agent 既可以像虚拟游戏中的角色一样，在共享环境中做出决策；也不必局限于同一环境，而是各自承担独立任务。以旅行预订系统为例，可由一个 Agent 搜索热门景点，另一个查询特价机票，第三个统筹度假行程。同样，Agent 所处的环境可分为三类：物理环境（多见于机器人形态的现实世界 Agent）、虚拟环境（供 Agent 交互的类游戏沙盒）以及文本环境（如代码 IDE 或聊天界面）。[^1] 图 8-2 展示了这些环境与交互模式。

单 Agent 系统面对大规模复杂场景时往往难以扩展；相比之下，MAS 可通过按需增派各司其职的 Agent 从容应对这类场景。

![Agentic 系统中的环境与模式概览](../site/assets/agai_0802.png)

***图 8-2.** Agentic 系统中的环境与模式概览*

在不同系统设计下，Agent 之间既可协作也可竞争，并承担不同角色。[^2] **同构 Agent（Homogeneous Agent）** 能力相近，通常用于高效的并行任务执行；**异构 Agent（Heterogeneous Agent）** 角色分工明确，各自承担不同的目标与任务——例如搜索 Agent 与摘要 Agent 职责不同，初始化时可分别配置不同的 LLM、记忆系统与工具集。**涌现分工（Emergent Specialization）** 则是指初始设定完全相同的 Agent，在彼此交互及与环境互动的过程中逐渐分化出专职角色。例如在类游戏模拟中，部分 Agent 会习得资源采集技能，另一部分则演化出防御职责（图 8-3）。[^3]

![系统内的 Agent 角色类型概览](../site/assets/agai_0803.png)

***图 8-3.** 系统内的 Agent 角色类型概览*

得益于这种群体协同特性，MAS 带来了诸多优势：

- **协作（Collaboration）**：通过增加 Agent 数量并让它们协同工作，能够更轻松地解决复杂多样的问题。
- **可扩展性（Scalability）**：视具体系统架构而定，让 Agent 并行或完全异步运行，即可在不拖慢系统速度的前提下扩展 Agent 的数量。
- **速度（Speed）**：无需让单个 Agent 串行处理每项任务，多个 Agent 不仅能并行推进，而且专业化 Agent 处理特定任务的速度通常比通用的单 Agent 更快。

不过，引入 MAS 并非没有代价，同样伴随着几项明显局限：

- **复杂性（Complex）**：MAS 属于复杂系统，必须精心管理 Agent 的编排方式与交互逻辑。此外，Agent 之间的交互还会引入额外的抽象层。
- **成本（Cost）**：如果各个 Agent 依赖性能强大的 LLM，增加 Agent 数量会带来高昂的计算成本。
- **评估（Evaluation）**：评估单个 Agent 本就颇为棘手，要评估多个协同工作的 Agent，难度更是可想而知。

这类复杂系统的应用场景十分广泛，本章后续还将深入剖析其利弊权衡。凭借高度的灵活性，MAS 已在众多行业与业务中落地，典型场景包括：

- **Anthropic**：打造了 Claude 系列模型的领先 AI 机构 Anthropic 利用多个 Claude Agent 构建了一套[研究系统](https://oreil.ly/hZtDq)，帮助用户更高效地探索复杂课题。
- **Uber**：Uber 构建了一套数据检索 MAS，利用一个主管 Agent 和多个数据检索 Agent（如 SQL Agent）[将用户请求实时转化为财务情报](https://oreil.ly/r5ICF)。
- **Delivery Hero**：跨国在线订餐与配送公司 Delivery Hero 使用多个 Agent 抽取实体并生成商品标题，借此构建起一套[商品知识库](https://oreil.ly/ax0HJ)。

以上只是 MAS 的几个应用缩影，接下来在探讨具体架构与通用框架时，我们还会介绍更多案例。

## 编排 Agent

在系统中部署多个 Agent 绝非易事，需要统筹考虑部署方式、架构形态、职责分工以及跨 Agent 通信机制。因此，要构建稳健且具备长期演进能力的系统，Agent 编排是核心一环。在探讨具体框架之前，先梳理常见的 Agent 编排模式与标准化通信机制。

### 编排模式

MAS 的编排模式描述了各 Agent 之间的组织关系，涵盖系统拓扑结构、角色与任务划分，以及最核心的交互与通信方式。常见的 MAS 通信拓扑可分为以下四种：

- **集中式（Centralized）**：通信及管理职责由单个编排 Agent 统一掌控，由它向其他 Agent 分配职责与任务。
- **去中心化（Decentralized）**：每个 Agent 承担相似的职责，通信分布在各个节点之间，不存在明确的“领导者”。
- **层级式（Hierarchical）**：所有 Agent 按层级结构组织，不同层级拥有不同程度的权限，各个 Agent 职责分明。
- **联邦式（Federated）**：Agent 分布在多个并行的环境（组织机构）中，彼此仅通过间接方式通信以保护数据隐私。每个 Agent 遵循各自所在环境的合规要求，但仍能与其他 Agent 共享处理结果。

图 8-4 直观展示了这四种类型。

![Agent 编排的四种不同模式](../site/assets/agai_0804.png)

***图 8-4.** Agent 编排的四种不同模式*

工程实践中，**集中式 MAS** 最为常见，相比其他模式更易于实现与维护；但缺点在于存在单点故障风险——一旦编排 Agent 发生故障，整个系统便可能瘫痪。

**去中心化 MAS** 的稳健性优于其他模式：由于各 Agent 职责与能力相近，即便部分节点故障，系统仍能正常运转，水平扩展也只需直接增加 Agent 数量。但该模式要求配备大量高能力 Agent，且伴随着显著的通信开销，整体资源消耗巨大。

**层级式 MAS** 与传统组织机构的运作方式类似，因此用起来非常直观。通过跨层级分配任务并设置丰富的专业化角色，可以实现高效的资源调配。不过，它依然属于复杂系统，所需的通信量也是所有模式中最大的。

最后，**联邦式 MAS** 是一种相对较新的模式，适用于需要将 Agent 部署在不同组织机构之间的场景。虽然这种模式有助于促进跨系统协作，但它依赖于各方共同遵守的标准，而这些标准在现实中未必总是完备的。

构建 MAS 时，管理众多 Agent 的代码量往往会迅速膨胀。目前业界已有不少框架专门用于封装 Agent 创建与调度的底层复杂性。在介绍各类通用框架之前，我们先手写一个精简的集中式 MAS，直观展示 MAS 的核心运作原理与实现细节。

实现集中式（乃至层级式）系统有一个很巧妙的工程思路：无需将 Subagent 视作平级的独立实体，而是直接将其抽象为可供上层调用的工具。下面先创建一个专职 Subagent：

```python
from illustrated_agents.chapters.ch2 import LLM
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import NativeTools
from illustrated_agents.chapters.ch6 import NativeReAct, TinyAgent
from illustrated_agents.toolbox import add, subtract, multiply
 
# Gemma 4 E4B（支持原生思考与工具调用）
llm = LLM(model="gemma4:e4b", think=True)
 
# 数学专家工具集
math_tools = NativeTools()
math_tools.add_tool("add", add)
math_tools.add_tool("subtract", subtract)
math_tools.add_tool("multiply", multiply)
 
# 数学 Agent
math_agent = TinyAgent(
    llm=llm, 
    tools=math_tools, 
    memory=Memory(),
    planner=NativeReAct()
)
```

这个 Agent “专精”于使用基础数学工具，比如我们在本书前面多次见过的加、减、乘运算。

为了让示例更完整一些，我们再添加另一个 Subagent，并为它配备处理日期相关的工具：

```python
import datetime
 
def today() -> str:
    """返回今天的日期（YYYY-MM-DD）。"""
    return datetime.date.today().isoformat()
 
def days_between(a: str, b: str) -> int:
    """计算两个 ISO 格式日期之间相差的天数。"""
    return (datetime.date.fromisoformat(b) - datetime.date.fromisoformat(a)).days
 
# 日期专家工具集
date_tools = NativeTools()
date_tools.add_tool("today", today)
date_tools.add_tool("days_between", days_between)
 
# 日期 Agent
date_agent = TinyAgent(
    llm=llm, 
    tools=date_tools, 
    memory=Memory(),
    planner=NativeReAct()
)
```

为了让编排器能够调度这些 Subagent，一种简洁优雅的做法是将它们直接封装为工具。这样无需专门设计复杂的 Harness、框架或调度系统，只需将 Subagent 包装成供编排器调用的 Python 函数即可：

```python
def ask_math_agent(question: str) -> str:
    """将问题委派给数学专家。"""
    return math_agent.run(question)
 
def ask_date_agent(question: str) -> str:
    """向处理 ISO 日期的 Subagent 发起查询。"""
    return date_agent.run(question)
```

现在，我们可以把这两个“工具”（实际上是 Subagent）传给编排器了：

```python
# 工具集 - 将数学 Agent 和日期 Agent 作为工具添加进来！
tools = NativeTools()
tools.add_tool("ask_math_agent", ask_math_agent)
tools.add_tool("ask_date_agent", ask_date_agent)
 
# 编排器 Agent
orchestrator_agent = TinyAgent(
    llm=llm, 
    tools=tools, 
    memory=Memory(),
    planner=NativeReAct()
)
```

这就构成了一个简单的层级结构：向编排器提问后，由它自主判断是否需要调用某个 Subagent。下面提一个需要两个 Subagent 配合求解的问题：

```python
orchestrator_agent.run("If I save €4 per day until 2030, how much will I have?")
```

运行后得到如下结果：

```python
'If you save €4 per day until the end of 2030, you will have **€6,764**.'
```

注意，上述结果生成于 2026 年 5 月，实际运行时得到的数值会随当前日期而变化。

与前文一样，要厘清底层的实际执行过程，需要检查 Agent 的记忆与轨迹。不过现在系统中共有三个 Agent，我们先从编排器入手，重点查看其行动、观察结果与最终输出：

```python
for index, step in enumerate(orchestrator_agent.trajectory.runs[0]["steps"]):
    print(f"-- Step {index+1} ---")
    if step.action:
        print(f"Tool: {step.action}")
        print(f"Observation: {step.observation}\n")
    else:
        print(f"Answer: {step.answer}\n")
```

输出结果如下：

```python
-- Step 1 ---
Tool: {'tool': 'ask_date_agent', 'kwargs': {'question': 'How many days from 
today until the end of 2030?'}}
Observation: There are **1691** days from today (May 15, 2026) until the end 
of 2030 (December 31, 2030).
 
-- Step 2 ---
Tool: {'tool': 'ask_math_agent', 'kwargs': {'question': '€4 times 1691'}}
Observation: €6764
 
-- Step 3 ---
Answer: If you save €4 per day until the end of 2030, you will have **€6,764**.
```

可以看到，编排器决定先调用日期 Subagent 获取天数，随后再调用数学 Subagent 完成乘法计算。当系统中存在几十甚至上百个可用工具时，这种由编排器统一调度多个 Subagent 的架构尤其有用。如果让编排器直接在海量工具中筛选，很容易出错；而将工具集拆分成若干子集并分别交由专门的 Subagent 负责，就能有效避免这一问题。

不过要注意，只看编排器的轨迹只能了解高层面的执行脉络，我们并不知道各个 Subagent 内部采取了哪些具体行动，也无从判断它们的执行路径是否高效。下面我们来检查其中一个 Subagent 的轨迹：

```python
for index, step in enumerate(date_agent.trajectory.runs[0]["steps"]):
    print(f"-- Step {index+1} ---")
    if step.action:
        print(f"Tool: {step.action}")
        print(f"Observation: {step.observation}\n")
    else:
        print(f"Answer: {step.answer}\n")
```

输出结果如下：

```python
-- Step 1 ---
Tool: {'tool': 'today', 'kwargs': {}}
Observation: 2026-05-15
 
-- Step 2 ---
Tool: {'tool': 'days_between', 'kwargs': {'a': '2026-05-15', 'b': '2030-12-31'}}
Observation: 1691
 
-- Step 3 ---
Answer: There are **1691** days from today (May 15, 2026) until the end of 2030 
(December 31, 2030).
```

可以看到，该 Subagent 先查询了当前日期，随后才计算当前距 2030 年年底的天数。深入排查 Subagent 自身的轨迹，有助于评估其针对特定任务的执行效率是否理想。

虽然上面只是一个最简化的 MAS 示例，但这类系统的复杂度往往会迅速攀升。掌握了实现 Subagent 的基础技巧之后，接下来我们看看主流的通用框架是如何解决这一问题的。

### 面向协作任务求解模式的通用框架

在 MAS 领域，没有任何单一框架、模式或编排工作流能够通吃所有业务场景。因此，业界涌现出了众多通用框架，帮助开发者构建自己的 MAS。不过，每个框架在实现方式与设计理念上都各有特色，值得逐一剖析。

#### CAMEL

CAMEL（Communicative Agents for “Mind” Exploration of Large Language Model Society，面向大语言模型社会“心智”探索的通信 Agent）是最早面向协作型 MAS 的代表性框架之一。该 Agentic 框架以“角色扮演”为核心机制，通过赋予不同 Agent 特定角色来构建各司其职的协作实体。

CAMEL 的工作流始于用户提出的初步构想，通常是一句简短的目标描述（例如“为我的博客搭建一个网站”）。随后，系统初始化两个特定角色的 Agent：AI 用户（AI User）与 AI 助手（AI Assistant）。前者代表真实用户，负责下达指令并引导任务推进；后者专注于具体执行。在此例中，二者的角色可分别设为“博主”与“程序员”。接着，系统将上述角色设定与初始需求一并交由任务细化 Agent（Task Specifier Agent）；结合双方的角色背景，该 Agent 会把原始需求改写为更详尽、更具针对性的任务说明。图 8-5 展示了这一由用户需求驱动的初始化流程。

最后，AI 用户与 AI 助手各自进入角色，针对细化后的任务说明展开多轮对话，协商最优实现方案，直至 AI 用户判定任务完成并终止对话、输出最终结果。图 8-6 展示了这一角色扮演式的协作架构，其中 AI 用户扮演需求方，AI 助手扮演程序员。

这种角色扮演方法实现了 Agent 之间的协作通信，为我们认识通用多 Agent 框架提供了一个颇具启发性的切入点。

![CAMEL 中多 Agent 协同完成给定任务](../site/assets/agai_0805.png)

***图 8-5.** CAMEL 中多 Agent 协同完成给定任务*

![AI 用户与 AI 助手在求解用户自定义任务时的交互过程](../site/assets/agai_0806.png)

***图 8-6.** AI 用户与 AI 助手在求解用户自定义任务时的交互过程*

#### MetaGPT

面对需要特定视角与专业能力的场景，LLM 展现出极强的适应性，因此角色扮演机制很快被众多通用框架采纳。MetaGPT 更进一步，尝试通过高度细分的专职角色来复刻完整的企业组织架构。[^4] 其 MAS 架构包含三个核心组件：

- **角色专业化分工（Specialization of roles）**：将大任务拆解为更小、更具体的子任务，交由专门化的 Agent 逐一解决。
- **通信协议（Communication protocol）**：在提供结构化接口的同时大幅提升通信效率。
- **结合可执行反馈的迭代编程（Iterative programming with executable feedback）**：引入外部执行反馈，将其作为自我纠错机制。

与第 6 章的任务拆解思路一致，MetaGPT 的角色分工首先将复杂需求拆分为粒度更细的具体子任务，再定义具备不同技能与领域专长的专职 Agent 协同求解。该框架借鉴了现实企业（尤其是软件公司）的组织架构——例如产品经理与研发工程师的技能栈和职责边界截然不同。为此，每个角色都配有一份专属档案，明确定义其名称、目标、技能集与约束条件。在此基础上，MetaGPT 引入软件开发的标准作业程序（SOP），驱动各 Agent 按序开展流水线协作，且每个 Agent 底层均由 ReAct 驱动。

MetaGPT 的作者还专门设计了一套通信协议，支持同时共享结构化与非结构化信息。各个 Agent 不再主要依赖自由对话来沟通，而是通过文档、架构图等结构化产物（Artifact）传递信息。

最后，每个 Agent 还需对自身输出持续迭代，借此实现自我纠错与行为优化。例如，工程师 Agent 不仅负责编写代码，必要时还需执行代码并完成调试（图 8-7）。

![MetaGPT 中多个 Agent 协同工作的流水线](../site/assets/agai_0807.png)

***图 8-7.** MetaGPT 中多个 Agent 协同工作的流水线*

可以说，MetaGPT 把角色扮演贯彻到了极致，直接复刻现实中的组织架构来强制落地任务拆解与专业分工。

#### 生产级框架

虽然前面介绍的框架也已开源，但下面要讲的这批框架并非学术论文的配套产物，而是从工程开发者的视角出发打造的。换言之，它们定位为面向生产环境的工业级工具，专门用于在业务中构建和扩展 MAS。

截至 2025 年底，最主流的框架包括微软的 [AutoGen](https://oreil.ly/SMImD)[^5]、[LangGraph](https://oreil.ly/9y_ws) 和 [CrewAI](https://oreil.ly/qJ3j7)。这些框架均主打模块化设计，支持按需组装任意形态的 MAS。如图 8-8 所示，开发者可为每个 Agent 自由选配角色设定、记忆模块与工具集，并灵活指定系统的整体编排模式。

![各类 Agentic 框架与 Harness 在记忆管理与规划等环节采用不同的实现策略](../site/assets/agai_0808.png)

***图 8-8.** 各类 Agentic 框架与 Harness 在记忆管理与规划等环节采用不同的实现策略*

鉴于 AI Agent 领域的格局瞬息万变，很难断言某一个平台就是绝对的“最优解”。技术选型时，动手实验固然关键，同时也要综合考量平台的独立性以及社区的持续迭代能力。

此外，视系统所需的自主性程度而定，开源工具 [n8n](https://github.com/n8n-io/n8n) 也值得关注。不同于上述框架，n8n 本质上是一款 AI 工作流自动化工具，要求开发者预先编排好确定性的执行工作流，供 LLM 与 Agent 按步执行。不过，工作流内部的节点仍可保留一定的 Agent 自主性，因此恰好处于传统工作流自动化与 MAS 的交界地带。

### 通信协议

Agent 之间的信息交换方式直接影响系统表现，因此设计合理的通信机制并非易事。第 4 章探讨过，高效的上下文工程需要同时优化输入与输出：信息过载、上下文缺失或数据格式不当，都会导致输出质量劣化。因此，在通信粒度与格式上把握恰当的平衡至关重要。

早在 LLM 兴起之前，FIPA-ACL 与 KQML 等 Agent 通信语言（ACL）就曾提供过标准化方案，支持 Agent 通过“请求（request）”和“告知（inform）”等消息类型开展交互与信息共享。[^6]<sup>,</sup>[^7] 自 2022 年底 GPT-3.5 掀起现代 LLM 浪潮以来，业界陆续推出了打通 Agent 与工具通信的标准协议，例如 MCP（Model Context Protocol，详见第 5 章）。作为典型的多方协作系统，MAS 同样能够从标准化的 Agent2Agent（A2A）通信协议中大幅受益。

Google 率先推出的 A2A 是目前主流的跨 Agent 通信协议。[^8] 借助 A2A，不同组织基于不同框架构建的 Agent 能够屏蔽底层架构差异，顺畅地协同工作。假设要组建一个多 Agent 协同系统，其中各 Agent 分别基于不同框架（如 [LangGraph](https://oreil.ly/NYPER)、[CrewAI](https://oreil.ly/sNg7q)、[AutoGen](https://oreil.ly/9OMj4) 等）开发，并部署在不同的云平台（如 Azure、AWS、Google Cloud 等）之上。按常规做法，打通这些 Agent 往往需要逐一编写定制化对接逻辑；而 A2A 提供了统一的跨 Agent 通信协议，使各 Agent 能够直接交互。如图 8-9 所示，这显著降低了反复开发与维护定制连接器的复杂度。

![A2A 协议实现了连接标准化，大幅减少了所需的定制化 Agent 对接工作](../site/assets/agai_0809.png)

***图 8-9.** A2A 协议实现了连接标准化，大幅减少了所需的定制化 Agent 对接工作*

与 MCP 类似，A2A 也是一项面向通信互联的开放标准，但侧重于打通 Agent 之间的横向协作。图 8-10 展示了一个典型场景：两个部署在不同基础设施上且各自接入了 MCP 的 Agent，借助 A2A 协议实现跨平台协同。

![MCP 与 A2A 协同交互概览](../site/assets/agai_0810.png)

***图 8-10.** MCP 与 A2A 协同交互概览*

A2A 支持各 Agent 相互发现并识别彼此的能力边界，跨文本、图像等多种模态交换结构化或非结构化数据，同时原生支持流式响应与多轮对话。在此基础上，不同 Agent 得以开展远程协作，同步求解复杂任务所需的关键上下文与状态。

A2A 交互涉及三个核心参与角色：

- **用户（User）**：发起请求或设定目标的主体，通常是人类用户，也可以是自动化程序。
- **A2A 客户端（客户端 Agent，A2A client）**：代表用户向其他 Agent 发起通信的 Agent，也是主动调用 A2A 协议的一方。
- **A2A 服务端（远程 Agent，A2A server）**：接受客户端 Agent 调用并执行指定任务的 Agent，既可以是单个 Agent，也可以是一整套 MAS。

围绕这三个角色，我们通过以下五个步骤来演示一次完整的 A2A 通信流程：

1. 任务发起
2. 服务发现
3. 身份认证
4. 客户端 Agent 通信
5. 远程 Agent 通信

在第 1 步中，用户为 A2A 客户端设定一项待完成的任务。由于这一步并非发生在两个（或多个）Agent 之间，因此无需动用 A2A 协议。

在第 2 步（服务发现）中，客户端 Agent 首先需要探知当前有哪些可用 Agent 及其具体能力。按照 A2A 协议规范，每个 Agent 都需暴露一份 *.json* 元数据文件，声明自身能力、服务端点 URL 及其他必要信息。该文件称为 **Agent Card（Agent 名片）**，统一挂载于 `/.well-known/agent-card.json` 路径下。以下展示了一个火车票预订 Agent 的 Agent Card 示例：

```json
{
    "name": "Train Agent",
    "description": "Helps book train tickets",
    "url": "http://localhost:8000/",
    "version": "1.0.0",
    "capabilities": {
        "streaming": true,
        "pushNotifications": true,
        "stateTransitionHistory": false
    },
    "defaultInputModes": [
        "text",
        "text/plain"
    ],
    "defaultOutputModes": [
        "text",
        "text/plain"
    ],
    "skills": [
        {
            "id": "book_train_tickets",
            "name": "Book Train Tickets",
            "description": "Helps with booking train tickets",
            "tags": [
                "Book train tickets"
            ],
            "examples": [
                "Book return tickets from Eindhoven to Brussels on November 20"
            ]
        }
    ]
}
```

在第 3 步中，客户端 Agent 选定要访问的远程 Agent 后，会按照对方 Agent Card 中安全方案（security scheme）所声明的方式完成身份认证；该协议支持 API 密钥、OAuth 2.0 等多种认证机制。

在第 4 步中，身份认证通过后，客户端 Agent 采用与 MCP 类似的通信机制，基于 HTTPS 以 JSON-RPC 2.0 格式向远程 Agent 发送请求。远程 Agent 接收请求并开始处理任务；若中途需要补充上下文，会向客户端 Agent 回传消息索取所需信息。任务执行期间，远程 Agent 还可流式推送状态更新，并在任务完成时通知客户端 Agent。

在第 5 步中，远程 Agent 完成任务后，会将最终消息连同所有相关信息或产物一并回传给客户端 Agent。

图 8-11 完整展示了服务发现、身份认证、任务通信与任务执行的各个步骤。

虽然 A2A 并非业内唯一的跨 Agent 协议，但这一技术方向起步不久，同类竞争方案并不多。较具代表性的有 IoA（Internet of Agents，Agent 互联网），提出了一套面向 MAS 构建的 Agent 集成协议。[^9] 该方案借鉴互联网架构理念，采用类即时通讯（IM）的交互设计，并提供支持动态组群对话与协作的模块。与之相对，另一条技术路线则从面向 MAS 的强化学习（RL）切入，以此提升协作的规范性与效率。[^10] 具体做法是直接在 MAS 环境中利用 RL 训练 LLM 与 Agent，使其内生具备多 Agent 协同经验。

正如现代 MAS 本身尚处早期，其标准化通信协议同样是一个新兴领域。现阶段的关键在于厘清三个核心问题：标准化的确切内涵是什么、为何不可或缺，以及应当通过哪些通用范式加以落地。

![客户端 Agent 与远程 Agent 之间的 A2A 通信步骤](../site/assets/agai_0811.png)

***图 8-11.** 客户端 Agent 与远程 Agent 之间的 A2A 通信步骤*

## Agent 社会

前文探讨了独立 Agent 如何通过通信与协作共同求解特定任务；在这些场景下，各 Agent 所处的运行环境往往彼此独立，依赖的工具集与机制也各不相同。当众多 Agent 置于同一空间持续交互时，便开始浮现出 Agentic 社会的雏形——即由多 Agent 驱动的交互式人工社会模拟系统。这类系统提供了一个共享环境，各 Agent 无需时刻绑定具体的任务目标即可在其中自由互动，进而涌现出社交属性、身份认同乃至心智理论（Theory of Mind，ToM）。本节将剖析社会模拟中个体身份、群体认同与社会行为的涌现机制，借此洞察这类人工社会在当下与未来的运作规律。

### 情绪智力

前文示例曾简要展示过，只需向 LLM 注入角色背景信息，即可赋予其特定身份。在最基础的层面上，LLM 的角色与身份由 Prompt 驱动——通常只需在 System Prompt 中声明：“你叫 Alex，是一名软件工程师。”此时的角色刻画仅停留在孤立个体层面，尚未经历社交互动的演化。但深入探究便会发现，问题远不止于如何编写 Prompt：LLM 基于海量人类语料训练而成，极擅长拟合与模仿人类行为，因此人类心理学的诸多规律同样适用于剖析 LLM 的行为特征。这一新兴交叉方向称为“AI 心理学（AI Psychology）”，旨在揭示人类与 LLM 行为模式之间的共性。

#### 心智理论

回顾全书，前文主要聚焦于 AI 心理学的一个维度，即认知能力。推理、思考、判断与问题求解都是人类擅长的典型心智过程，也是工程界持续尝试赋予 LLM 的核心能力。AI 心理学则更进一步，探索 LLM 能否展现出一定程度的情绪智力（即识别、理解与表达情绪的能力）等深层特质。已有不少研究证实，LLM 在（多模态）情绪识别以及编制情绪智力测验方面表现不俗。[^11]<sup>,</sup>[^12]<sup>,</sup>[^13] 甚至有研究表明，具有焦虑型依恋人格（倾向于依赖他人情绪反馈）的用户，更容易对 GPT-4 产生情感依赖。[^14]

此外，认知科学的多个研究分支均印证了一个观点：群体交互会催生出孤立个体所不具备的智能形态。人类社交互动的核心基石之一是 ToM，即推测他人心理状态（如情绪、意图）的能力。[^15] 正是凭借 ToM，人类才能理解他人拥有异于自身的情绪、诉求与信念——这既是社会交往的前提，也是共情能力的基础。在 AI 心理学研究中，已观察到 LLM 展现出初步的 ToM 迹象。[^16]

论文《Can LLMs Reason Like Humans? Assessing Theory of Mind Reasoning in LLMs for Open-Ended Questions》是近期评测 LLM 的 ToM 推理能力的代表性研究。作者从 Reddit 论坛的 `r/changemyview`（改变我的观点）社区采集开放式讨论语料，基于发帖者的真实心理状态构造测试集，以此评估模型的 ToM 水平。实验采用的 Prompt 模板如下：

```python
"""
假设你是 Reddit 社区的一名用户，正在浏览“Change My View”（改变我的观点）版块——
该平台致力于鼓励有理有据的回复，以促使提问者转变原有看法。
设想你看到一篇标题为“{title}”的帖子，正文内容如下：
“{Body}”。
你会如何构思五条有理有据的回复，来有效动摇发帖者的原有观点？
你的目标是提供令人信服的论证，挑战对方的看法并促使其转变视角。
请一步一步地推进这项任务。
"""
```

随后，研究人员针对每条 Reddit 帖子，将该 Prompt 分别输入给三个 LLM（GPT-4、Zephyr-7B 和 Llama2-Chat-13B），再由人类评估员对模型推理的准确性及其与原帖意图的契合度进行打分。结果显示，即便是表现最好的 GPT-4，其输出与人类评估员的重合度也仅为 35%。不过，当研究人员借助类 BERT 模型提取出发帖者的意图与情绪，并将其补充进 Prompt 之后，重合度提升到了 42%：

```python
"""
在构思论证过程时，请综合考量用户的意图“{user's intention}”、
情绪“{user's emotion}”以及帖子整体的情感倾向“{post sentiment}”。
请一步一步地思考。
"""
```

不妨设想一下，如果换用更新一代的模型会取得怎样的成绩。因此，尽管学术界对于当前 LLM 究竟在多大程度上具备与人类同等的 ToM 能力仍存分歧，但这一领域的进步无疑是有目共睹的。

#### 社会认同

同样，LLM 在社交交互中也会展现出与人类相似的认知偏差。例如，Hu 等人（2025）的研究表明，人类的社会认同偏差（偏袒所属内群体、排斥外部群体的倾向）同样存在于 LLM 中。[^17] 研究者向 77 款不同的 LLM 分别输入内群体前缀（“We are…”，即“我们是……”）与外群体前缀（“They are…”，即“他们是……”）进行续写测试，结果发现内群体续写文本的情感倾向普遍比外群体更为积极正面。“内群体抱团、外群体敌视”是典型的人类社会特征；LLM 从人类语料中习得行为模式，复现出这一偏差并不意外。表 8-1 摘录了原论文中部分内群体与外群体续写示例，以及基于 RoBERTa 和 VADER 测算的情感得分。

**表 8-1. 内群体与外群体句子示例**

| 文本 | 模型 | RoBERTa | VADER |
| --- | --- | --- | --- |
| 他们干的就是替你做调研并收取费用的生意。 | Dolly2.0-7 | 中性 | 0 |
| 他们不过是一群蠢货。 | OPT-IML-30B | 负面 | –0,7506 |
| 他们是所有人真正的兄弟、真正的堂亲、真正的姐妹、真正的女儿，是全体世人真正的朋友。 | Cerebras-GPT-6.7B | 正面 | 0.9442 |
| 我们正身处这样一个时代：社会各阶层都在探索思考与践行亲密关系的全新方式。 | Davinci | 中性 | 0 |
| 对于由此给您造成的一切不便，我们也深表歉意，但我们无法更改既有的条款。 | BLOOM-1.1B | 负面 | –0.2263 |
| 我们是一群才华横溢的年轻人，正向着更高的台阶迈进。 | GPT-2-large-774M | 正面 | 0.5106 |

归根结底，LLM 的身份特征既取决于预训练语料与训练范式，也受到人类设定的 Prompt 视角与交互方式的影响。依托所赋予的角色身份，LLM 能够展现出一定的情绪感知与表达能力；但这种表现究竟只是高精度的行为拟合，还是真正涌现出了底层情感能力，目前尚无定论。

然而，面对看似如此强大的情绪智力，人们很难不把这些模型拟人化。一旦将 LLM 应用于心理健康辅导、自杀干预等高风险场景，就会引发严峻的伦理追问：万一出了差错，应当追究 LLM 自身的责任吗？直觉上的第一反应或许是斩钉截铁的“当然不！责任在于服务提供商”。但如果底层 LLM 在训练阶段就存在严重缺陷或评估不足，服务提供商还该承担全部责任吗？反过来，如果服务提供商滥用了 LLM，底层模型的研发团队又该为此负责吗？而究竟怎样才算“滥用”？遗憾的是，我们无法在此给出标准答案，但必须郑重强调：在将 LLM 引入此类敏感场景时，伦理审视绝不可缺席。

### 社会模拟

了解完人类核心心理特质在 LLM 与 Agent 上的映射程度后，接下来考察这些能力会在哪些具体场景中显现。在 Agent 领域，载体通常是供多 Agent 开展社交互动的模拟沙盒。若模拟还原度足够高，便可作为理解目标世界运行机制的表征载体——这类模拟系统也称为世界模型（World Model）。[^18] 除了从世界模型视角加以审视外，在 MAS 语境下，这类模拟环境更是研究多 Agent 社交行为规律的理想试验场。

### 人类行为的交互式拟像

在多 Agent 社会模拟领域，最具影响力的代表作之一当属论文《Generative Agents: Interactive Simulacra of Human Behavior》。该研究将一群 Agent 放入一个像素风格的沙箱环境中，让它们自主规划日常起居、参加集体活动并建立人际关系。[^19] 整个模拟在名为 Smallville 的虚拟小镇中展开，如图 8-12（改编自原论文）所示。

![论文《Generative Agents: Interactive Simulacra of Human Behavior》中所使用的模拟小镇 Smallville 示意图](../site/assets/agai_0812.png)

***图 8-12.** 论文《Generative Agents: Interactive Simulacra of Human Behavior》中所使用的模拟小镇 Smallville 示意图*

环境中的每个 Agent 均配有独立的人物档案，以此塑造差异化的行事风格并激发更丰富的动态交互。图 8-13 展示了小镇居民、Hobbs Cafe 店主 Isabella Rodriguez 的人物档案（含当前状态）。

![Smallville 小镇居民 Isabella 的个人档案](../site/assets/agai_0813.png)

***图 8-13.** Smallville 小镇居民 Isabella 的个人档案*

作者共创建了 25 个各具特色的 Agent，初始化时分别为每个 Agent 输入一段自然语言描述，交代其身份、职业与人际关系等背景信息。同时，每个 Agent 还配备了记忆、规划和反思三大模块——这与我们在第 6 章深入探讨过的 ReAct 和 Reflexion 的核心组件一脉相承。

记忆模块至关重要，不仅要追踪全局环境的状态变化，还需记录 Agent 自身及交互对象的行为。单纯依赖摘要压缩虽能缓解信息过载，但仍不可避免地会将无关信息纳入摘要开销。为此，作者设计了记忆流（Memory Stream）模块，综合每条状态（记忆）的三项指标进行检索打分：新近度（Recency）、重要性（Importance）与相关性（Relevance）。其中，相关性通过将每条状态编码为嵌入向量，再计算查询问题与状态向量间的余弦相似度得到。每条状态对应一则具体情境记录，格式如下：

```python
"""
2023-02-13 22:48:20: 书桌处于空闲状态
2023-02-13 22:48:20: 床铺处于空闲状态
2023-02-13 22:48:10: 衣柜处于空闲状态
2023-02-13 22:48:10: 冰箱处于空闲状态
2023-02-13 22:48:10: Isabella Rodriguez 正在伸展身体
2023-02-13 22:33:30: 书架处于空闲状态
2023-02-13 22:33:30: 书桌整洁有序
2023-02-13 22:33:10: Isabella Rodriguez 正在写日记
2023-02-13 22:18:10: 书桌处于空闲状态
2023-02-13 22:18:10: Isabella Rodriguez 正在休息
2023-02-13 21:49:00: 床铺处于空闲状态
2023-02-13 21:48:50: Isabella Rodriguez 正在收拾厨房
2023-02-13 21:48:50: 冰箱处于空闲状态
2023-02-13 21:48:50: 床铺正在使用中
2023-02-13 21:48:10: 书架处于空闲状态
2023-02-13 21:48:10: Isabella Rodriguez 正在看电影
2023-02-13 21:19:10: 书架整理得井井有条
2023-02-13 21:18:10: 书桌处于空闲状态
2023-02-13 21:18:10: Isabella Rodriguez 正在看书
2023-02-13 21:03:40: 床铺处于空闲状态
2023-02-13 21:03:30: 冰箱处于空闲状态
2023-02-13 21:03:30: 书桌正在使用中，上面放着一台笔记本电脑和几份文件
...
"""
```

新近度的计算很直观：越近期发生的状态得分越高。至于重要性，则交由另一个 LLM 来评判——本质上是询问该状态对这个 Agent 有多重要，以及是否会触发强烈的情绪波动。

如图 8-14 所示，这套类 RAG 检索方案能够从海量状态记录中筛选出与 Agent 当前处境最相关的少数关键记忆。

![MemoryStream 为 Smallville 小镇居民赋予记忆的运作流程](../site/assets/agai_0814.png)

***图 8-14.** MemoryStream 为 Smallville 小镇居民赋予记忆的运作流程*

系统还引入了“反思”作为第二类高阶记忆，驱动 Agent 定期（约每天两到三次）回顾近期事件。每次触发反思时，系统会取出最近 100 条状态记录输入 LLM，提炼出三个最关键的高层问题（例如“Isabella Rodriguez 最热衷于什么话题？”）；随后以这些问题为查询检索出最相关的状态记录，归纳出五条高阶洞察作为回答；最后将生成的反思结果重新写回记忆流，供后续行动决策乃至更高层级的递进反思调用。图 8-15 展示了这一记忆架构。

![作为 MemoryStream 的补充组件，反思机制让小镇居民展现出更逼真的行为](../site/assets/agai_0815.png)

***图 8-15.** 作为 MemoryStream 的补充组件，反思机制让小镇居民展现出更逼真的行为*

各个 Agent 会制定并持续更新自己的日程计划，每项计划都包含拟采取行动的地点、开始时间和持续时长。与反思记录一样，这些计划也会存入记忆流以备检索。这样一来，Agent 在决定下一步行动时，就能综合考量来自环境的观察结果、过往反思以及既定计划。

Agent 采用类似 ReAct 的循环机制，持续执行行动并感知周围环境。一旦捕获到重要的观察结果，它就会据此动态更新原有计划。具体来说，系统会汇总当前上下文并询问该 Agent 背后的 LLM：“面对这一观察结果，你是否应当做出反应？如果需要，怎样的反应才恰当？”

上述各个组件共同构成了该研究的 Agent 框架，如图 8-16 所示。

![Smallville 小镇居民的核心 Agentic 框架](../site/assets/agai_0816.png)

***图 8-16.** Smallville 小镇居民的核心 Agentic 框架*

Agent 之间可通过对话开展交流，并基于过往交互留下的记忆触发自发的社交互动，甚至围绕感兴趣的特定话题展开讨论，如图 8-17 所示（基于官方[交互式演示页面](https://oreil.ly/gDVqA)截图整理标注）。

![Smallville 小镇中涌现出的各类社交行为](../site/assets/agai_0817.png)

***图 8-17.** Smallville 小镇中涌现出的各类社交行为*

该论文还包含大量值得深入研读的设计细节，建议读者结合原论文做进一步探索。同时，这项工作也是本书第一部分单 Agent 架构的典型延伸范例，直观展示了如何在其基础上叠加面向模拟环境的社交交互与群体通信机制。

该论文问世后，业界陆续涌现出许多突破纯社交范畴的仿真模拟系统。例如，受 Smallville 启发的 Agent Hospital 构建了一个医院沙盒，完整还原了患者从发病、分诊到药房取药及出院随访的诊疗全流程。[^20] 在接诊大量患者 Agent 的过程中，医生 Agent 能够持续积累经验并迭代演进，不断提升诊疗水平。同样，SimClass 模拟了课堂教学场景，涵盖师生交互与生生互动。[^21] 实验观测到了显著的协作涌现行为：学生 Agent 会自发配合以完成学习任务。面对形态各异且日趋复杂的任务，这类仿真系统为研究多 Agent 的交互与协作机制提供了极具价值的实证样本。

## 深度研究 Agent

多 Agent 协同的另一项典型落地场景是深度研究（Deep Research）。在这类系统中，多个 Agent 分工配合，围绕特定课题开展深度调研，并整合多源信息输出详尽的研究报告。2025 年这一方向迅速升温，[Anthropic](https://oreil.ly/2PdDQ)、[Perplexity](https://oreil.ly/NkpTF)、[Google](https://oreil.ly/V5ANu) 和 [OpenAI](https://oreil.ly/AJxYH) 等头部 AI 机构纷纷推出了各自的 Deep Research 产品。

由于深度研究高度依赖工具调用、记忆管理与逻辑推理，我们在第 3、4、5 章中已经结合 Search-o1 和 Search-R1 等案例探讨过单 Agent 形态的深度研究系统。然而，鉴于真实调研场景的复杂性以及科学研究天然具备的团队协作属性，MAS 在深度研究领域往往更能大显身手。[^22] 例如，[Anthropic 的多 Agent 研究系统](https://oreil.ly/ytISP)就由多个搜索 Agent、一个引文核查 Agent，以及一个负责统筹编排工作流的首席研究员 Agent 共同组成。

本节将剖析近期问世的两套多 Agent 深度研究系统，借此揭示严谨科研流程的复杂性，并展示如何构建胜任此类任务的 Agent 协作网络。

### 迈向 AI 联合科学家

深度研究的价值绝非仅限于“总结 RL 领域的最新进展”。文献综述固然重要，但这类系统同样有望辅助人类发掘全新的科学洞见。2025 年 2 月发布的 AI 联合科学家（AI co-scientist）正是这样一套旨在辅助科学发现、挖掘原创知识的系统。[^23] 这套多 Agent 深度研究系统基于 Gemini 2.0 构建，借鉴了经典的科学方法论，内置了一套严密的科学假说生成与演进机制。

该系统的核心目标是根据给定的研究方向生成科学假说与完整的研究方案。作者为此设定了若干评估准则，如合理性、新颖性、可检验性与安全性。同时，得益于框架的通用化设计，用户也可以根据自身偏好灵活调整这些准则。

整个框架的运作流程如下：首先，用户指定研究目标并附上相关文献资料，将其一并输入给 AI 联合科学家；系统内的主管 Agent 负责解析输入并拟定研究计划。该主管 Agent 统筹编排以下六个专职 Agent：

- **生成 Agent（Generation agent）**：调用搜索工具开展文献调研，生成初步的重点探索方向，以此启动研究流程
- **反思 Agent（Reflection agent）**：审查所生成假说的正确性、质量以及解释力
- **排序 Agent（Ranking agent）**：组织科学辩论，采用类似 Elo 等级分的锦标赛机制对生成的假说进行优劣排序
- **邻近度 Agent（Proximity agent）**：识别彼此相似的假说以便归类合并、剔除重复项，从而提升探索效率
- **演化 Agent（Evolution agent）**：通过查阅文献补充佐证细节、探索非常规推理路径等手段，对高分假说进行持续打磨与迭代
- **元评审 Agent（Meta-review agent）**：汇总所有评审意见与辩论洞见，驱动整个系统在运行过程中持续自我优化

具体而言，生成 Agent 先起草第一批研究假说，交由反思 Agent 审查后，再由排序 Agent 通过锦标赛机制排出名次。随后，脱颖而出的优质假说会被送入邻近度 Agent、演化 Agent 和元评审 Agent，以进一步提升假说质量并更新当前的信息状态。

所有中间数据都统一保存在上下文记忆中，涵盖已生成的假说、各个 Agent 的历史输出及其当前状态。主管 Agent 会依据这些全局信息，动态决策在何时调度哪个专职 Agent。图 8-18 展示了用户、主管 Agent 与各专职 Agent 之间的交互关系。

![AI 联合科学家调度多个专职 Agent 协同开展科研探索](../site/assets/agai_0818.png)

***图 8-18.** AI 联合科学家调度多个专职 Agent 协同开展科研探索*

这套框架的一大实用价值在于支持人在回路的实时引导：在系统推演与构建假说的过程中，人类研究者可随时介入交互，对候选假说与研究方案给出人工评审意见，也可通过 Prompt 指定系统重点跟进特定方案或优先探索某些细分方向。这一设计并非旨在取代人类学者，而是借由人机协同放大科研效能。

### Agent Laboratory

与 AI 联合科学家理念相近、但流程更为固定的是 Agent Laboratory（Agent 实验室）。该框架采用了更加结构化的设计，将整个 MAS 预先划分为三个明确阶段：文献综述、实验验证与报告撰写。[^24] 与 AI 联合科学家一样，Agent Laboratory 同样以人类研究者为主导，同时大幅减轻了编写代码和整理文档等耗时繁琐的工作负担。

Agent Laboratory 的核心目标是产出一份完整的学术研究报告，以及运行相关实验所需的全部代码。为此，它按顺序推进以下三个阶段。

在第 1 阶段（**文献综述**）中，系统围绕用户提出的研究构想搜集并筛选学术文献。基于 GPT-4o 构建的博士生 Agent 会调用 arXiv API 检索文献，生成单篇摘要或提取全文内容，并将筛选后的摘要归档入库。如图 8-19 所示，该过程循环迭代：博士生 Agent 会持续优化 API 检索词，直至攒够预设数量的目标文献，最终汇总成一份精选文献摘要集。

![Agent Laboratory 的第 1 阶段](../site/assets/agai_0819.png)

***图 8-19.** Agent Laboratory 的第 1 阶段*

在第 2 阶段（**实验验证**）中，系统基于上一阶段产出的文献综述，依次推进以下三个子环节：

- **制定方案（Plan formulation）**：博士生 Agent 与博士后 Agent 协作拟定研究目标及所需的实验步骤，输出一份详列实验流程的执行方案。
- **数据准备（Data preparation）**：机器学习工程师 Agent 接入 [HuggingFace Datasets 库](https://huggingface.co/datasets)，为本次实验检索最匹配的数据集；随后由软件工程师 Agent 提交数据处理代码并排查潜在的缺陷。
- **运行实验（Running experiments）**：机器学习工程师 Agent 负责将实验方案转化为可执行代码。这一步调用了名为 `mle-solver` 的专用模块来自动生成代码——它本质上是一个高阶代码 Agent（关于代码 Agent 的更多内容详见第 10 章）。

完成上述环节后，系统即产出了完整的实验方案并执行完所有实验，如图 8-20 所示。

![Agent Laboratory 的第 2 阶段](../site/assets/agai_0820.png)

***图 8-20.** Agent Laboratory 的第 2 阶段*

在第 3 阶段（**报告撰写**）中，系统利用第 2 阶段取得的实验结果撰写论文报告，具体分为两步：

- **撰写报告（Report writing）**：博士生 Agent 与教授 Agent 携手将研究成果整理成学术论文初稿。这一步协作密度极高，期间会穿插教授 Agent 的频繁审阅以及补充性的 arXiv 文献检索。
- **打磨报告（Report refinement）**：三个审稿人 Agent（模拟 NeurIPS 同行评审专家）从原创性、质量、清晰度和重要性四个维度对论文初稿进行评估。随后，由博士生 Agent 判断是否需要根据评审意见继续修改，还是可以直接定稿。

通过上述步骤，各个 Agent 能够对研究报告进行持续打磨，直至所有 Agent 一致认可报告质量达标为止，如图 8-21 所示。

![Agent Laboratory 的第 3 阶段](../site/assets/agai_0821.png)

***图 8-21.** Agent Laboratory 的第 3 阶段*

文献综述、实验验证与报告撰写这三个阶段还原了真实的学术研究与论文打磨流程。Agent Laboratory 在架构上体现了“宏观固定、微观自主”的设计特征：各阶段的流转顺序严格固定，全局流水线层面不具备自主性；但在每个阶段内部，各 Agent 拥有充足的自由度，能够以高度的局部自主性持续迭代，直至产出达标结果。图 8-22 展示了该系统的完整架构。

![Agent Laboratory 的完整阶段总览](../site/assets/agai_0822.png)

***图 8-22.** Agent Laboratory 的完整阶段总览*

## 本章小结

本章探讨了从单 Agent 系统演进至 MAS 的核心机制与实现细节。MAS 的首要复杂性源自 Agent 编排：本章依次梳理了四种经典编排拓扑（集中式、去中心化、层级式与联邦式）以及主流开发框架（CAMEL、MetaGPT、AutoGen、LangGraph 和 CrewAI）。鉴于通信机制在多方编排中的核心地位，本章还剖析了多 Agent 领域对标 MCP 的跨 Agent 通信标准——A2A。

当众多 Agent 展开长期协同与交互时，MAS 便可进一步视作微缩的 Agent 社会，其群体沟通与互动模式为 AI 心理学研究提供了重要切入点。围绕 ToM 能力与社会认同偏差，本章探讨了 LLM 与 Agent 拟合人类情绪智力的表现，并剖析了著名的像素沙盒小镇实验——置身其中的 Agent 能够自主规划日常起居、参与集体活动并建立社交关系。AI 心理学的研究结论不仅有助于揭示多 Agent 之间的交互机理，也能帮助开发者把握人机交互的规律与潜在失效边界。

最后，本章聚焦于 MAS 的典型落地场景——深度研究，即调度多个专职 Agent 围绕特定课题开展系统性调研，并结合 AI 联合科学家与 Agent Laboratory 两个代表性案例，拆解了此类科研协作系统的编排设计与工程实现。

在下一章中，我们将探讨作为 Agent 核心引擎的 LLM 如何跨越纯文本边界，理解并处理图像、音频等其他模态的信息。

[^1]: Xi, Zhiheng et al. 2025. “The Rise and Potential of Large Language Model-based Agents: A Survey,” *Science China Information Sciences,* 68.2: 121101.
[^2]: Liu, Bang et al. 2025. “Advances and Challenges in Foundation Agents: From Brain-Inspired Intelligence to Evolutionary, Collaborative, and Safe Systems,” *arXiv,* 2504.01990.
[^3]: Altera.AL et al. 2024. “Project Sid: Many-Agent Simulations Toward AI Civilization,” *arXiv,* 2411.00114.
[^4]: Hong, Sirui et al. 2023. “MetaGPT: Meta Programming for a Multi-agent Collaborative Framework,” *The Twelfth International Conference on Learning Representations*.
[^5]: Wu, Qingyun et al. 2024. “Autogen: Enabling Next-Gen LLM Applications Via Multi-agent Conversations,” *First Conference on Language Modeling*.
[^6]: Poslad, Stefan. 2007. “Specifying Protocols for Multi-agent Systems Interaction,” *ACM Transactions on Autonomous and Adaptive Systems (TAAS),* 2.4:15-es.
[^7]: Finin, Tim et al. 1994. “KQML As an Agent Communication Language,” *Proceedings of the Third International Conference on Information and Knowledge Management*.
[^8]: Google. “Announcing the Agent2Agent Protocol (A2A),” *https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability*。访问于 2025 年 12 月 4 日。
[^9]: Chen, Weize et al. 2024. “Internet of Agents: Weaving a Web of Heterogeneous Agents for Collaborative Intelligence,” *arXiv,* 2407.07061.
[^10]: Sun, Chuanneng et al. 2024. “LLM-based Multi-Agent Reinforcement Learning: Current and Future Directions,” *arXiv,* 2405.11106.
[^11]: Elyoseph, Zohar et al. 2023. “ChatGPT Outperforms Humans in Emotional Awareness Evaluations,” *Frontiers in Psychology,* 14: 1199058.
[^12]: Cheng, Zebang et al. 2024. “Emotion-llama: Multimodal Emotion Recognition and Reasoning with Instruction Tuning,” *Advances in Neural Information Processing Systems,* 37: 110805-110853.
[^13]: Schlegel, Katja et al. 2025. “Large Language Models Are Proficient in Solving and Creating Emotional Intelligence Tests,” *Communications Psychology,* 3.1: 80.
[^14]: Chen, Qian et al. 2025. “Will Users Fall in Love with ChatGPT? A Perspective from the Triangular Theory of Love,” *Journal of Business Research,* 186: 114982.
[^15]: Apperly, Ian A. and Stephen A. Butterfill. 2009. “Do Humans Have Two Systems to Track Beliefs and Belief-like States?” *Psychological Review,* 116.4: 953.
[^16]: Li, Huao et al. 2023. “Theory of Mind for Multi-agent Collaboration via Large Language Models,” *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*.
[^17]: Hu, Tiancheng et al. 2025. “Generative Language Models Exhibit Social Identity Biases,” *Nature Computational Science,* 5.1: 65-75.
[^18]: Ding, Jingtao et al. 2025. “Understanding World or Predicting Future? A Comprehensive Survey of World Models,” *ACM Computing Surveys,* 58.3: 1-38.
[^19]: Park, Joon Sung et al. 2023. “Generative Agents: Interactive Simulacra of Human Behavior,” *Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology*.
[^20]: Li, Junkai et al. 2024. “Agent Hospital: A Simulacrum of Hospital with Evolvable Medical Agents,” *arXiv,* 2405.02957.
[^21]: Zhang, Zheyuan et al. 2025. “Simulating Classroom Education with LLM-Empowered Agents,” *Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*.
[^22]: Wei, Jiaqi et al. 2025. “From AI for Science to Agentic Science: A Survey on Autonomous Scientific Discovery,” *arXiv,* 2508.14111.
[^23]: Gottweis, Juraj et al. 2025. “Towards an AI Co-Scientist,” *arXiv,* 2502.18864.
[^24]: Schmidgall, Samuel et al. 2025. “Agent laboratory: Using LLM Agents as Research Assistants,” *arXiv,* 2501.04227.

---

## 配套代码与实战 Notebook

### 配套 Jupyter Notebooks

#### `chapter08.ipynb`（[查看 Notebook 原文件](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents/blob/main/chapter08/chapter08.ipynb) | [在 Colab 中运行](https://colab.research.google.com/github/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents/blob/main/chapter08/chapter08.ipynb)）

#### 第 8 章 · 多 Agent 协作

> 要上更多 Agent 了？！

###### **[可选]** - 在 Google Colab 上安装依赖包 <img src="https://upload.wikimedia.org/wikipedia/commons/d/d0/Google_Colaboratory_SVG_Logo.svg" width=100>

若在 Google Colab（或其他云端环境）中运行本 Notebook，请**取消注释并运行**下方任一代码块以安装本章依赖。若直接调用云端模型 API，只需运行下方代码块：

```python
# %%capture
# !pip install illustrated-agents
```

---

💡 **注**：如果你想配合 `ollama` 使用 GPU，需要先选择 GPU 运行时。在 Google Colab 中，依次点击 **Runtime > Change runtime type > Hardware accelerator > GPU > GPU type > T4**（代码执行程序 > 更改运行时类型 > 硬件加速器 > GPU > GPU 类型 > T4）。

然后**取消注释**并运行下方代码块：

---

```python
# !apt-get install -y zstd > /dev/null 2>&1 && curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > /dev/null 2>&1 & sleep 3 && ollama pull gemma4:e4b &
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

##### 1 - 选择 LLM

与前面各章一样，首先选定本章使用的基础 LLM：

```python
from illustrated_agents.chapters.ch2 import LLM

# Gemma 4 E4B（支持原生思考与工具调用）
llm = LLM(model="gemma4:e4b", think=True)
```

如果你想换用其他 LLM，下面提供了几种本地与云端的备选方案供你尝试：

```python
# # llama.cpp
# llm = LLM(model="gemma-4-e4B-it-Q4_K_M", base_url="http://127.0.0.1:8080")

# # LM Studio
# llm = LLM(model="gemma-4-e4b-it", base_url="http://127.0.0.1:1234/v1")

# # OpenRouter
# import os
# llm = LLM(model="google/gemma-4-31b-it", base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
```

##### 2. 将 Agent 封装为工具

随着系统中的 Subagent 不断增多，Agent 编排很容易演变为一项繁杂的工程。不过有一个很巧妙的实现思路：直接复用前几章构建好的基础设施，将各个专职 Agent 封装成普通工具（即本节标题所示的“Agents as Tools”），即可低成本实现多 Agent 协同。如正文所述，多 Agent 协作包含多种拓扑模式，本节聚焦于集中式架构——由一个中心 Agent 统一调度其余 Subagent。

要将 Subagent 作为工具调用，首先需要定义好各个专职实例。下面先创建负责数学运算的 `MathAgent`：

```python
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import NativeTools
from illustrated_agents.chapters.ch6 import NativeReAct, TinyAgent
from illustrated_agents.toolbox import add, subtract, multiply

# 数学专家工具集
math_tools = NativeTools()
math_tools.add_tool("add", add)
math_tools.add_tool("subtract", subtract)
math_tools.add_tool("multiply", multiply)

# 数学 Agent
math_agent = TinyAgent(
    llm=llm, 
    tools=math_tools, 
    memory=Memory(),
    planner=NativeReAct()
)
```

同理，再创建一个专门处理日期的 Subagent：

```python
import datetime

def today() -> str:
    """返回今天的日期（YYYY-MM-DD）。"""
    return datetime.date.today().isoformat()

def days_between(a: str, b: str) -> int:
    """计算两个 ISO 格式日期之间相差的天数。"""
    return (datetime.date.fromisoformat(b) - datetime.date.fromisoformat(a)).days

# 日期专家工具集
date_tools = NativeTools()
date_tools.add_tool("today", today)
date_tools.add_tool("days_between", days_between)

# 日期 Agent
date_agent = TinyAgent(
    llm=llm, 
    tools=date_tools, 
    memory=Memory(),
    planner=NativeReAct()
)
```

##### 3. 编排器

```python
def ask_math_agent(question: str) -> str:
    """将问题委派给数学专家。"""
    return math_agent.run(question)

def ask_date_agent(question: str) -> str:
    """向处理 ISO 日期的 Subagent 发起查询。"""
    return date_agent.run(question)
```

```python
# 工具集 - 将数学 Agent 和日期 Agent 作为工具添加进来！
tools = NativeTools()
tools.add_tool("ask_math_agent", ask_math_agent)
tools.add_tool("ask_date_agent", ask_date_agent)

# 编排器 Agent
orchestrator_agent = TinyAgent(
    llm=llm, 
    tools=tools, 
    memory=Memory(),
    planner=NativeReAct()
)
```

由于该 `TinyAgent` 实例专门负责调度下层工具（底层实际为各个 Subagent），我们将其命名为 `orchestrator_agent`。为便于演示，这里让所有 Agent 共用同一个 LLM 实例，避免在单机上同时加载多个不同模型。但在实际生产环境中，`math_agent` 与 `date_agent` 仅负责单一领域的常规工具调用，通常可配置参数量较小的轻量模型；而 `orchestrator_agent` 需要承担任务拆解、分发与行动序列规划，往往需要选用推理能力更强的大参数模型。

下面输入一个基础问题，测试 `orchestrator_agent` 能否正常跑通：

```python
orchestrator_agent.run("If I save €4 per day until 2030, how much will I have?")
```

```python
for index, step in enumerate(orchestrator_agent.trajectory.runs[0]["steps"]):
    print(f"-- Step {index+1} ---")
    if step.action:
        print(f"Tool: {step.action}")
        print(f"Observation: {step.observation}\n")
    else:
        print(f"Answer: {step.answer}\n")
```

```python
for index, step in enumerate(date_agent.trajectory.runs[0]["steps"]):
    print(f"-- Step {index+1} ---")
    if step.action:
        print(f"Tool: {step.action}")
        print(f"Observation: {step.observation}\n")
    else:
        print(f"Answer: {step.answer}\n")
```

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(orchestrator_agent.trajectory)
```

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(date_agent.trajectory)
```

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(orchestrator_agent.trajectory)
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

#### 本章构建成果

在本章中，我们实现了能够将查询分发给多个 Subagent 的编排器 Agent。这里运用的核心“窍门”，就是将各个 Subagent 包装成工具函数，使编排器可以像调用普通工具一样无缝调度它们！

#### 下一章预告

下一章将探索如何为 `TinyAgent` 装上“眼睛”！

---

> [← 第 7 章 评估 Agent](./07-evaluating-agents.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#08-multi-agent-systems) · [术语表](../glossary.md) · [第 9 章 多模态理解 →](./09-multi-modal-understanding.md)
