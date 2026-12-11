> [← 第 9 章 多模态理解](./09-multi-modal-understanding.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#10-code-agents-and-code-llms) · [术语表](../glossary.md) · [后记 →](./11-afterword.md)

# 第 10 章 代码 Agent 与代码大模型

论潜在影响力的广度与深度，代码 Agent 无疑是最具威力的 AI Agent 品类之一。2020 年 LLM 达到 GPT-3 的参数规模后，代码生成便成了最早落地的应用方向之一；第 3 章也提到，代码生成同样是推理型 LLM 解决复杂推理问题的核心抓手。代码之所以成为 LLM 重点攻坚的领域，主要有两方面原因：第一，从软件工程到科研、数据分析与可视化，海量知识工作都可以编码表达；第二，对模型训练尤为关键的是，代码往往支持自动验证——直接运行或跑一遍测试，就能拿到代码是否生效的明确反馈信号。正是这种可验证性，让编程任务比缺乏客观检验标准的开放式任务更容易攻克。

本章将系统拆解代码 Agent 的技术全貌：先梳理代码 Agent 的使用者与构建者生态，剖析软件工程 Agent 的独特之处，再从零动手实现一个代码 Agent，最后深入底层代码 LLM 的训练方法。

## 代码 Agent 与代码大模型的用户和构建者

在探讨代码 Agent 的构建方法之前，有必要先厘清它的目标受众——不同使用者与构建者的诉求截然不同。图 10-1 梳理了其中的核心角色。

![代码 Agent 的目标受众涵盖终端用户、专业软件开发者以及 AI 研究人员](../site/assets/agai_1001.png)

***图 10-1.** 代码 Agent 的目标受众涵盖终端用户、专业软件开发者以及 AI 研究人员*

总体来看，相关角色可分为使用者与构建者两大类。代码 Agent 的使用者按接触代码的深度可分为三类：第一类只需要图表或分析报告等非代码产物，全程甚至无需看到代码；第二类是氛围编程者（Vibe Coder），目标是做出可运行的软件，但全程通过自然语言交互驱动，把实现细节全权交给 Agent；第三类是专业软件工程师，直接在代码库中阅读、审查代码，并指挥 Agent 协同开发。构建者同样分为两类：一类负责工程组装，围绕模型搭建工具、上下文与执行循环（本章稍后也将动手实现）；另一类则负责训练支撑整套体系的底层代码 LLM。

日常使用中，用 LLM 生成代码已十分普遍，而代码 Agent 将这一能力推向了全新高度：它不仅能实际运行代码、排查报错，还能通过多步迭代攻克规模与复杂度不断升级的任务。图 10-2 通过三个典型场景，展示了从基础 LLM 代码生成到高阶代码 Agent 的演进脉络。

![代码 Agent 将 LLM 的代码生成能力提升到新高度，从而能够解决更复杂的问题](../site/assets/agai_1002.png)

***图 10-2.** 代码 Agent 将 LLM 的代码生成能力提升到新高度，从而能够解决更复杂的问题*

第一个场景是最基础的交互模式：用户通常在对话界面（Playground UI）中让 LLM 编写特定代码片段。第二个场景更具突破意义，使用者无需具备开发背景——LLM 生成代码后直接在执行环境中运行，并将最终结果呈现给用户，这类工作流让代码 Agent 得以覆盖庞大的非技术人群。第三个场景则是用代码 Agent 辅助专业软件研发：此时任务规模显著扩大，往往要经历数十乃至上百步迭代才能交付结果，对底层执行环境的完备性也提出了更高要求。

本章先剖析代码 Agent 的构建架构与核心工具链，随后深入探讨驱动 Agent 的底层代码 LLM，厘清究竟具备哪些特质的模型更胜任代码 Agent 任务。

## 构建代码 Agent

许多读者一看到“代码 Agent”，脑海里首先浮现的就是类似 Cursor 的软件工程 Agent。这固然是核心品类之一，但我们不妨先从受众面广得多的场景讲起——服务非程序员群体的代码 Agent。

### 服务非程序员的代码 Agent

借助代码 Agent，非程序员也能直接调用过去难以企及的编程工具，数据分析便是典型场景。以图 10-3 为例，我们具体拆解代码 Agent 处理图表绘制请求的全过程。

![Agent 编写代码获取数据，并调用绘图库渲染生成可视化图表](../site/assets/agai_1003.png)

***图 10-3.** Agent 编写代码获取数据，并调用绘图库渲染生成可视化图表*

当我们要求 Agent 绘制图表时，期望它完成以下几个核心动作：

- **1. 数据获取**：Agent 需要决定使用哪种工具来获取绘图所需的数据。简单场景下直接调用网页搜索工具即可，但复杂场景下可能需要 Agent 自行编写代码来获取数据。

- **2. 绘制图表**：拿到所需数据后，Agent 需要编写绘图代码，并返回生成的图表。
- **3. 故障排查**：我们不能假设一切都会一帆风顺：数据可能无法访问，模型编写的查询语句也可能存在错误或受限于已知信息。因此，必须提前为 Agent 可能遇到的各种失败情况做好预案。很多时候，只要把执行环境抛出的报错传回给 LLM，它就能在下一步自行恢复。这正是第 6 章介绍的 ReAct（推理与行动交替范式）循环在发挥作用：报错只是另一条观察结果，模型会据此推理并尝试修正后的行动。不过，我们不能单靠模型自己纠错；针对具体故障场景设计越充分的预案，终端用户的体验就越好。

在整个过程中，用户无需查看或接触任何代码。这种“代码隐身”的交互机制，正是此类系统打破技术门槛、大幅拓宽受众边界的核心支点。

### 代码工具

代码工具是将 LLM 接入软件系统的关键组件。模型负责决定要做什么，工具则负责在真实环境中执行具体行动——比如在沙箱环境中运行代码、执行 Shell 命令或查询数据库。图 10-4 展示了另一个绘图请求，从中可以清楚看到具体的代码工具（SQL 工具与 Python 执行工具）是如何将 LLM 与对应的执行环境连接起来的。

![代码 Agent 通过两步轨迹（Trajectory）完成请求，并在每一步调用不同的工具](../site/assets/agai_1004.png)

***图 10-4.** 代码 Agent 通过两步轨迹（Trajectory）完成请求，并在每一步调用不同的工具*

理解代码工具的能力边界，有助于厘清代码 Agent 的整体设计空间。以下逐一剖析几类核心代码工具。

#### 文件操作工具

文件读取、检索与编辑是代码 Agent 最基础的操作。工程上通常将这些能力拆分为独立工具，分别配置权限控制与安全校验，使 Agent 能够检索目标文件、修改内容、新建文件及遍历目录树。在底层实现上，这类工具大多基于标准命令行工具封装而成（也有部分采用原生 API 实现）。

常配备给代码 Agent 的文件操作工具包括：

- 读取完整文件（例如 `cat`）。
- 读取文件的指定片段，以便在处理长文件时更高效地管理模型上下文（例如 `sed`、`head`、`tail`）。
- 列出目录中的文件（例如 `ls`）。
- 按指定模式匹配文件名（例如 `glob`）。
- 搜索文件内容（例如 `grep`）。

#### 代码解释器沙箱环境

代码解释器（或称沙箱）是一种权限比完整虚拟机更受限的代码执行环境。从安全视角来看，这层隔离必不可少：LLM 生成的代码并非绝对安全，Agent 一旦失控，可能会误删关键文件、破坏宿主机系统，甚至将隐私数据外泄给第三方。这类风险既可能源于蓄意攻击（如利用 Prompt 注入诱导执行恶意指令），也可能是 Agent 在正常执行任务时因缺乏全局考量而做出的莽撞操作。

沙箱环境必须设置明确的计算资源上限（如内存、处理器和磁盘空间），并且通常是临时性的（用完即毁），这样能带来两点保障：

1. 为每位用户或每次会话创建全新的环境。这不仅让沙箱环境的初始状态（例如预装了哪些软件包）完全可预期，还能确保用户 A 的数据与用户 B 的 Agent 彻底隔离。
2. 会话结束时自动销毁数据，不留存任何持久化数据。

出于安全考量，沙箱通常会限制可执行命令的白名单，并支持按需开关公网访问权限。每一项限制本质上都是在便利性与安全性之间做权衡：为了避免 Agent 执行受阻，开发者很容易倾向于放开宽泛的权限；但每多开放一项能力，误操作或恶意攻击的爆炸半径就会随之扩大。后文探讨命令行工具与最小权限原则时，还会进一步剖析这一取舍策略。

如今，代码沙箱已成为各大模型厂商与 Agent 平台的标准商业化组件；许多日常工具其实早已在后台静默调用代码解释器来辅助完成任务。以 Gemini 为例，其官方 API 原生内置了专属的代码执行工具，调用方式如下面的代码所示。

运行本章示例无需依赖任何云端托管服务：后文动手实现的 `TinyAgent` 基于本地开源模型构建，可直接在本地机器上执行代码：

```python
## 在终端中使用以下命令安装：
## pip install google-genai
 
## 需要从 Google AI Studio 获取 Gemini API 密钥（免费额度，无需绑定信用卡）
## 注意：免费额度下的 Prompt 可能会用于改进 Google 产品，
## 因此请勿发送任何敏感信息
## 将密钥配置到环境变量中，例如：
##   export GEMINI_API_KEY="..."
 
from google import genai
from google.genai import types
 
# 也可以直接在这里传入 API 密钥：genai.Client(api_key="<api_key>")
client = genai.Client()
 
system_message = """
You are a personal math tutor. When asked a math question,
write and run code using the code execution tool to answer the question.
"""
 
prompt = "We sell 5,000 units a month at $29 each, and each unit costs 
$14 to make. If we cut the price 10% and that lifts volume 10%, what's the change 
in monthly profit?"
 
# 查看最新可用模型列表：
https://ai.google.dev/gemini-api/docs/models
 
resp = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=prompt,
    config=types.GenerateContentConfig(
        system_instruction=system_message,
        tools=[types.Tool(code_execution=types.ToolCodeExecution())],
    ),
)
```

检查返回的响应对象可以看到，模型编写了如下代码：

```python
# 原始方案
original_units = 5000
original_price = 29
cost_per_unit = 14
 
original_revenue = original_units * original_price
original_cost_of_goods = original_units * cost_per_unit
original_profit = original_revenue - original_cost_of_goods
 
print(f'{original_profit=}')
 
# 新方案
price_cut_percentage = 0.10 # 10%
volume_lift_percentage = 0.10 # 10%
 
new_price = original_price * (1 - price_cut_percentage)
new_units = original_units * (1 + volume_lift_percentage)
 
new_revenue = new_units * new_price
new_cost_of_goods = new_units * cost_per_unit
new_profit = new_revenue - new_cost_of_goods
 
print(f'{new_profit=}')
 
# 利润变化
change_in_profit = new_profit - original_profit
 
print(f'{change_in_profit=}')
 
```

代码运行后，以下执行结果会传回给模型：

```python
original_profit=75000
new_profit=66550.0
change_in_profit=-8450.0
```

模型拿到所需的计算结果后，生成了最终回复：

```python
[...] Cutting the price 10% and lifting volume 10% would result in 
a **decrease of $8,450** in monthly profit.
```

图 10-5 展示了这一执行过程的两个步骤：首先，模型编写用于计算答案的代码，并将其发送给工具执行；随后，执行结果返回给模型，模型据此推进下一步——向用户呈现最终答案。

在底层实现上，OpenAI 会在后台拉起一个独立容器来运行该段代码并单独计费。因此，执行完这条轨迹共产生两部分开销：按 Token 计量的 LLM 推理费用，以及按会话计费的单容器运行费用。

![Agent 与代码解释器的交互循环：LLM 编写代码并发送给代码解释器，再根据执行输出决定下一步行动](../site/assets/agai_1005.png)

***图 10-5.** Agent 与代码解释器的交互循环：LLM 编写代码并发送给代码解释器，再根据执行输出决定下一步行动*

即便继续使用同一个模型，代码执行也有其他选择。我们可以接入第三方商业厂商提供的托管沙箱服务，例如 [Modal](https://modal.com)、[Daytona](https://daytona.io)、[E2B](https://e2b.dev) 和 [Together Code Sandbox](https://together.ai/sandbox)。这些服务都提供了 SDK 或 API，用于接收 Agent 要执行的代码并返回运行结果，同时屏蔽底层环境管理的复杂性。

此外也可以自建代码解释器：基于 [Open Interpreter](https://oreil.ly/De0U5) 或 [E2B 开源仓库](https://github.com/e2b-dev/e2b) 等开源方案，即可在自主可控的隔离容器中部署 Python 沙箱来运行 Agent 代码。当业务存在严苛的安全合规或内网隔离要求、外部托管服务无法满足时，投入精力自建沙箱便是合理的工程选择。

#### 命令行工具

代码解释器出于安全考量施加了诸多限制；若在此基础上再进一步，便是赋予模型访问命令行的更大权限，让它能够调用丰富的命令行工具，更深度地控制计算机或专用虚拟机。当模型需要检查或修改运行环境时（例如安装代码解释器镜像中未预装的 Python 包），就离不开这一层级的权限。像 Cursor、Claude Code 这类软件工程 Agent 在日常工作中通常也需要命令行权限，用来配置环境、运行 Python 脚本、执行单元测试等。

毋庸置疑，一旦向 LLM 开放不受限制的命令行权限，很快就会演变成一场安全噩梦。近期多项研究都在强调：必须把代码 Agent 的执行环境视作对抗性攻击面，而不能当成温和可信的后端。例如，2024 年的论文 [“RedCode: Risky Code Execution and Generation Benchmark for Code Agents”](https://arxiv.org/abs/2411.07781) 提出了一套代码 Prompt 基准测试，专门探测 Agent 是否会做出文件删除、权限提升或网络滥用等危险行为。2025 年的另一项研究 [“SandboxEval: Towards Securing Test Environment for Untrusted Code”](https://arxiv.org/abs/2504.00018v1) 则梳理了沙箱环境在安全方面的核心风险维度：

1. 暴露系统、目录及元数据信息
2. 篡改文件系统的结构、内容与权限
3. 发起外部网络通信与高危操作

近期研究进一步将视角从单一沙箱延伸至 2026 年兴起的个人 Agent 系统。2026 年发表的论文 [“Your Agent, Their Asset: A Real-World Safety Analysis of OpenClaw”](https://arxiv.org/abs/2604.04759) 对此类系统开展了首次真实环境安全评估，发现只要对其持久化状态中的任一维度（能力、身份或知识）实施投毒，攻击成功率便会从约 25% 飙升至 64%～74%。研究指出，这种风险敞口属于架构层面的固有缺陷，而非靠常规打补丁就能修复的局部漏洞。

正因存在上述威胁，IDE 中的编程 Agent 通常会在执行命令前弹窗请求人工审批，由开发者充当最终把关人，逐条审查放行。当审批者像专业开发者那样具备研判命令后果的能力时，这套机制行之有效；但对于本章开头提到的非技术用户，由于无从判断命令的实际行为，人工审批便形同虚设。无论是恶意用户的蓄意诱导，还是模型考虑不周的误操作，都可能引发数据丢失等严重后果。因此，安全防线必须由 Agent 构建者在架构设计阶段前置落实：严格遵循最小权限原则，仅授予完成任务所必需的权限与数据访问范围，并收紧任务与工作流边界，将潜在失误的影响隔离在可控范围内。这些边界必须由构建者预先固化，绝不能交由 Agent 在运行时自行裁量。

#### Computer Use（计算机操作）工具

Computer Use 工具与运行在虚拟机上的命令行工具类似，核心区别在于它能直接操控操作系统 UI，并持续截取界面画面作为关键输入传给底层的视觉-语言模型。在需要操控 Microsoft Excel 等桌面应用，或是前端开发 Agent 需要验证页面在特定浏览器及窗口尺寸下的真实渲染效果时，这类工具尤为实用（见图 10-6）。

![Computer Use Agent 直接与虚拟机中的浏览器交互以完成任务](../site/assets/agai_1006.png)

***图 10-6.** Computer Use Agent 直接与虚拟机中的浏览器交互以完成任务*

#### 代码搜索

高阶软件工程 Agent 往往需要更强大的代码检索能力。[`ast-grep`](https://oreil.ly/k8hY0) 就是典型代表，它在代码模式匹配上比单纯的 `grep` 实用得多。它直接解析代码的抽象语法树（AST）而非原始文本，操作的是代码的语法结构而非表面字符，因此能在忽略代码格式、变量命名和空白符差异的前提下精准匹配目标模式。

代码语义搜索是强化代码 Agent 检索能力的另一条技术路径。该方案利用代码表征模型生成的稠密向量（Dense Embedding）进行相似度检索，Agent 只需输入诸如“查找遍历列表的代码片段”之类的自然语言查询，即可召回最相关的候选代码。在代码检索评测领域，代码信息检索基准（Code Information Retrieval Benchmark，CoIR）[^1] 颇具代表性，其官方同步维护了一份对比各模型检索性能的[排行榜](https://oreil.ly/NvlmD)。

#### SQL 工具

企业或机构最核心的数据通常存放在数据库中，而 Agent 最有价值的行动之一，就是针对特定任务或业务场景提取相关数据。通用搜索或网页搜索工具虽然也能查到一部分信息，但访问数据库必须通过 SQL 语句——而编写 SQL 正是代码 LLM 的拿手好戏。无论数据存放在单个数据库还是分散在多个数据库中，代码 Agent 都能利用已有上下文编写极其复杂的 SQL 语句来提取数据，哪怕需要连续执行多条查询也不在话下。这类工作流对数据分析和报表生成等任务至关重要。

最简单的 SQL 工具就是接收一条查询语句，并在预先配置好的数据库上直接执行，如图 10-7 所示。

![SQL Agent 执行多步轨迹，依次检查数据库表结构（Schema）并查询数据表](../site/assets/agai_1007.png)

***图 10-7.** SQL Agent 执行多步轨迹，依次检查数据库表结构（Schema）并查询数据表*

SQL 工具的上下文管理本身就是一个专门的研究方向，与数据库领域经典的*模式链接（Schema Linking）*一脉相承。基础版 SQL Agent 只需在上下文中传入描述库表与字段结构的通用 Schema 即可运行；高阶 SQL Agent 则往往引入专门的*语义层（Semantic Layer）*，不仅负责关联目标字段，还会对表内关键枚举值及用户的日常业务术语建立索引，从而弥合自然语言问法与数据库底层存储值之间的语义鸿沟。

例如，用户在某服装电商的 SQL Agent 中输入查询：*列出所有外套（outerwear）商品*。然而底层数据库的商品类目字段中实际存储的是夹克（jacket）、西装外套（blazer）和大衣（coat），并不存在名为“外套（outerwear）”的显式类目。若需深入探究 SQL Agent 技术，可参阅 2024 年的三篇代表性文献：“[Large Language Model Enhanced Text-to-SQL Generation: A Survey](https://arxiv.org/abs/2410.06011)”、“[The Dawn of Natural Language to SQL: Are We Fully Ready?](https://arxiv.org/abs/2406.01265)”以及“[A Survey on Employing Large Language Models for Text-to-SQL Tasks](https://arxiv.org/abs/2407.15186)”。此外，2026 年的研究“[Arming Data Agents with Tribal Knowledge](https://arxiv.org/abs/2602.13521)”提出了一种无需人工构建语义层的新思路：让 SQL Agent 从自身的查询失败案例中持续沉淀业务内部的“部落知识”（涵盖字段的真实业务语义及用户的习惯问法），从而不断强化数据查询的准确度。

以上便是连接代码 Agent 与外部环境的核心工具。但当这些工具在长程任务中持续运转时，新的工程挑战随之而来：工具调用与多步执行会将海量信息源源不断注入模型上下文，必须对其进行有效管理。

### 上下文管理

与其他 Agent 系统类似，随着交互环境规模扩大，上下文管理面临双重约束：既要应对 LLM 上下文窗口的容量上限；即便模型原生支持超长上下文，也必须严格控制随之飙升的推理延迟与调用成本。

#### 面向 LLM 缓存的上下文优化

哪怕用户只下达了一条简短指令，Agent 底层在组装上下文时也会注入大量附加信息。除常规的 System Prompt、开发者 Prompt、角色设定与工具定义外，软件工程 Agent 的上下文通常还包含安全行为准则及目标代码仓库的结构信息。早期软件工程 Agent 大多面向单一项目运行（如在 IDE 中打开单个代码仓库），将仓库目录结构直接写入 Prompt 成了常见做法。在 Agent 多步推进任务的过程中，这部分内容基本保持静态，每次调用模型时都会重复传入。

这种高度重复的特征恰好让缓存机制得以发挥威力。只要合理编排上下文结构，就能显著降低推理延迟与调用开销——业界通常将其称为 KV Cache、Prompt 缓存（Prompt Caching）或前缀缓存（Prefix Caching）。第 2 章已介绍过其核心原理，如图 10-8 所示。

![缓存机制让模型能够直接复用此前已在输入前缀上完成的计算结果，无需在每一步重新计算。图中体积庞大且固定不变的前缀（System Prompt 与代码仓库结构）已被缓存](../site/assets/agai_1008.png)

***图 10-8.** 缓存机制让模型能够直接复用此前已在输入前缀上完成的计算结果，无需在每一步重新计算。图中体积庞大且固定不变的前缀（System Prompt 与代码仓库结构）已被缓存*

如图 10-9 所示，哪怕是对软件工程 Agent 发起的第一次调用，上下文长度都可能高达数万个 Token；随着 Agent 连续执行多步（有时多达几十步）操作，其中相当一部分内容会在后续每次调用中反复出现。

![单次软件工程 Agent 调用所组装的完整上下文](../site/assets/agai_1009.png)

***图 10-9.** 单次软件工程 Agent 调用所组装的完整上下文*

换个视角来看，图 10-10 同样展示了 LLM 调用与工具调用两步操作；随后 Agent 循环继续推进，将工具返回结果再次喂给 LLM。在新一轮 LLM 调用中，系统无需对整段输入重新做前向计算（从而避免重复的延迟与 Token 计费开销），而是直接复用首步缓存的计算状态，仅在末尾追加轨迹中的增量内容。

![在 Agent 的多轮循环中，随着每一步行动与观察结果不断追加到 Prompt 末尾，上下文缓存也随之持续增长](../site/assets/agai_1010.png)

***图 10-10.** 在 Agent 的多轮循环中，随着每一步行动与观察结果不断追加到 Prompt 末尾，上下文缓存也随之持续增长*

需要注意，缓存要想生效，必须同时满足两个条件：

- 已缓存的输入前缀必须保持完全一致——在现有缓存机制下，哪怕改动其中单个 Token 都会导致缓存失效。
- 所有新增输入都必须严格追加在已缓存输入的末尾。

你能猜到在下一轮 LLM 调用时，我们会把哪些部分纳入缓存吗？答案见图 10-11。

![直接从缓存读取累积的全部历史上下文，从而大幅优化延迟与成本](../site/assets/agai_1011.png)

***图 10-11.** 直接从缓存读取累积的全部历史上下文，从而大幅优化延迟与成本*

如果你猜的是“把第 2 步的整段输入全部缓存”，那就答对了。到了第三次 LLM 调用（即图中的第 5 步）时，前面各步累积下来的全部上下文都会作为一个完整数据块直接命中缓存，模型只需计算最新一轮的输出即可。让缓存随着执行过程持续扩展、覆盖整条历史轨迹，正是最大化缓存命中率的秘诀。

这种缓存管理机制是所有 Agent（尤其是代码 Agent）最核心的架构设计约束之一。[^2]理想情况下，缓存应当随轨迹同步增长，从而最大限度提升缓存命中率，将成本与延迟压到最低。

#### Repo Map（代码库结构地图）

如前文“上下文管理”一节所述，向模型清晰呈现代码仓库结构，是众多软件工程 Agent 不可或缺的上下文基础。一份代码仓库映射（Repo Map）通常包含两类核心要素：特定粒度下的目录与文件树，以及全部或部分关键文件的补充摘要。

[Gitingest](https://oreil.ly/vtUQ-) 是一款常用的 Repo Map 生成工具，只需传入 GitHub 仓库 URL，即可输出包含完整目录树及短文件全文的仓库摘要。

作为早期命令行代码 Agent 的代表，Aider 堪称 Claude Code 等工具的直接先驱。其开发团队在一篇[技术博客](https://oreil.ly/1Byf_)中详细阐述了一套更精巧的文件摘要方案：先解析 AST 提取类与函数签名等关键语法结构作为文件摘要，再基于跨文件引用频次做排序与过滤，仅保留整个仓库中被高频调用、关联度最高的核心定义。

图 10-12 展示了一个仿照 Aider Repo Map 风格生成的代码仓库摘要示例，其中同时列出了文件树与关键文件的结构摘要。

![仿照 Aider 风格生成的代码仓库摘要（即 Repo Map），既呈现了目录结构，也附带了最相关文件的内容预览](../site/assets/agai_1012.png)

***图 10-12.** 仿照 Aider 风格生成的代码仓库摘要（即 Repo Map），既呈现了目录结构，也附带了最相关文件的内容预览*

当任务预算允许额外调用模型时，还有一种仓库表示方案：直接调用 LLM 为关键文件生成摘要。论文“CodeMonkeys: Scaling Test-Time Compute for Software Engineering”[^3] 便采用了这一策略，其高效性源于开销摊销——由于系统本身就要针对单个问题采样大量候选解，前期让 LLM 遍历全库文件以筛选相关代码的这笔一次性开销，平摊到下游所有采样分支后仅占总预算的 15% 左右。筛选出的相关文件随后会按重要性排序并裁剪，以适配后续步骤的上下文窗口。

#### 上下文压缩（Context Compaction）

第 4 章曾讨论过，将长对话历史做摘要压缩是实现短期记忆的一种常见手段，能够有效缩减上下文体积，保障多轮交互持续推进。对于垂类专用 Agent，摘要中保留的关键信息通常需要结合具体场景定制优化。以代码 Agent 为例，摘要往往需要保留运行环境配置、代码风格规范、测试触发时机与执行方式，以及版本控制提交策略等工程约束。

结合前文介绍的缓存优化思路，我们可以设计出一种分区模式：尽可能让轨迹中的不同区段保持静态，以此优化缓存命中率。图 10-13 展示了一种按变化频率划分上下文区段的示例：静态区（Static Section）始终不变，稳定区（Stable Section）偶尔更新，只有动态区（Dynamic Section）随着每一步推进而频繁更替。执行上下文压缩后，动态区大幅收缩，而位于它前方的所有内容都能继续直接命中缓存。

只要合理组织上下文结构，每次执行上下文压缩后，动态区都会显著变小，而静态区与稳定区则基本原封不动，可以在后续越来越多的步骤中持续复用缓存。

![将轨迹划分为静态区、慢速变化区与快速变化区，以最大化缓存效率](../site/assets/agai_1013.png)

***图 10-13.** 将轨迹划分为静态区、慢速变化区与快速变化区，以最大化缓存效率*

### 面向软件工程的代码 Agent

当终端用户是软件工程师时，代码 Agent 的形态与定位就截然不同了。如今，大多数开发者初次接触代码 Agent 都是在自己的 IDE 或代码编辑器里。这类工具最初只是提供代码自动补全等 LLM 代码生成功能——在编写文档，或是先写好函数签名再生成函数初稿时，自动补全非常顺手。随着技术演进，Agent 开始具备解决更复杂问题的能力，能够跨多处文件协同修改代码，攻克单靠自动补全无法胜任的高难度任务。

初代代码 Agent 高度依赖精细的外部引导——仓库级软件工程任务与单段代码生成存在本质差异，早期模型的预训练语料中鲜有覆盖。为此，早期系统不得不搭建厚重的外部脚手架（Scaffolding）来兜底模型能力的短板。例如，初代 SWE-agent 专门设计了一套“Agent-计算机接口（Agent-Computer Interface，ACI）”：鉴于当时的模型尚无法可靠地自主浏览代码库，ACI 通过一组受限命令为其提供结构化的仓库导航能力。相比之下，新一代代码 Agent 对这类保姆式辅助的依赖已大幅降低，其底层模型在训练阶段便直接纳入了工具调用、多步轨迹与真实软件工程任务数据，本章后半部分将展开剖析。

从编写函数级代码跨越到创建或修改整个代码仓库，虽然最终落脚点都是写代码，但所需的能力体系完全不同。代码 Agent 必须掌握整套软件工程能力，包括环境管理、单元测试、调试与故障排查，以及复现 Bug 并追查根因的能力——这就要求它能在代码仓库中找准位置、读懂足够多的上下文，真正理解程序的设计意图与执行流程。

图 10-14 展示了代码问题在性质与规模上的这一演进：从解答单道 LeetCode 风格的算法题，升级为攻克完整的软件工程问题。下一小节我们将具体探讨这一转变。

![从编写孤立的函数，演进到需要“规划—编码”循环的完整软件工程任务](../site/assets/agai_1014.png)

***图 10-14.** 从编写孤立的函数，演进到需要“规划—编码”循环的完整软件工程任务*

#### SWE-bench：GitHub Issue 级别的代码问题

SWE-bench 是首个被业界广泛采用的代码 Agent 评测基准[^4]，汇集了来自知名开源仓库的数百个真实用户 Issue。在每条评测任务中，系统会将一条 GitHub Issue 连同对应时间点的仓库代码快照一并输入代码 Agent；Agent 生成的修复补丁必须跑通配套的验证测试套件，才算成功解决该问题。

SWE-bench 之所以迅速成为主流标准，在于它评测的是真刀真枪的工程实战能力：所有任务均取自真实开源项目，并附带仓库原生的测试套件，只需跑一遍测试即可客观判定修复是否生效，彻底摆脱了主观打分。一方面，这种客观可验证性正是代码成为 LLM 理想突破口的核心原因；另一方面，早期系统在该基准上的解决率极低，留出了充足的攻关空间。这两点共同促使 SWE-bench 成为各大 AI 实验室竞相角逐的核心刷榜指标。

#### 软件工程 Agent 的规划机制

面对规模庞大、需多步推进的复杂工程问题，“规划”逐渐演变为代码 Agent 的核心环节。Agent 不仅要预先拆解出步骤明确的执行计划，还需随着对任务理解的深入，持续回溯并更新各步状态，必要时甚至重构整份计划。如今许多代码 Agent 也在 UI 中将执行计划与待办清单独立呈现，便于开发者实时追踪任务进展（见图 10-15）。

![代码 Agent 分析 Bug 报告并生成可供用户审阅的代码库修改计划](../site/assets/agai_1015.png)

***图 10-15.** 代码 Agent 分析 Bug 报告并生成可供用户审阅的代码库修改计划*

“制定计划”与“分步执行”在任务性质上差异显著，工程上完全可以拆交给两套独立的 Prompt，甚至交由不同的专用 Agent 分工协作。不少 Agentic 编程系统便采用这种架构：由专门的规划 Agent 负责全局拆解，再将具体子任务派发给一个或多个代码 Agent 落地执行。即便在单 Agent 架构中，规划质量同样直接决定任务成败；因此，工程实践中通常将规划环节交由当前能力最强的模型负责，并为其分配与任务复杂度相匹配的推理思考预算。

设计规划 Prompt 或规划 Agent 时需注意：许多任务唯有经过前期摸排，才能明确具体的技术路径。软件研发任务尤为如此，通常需要先检索代码库、定位上下文，或向用户追问以澄清模糊需求。因此，切忌假设在初始规划阶段就能敲定全部实现细节；合理的计划应将代码探索与前期调研本身纳入执行步骤，并预留动态调整的弹性，根据摸排结果随时修正后续方案。

### 面向特定任务的工作流

在不少场景下，采用静态工作流反而比引入 Agent 更简洁高效。静态工作流严格按照预先编排的固定流水线依次执行，无需让模型在每一轮动态决策下一步动作。许多常规任务逻辑本就简单明了，强行上马 Agent 纯属杀鸡用牛刀。成熟的工程开发者往往会备齐多种技术方案，依据问题复杂度按需选型，而非将所有需求都生搬硬套进 Agent 架构。

#### Agentless

在软件工程领域，Agentless（即不依赖自主循环的固定三阶段流水线：定位、修复与验证）凭借极简架构脱颖而出，仅靠清晰的三步流程便能取得与复杂 Agentic 方案相媲美的效果[^5]，如图 10-16 所示。

![Agentless 通过三个固定阶段解决 Issue：先定位相关代码，再生成多个候选补丁，最后借助生成的单元测试选出最佳方案](../site/assets/agai_1016.png)

***图 10-16.** Agentless 通过三个固定阶段解决 Issue：先定位相关代码，再生成多个候选补丁，最后借助生成的单元测试选出最佳方案*

从架构上看，Agentless 的运作逻辑与检索增强生成（RAG）颇为相似：第一步先做检索，在代码仓库中找出与待修复 Issue 相关的全部代码片段，即**定位（Localization）**；第二步将这些代码片段与 Issue 描述一并输入代码 LLM，生成候选修复补丁，即**修复（Repair）**。

为了让修复 Bug 的成功率更高，该方法会让 LLM 多次采样生成多个候选方案，相当于给模型提供了多次尝试解决问题的机会。

那么，如何从众多候选中挑出最佳修复方案呢？这里用到了另一个精妙的思路：代码 LLM 同样擅长编写单元测试。因此，我们可以把 Issue 交给 LLM，让它专门生成一套用于复现并检验该 Bug 的单元测试，以此验证并筛选各个候选方案。

随后，我们就可以利用这些自动生成的单元测试对候选方案排序，从中选出最优解。由于单元测试本身也是模型生成的，质量未必完全可靠，因此最终入选的方案不需要通过全部测试——只要通过的测试用例数比其他候选方案更多即可。

上述两项设计值得重点提炼，其背后贯穿着运用 LLM 的高阶工程思路——顺应并利用模型的概率生成特性：一是适当调高采样温度（Temperature）以引入合理的多样性，并行采样多份候选解；二是将模型生成的单元测试作为相对排序依据，而非一票否决的硬性“通过/失败”门槛。这两项设计都是 Agent 工程开发中极具实用价值的通用范式。

#### 配备代码工具的 TinyAgent

前文依次梳理了代码 Agent 的工具体系、上下文管理机制，以及软件工程 Agent 解决复杂任务的架构思路。接下来，我们将这些模块串联起来，动手实现一个完整的代码 Agent。

代码 Agent 的核心在于它所使用的工具，正是这些工具将 LLM 与软件系统连接在一起。前文介绍了好几类工具，其中最常用、最基础的两类当属：

- **文件操作工具**：让 Agent 能够读取、列出并写入文件。
- **代码解释器**：让 Agent 能够运行自己编写的代码。

为赋予 `TinyAgent` 编程能力，我们先实现涵盖上述两大类别的几个基础工具函数：

```python
import subprocess
import sys
 
from pathlib import Path
 
 
def read_file(path: str) -> str:
    """读取文件内容。"""
    target = Path(path)
    if not target.exists():
        return f"Error: '{path}' not found."
    return target.read_text(encoding="utf-8")
 
 
def list_files(directory: str = ".") -> str:
    """列出目录中的文件。"""
    target = Path(directory)
    if not target.is_dir():
        return f"Error: '{directory}' is not a directory."
    entries = sorted(target.iterdir())
    lines = [f"{p.name}/" if p.is_dir() else p.name for p in entries]
    return "\n".join(lines) or "(empty)"
 
 
def write_file(path: str, content: str) -> str:
    """将内容写入文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Written to '{path}'."
 
 
def execute_python(code: str) -> str:
    """执行 Python 代码并返回输出。"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return "Error: Code execution timed out (30s limit)."
 
    if result.returncode != 0:
        return (
            f"Exit code {result.returncode}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        ).strip()
    return result.stdout.strip() or "(no output)"
```

正如第 5 章所见，无论执行成功与否，这些工具一律返回字符串。返回的字符串随后会作为观察结果（Observation）写入消息列表，告知模型此次工具调用是否成功。

其中部分工具（如 `execute_python` 和 `write_file`）默认存在安全隐患。如果放任 `TinyAgent` 不受限制地自由调用，它可能会损坏文件或做出危险操作。为此，我们启用第 5 章介绍过的 `requires_approval` 参数。

在实际执行前，系统会提示你输入“Y”（同意）或“N”（拒绝），方便你先行检查当前行动是否安全：

```python
from illustrated_agents.chapters.ch5 import NativeTools
 
# 部分工具执行前需要人工审批
tools = NativeTools(requires_approval=["write_file", "execute_python"])
tools.add_tool("read_file", read_file)
tools.add_tool("list_files", list_files)
tools.add_tool("write_file", write_file)
tools.add_tool("execute_python", execute_python)
```

打通代码编写与执行能力后，`TinyAgent` 便具备了基础代码 Agent 的核心形态。此时像此前一样调用 `agent.run`，即可驱动它执行各类编程任务。

不过，仅靠函数调用交互在工程体验上仍显简陋。成熟的编程 Agent 通常深度集成于 Cursor 等编辑器，或以常驻终端的命令行工具形态运行。为此，接下来我们为 `TinyAgent` 实现一套交互式终端界面，使其能在任意终端环境下随调随用。

首先构建一个 `Display` 类，用于在 `TinyAgent` 运行期间实时输出当前执行状态。这里沿用前文的配色规范，将 ReAct 循环的各个阶段拆分展示：

- **THOUGHT（思考）**：Agent 的推理思考过程
- **ACTION（行动）**：Agent 决定调用的工具
- **OBSERVATION（观察结果）**：工具调用返回的输出结果
- **ANSWER（回答）**：Agent 给出的最终回答

`Display` 类利用 ANSI 转义序列（例如 `"\033[35m"`）为终端输出着色。给 ReAct 循环的每个阶段分配醒目的专属颜色后，Agent 的推理过程、工具执行与最终回答便一目了然，极易浏览：

```python
from illustrated_agents.chapters.ch2 import Response
 
BOLD = "\033[1m"
RESET = "\033[0m"
GREEN = "\033[32m"   # THOUGHT（思考）
RED = "\033[31m"     # ACTION（行动）
YELLOW = "\033[33m"  # OBSERVATION（观察结果）
PURPLE = "\033[35m"  # ANSWER（回答）
 
 
class Display:
    """带样式的终端聊天界面。"""
 
    def __call__(self, event: str, data: str | Response = None) -> None:
 
        # 打印“正在思考”提示行
        if event == "thinking":
            print(f"  Thinking...\n{RESET}")
 
        # THOUGHT（思考）
        elif event == "response":
            print(f"{BOLD}{GREEN}{'▒▒ THOUGHT ▒▒':<13}{RESET}")
            print(f"{data.reasoning}{RESET}\n")
 
            # ANSWER（回答）
            if data.content:
                print(f"{BOLD}{PURPLE}{'▒▒ ANSWER ▒▒':<13}{RESET}")
                print(f"{data.content}{RESET}\n")
 
        # ACTION（行动）
        elif event == "tool_call" and data:
            tool = data.tool_call["tool"]
            kwargs = data.tool_call["kwargs"]
            print(f"{BOLD}{RED}{'▒▒ ACTION ▒▒':<13}{RESET}")
            print(f"{tool}({kwargs}){RESET}\n")
 
        # OBSERVATION（观察结果）
        elif event == "observation":
            print(f"{BOLD}{YELLOW}{'▒▒ OBSERVATION ▒▒':<13}{RESET}")
            print(f"{data}{RESET}\n")
            print(f"{'─' * 40}STEP{'─' * 40}{RESET}\n")
```

下面我们构造一个 `Response` 对象来模拟 Agent 的输出，测试一下 `Display` 的显示效果：

```python
# 创建一个包含工具调用、无最终回答的 Response 对象
response = Response(
    content="I executed Python.",
    reasoning="Let's execute some python!",
    tool_call= {
        "tool": "execute_python",
        "kwargs": {"code": "print('Hello World!')"}
    }
)
 
 
# 展示该 Response 对象
display = Display()
display("thinking", response)
display("response", response)
display("tool_call", response)
display("observation", "Hello World!")
```

运行后输出如下：

```python
Thinking...
 
▒▒ THOUGHT ▒▒
Let's execute some python!
 
▒▒ ACTION ▒▒ 
execute_python({'code': "print('Hello World!')"})
 
▒▒ OBSERVATION ▒▒
Hello World!
 
▒▒ ANSWER ▒▒ 
I executed Python.
```

可以看到，每一步都带有清晰美观的样式，将 `THOUGHT` / `ACTION` / `OBSERVATION`（思考 / 行动 / 观察结果）循环的各个环节明确区分开来。这里的配色也与前几章插图中的视觉配色体系保持一致。

接下来将 `Display` 集成至 `TinyAgent`。实现逻辑十分简洁，只需在各追踪节点插入 `self.display(...)` 调用即可。与前几章一致，下方代码通过注释标出了新增部分：

```python
from illustrated_agents.chapters.ch2 import Response, Trajectory
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import Tools
from illustrated_agents.chapters.ch6 import ReAct
 
 
class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""
 
    def __init__(
        self,
        llm: LLM,
        memory: Memory,
        tools: Tools,
        planner: ReAct,
        display: Display,
    ):
        self.llm = llm
        self.memory = memory
        self.tools = tools
        self.planner = planner
        self.display = display
 
        self.trajectory = Trajectory()
 
        # 组装包含所有组件的 System Prompt
        system_prompt = "You are a helpful assistant.\n\n"
        system_prompt += self.planner.prompt
        system_prompt += self.tools.prompt
        self.memory.add("system", system_prompt)
 
    def run(self, task: str, image_data: str = None) -> str:
        """在指定任务上运行 Agent。"""
        self.memory.add("user", task, image_data=image_data)
        self.trajectory.initialize(task)
 
        # *自主性（Autonomy）*循环
        for step in range(self.planner.max_steps):
            result = self._step()
            if result is not None:
                return result
 
        return "Max steps reached without completion."
 
    def _step(self) -> str | None:
        """执行单步循环。"""
        # THOUGHT（思考）：生成响应并写入记忆
        self.display("thinking")
        response = self.llm.generate(
            self.memory.get_messages(), tools=self.tools.schemas
        )
        self.memory.add(
            "assistant", response.content, tool_call=response.tool_call
        )
        self.display("response", response)
 
        # 解析工具调用
        response = self.planner.parse(response)
        response = self.tools.parse(response)
 
        # ANSWER（回答）：终止机制
        if self.tools.is_done(response):
            self.trajectory.add(response)
            return response.content
 
        return self._execute_action(response)
 
    def _execute_action(self, response: Response) -> None:
        """执行工具行动。"""
 
        # ACTION（行动）：执行工具
        self.display("tool_call", response)
        result = self.tools.execute(response)
 
        # OBSERVATION（观察结果）：将工具返回结果写入记忆并展示
        role, observation = self.tools.observation(result)
        self.memory.add(role, observation)
        self.trajectory.add(response, observation)
        self.display("observation", observation)
 
        return None
```

初始化代码 Agent 时，只需像下面这样传入 `display` 参数：

```python
from illustrated_agents.chapters.ch2 import LLM
from illustrated_agents.chapters.ch6 import NativeReAct
 
# Gemma 4 E4B（原生支持思考与工具调用）
llm = LLM(model="gemma4:e4b", think=True)
 
# 初始化代码 Agent
agent = TinyAgent(
    llm=llm, 
    tools=tools, 
    memory=Memory(),
    planner=NativeReAct(),
    display=display
)
```

在正式启动 `TinyAgent` 之前，我们先编写一个入口函数，方便在终端里交互式运行这个代码 Agent。注意这里加了一点字符画样式，让界面更美观：

```python
NAME = """
██████ ██ ███  ██ ██  ██   ▄████▄  ▄████  ██████ ███  ██ ██████
  ██   ██ ██ ▀▄██ ▀██▀    ██▄▄██ ██  ▄▄▄ ██▄▄   ██ ▀▄██  ██
  ██   ██ ██   ██   ██     ██  ██  ▀███▀  ██▄▄▄▄ ██   ██  ██
"""  # ANSI 紧凑字符画标题
 
def main():
  import shutil
 
  print(f"\n{NAME}\n")
 
  while True:
      try:
          query = input().strip()
          print("\033[0m")
      except (KeyboardInterrupt, EOFError):
          print("\033[0m", end="")
          break
      if not query or query.lower() in ("exit", "quit"):
          break
      try:
          agent.run(query)
      except Exception as e:
          print(f"ERROR: {e}\n")
 
 
if __name__ == "__main__":
  main()
```

前文编写的全部代码均已收录于 [`illustrated-agents` 代码包](https://github.com/xiongxuechun/ai-agent-book/tree/main/code)。该项目基于纯 Python 实现，可直接在终端执行以下命令启动代码 Agent：

```python
python .\src\illustrated_agents\chapters\ch10.py
```

运行该命令后，你会看到如图 10-17 所示的清爽终端交互界面。

![运行 `TinyAgent` 时会逐步呈现完整的推理循环，清晰展示列出当前目录文件时的 THOUGHT（思考）、ACTION（行动）与 OBSERVATION（观察结果）](../site/assets/agai_1017.png)

***图 10-17.** 运行 `TinyAgent` 时会逐步呈现完整的推理循环，清晰展示列出当前目录文件时的 THOUGHT（思考）、ACTION（行动）与 OBSERVATION（观察结果）*

下达任务后，终端会分段呈现 `THOUGHT` / `ACTION` / `OBSERVATION` 各阶段输出，便于直观观察 Agent 的底层运转逻辑。读者可尝试不同任务，检验 `TinyAgent` 的优势场景与能力短板。同时，底层 LLM 的选型直接决定了系统的表现上限：若 40 亿参数的小模型难以满足需求，可替换为参数规模更大的模型，或专门针对编程场景训练的垂类模型。例如，Cohere 基于 Apache 2.0 协议开源的 [North Mini Code](https://oreil.ly/tcES8)[^6] 便是专为 Agentic 编程设计的混合专家（MoE）模型，总参数量 300 亿，单 Token 激活参数仅 30 亿；其硬件资源开销虽略高于 Gemma，但专门针对 `TinyAgent` 这类面向代码、多步迭代与高频工具调用的场景做了深度优化。

至此，我们已完全从零开始，用纯 Python 实现了一个可在命令行（CLI）中运行的交互式代码 Agent。

> **专栏：本章构建成果**
>
> ```text
> TinyAgent/
> ├── agent.py ← 已更新（为 TinyAgent 集成 Display）
> ├── cli.py  ← 新增（在 CLI 中运行配备 Display 的新版 TinyAgent）
> ├── display.py  ← 新增（添加用于可视化 ReAct 循环的 Display 类）
> ├── evaluator.py
> ├── llm.py
> ├── memory.py
> ├── planning.py
> ├── toolbox.py ← 已更新（新增各类编程工具）
> ├── tools.py
> └── trajectory.py
> ```

在实际测试中不难发现，决定 Agent 行为质量的核心变量正是其背后的基座模型。接下来我们将深入模型层，探讨如何训练出足以支撑代码 Agent 的专用 LLM。

## 构建代码大模型

代码 Agent 的能力上限很大程度上受制于底层模型的综合素质。要胜任代码 Agent 的驱动引擎，模型不仅需要具备扎实的代码生成功底，还必须擅长工具调用与 Agentic 软件工程任务。本节结合当前业界主流的模型训练方案，系统梳理代码 LLM 的完整训练流程（见图 10-18）。

![代码 Agent 底层模型的训练阶段：语言建模、监督微调（SFT）与强化学习](../site/assets/agai_1018.png)

***图 10-18.** 代码 Agent 底层模型的训练阶段：语言建模、监督微调（SFT）与强化学习*

与通用 LLM 相比，训练代码 LLM 最核心的差异体现在以下两个方面：

- **训练数据**：一是数据配比：这类模型必须在各个训练阶段接触远多于通用模型的代码数据。例如，[Qwen3 Coder 在预训练阶段使用了 7.5 万亿个 Token，其中 70% 为代码](https://oreil.ly/bumfq)。二是编程任务数据：为了更好地充当驱动代码 Agent 的核心引擎，代码 LLM 还需要使用贴近实际运行场景的交互与任务数据进行训练（具体数据类型见下文）。

- **强化学习**：如今已成为训练流程中的重头戏。过去人们主要用基于人类反馈的强化学习（RLHF）来打磨模型的对话行为，而如今的代码 LLM 则普遍采用第 2 章介绍过的大规模 RLVR（基于可验证奖励的强化学习方法）进行训练。

图 10-19 展示了训练过程中常用的几类编程数据。

![代码 Agent 底层模型在各训练阶段所使用的代码类数据集明细](../site/assets/agai_1019.png)

***图 10-19.** 代码 Agent 底层模型在各训练阶段所使用的代码类数据集明细*

纯代码语料固然关键，但要让 LLM 可靠地驱动代码 Agent，多维度的配套能力同样不可或缺：既包括逻辑推理、多步工具调用、长上下文建模与任务规划能力，也离不开示范标准软件工程实践的高质量执行轨迹（如复现 Issue、调用开发工具链与常用第三方库等）。

以颇具代表性的开源模型 [GLM-5 训练流水线](https://z.ai/blog/glm-5)为例，可以直观看到各阶段的数据规模量级（见图 10-20）：预训练阶段消耗约 28 万亿 Token；随后的中期训练（Mid-training）混入长代码与 Agent 语料，将上下文窗口扩展至 200K；接着依次经历 SFT，以及拆分为推理、Agentic 与通用三个子阶段的强化学习，最终通过一轮模型蒸馏收尾。

![GLM-5 的完整训练流水线，各阶段的 Token 规模与上下文长度直观展现了打造前沿竞争力模型所需的数据量级[^7]](../site/assets/agai_1020.png)

***图 10-20.** GLM-5 的完整训练流水线，各阶段的 Token 规模与上下文长度直观展现了打造前沿竞争力模型所需的数据量级[^7]*

> **专栏：智能自举：合成数据反馈闭环**
>
> 大模型研发领域在 2024 年前后出现了一个许多圈外人士未必留意的拐点：上一代 LLM 开始成为下一代模型训练数据的主力来源。这一趋势在 [Llama 3.1](https://oreil.ly/JNNJt) 中尤为明显，其后训练（Post-training）阶段的大量数据直接由 [Llama 3](https://oreil.ly/5lkF1) 合成。数学与代码领域同样沿袭了这一范式：Qwen2.5-Math 与 Qwen2.5-Coder 在构建 [Qwen3](https://arxiv.org/abs/2505.09388) 和 [Qwen3-Coder](https://oreil.ly/dXFkc) 训练语料时发挥了核心作用；第 3 章剖析 [DeepSeek-R1](https://oreil.ly/kBpH3) 时也曾提到，其训练所依赖的大批高价值长链推理轨迹，同样由前序模型 DeepSeek-R1-Zero 采样生成（见图 10-21）。
>
> ![合成数据生成配方利用现有模型产出覆盖代码、推理、多步工具使用等多个类别的数据，反哺预训练与后训练两个阶段](../site/assets/agai_1021.png)
>
> ***图 10-21.** 合成数据生成配方利用现有模型产出覆盖代码、推理、多步工具使用等多个类别的数据，反哺预训练与后训练两个阶段*
>
> 如果你想深入探究合成数据生成，已有不少开源项目公开了相关流水线的实现细节与脚本代码，代表性示例包括：NVIDIA 的 [Nemotron 3 Nano](https://oreil.ly/8a0ZJ) 与 [Nemotron 2 Nano](https://arxiv.org/abs/2508.14444)、AI21 的 [“Scaling Text-Rich Image Understanding via Code-Guided Synthetic Multimodal Data Generation”](https://oreil.ly/bq6G8)（[GitHub 仓库](https://oreil.ly/GNKgy)），以及 [“OmniSQL - Synthesizing High-quality Text-to-SQL Data at Scale”](https://oreil.ly/NY5rz)。

## 本章小结

本章系统探讨了代码 Agent 这一极具影响力的 AI Agent 品类。代码 Agent 通过编写代码、执行验证、排查报错与多轮迭代，将基础 LLM 的单次代码生成能力拓展为面向复杂任务的多步求解能力。值得强调的是，其受益群体绝不局限于专业开发者，普通非技术用户同样能从中获益——如开篇的数据分析场景所示，用户全程无需接触任何代码即可直接获取可视化分析结果。

随后，本章拆解了支撑代码 Agent 与外部环境交互的工具体系与运行环境设计空间：不仅涵盖了文件操作工具、沙箱代码解释器及专用虚拟机命令行工具等基础模块，还深入剖析了各层级权限背后的安全权衡与最小权限原则。在此基础上，进一步介绍了直接操控图形界面（GUI）的 Computer Use 工具、超越纯文本匹配的语法与语义代码检索方案，以及打通企业数据库的 SQL 工具。

围绕软件工程 Agent 的上下文管理，本章介绍了如何结合 Prompt 缓存、Repo Map 与上下文压缩，将长轨迹的推理开销与延迟控制在合理范围内。同时，本章剖析了面向专业软件工程师时任务形态的本质转变，梳理了 SWE-bench 等评测基准如何以“修复真实 GitHub Issue 并跑通测试套件”来客观衡量工程能力，并探讨了任务规划、记忆机制以及 Agentless 等专用固定流水线——在某些场景下，甚至无需引入完整的自主 Agent 即可高效解决工程问题。

在此基础上，我们将上述模块整合落地，动手构建了一个完整的代码 Agent：为前几章实现的 `TinyAgent` 扩展了文件操作与代码执行工具，并封装了交互式终端界面，使 `THOUGHT`、`ACTION` 与 `OBSERVATION` 循环的运转过程在本地终端中一目了然。

最后，视角深入至驱动 Agent 的底层代码 LLM：梳理了横跨预训练、SFT 与强化学习的完整训练链路，阐明了为何代码模型比通用模型需要更高比例的代码、工具调用与软件工程语料，并揭示了可验证奖励强化学习（RLVR）如何将“代码可通过运行自动验证”这一特性转化为直接的训练监督信号。章末还探讨了合成数据演进闭环——每一代大模型正日益成为构建下一代模型训练语料的主力。

[^1]: Li, Xiangyang et al. 2024. “CoIR: A Comprehensive Benchmark for Code Information Retrieval Models,” *arXiv*, 2407.02883.
[^2]: Ji, Yichao. “Peak.” 2025. “Context Engineering for AI Agents: Lessons from Building Manus,” 技术博客，*https://oreil.ly/fbw-y*.
[^3]: Ehrlich, Ryan et al. 2025. “CodeMonkeys: Scaling Test-Time Compute for Software Engineering,” *arXiv*, 2501.14723.
[^4]: Jimenez, Carlos E. et al. 2023. [“SWE-bench: Can Language Models Resolve Real-World GitHub Issues?”](https://oreil.ly/35iN-) *arXiv*, 2310.06770.
[^5]: Xia, Chunqiu Steven et al. 2024. “Agentless: Demystifying LLM-based Software Engineering Agents,” *arXiv*, 2407.01489.
[^6]: 本书合著者 Jay 曾是构建 North Mini Code 的核心团队成员。
[^7]: 资料来源：GLM-5 技术报告（Zhipu AI et al., 2026）。

---

## 配套代码与实战 Notebook

### `TinyAgent` 模块化源码（`illustrated_agents`）

#### `ch10.py`（[查看中文注释源码](../code/src/illustrated_agents/chapters/ch10.py) | [GitHub 源码](https://github.com/xiongxuechun/ai-agent-book/blob/main/code/src/illustrated_agents/chapters/ch10.py)）

```python
import subprocess
import sys
from pathlib import Path


from illustrated_agents.chapters import ch9
from illustrated_agents.chapters.ch2 import LLM, Response, Trajectory
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import Tools, NativeTools
from illustrated_agents.chapters.ch6 import ReAct, NativeReAct

from illustrated_agents.utils import CodeAnnotator, DiffViewer, ChapterOverview


BOLD = "\033[1m"
RESET = "\033[0m"
GREEN = "\033[32m"  # THOUGHT（思考）
RED = "\033[31m"  # ACTION（行动）
YELLOW = "\033[33m"  # OBSERVATION（观察结果）
PURPLE = "\033[35m"  # ANSWER（回答）


def read_file(path: str) -> str:
    """读取文件内容。"""
    target = Path(path)
    if not target.exists():
        return f"Error: '{path}' not found."
    return target.read_text(encoding="utf-8")


def list_files(directory: str = ".") -> str:
    """列出目录中的文件。"""
    target = Path(directory)
    if not target.is_dir():
        return f"Error: '{directory}' is not a directory."
    entries = sorted(target.iterdir())
    return (
        "\n".join(p.name + ("/" if p.is_dir() else "") for p in entries)
        or "(empty)"
    )


def write_file(path: str, content: str) -> str:
    """将内容写入文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Written to '{path}'."


def execute_python(code: str) -> str:
    """执行 Python 代码并返回输出。"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return "Error: Code execution timed out (30s limit)."

    if result.returncode != 0:
        return (
            f"Exit code {result.returncode}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        ).strip()
    return result.stdout.strip() or "(no output)"


class Display:
    """带样式的终端聊天界面。"""

    def __call__(self, event: str, data: str | Response = None) -> None:

        # 打印“正在思考”提示行
        if event == "thinking":
            print(f"  Thinking...\n{RESET}")

        # THOUGHT（思考）
        elif event == "response":
            print(f"{BOLD}{GREEN}{'▒▒ THOUGHT ▒▒':<13}{RESET}")
            print(f"{data.reasoning}{RESET}\n")

            # ANSWER（回答）
            if data.content:
                print(f"{BOLD}{PURPLE}{'▒▒ ANSWER ▒▒':<13}{RESET}")
                print(f"{data.content}{RESET}\n")

        # ACTION（行动）
        elif event == "tool_call" and data:
            tool = data.tool_call["tool"]
            kwargs = data.tool_call["kwargs"]
            print(f"{BOLD}{RED}{'▒▒ ACTION ▒▒':<13}{RESET}")
            print(f"{tool}({kwargs}){RESET}\n")

        # OBSERVATION（观察结果）
        elif event == "observation":
            print(f"{BOLD}{YELLOW}{'▒▒ OBSERVATION ▒▒':<13}{RESET}")
            print(f"{data}{RESET}\n")
            print(f"{'─' * 40}STEP{'─' * 40}{RESET}\n")


class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""

    def __init__(
        self,
        llm: LLM,
        memory: Memory,
        tools: Tools,
        planner: ReAct,
        display: Display,
    ):
        self.llm = llm
        self.memory = memory
        self.tools = tools
        self.planner = planner
        self.display = display

        self.trajectory = Trajectory()

        # 组装包含所有组件的 System Prompt
        system_prompt = "You are a helpful assistant.\n\n"
        system_prompt += self.planner.prompt
        system_prompt += self.tools.prompt
        self.memory.add("system", system_prompt)

    def run(self, task: str, image_data: str = None) -> str:
        """在指定任务上运行 Agent。"""
        self.memory.add("user", task, image_data=image_data)
        self.trajectory.initialize(task)

        # *自主性（Autonomy）*循环
        for step in range(self.planner.max_steps):
            result = self._step()
            if result is not None:
                return result

        return "Max steps reached without completion."

    def _step(self) -> str | None:
        """执行单步循环。"""
        # THOUGHT（思考）：生成响应并写入记忆
        self.display("thinking")
        response = self.llm.generate(
            self.memory.get_messages(), tools=self.tools.schemas
        )
        self.memory.add(
            "assistant", response.content, tool_call=response.tool_call
        )
        self.display("response", response)

        # 解析工具调用
        response = self.planner.parse(response)
        response = self.tools.parse(response)

        # ANSWER（回答）：终止机制
        if self.tools.is_done(response):
            self.trajectory.add(response)
            return response.content

        return self._execute_action(response)

    def _execute_action(self, response: Response) -> None:
        """执行工具行动。"""

        # ACTION（行动）：执行工具
        self.display("tool_call", response)
        result = self.tools.execute(response)

        # OBSERVATION（观察结果）：将工具返回结果写入记忆并展示
        role, observation = self.tools.observation(result)
        self.memory.add(role, observation)
        self.trajectory.add(response, observation)
        self.display("observation", observation)

        return None


NAME = """
██████ ██ ███  ██ ██  ██   ▄████▄  ▄████  ██████ ███  ██ ██████
  ██   ██ ██ ▀▄██  ▀██▀    ██▄▄██ ██  ▄▄▄ ██▄▄   ██ ▀▄██   ██
  ██   ██ ██   ██   ██     ██  ██  ▀███▀  ██▄▄▄▄ ██   ██   ██
"""  # ANSI 紧凑字符画标题


def main():
    import shutil

    # 初始化 TinyAgent
    tools = NativeTools(requires_approval=["write_file", "execute_python"])
    tools.add_tool("read_file", read_file)
    tools.add_tool("list_files", list_files)
    tools.add_tool("write_file", write_file)
    tools.add_tool("execute_python", execute_python)
    agent = TinyAgent(
        llm=LLM(model="gemma4:e4b", think=True),
        memory=Memory(),
        tools=tools,
        planner=NativeReAct(),
        display=Display(),
    )

    print(f"\n{NAME}\n")

    while True:
        try:
            w = shutil.get_terminal_size().columns
            print(
                f"\033[48;5;237m \033[36m▎\033[97;1m >  {' ' * (w - 6)}\033[{w - 6}D",
                end="",
                flush=True,
            )
            query = input().strip()
            print("\033[0m")
        except (KeyboardInterrupt, EOFError):
            print("\033[0m", end="")
            break
        if not query or query.lower() in ("exit", "quit"):
            break
        try:
            agent.run(query)
        except Exception as e:
            print(f"ERROR: {e}\n")


what_we_built = ChapterOverview(
    [
        (
            "agent.py",
            "updated",
            "为 TinyAgent 集成 Display。",
        ),
        ("cli.py", "new", "在 CLI 中使用配备 Display 的新版 TinyAgent。"),
        (
            "display.py",
            "new",
            "新增 `Display` 类，用于格式化展示 Agent 的 THOUGHT、ACTION 与 OBSERVATION。",
        ),
        ("llm.py", None, ""),
        ("memory.py", None, ""),
        ("planning.py", None, ""),
        ("skills.py", None, ""),
        ("toolbox.py", "updated", "新增面向代码 Agent 的工具。"),
        ("tools.py", None, ""),
        ("trajectory.py", None, ""),
    ]
)


tinyagents_diff = DiffViewer(
    ch9.TinyAgent, TinyAgent, "ch9.TinyAgent", "ch10.TinyAgent"
)


display_annotated = CodeAnnotator(
    Display.__call__,
    annotations={
        5: "当 LLM 开始生成时，显示 `Thinking...`，提示用户 Agent 正在处理中。",
        9: "收到模型响应后，结束等待提示并展示提取出的 <b>THOUGHT</b>（思考）。",
        21: "将中间工具调用作为 <b>ACTION</b>（行动）打印出来，并继续推进循环。",
        26: "展示工具执行后返回的 <b>OBSERVATION</b>（观察结果）。",
    },
)

if __name__ == "__main__":
    main()
```

### 配套 Jupyter Notebooks

#### `chapter10.ipynb`（[查看中文注释 Notebook](../code/chapter10/chapter10.ipynb) | [在 Colab 中运行](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter10/chapter10.ipynb)）

#### 第 10 章 · 代码 Agent

> 构建一个用于编写与开发代码的 Agent。

###### **[可选]** - 在 Google Colab 上安装依赖包 <img src="https://upload.wikimedia.org/wikipedia/commons/d/d0/Google_Colaboratory_SVG_Logo.svg" width=100>

如果你在 Google Colab（或其他云端环境）中运行本 Notebook，请**取消注释并运行**下方代码块之一，以安装本章所需的依赖包。如果直接使用云端模型服务商，只需运行下面这个代码块即可：

```python
# %%capture
# !pip install "git+https://github.com/xiongxuechun/ai-agent-book.git#subdirectory=code"
```

---

💡 **提示**：如果你想让 `ollama` 使用 GPU 加速，请先配置 GPU 运行时。在 Google Colab 中，依次点击
**Runtime（代码执行程序） > Change runtime type（更改运行时类型） > Hardware accelerator（硬件加速器） > GPU > GPU type（GPU 类型） > T4**。

随后，**取消注释**并运行下方代码块：

---

```python
# !apt-get install -y zstd > /dev/null 2>&1 && curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > /dev/null 2>&1 & sleep 3 && ollama pull gemma4:e4b &
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

##### 1 - 选择 LLM

与前几章一样，首先选定本章要使用的底层 LLM：

```python
from illustrated_agents.chapters.ch2 import LLM

# Gemma 4 E4B（原生支持思考与工具调用）
llm = LLM(model="gemma4:e4b", think=True)
```

如需切换其他基座模型，以下提供了几种本地部署与云端 API 调用的备选配置：

```python
# # llama.cpp
# llm = LLM(model="gemma-4-e4B-it-Q4_K_M", base_url="http://127.0.0.1:8080")

# # LM Studio
# llm = LLM(model="gemma-4-e4b-it", base_url="http://127.0.0.1:1234/v1")

# # OpenRouter
# import os
# llm = LLM(model="google/gemma-4-31b-it", base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
```

##### 2 - 编程工具

代码工具是连接 LLM 与外部软件系统的桥梁，核心涵盖两大类别：

* **文件操作工具**：支持 Agent 读取、列出及写入文件。
* **代码解释器**：支持 Agent 实际运行其编写的代码。

下面定义涵盖上述两类的四个工具函数：`read_file` 与 `list_files` 用于浏览现有文件，`write_file` 用于新建或修改文件，`execute_python` 则在带超时保护的子进程中执行 Python 代码。此外还提供了 `show_python` 函数，用于格式化展示代码内容。

```python
import subprocess
import sys
from pathlib import Path


def read_file(path: str) -> str:
    """读取文件内容。"""
    target = Path(path)
    if not target.exists():
        return f"Error: '{path}' not found."
    return target.read_text(encoding="utf-8")


def list_files(directory: str = ".") -> str:
    """列出目录中的文件。"""
    target = Path(directory)
    if not target.is_dir():
        return f"Error: '{directory}' is not a directory."
    entries = sorted(target.iterdir())
    return "\n".join(p.name + ("/" if p.is_dir() else "") for p in entries) or "(empty)"


def write_file(path: str, content: str) -> str:
    """将内容写入文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Written to '{path}'."


def execute_python(code: str) -> str:
    """执行 Python 代码并返回输出。"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return "Error: Code execution timed out (30s limit)."

    if result.returncode != 0:
        return (
            f"Exit code {result.returncode}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        ).strip()
    return result.stdout.strip() or "(no output)"
```

注意，每个函数的 `return` 返回值本质上就是回传给 `TinyAgent` 的 `OBSERVATION`（观察结果）！

接下来，我们定义这些工具并将它们注册到 `NativeTools` 中：

##### 3 - 自主性过高？

虽然目前已配备多项实用工具，但部分高危操作一旦失控，极易破坏本地运行环境。无论是写入文件还是直接执行 Python 代码，都不应放任模型随意调用。为此，我们为 `Tools` 与 `NativeTools` 增加一道安全护栏：高危工具在执行前必须经过人工审批。LLM 并非绝对可靠，实践中确实发生过模型擅自篡改自身配置文件、导致运行环境彻底崩溃的真实案例。

这项改造本身非常简洁，更新后的 `Tools` 类仅做了少量改动（稍后具体拆解）：

我们唯一的改动是在 `run` 中检查目标工具是否需要审批；如果需要，用户必须回复 `"y"` 或 `"yes"` 才能继续执行：

下面我们仔细看看具体实现：

```python
from illustrated_agents.chapters.ch5 import execute_tool_annotated; execute_tool_annotated
```

现在，`NativeTools` 会直接从 `Tools` 继承这一审批机制，通过 `requires_approval` 参数来识别哪些工具函数在运行前必须征得用户明确批准。

下面我们重新实例化 `NativeTools`，确保文件写入（`write`）与代码执行（`execute`）工具在运行前必须经过审批：

```python
from illustrated_agents.chapters.ch5 import NativeTools

# 部分工具执行前需要人工审批
tools = NativeTools(requires_approval=["write_file", "execute_python"])
tools.add_tool("read_file", read_file)
tools.add_tool("list_files", list_files)
tools.add_tool("write_file", write_file)
tools.add_tool("execute_python", execute_python)
```

可以看到，文件写入与代码执行工具均已标记为 `requires_approval`。每当 `TinyAgent` 准备调用这两项工具时，都会先暂停并请求人工确认，获批后才会继续执行。

下面实际运行测试，观察模型尝试执行 Python 代码时的审批拦截效果：

```python
from illustrated_agents.chapters.ch2 import Response

# 定义工具调用
response = Response(
    content="Some content...",
    reasoning="Some reasoning...",
    tool_call= {
        "tool": "execute_python",
        "kwargs": {"code": "print('Hello World!')"}
    }
)

# 执行工具
tools.execute(response)
```

##### 4 - 终端界面样式

构建代码 Agent 时，清晰的终端交互界面有助于直观追踪模型的思考、行动与观察结果。这里借助 [`rich`](https://github.com/Textualize/rich) 库实现终端富文本渲染与格式化输出。

下面定义一个专门负责终端样式渲染的 `Display` 类，用于动态呈现推理与作答的各个阶段：

```python
BOLD = "\033[1m"
RESET = "\033[0m"
GREEN = "\033[32m"   # THOUGHT（思考）
RED = "\033[31m"     # ACTION（行动）
YELLOW = "\033[33m"  # OBSERVATION（观察结果）
PURPLE = "\033[35m"  # ANSWER（回答）


class Display:
    """带样式的终端聊天界面。"""

    def __call__(self, event: str, data: str | Response = None) -> None:

        # 打印“正在思考”提示行
        if event == "thinking":
            print(f"  Thinking...\n{RESET}")

        # THOUGHT（思考）
        elif event == "response":
            print(f"{BOLD}{GREEN}{'▒▒ THOUGHT ▒▒':<13}{RESET}")
            print(f"{data.reasoning}{RESET}\n")

            # ANSWER（回答）
            if data.content:
                print(f"{BOLD}{PURPLE}{'▒▒ ANSWER ▒▒':<13}{RESET}")
                print(f"{data.content}{RESET}\n")

        # ACTION（行动）
        elif event == "tool_call" and data:
            tool = data.tool_call["tool"]
            kwargs = data.tool_call["kwargs"]
            print(f"{BOLD}{RED}{'▒▒ ACTION ▒▒':<13}{RESET}")
            print(f"{tool}({kwargs}){RESET}\n")

        # OBSERVATION（观察结果）
        elif event == "observation":
            print(f"{BOLD}{YELLOW}{'▒▒ OBSERVATION ▒▒':<13}{RESET}")
            print(f"{data}{RESET}\n")
            print(f"{'─' * 40}STEP{'─' * 40}{RESET}\n")
```

下面我们结合代码逐行看看它的具体逻辑与设计意图：

```python
from illustrated_agents.chapters.ch10 import display_annotated; display_annotated
```

为了进一步演示 `Display` 的效果，我们可以模拟 Agent 的运行行为，让它依次“生成” `THOUGHT`、`ACTION`、`TOOL_CALL` 和 `OBSERVATION`。

```python
# 创建一个包含工具调用、无最终回答的 Response 对象
response = Response(
    content="I executed Python.",
    reasoning="Let's execute some python!",
    tool_call= {
        "tool": "execute_python",
        "kwargs": {"code": "print('Hello World!')"}
    }
)


# 展示该 Response 对象
display = Display()
display("thinking", response)
display("response", response)
display("tool_call", response)
display("observation", "Hello World!")
```

```python
# 创建一个包含工具调用、无最终回答的 Response 对象
response = Response(
    content="",
    reasoning="Let's execute some python!",
    tool_call= {
        "tool": "execute_python",
        "kwargs": {"code": "print('Hello World!')"}
    }
)


# 展示该 Response 对象
display = Display()
display("response", response)
display("tool_call", response)
display("observation", "Hello World!")
```

我们还可以演示最终回答的显示效果：

```python
# 创建一个包含最终回答、不含工具调用的 Response 对象
response = Response(
    content="I believe that one plus one is two!",
    reasoning="I should answer the question.",
)

# 展示该 Response 对象
display = Display()
display("thinking", response)
display("response", response)
```

##### 5 - 更新 `TinyAgent`

接下来我们还需要更新 `TinyAgent`，让它在生成 `THOUGHT`、`ACTION`、`TOOL_CALL` 和 `OBSERVATION` 时都能调用 `Display` 进行展示。

具体改动非常精简：只需将 `Display` 传入 `TinyAgent`，并在几个关键节点调用 `self.display(...)` 来实时追踪执行进展即可。

下面通过代码对比看看具体改了哪些地方：

```python
from illustrated_agents.chapters.ch10 import tinyagents_diff; tinyagents_diff
```

更新后的完整 `TinyAgent` 类如下：

```python
from illustrated_agents.chapters.ch2 import Response, Trajectory
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import Tools
from illustrated_agents.chapters.ch6 import ReAct


class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""

    def __init__(
        self,
        llm: LLM,
        memory: Memory,
        tools: Tools,
        planner: ReAct,
        display: Display,
    ):
        self.llm = llm
        self.memory = memory
        self.tools = tools
        self.planner = planner
        self.display = display

        self.trajectory = Trajectory()

        # 组装包含所有组件的 System Prompt
        system_prompt = "You are a helpful assistant.\n\n"
        system_prompt += self.planner.prompt
        system_prompt += self.tools.prompt
        self.memory.add("system", system_prompt)

    def run(self, task: str, image_data: str = None) -> str:
        """在指定任务上运行 Agent。"""
        self.memory.add("user", task, image_data=image_data)
        self.trajectory.initialize(task)

        # *自主性（Autonomy）*循环
        for step in range(self.planner.max_steps):
            result = self._step()
            if result is not None:
                return result

        return "Max steps reached without completion."

    def _step(self) -> str | None:
        """执行单步循环。"""
        # THOUGHT（思考）：生成响应并写入记忆
        self.display("thinking")
        response = self.llm.generate(
            self.memory.get_messages(), tools=self.tools.schemas
        )
        self.memory.add(
            "assistant", response.content, tool_call=response.tool_call
        )
        self.display("response", response)

        # 解析工具调用
        response = self.planner.parse(response)
        response = self.tools.parse(response)

        # ANSWER（回答）：终止机制
        if self.tools.is_done(response):
            self.trajectory.add(response)
            return response.content

        return self._execute_action(response)

    def _execute_action(self, response: Response) -> None:
        """执行工具行动。"""

        # ACTION（行动）：执行工具
        self.display("tool_call", response)
        result = self.tools.execute(response)

        # OBSERVATION（观察结果）：将工具返回结果写入记忆并展示
        role, observation = self.tools.observation(result)
        self.memory.add(role, observation)
        self.trajectory.add(response, observation)
        self.display("observation", observation)

        return None
```

##### 6 - 整合运行

```python
from illustrated_agents.chapters.ch6 import NativeReAct

# 初始化代码 Agent
agent = TinyAgent(
    llm=llm, 
    tools=tools, 
    memory=Memory(),
    planner=NativeReAct(),
    display=display
)
```

> **提示**：不妨输入 **"How large is each file in the current folder?"**（当前目录下每个文件有多大？）进行测试——该问题会触发 Agent 现场编写一段 Python 脚本并请求执行。

```python
NAME = """
██████ ██ ███  ██ ██  ██   ▄████▄  ▄████  ██████ ███  ██ ██████
  ██   ██ ██ ▀▄██  ▀██▀    ██▄▄██ ██  ▄▄▄ ██▄▄   ██ ▀▄██   ██
  ██   ██ ██   ██   ██     ██  ██  ▀███▀  ██▄▄▄▄ ██   ██   ██
"""  # ANSI 紧凑字符画标题

def main():
  import shutil

  print(f"\n{NAME}\n")

  while True:
      try:
          query = input().strip()
          print("\033[0m")
      except (KeyboardInterrupt, EOFError):
          print("\033[0m", end="")
          break
      if not query or query.lower() in ("exit", "quit"):
          break
      try:
          agent.run(query)
      except Exception as e:
          print(f"ERROR: {e}\n")


if __name__ == "__main__":
  main()
```

至此，一个完整的自定义代码 Agent 便构建完成了：它能够调用文件工具、执行 Python 代码，并在执行高危操作前交由人工审批把关。与前几章一样，下面查看底层的完整消息列表：

#### 本章小结

本章为 Agent 接入了代码编写与受控执行能力，迈出了构建实用编程助手的关键一步。

```python
from illustrated_agents.chapters.ch10 import what_we_built; what_we_built
```

---

> [← 第 9 章 多模态理解](./09-multi-modal-understanding.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#10-code-agents-and-code-llms) · [术语表](../glossary.md) · [后记 →](./11-afterword.md)
