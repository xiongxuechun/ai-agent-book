# 《图解 AI Agent》核心专业术语与缩写速查

本表汇总全书涉及的核心概念、架构组件与常用技术缩写，供阅读与工程实践速查。术语处理遵循三条工程惯例：
1. **成熟规范词沿用国内主流叫法**（如大语言模型、推理大模型、思维链、检索增强生成、模型上下文协议、低秩适配、过程监督奖励模型等）；
2. **业界尚无统一译名或习惯直接使用原词的术语保留英文**（如 `Agent`、`Harness`、`Agentic`、`LLM-as-a-Judge`、`Computer Use`、`Agentless`、`Scaling Laws` 等），首次出现时给出中文释义；
3. **常用技术缩写采取“每章首次出现写中文全称（缩写），后文直接用缩写”**（如 `SFT`、`DPO`、`GRPO`、`RLVR`、`KV Cache`、`GQA`、`MLA`、`MoE`、`RAG`、`MCP`、`A2A` 等），避免重复堆砌全称。

---

## 一、Agent 核心架构与运行范式

| 术语 / 缩写 | 英文全称 | 本书中文表述 | 核心技术释义 |
| :--- | :--- | :--- | :--- |
| **Agent / AI Agent** | Artificial Intelligence Agent | **Agent / AI Agent** | 以大模型为核心控制器，能够感知环境、自主规划并调用外部工具分步完成目标的软件系统（中文规范译名亦称“智能体”）。 |
| **Subagent** | Subagent | **Subagent（子 Agent）** | 由主控 Agent 派生或委派，在独立上下文中专职完成特定子任务的下级 Agent。 |
| **Agentic** | Agentic | **Agentic** | 形容系统或工作流具备自主拆解任务、调用工具与多步循环迭代特征（如 `Agentic Workflow`），区别于固定分支的传统流水线。 |
| **Agency vs. Autonomy** | Agency / Autonomy | **能动性 / 自主性** | **能动性**指系统主动采取行动影响外部环境的能力；**自主性**指系统在无需人工逐步干预的情况下独立决策与推进任务的程度。 |
| **Harness / Agent Harness** | Agent Harness | **Harness / Agent Harness** | 包裹在模型外层的运行时控制外壳，负责管理执行循环、状态持久化、上下文组装、工具调度、权限隔离与错误恢复。 |
| **Agent Scaffolding** | Agent Scaffolding | **Agent 脚手架** | 围绕基座模型搭建的提示词模板、状态机、记忆存储与工具编排基础设施。 |
| **Environment / Sensors / Actuators** | Environment / Sensors / Actuators | **环境 / 传感器 / 执行器** | 经典 Agent 架构的外部交互要素：环境是作用对象（代码库、浏览器、数据库），传感器负责采集输入（文本、多模态输入），执行器负责执行动作（各类工具与 API）。 |
| **Trajectory** | Trajectory | **轨迹** | Agent 从接收任务到产出最终结果之间经历的完整中间记录，包含每一步的推理过程、工具调用参数与环境返回结果。 |
| **ReAct** | Reason and Act | **ReAct** | “推理（Thought）→ 行动（Action）→ 观察（Observation）”交替推进的控制循环范式，每步根据环境反馈动态决定下一动作。 |
| **Guardrails** | Guardrails | **安全护栏** | 部署在输入、工具调用或输出环节的安全校验与策略拦截层，用于防止越权操作、提示词注入或违规输出。 |
| **Human-in-the-loop** | Human-in-the-loop (HITL) | **人在回路** | 在高风险动作（删除数据、外部发信、生产环境变更）执行前暂停自动循环，交由人工审批、修正或接管的协同机制。 |

---

## 二、大语言模型与底层架构

| 术语 / 缩写 | 英文全称 | 本书中文表述 | 核心技术释义 |
| :--- | :--- | :--- | :--- |
| **LLM** | Large Language Model | **大语言模型（LLM）** | 基于大规模语料预训练的自回归 Transformer 语言模型，在 Agent 系统中承担核心推理与决策职责。 |
| **Reasoning LLM / LRM** | Reasoning Large Language Model | **推理大模型 / 推理模型** | 在输出最终结论前显式生成中间推理步骤（思维链），通过扩展推理阶段算力解决复杂多步问题的语言模型（如 `DeepSeek-R1`、`OpenAI o1`）。 |
| **Token / Tokenizer** | Token / Tokenizer | **Token（词元）/ 分词器** | 模型处理文本的最小离散编码单元；分词器负责在原始字符串与 Token ID 序列之间双向转换。 |
| **Autoregression** | Autoregression | **自回归** | 每次基于已有上下文序列预测下一个 Token，并将其追加到输入末尾循环生成的解码机制。 |
| **KV Cache** | Key-Value Cache | **KV Cache（键值缓存）** | 自回归解码时缓存历史 Token 在各注意力层的 Key 与 Value 张量，避免每步重复计算，降低长序列生成延迟。 |
| **Prefix / Prompt Caching** | Prefix Caching / Prompt Caching | **前缀缓存 / Prompt 缓存** | 跨多轮请求复用相同上下文前缀（如 `System Prompt`、工具定义与历史对话）的 `KV Cache`，降低首字延迟与推理开销。 |
| **MHA / MQA / GQA** | Multi-Head / Multi-Query / Grouped-Query Attention | **多头 / 多查询 / 分组查询注意力** | 注意力头共享机制演进：`GQA` 让每组 Query 头共享一套 Key-Value 头，在保持模型效果的同时大幅削减 `KV Cache` 显存占用。 |
| **MLA / DSA** | Multi-Head Latent Attention / DeepSeek Sparse Attention | **多头潜在注意力 / DeepSeek 稀疏注意力** | 通过低秩潜在向量压缩 `KV Cache`（`MLA`）或动态筛选高相关上下文块计算注意力（`DSA`），支撑长上下文高效推理。 |
| **RoPE** | Rotary Position Embedding | **旋转位置编码（RoPE）** | 通过复数空间旋转变换将相对位置信息注入 Query 与 Key 向量的主流位置编码方案。 |
| **FFN / MLP** | Feed-Forward Network / Multi-Layer Perceptron | **前馈网络 / 多层感知机** | Transformer 块中紧随注意力层之后的逐位置非线性特征变换层。 |
| **MoE** | Mixture of Experts | **混合专家模型（MoE）** | 将稠密前馈层拆分为多个专家子网络，由门控路由器（Router）为每个 Token 动态激活少量稀疏专家，兼顾大参数容量与低单步推理开销。 |
| **LoRA** | Low-Rank Adaptation | **低秩适配（LoRA）** | 冻结预训练主干权重，仅注入并训练低秩分解矩阵的参数高效微调方法。 |
| **Scaling Laws** | Scaling Laws | **Scaling Laws（缩放定律，亦译规模定律）** | 描述模型损失随参数规模、训练数据量与算力预算呈幂律下降的经验规律。 |
| **FLOPs** | Floating Point Operations | **浮点运算次数（FLOPs）** | 衡量模型训练或单次推理所消耗算力规模的基础指标。 |

---

## 三、推理训练与后训练强化学习

| 术语 / 缩写 | 英文全称 | 本书中文表述 | 核心技术释义 |
| :--- | :--- | :--- | :--- |
| **Train-Time vs. Test-Time Compute** | Train-Time / Test-Time Compute | **训练时计算 / 测试时计算** | 训练时计算指预训练与后训练阶段投入的算力；测试时计算指推理阶段通过延长思考链、并行采样或验证搜索投入的算力。 |
| **Proposal Distribution** | Proposal Distribution | **候选采样分布（提议分布）** | 给定上下文时模型生成候选输出或下一 Token 的概率分布；通过 `SFT` 或 `RL` 训练推理模型，即直接优化该输出分布使其原生倾向于生成高质量推理步骤。 |
| **CoT / CoD** | Chain-of-Thought / Chain-of-Draft | **思维链（CoT）/ 草稿链（CoD）** | `CoT` 让模型在给出最终答案前显式生成逐步推导过程；`CoD` 约束每步仅保留极简关键算式或要点以压缩推理延迟。 |
| **LtM Prompting** | Least-to-Most Prompting | **由少到多提示（LtM）** | 先引导模型将复杂问题拆解为由简到繁的子问题序列，再将前序子问题的答案代入后续步骤依次求解的提示策略。 |
| **Self-Consistency / Best-of-N** | Self-Consistency / Best-of-N | **自洽性 / Best-of-N 采样** | 并行采样多条独立推理路径，通过多数投票（自洽性）或验证器/奖励模型打分择优（`Best-of-N`）提升准确率。 |
| **PRM / ORM** | Process / Outcome Reward Model | **过程监督奖励模型 / 结果监督奖励模型** | `ORM` 仅对最终输出结果打分；`PRM` 对推理链中的每一个中间步骤逐一打分，提供更细粒度的搜索引导与训练反馈。 |
| **SFT** | Supervised Fine-Tuning | **监督微调（SFT）** | 使用高质量指令-回复或轨迹示范数据对基座模型进行有监督微调，建立基础指令遵循与输出格式。 |
| **RLHF / RM** | Reinforcement Learning from Human Feedback / Reward Model | **基于人类反馈的强化学习 / 奖励模型** | 先基于人类偏好数据训练奖励模型（`RM`），再通过强化学习优化策略模型以对齐人类偏好。 |
| **DPO** | Direct Preference Optimization | **直接偏好优化（DPO）** | 省去独立奖励模型建模，直接在成对偏好数据（胜出回答与落败回答）上优化语言模型策略。 |
| **GRPO** | Group Relative Policy Optimization | **组相对策略优化（GRPO）** | 省去独立的价值网络（Critic），对同一输入采样一组候选输出，利用组内相对奖励均值与标准差计算优势值来更新策略。 |
| **RLVR** | Reinforcement Learning with Verifiable Rewards | **RLVR（基于可验证奖励的强化学习）** | 利用数学答案校验器、编译器或单元测试等确定性程序直接给出客观奖励信号，驱动模型习得长程推理与编码能力的强化学习范式。 |
| **TTRL** | Test-Time Reinforcement Learning | **TTRL（测试阶段强化学习）** | 在测试阶段利用无标签输入，通过多数投票生成伪奖励信号在线更新模型权重的自适应方法。 |
| **Latent Space Reasoning** | Reasoning in Latent Space | **潜空间推理** | 不将中间思考解码为离散文本 Token，而是直接在连续隐藏状态向量空间中迭代传递并完成多步推演。 |

---

## 四、记忆系统与上下文工程

| 术语 / 缩写 | 英文全称 | 本书中文表述 | 核心技术释义 |
| :--- | :--- | :--- | :--- |
| **Context Engineering** | Context Engineering | **上下文工程** | 在有限上下文窗口内，动态筛选、检索、压缩并按注意力特性排布模型每步所需信息的工程方法。 |
| **Short-Term / Working Memory** | Short-Term / Working Memory | **短期记忆 / 工作记忆** | 驻留在当前上下文窗口内的活跃信息，包括近期对话历史、当前任务目标与本轮工具执行中间结果。 |
| **Episodic / Semantic / Procedural Memory** | Episodic / Semantic / Procedural Memory | **情景记忆 / 语义记忆 / 程序性记忆** | 长期记忆的三类划分：**情景记忆**存历史交互事件与执行轨迹；**语义记忆**存结构化事实与领域知识；**程序性记忆**存技能规程、系统指令与行动规范。 |
| **ICL** | In-Context Learning | **上下文学习（ICL）** | 无需更新模型权重，仅在上下文中提供少量示例或指令即可引导模型完成特定任务的能力。 |
| **RAG** | Retrieval-Augmented Generation | **检索增强生成（RAG）** | 先根据查询从外部向量库或文档库检索相关片段注入上下文，再交由模型生成有据可查的回答。 |
| **Agentic RAG** | Agentic Retrieval-Augmented Generation | **Agentic RAG（智能体检索增强生成）** | 将检索器封装为可自主调用的工具，由 Agent 决定何时检索、改写查询、评估召回结果并按需发起多轮补充检索。 |
| **MMR** | Maximal Marginal Relevance | **最大边际相关性（MMR）** | 在检索重排中同时兼顾“与查询的相关度”和“候选片段之间的多样性”，减少重复片段占满窗口的经典算法。 |
| **Context Compaction** | Context Compaction | **上下文压缩** | 当会话接近窗口上限或信噪比下降时，通过清理大体积工具输出、滑动截断或生成摘要来缩减上下文体积的机制。 |
| **Trimming / Summarization** | Trimming / Summarization | **截断 / 摘要压缩** | 两种主流短期记忆降载策略：截断按滑动窗口丢弃早期消息；摘要压缩调用模型将早期多轮交互提炼为紧凑状态摘要。 |

---

## 五、工具使用、Skills 与通信协议

| 术语 / 缩写 | 英文全称 | 本书中文表述 | 核心技术释义 |
| :--- | :--- | :--- | :--- |
| **Tool / Function Calling** | Tool Calling / Function Calling | **工具调用 / 函数调用** | 模型依据工具的 JSON Schema 定义输出结构化的函数名与参数，交由外围 `Harness` 执行并将返回结果写回上下文的交互机制。 |
| **MCP** | Model Context Protocol | **模型上下文协议（MCP）** | 标准化大模型应用与外部数据源、工具服务连接的开放协议，通过 `MCP Host`、`MCP Client`、`MCP Server` 三层结构消除重复适配代码。 |
| **Skills** | Agent Skills | **Skills（技能包）** | 由 `SKILL.md` 说明文件与配套脚本、参考模板组成的模块化领域能力包，按需为通用 Agent 注入特定作业规程。 |
| **Progressive Disclosure** | Progressive Disclosure | **渐进式披露** | 会话启动时仅向上下文注入 `Skills` 的名称与简短描述，待任务命中后再按需读取完整指令与附属资源，大幅节省上下文开销。 |
| **A2A** | Agent2Agent Protocol | **A2A（Agent2Agent 协议）** | 支持不同框架或厂商构建的独立 Agent 通过 `Agent Card` 发现彼此能力、委派任务并同步执行状态的跨系统通信协议。 |
| **IoA** | Internet of Agents | **IoA（Agent 互联网）** | 异构分布式 Agent 通过开放协议动态组队、协商与协同作业的互联架构。 |

---

## 六、规划、评估、多 Agent、多模态与编程 Agent

| 术语 / 缩写 | 英文全称 | 本书中文表述 | 核心技术释义 |
| :--- | :--- | :--- | :--- |
| **Task Decomposition / Explicit Planning** | Task Decomposition / Explicit Planning | **任务拆解 / 显式规划** | 在执行具体动作前先将复杂目标拆解为结构化子任务清单，并在执行过程中跟踪与更新计划。 |
| **Reflection** | Reflection | **反思** | Agent 审视刚产出的结果或报错信息，定位问题原因并在后续轮次修正行为的闭环机制（代表方法如 `Self-Refine`、`Reflexion`）。 |
| **Outcome vs. Trajectory Evaluation** | Outcome / Trajectory Evaluation | **结果评估 / 轨迹评估** | **结果评估**检验最终输出是否正确；**轨迹评估**审查中间工具选择、参数合法性、步骤效率与安全边界。 |
| **LLM-as-a-Judge** | LLM-as-a-Judge | **LLM-as-a-Judge** | 用高能力大模型充当评估者，依据评分量表或成对比较规则对开放式输出与执行轨迹自动打分。 |
| **Rubric** | Evaluation Rubric | **评分量表（Rubric）** | 将宽泛的质量要求拆解为可逐项核对的具体得分点与扣分标准，提升自动化评估的一致性。 |
| **pass@k / pass^k** | pass@k / pass^k | **pass@k / pass^k** | **pass@k** 衡量尝试 $k$ 次至少成功 1 次的概率（反映能力上限）；**pass^k** 衡量连续独立运行 $k$ 次全部成功的概率（反映生产交付稳定性）。 |
| **MAS** | Multi-Agent System | **多 Agent 系统（MAS）** | 由多个具备独立角色指令、工具权限或独立上下文窗口的 Agent 协同求解复杂任务的系统。 |
| **AI Co-Scientist** | AI Co-Scientist | **AI 协同科学家（AI Co-Scientist）** | 基于多 Agent 编排辅助科研人员综述文献、生成科学假说、评审与迭代实验方案的深度研究系统。 |
| **ToM** | Theory of Mind | **心智理论（ToM）** | Agent 在交互中推断人类用户或其他协作 Agent 的知识盲区、意图与信念状态的认知建模能力。 |
| **MLLM** | Multimodal Large Language Model | **多模态大语言模型（MLLM）** | 能统一编码、对齐并联合推理文本、图像、音频、视频等多种模态输入的语言模型。 |
| **ViT / ViViT / CLIP / Q-Former** | Vision Transformer / Video ViT / Contrastive Language-Image Pre-training / Querying Transformer | **ViT / ViViT / CLIP / Q-Former** | 多模态核心组件：`ViT`/`ViViT` 将图像与视频切块编码为视觉特征；`CLIP` 通过图文对比学习对齐语义空间；`Q-Former` 用固定数量可学习查询向量提炼视觉特征并桥接至 LLM。 |
| **Modality Connector** | Projection / Query / Fusion-Based Connector | **模态连接器（投影式 / 查询式 / 融合式）** | 将非文本编码器输出对齐到 LLM 表示空间的桥接模块，主流分为 MLP 线性投影、Q-Former 查询重采样与交叉注意力层深度融合三类。 |
| **Coding Agent / Code LLM** | Coding Agent / Code LLM | **编程 Agent（代码 Agent）/ 代码大模型** | 面向代码生成、仓库检索、调试修复与数据分析的专用 Agent 及其底层代码大模型。 |
| **Sandbox / Code Interpreter** | Sandbox / Code Interpreter | **沙箱环境 / 代码解释器** | 进程、文件系统与网络受限隔离的执行环境，供 Agent 安全运行生成的代码并捕获输出与异常堆栈。 |
| **Computer Use** | Computer Use | **Computer Use（计算机操作）** | Agent 结合屏幕截图解析与键鼠事件模拟，直接操作桌面软件或浏览器图形界面的能力。 |
| **AST / Repo Map** | Abstract Syntax Tree / Repository Map | **抽象语法树（AST）/ Repo Map（代码库结构图）** | `AST` 将源码解析为语法节点树以支持精确结构检索；`Repo Map` 提取仓库目录与关键类/函数签名摘要，为编程 Agent 提供全局代码导航。 |
| **Agentless** | Agentless | **Agentless** | 不使用开放式工具循环，而是按“定位（Localize）→ 修复（Repair）→ 验证（Validate）”固定三阶段流水线解决代码修复任务的极简方案。 |
| **SWE-bench** | Software Engineering Benchmark | **SWE-bench** | 基于真实开源仓库 GitHub Issue 与单元测试补丁验证的软件工程基准测试（精选子集为 `SWE-bench Verified`）。 |
