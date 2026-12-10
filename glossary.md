# 《图解 AI Agent》核心专业术语与缩写速查

本表汇总全书涉及的核心概念、架构组件与常用技术缩写，按模块分类编排，供阅读与工程实践速查。对于业界通用或尚无统一中文定名的前沿术语（如 `Agent`、`Harness`、`Agentic`、`MCP`、`LLM-as-a-Judge` 等），本书遵循一线工程惯例直接保留英文原词或标准缩写。

---

## 一、Agent 核心架构与运行范式

| 术语 / 缩写 | 英文全称 | 本书中文表述 | 核心技术释义 |
| :--- | :--- | :--- | :--- |
| **Agent / AI Agent** | Artificial Intelligence Agent | **Agent / AI Agent** | 以大模型为核心控制器，能够感知环境、自主规划并调用外部工具分步达成目标的软件系统。 |
| **Subagent** | Subagent | **Subagent（子 Agent）** | 由主控 Agent 派生或委派，在独立上下文中专职完成特定子任务的下级 Agent。 |
| **Agentic** | Agentic | **Agentic** | 形容系统或工作流具备自主决策、多步循环迭代与环境交互特征（如 `Agentic Workflow`），区别于固定分支的传统流水线。 |
| **Agency vs. Autonomy** | Agency / Autonomy | **能动性 / 自主性** | **能动性**指系统主动采取行动影响环境的能力；**自主性**指系统在无需人工逐步干预的情况下独立决策与推进任务的程度。 |
| **Harness / Agent Harness** | Agent Harness | **Harness / Agent Harness** | 包裹在模型外层的运行时控制外壳，负责管理执行循环、状态持久化、上下文组装、工具调度、权限沙箱与错误恢复。 |
| **Agent Scaffolding** | Agent Scaffolding | **Agent 脚手架** | 围绕基础模型搭建的提示模板、状态机、记忆存储与工具编排基础设施。 |
| **Environment / Sensors / Actuators** | Environment / Sensors / Actuators | **环境 / 传感器 / 执行器** | 经典 Agent 四要素中的外部交互层：环境是作用对象（如代码库、浏览器、数据库），传感器负责采集输入（文本、多模态感知），执行器负责施加改动（各类工具与 API）。 |
| **Trajectory** | Trajectory | **轨迹** | Agent 从接收任务到产出最终结果之间经历的完整中间序列，包含每一步的思考、工具调用参数与环境返回结果。 |
| **ReAct** | Reason and Act | **ReAct** | 经典的“思考（Thought）→ 行动（Action）→ 观察结果（Observation）”交替循环范式，每步根据环境反馈动态决定下一动作。 |
| **Guardrails** | Guardrails | **护栏** | 部署在输入、工具调用或输出环节的安全校验与策略拦截层，用于防止越权操作、注入攻击或违规输出。 |
| **Human-in-the-loop** | Human-in-the-loop (HITL) | **人在回路** | 在高风险动作（如删除数据、外部发信、生产部署）执行前暂停自动循环，交由人工审批、修正或接管的协同机制。 |

---

## 二、大语言模型与底层架构

| 术语 / 缩写 | 英文全称 | 本书中文表述 | 核心技术释义 |
| :--- | :--- | :--- | :--- |
| **LLM** | Large Language Model | **大语言模型（LLM）** | 基于海量语料预训练的自回归 Transformer 语言模型，在 Agent 系统中承担推理与决策“大脑”职责。 |
| **Token / Tokenizer** | Token / Tokenizer | **Token（词元）/ 分词器** | 模型处理文本的最小离散编码单元；分词器负责在原始字符串与 Token ID 序列之间双向转换。 |
| **Autoregression** | Autoregression | **自回归** | 每次基于已有上下文序列预测下一个 Token，并将其拼接到输入末尾循环生成的解码机制。 |
| **KV Cache** | Key-Value Cache | **KV Cache（键值缓存）** | 自回归解码时缓存历史 Token 在各注意力层的 Key 与 Value 张量，避免每步重复计算，将解码复杂度从二次降为线性。 |
| **Prefix / Prompt Caching** | Prefix Caching / Prompt Caching | **前缀缓存 / Prompt 缓存** | 跨多轮请求复用相同上下文前缀（如 System Prompt、工具定义与历史对话）的 KV Cache，显著降低首字延迟与推理成本。 |
| **MHA / MQA / GQA** | Multi-Head / Multi-Query / Grouped-Query Attention | **多头 / 多查询 / 分组查询注意力** | 注意力头共享机制演进：GQA 让每组 Query 头共享一套 Key-Value 头，在保持表达能力的同时大幅削减 KV Cache 显存占用。 |
| **MLA / DSA** | Multi-Head Latent Attention / DeepSeek Sparse Attention | **多头潜在注意力 / DeepSeek 稀疏注意力** | 通过低秩潜在向量压缩 KV Cache（MLA）或动态筛选高相关上下文块计算注意力（DSA），支撑超长上下文高效推理。 |
| **RoPE** | Rotary Position Embedding | **旋转位置编码（RoPE）** | 通过复数空间旋转变换将相对位置信息注入 Query 与 Key 向量的主流位置编码方案。 |
| **FFN / MLP** | Feed-Forward Network / Multi-Layer Perceptron | **前馈神经网络 / 多层感知机** | Transformer 块中紧随注意力层之后的逐位置非线性特征变换层。 |
| **MoE** | Mixture of Experts | **混合专家（MoE）** | 将稠密 FFN 拆分为多个专家子网络，由门控路由器（Router）为每个 Token 动态激活少量稀疏专家，实现大总参数量、低单步计算开销。 |
| **LoRA** | Low-Rank Adaptation | **低秩适配（LoRA）** | 冻结预训练主干权重，仅注入并训练低秩分解矩阵的参数高效微调技术。 |
| **Scaling Laws** | Scaling Laws | **Scaling Laws（缩放定律 / 规模定律）** | 描述模型交叉熵损失随参数规模、训练数据量与算力预算（FLOPs）呈幂律下降的经验规律。 |
| **FLOPs** | Floating Point Operations | **浮点运算次数（FLOPs）** | 衡量模型训练或单次推理所消耗算力规模的基础指标（大写 `S` 时亦指每秒浮点运算次数）。 |

---

## 三、推理模型与后训练强化学习

| 术语 / 缩写 | 英文全称 | 本书中文表述 | 核心技术释义 |
| :--- | :--- | :--- | :--- |
| **Train-Time vs. Test-Time Compute** | Train-Time / Test-Time Compute | **训练时计算 / 测试时计算** | 训练时计算指预训练与后训练阶段投入的算力；测试时计算指推理阶段通过延长思考链、并行采样或搜索投入的额外算力。 |
| **CoT / CoD** | Chain-of-Thought / Chain-of-Draft | **思维链（CoT）/ 草稿链（CoD）** | CoT 让模型在给出最终答案前显式生成逐步推理过程；CoD 进一步约束每步仅保留极简关键算式或要点以压缩推理延迟。 |
| **LtM Prompting** | Least-to-Most Prompting | **从易到难提示（LtM）** | 先引导模型将复杂问题拆解为递进子问题列表，再由浅入深依次求解的提示策略。 |
| **Self-Consistency / Best-of-N** | Self-Consistency / Best-of-N | **自洽性 / Best-of-N 采样** | 并行采样多条独立推理路径，通过多数投票（自洽性）或验证器/奖励模型择优（Best-of-N）提升复杂任务准确率。 |
| **PRM / ORM** | Process / Outcome Reward Model | **过程监督奖励模型 / 结果监督奖励模型** | ORM 仅对最终输出结果打分；PRM 对推理链中的每一个中间步骤逐一打分，提供更细粒度的搜索引导与训练反馈。 |
| **SFT** | Supervised Fine-Tuning | **监督微调（SFT）** | 使用高质量指令-回复或轨迹示范数据对基座模型进行有监督微调，塑造指令遵循与基础交互格式。 |
| **RLHF / RM** | Reinforcement Learning from Human Feedback / Reward Model | **基于人类反馈的强化学习 / 奖励模型** | 先基于人类偏好数据训练奖励模型（RM），再通过强化学习优化策略模型以对齐人类意图。 |
| **DPO** | Direct Preference Optimization | **直接偏好优化（DPO）** | 绕过独立奖励模型建模，直接在偏好成对数据（胜出回答 vs. 落败回答）上以分类损失优化语言模型策略。 |
| **GRPO** | Group Relative Policy Optimization | **群组相对策略优化（GRPO）** | 省去独立的价值评估模型（Critic），对同一问题采样一组候选输出，利用组内相对奖励均值与标准差计算优势值进行策略更新。 |
| **RLVR** | Reinforcement Learning with Verifiable Rewards | **RLVR（基于可验证奖励的强化学习）** | 利用数学答案校验器、编译器或单元测试等确定性规则直接产出客观奖励信号，驱动推理与代码能力涌现的强化学习范式。 |
| **TTRL** | Test-Time Reinforcement Learning | **TTRL（测试阶段强化学习）** | 在测试推理阶段利用无标签测试输入，通过多数投票自生成伪奖励信号在线更新模型权重的自适应技术。 |
| **ETO** | Exploration-based Trajectory Optimization | **ETO（探索轨迹对比优化）** | 让 Agent 在环境中自主探索收集成功与失败轨迹对，通过迭代对比偏好学习持续提升多步任务决策能力。 |
| **Latent Space Reasoning** | Reasoning in Latent Space | **潜空间推理** | 不将中间思考显式解码为离散文本 Token，而是直接在连续隐藏状态向量空间中迭代传递并完成多步推理。 |

---

## 四、记忆系统与上下文工程

| 术语 / 缩写 | 英文全称 | 本书中文表述 | 核心技术释义 |
| :--- | :--- | :--- | :--- |
| **Context Engineering** | Context Engineering | **上下文工程** | 在有限上下文窗口内，动态编排、筛选、检索、压缩与结构化组装模型每步所需全部信息的系统工程方法。 |
| **Short-Term / Working Memory** | Short-Term / Working Memory | **短期记忆 / 工作记忆** | 驻留在当前上下文窗口内的活跃信息，包括近期对话历史、当前任务目标与本轮工具执行中间状态。 |
| **Episodic / Semantic / Procedural Memory** | Episodic / Semantic / Procedural Memory | **情景记忆 / 语义记忆 / 程序性记忆** | 长期记忆的三类划分：**情景记忆**存历史交互事件与经验轨迹；**语义记忆**存结构化事实与领域知识；**程序性记忆**存技能规程、系统指令与行动准则。 |
| **ICL** | In-Context Learning | **上下文学习（ICL）** | 无需更新模型权重，仅在上下文中提供少量输入-输出示例或指令即可引导模型适配新任务的能力。 |
| **RAG** | Retrieval-Augmented Generation | **检索增强生成（RAG）** | 先根据查询从外部向量库或文档库检索相关片段注入上下文，再交由模型生成有据可查的回答。 |
| **Agentic RAG** | Agentic Retrieval-Augmented Generation | **Agentic RAG（智能体检索增强生成）** | 将检索器封装为可自主调用的工具，由 Agent 自主决定何时检索、改写查询、评估检索质量并按需发起多跳补充检索。 |
| **MMR** | Maximal Marginal Relevance | **最大边际相关性（MMR）** | 在检索重排中同时兼顾“与查询的相关度”和“候选片段间的多样性”，减少冗余重复召回的经典算法。 |
| **Context Compaction** | Context Compaction | **上下文压缩** | 当会话接近上下文窗口上限或信噪比下降时，通过工具输出清理、历史截断或结构化摘要缩减上下文体积的机制。 |
| **Trimming / Summarization** | Trimming / Summarization | **截断 / 摘要压缩** | 两种主流短期记忆降载策略：截断按滑动窗口丢弃早期消息；摘要压缩调用模型将早期多轮交互提炼为紧凑状态摘要。 |

---

## 五、工具使用、Skills 与通信协议

| 术语 / 缩写 | 英文全称 | 本书中文表述 | 核心技术释义 |
| :--- | :--- | :--- | :--- |
| **Tool / Function Calling** | Tool Calling / Function Calling | **工具调用 / 函数调用** | 模型根据工具 JSON Schema 描述，输出结构化的函数名与参数负载，交由宿主环境执行并回填观察结果的交互机制。 |
| **TIR** | Tool-Integrated Reasoning | **工具集成推理（TIR）** | 模型在长思维链推理中途原生穿插调用代码解释器或搜索引擎，获取精确计算或实时信息后继续后续推演。 |
| **MCP** | Model Context Protocol | **模型上下文协议（MCP）** | 标准化大模型应用与外部数据源、工具服务连接的开放协议，将 N×M 适配难题解耦为统一的客户端-服务端接口（含 `MCP Host`、`MCP Client`、`MCP Server`）。 |
| **Skills** | Agent Skills | **Skills（技能扩展包）** | 按需加载的模块化领域指令、工作流规范与脚本资源包，让通用 Agent 动态获得特定领域的专业作业标准。 |
| **Progressive Disclosure** | Progressive Disclosure | **渐进式披露** | 初始仅向上下文注入工具或 Skills 的轻量名称与一行摘要，待 Agent 明确命中需求后再按需加载完整说明与绑定资源，大幅节省上下文开销。 |
| **A2A** | Agent2Agent Protocol | **A2A（Agent2Agent 协议）** | 支持不同框架、不同厂商构建的独立 Agent 之间彼此发现能力（Agent Card）、委派任务与交换状态的跨系统通信协议。 |
| **IoA** | Internet of Agents | **IoA（Agent 互联网）** | 异构分布式 Agent 通过开放网络协议动态组队、协商与协同作业的互联生态架构。 |

---

## 六、规划、评估、多Agent、多模态与代码 Agent

| 术语 / 缩写 | 英文全称 | 本书中文表述 | 核心技术释义 |
| :--- | :--- | :--- | :--- |
| **Task Decomposition / Explicit Planning** | Task Decomposition / Explicit Planning | **任务拆解 / 显式规划** | 在动手执行前先将复杂目标分解为结构化子任务清单或依赖图，并在执行过程中动态追踪与修订计划。 |
| **Reflection** | Reflection | **反思** | Agent（或独立评审模块）审视自身刚产出的输出或报错轨迹，定位缺陷并迭代自我修正的闭环机制。 |
| **Outcome vs. Trajectory Evaluation** | Outcome / Trajectory Evaluation | **结果评估 / 轨迹评估** | **结果评估**只看最终状态或答案是否正确；**轨迹评估**深入审查中间工具选择、参数准确性、步骤效率与安全合规性。 |
| **LLM-as-a-Judge** | LLM-as-a-Judge | **LLM-as-a-Judge** | 使用能力更强的独立大模型依据预设标准或成对比较规则，对开放式生成结果与执行轨迹进行自动化评分。 |
| **Rubric** | Evaluation Rubric | **评分量表（Rubric）** | 将主观笼统的质量要求拆解为多条可逐项核验的客观得分点与扣分准则，显著提升自动评估的一致性与可解释性。 |
| **pass@k / pass^k** | pass@k / pass^k | **pass@k / pass^k** | **pass@k** 衡量尝试 k 次至少成功 1 次的概率（测能力上限）；**pass^k** 衡量连续独立运行 k 次全部成功的概率（测生产级稳定性与可靠性）。 |
| **MAS** | Multi-Agent System | **多 Agent 系统（MAS）** | 由多个具备独立角色提示、工具权限或上下文空间的 Agent 通过中心化主管（Supervisor）或去中心化交接协同求解复杂任务的系统。 |
| **ToM** | Theory of Mind | **心智理论（ToM）** | Agent 在交互中建模并推断人类用户或其他协作 Agent 的知识盲区、意图与信念状态的高阶认知能力。 |
| **MLLM** | Multi-Modal Large Language Model | **多模态大语言模型（MLLM）** | 能统一理解与融合文本、图像、音频、视频等多种模态输入的语言模型。 |
| **ViT / ViViT / CLIP / Q-Former** | Vision Transformer / Video ViT / Contrastive Language-Image Pre-training / Querying Transformer | **ViT / ViViT / CLIP / Q-Former** | 多模态视觉核心组件：ViT/ViViT 将图像与视频切块编码为视觉 Token；CLIP 通过图文对比学习对齐共享语义空间；Q-Former 用可学习查询向量桥接视觉编码器与 LLM。 |
| **Sandbox / Code Interpreter** | Sandbox / Code Interpreter | **沙箱环境 / 代码解释器** | 资源受限、网络与文件系统隔离的临时执行容器，供 Agent 安全运行生成的代码并捕获标准输出与异常堆栈。 |
| **Computer Use** | Computer Use | **Computer Use（计算机操作）** | Agent 通过观察屏幕截图或无障碍树，直接模拟鼠标点击、拖拽与键盘输入来操作通用图形界面软件的能力。 |
| **AST / Repo Map** | Abstract Syntax Tree / Repository Map | **抽象语法树（AST）/ Repo Map** | AST 将源码解析为结构化语法节点树以支持精准检索与重构；Repo Map 提取代码库目录与核心类/函数签名摘要，为代码 Agent 提供全局导航地图。 |
| **Agentless** | Agentless | **Agentless** | 不依赖开放式自主工具循环，而是采用“定位（Localize）→ 修复（Repair）→ 验证（Validate）”固定三阶段流水线解决软件工程修复任务的极简架构。 |
| **SWE-bench** | Software Engineering Benchmark | **SWE-bench** | 基于真实开源项目 GitHub Issue 与隐藏单元测试补丁验证的权威软件工程 Agent 基准测试（精选子集为 `SWE-bench Verified`）。 |
