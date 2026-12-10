> [← 第 2 章 大语言模型](./02-large-language-models.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#03-reasoning-llms) · [术语表](../glossary.md) · [第 4 章 记忆与上下文工程 →](./04-memory.md)

# 第 3 章 推理型大语言模型

[DeepSeek-R1](https://oreil.ly/7kt3A)、[OpenAI GPT-5](https://openai.com/gpt-5) 和 [Google Gemini](https://oreil.ly/jVUbU) 等模型充分展示了推理框架如何将 LLM 的能力推向新高度。LLM 推理借鉴了人类的思考方式：在给出最终答案前，先生成一系列 Token 来外化思考过程。如图 3-1 所示，这些 Token 构成了模型的思维链，使推理型 LLM 能够将复杂问题拆解为更小的步骤（常称为*推理步骤*或*思考过程*）。

![非推理型 LLM 与推理型 LLM 的区别](../site/assets/agai_0301.png)

***图 3-1.** 非推理型 LLM 与推理型 LLM 的区别*

推理型 LLM 会先进行“思考”并生成中间信息，最后才回答问题。

从人类认知的视角来看，*非推理型*与*推理型* LLM 的差异恰好对应丹尼尔·卡尼曼（Daniel Kahneman）双过程理论[^1]中的两种认知模式：系统 1（System 1）与系统 2（System 2）思维。

在人类认知中，系统 1 自动且快速地运转，凭直觉与习得联想做出即时判断。非推理型 LLM 的工作机制与系统 1 十分相似：直接依据训练阶段习得的模式快速生成回复，不经过显式的逐步推演便立即给出答案。

相比之下，系统 2 负责更缓慢、审慎的推理，需要主动集中注意力并付出认知努力。推理型 LLM 恰如系统 2 思维：在得出结论前先展开严谨的逐步分析，通过显式推演来捕捉非推理型 LLM 容易遗漏的错误。

系统 1 处理常规任务十分高效，但容易受认知偏差影响；系统 2 则依托逻辑推理，决策往往更加准确。推理能力对 AI Agent 至关重要：有了推理，Agent 才能规划行为、敲定下一步动作并反思既有执行结果（见图 3-2），进而在运行中主动搜集信息、调用各类工具并动态修正推理链路。

![Agent 利用深度推理来规划行为、逐步执行动作并反思结果](../site/assets/agai_0302.png)

***图 3-2.** Agent 利用深度推理来规划行为、逐步执行动作并反思结果*

AI Agent 需要依靠推理来制定计划、决定采取哪些行动，并反思执行结果。在规划行动与事后反思这两个环节尤为如此。例如，在 Cursor 和 Cline 等典型的 AI 辅助编程环境中，Agent 可能会创建专门的 Markdown 文件来跟踪计划，并在必要时加以修订。

如图 3-3 所示，在剖析 AI Agent 如何展现自主行为之前，本章先探讨 LLM 如何实现高阶思考过程；第 5 章和第 6 章再进一步展开推理如何支撑工具选择、规划与反思。

![推理型 LLM 是实现高级规划与工具使用的核心组件。缺乏推理能力，反思等方法的效果就会大打折扣。](../site/assets/agai_0303.png)

***图 3-3.** 推理型 LLM 是实现高级规划与工具使用的核心组件。缺乏推理能力，反思等方法的效果就会大打折扣。*

本章将围绕“重心从训练转向推理”这一关键范式转移，梳理推理型 LLM 的演进脉络，并介绍构建推理型 LLM 的各类方法；随后在“基于验证器的搜索”一节中结合代码示例，演示如何激发并提升模型的推理能力。由于本章重在剖析模型自身的推理机制，暂不对 `TinyAgent` 做代码改动。

> **[!NOTE] 注**
>
> 本章涉及的许多术语在日常技术文献中通常以缩写形式出现。为避免混淆，我们在本章首次提及时均给出了完整名称，并在括号中附上缩写。同时，我们还在[本书代码仓库](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents)中整理了一份核心术语与缩写词表供参考。

## 从训练时计算到测试时计算的范式转移

深入剖析推理型 LLM 之前，有必要先厘清它为何会成为当前业界关注的焦点。这源于一次根本性的技术转向：算力扩展的重心已从训练时计算转向测试时计算。

### 训练时计算与测试时计算

过去，为了在预训练阶段提升 LLM 的性能，开发者主要关注以下三个因素（见图 3-4）：

- 扩大*模型规模*（参数量）
- 扩大*数据集规模*（Token 数量）
- 增加*算力投入*（每秒浮点运算次数 [FLOPs]）

这三要素的组合被称为*训练时计算*（Train-Time Compute），长期以来一直是核心策略。其基本原则很简单：投入的预训练资源越多，得到的模型就越优秀、越强大。

![训练时计算贯穿 LLM 的整个训练过程](../site/assets/agai_0304.png)

***图 3-4.** 训练时计算贯穿 LLM 的整个训练过程*

训练时计算不仅涵盖预训练阶段，也包括后训练（Post-Training）阶段可调配的各项资源。如图 3-5 所示，后训练阶段同样可以通过扩充数据与算力来提升性能；此外，微调时通常可以自由设定待更新的参数规模，从某种意义上说，这也相当于在后训练阶段变相扩大了“模型规模”。

![训练时计算同时涵盖 LLM 的预训练与后训练阶段](../site/assets/agai_0305.png)

***图 3-5.** 训练时计算同时涵盖 LLM 的预训练与后训练阶段*

如图 3-6 所示，训练时计算路线将重心放在扩充预训练与后训练资源上，对推理阶段的算力投入则着墨甚少。这一模式主要对应非推理型 LLM。

![训练非推理型 LLM 时的训练时计算资源分布](../site/assets/agai_0306.png)

***图 3-6.** 训练非推理型 LLM 时的训练时计算资源分布*

相比之下，*测试时计算*（Test-Time Compute）更注重扩展推理阶段的投入，而非预训练和后训练。扩展推理计算通常适用于推理型 LLM，能够让模型在推理阶段“思考得更久”。

以图 3-7 为例，非推理型 LLM 会直接输出最终答案，中间不产生任何过渡 Token。面对问题“3 + 2 等于多少？”，模型直接回答“5”，全部算力都用于生成这一个 Token。

在这个例子中，扩展推理意味着在输出时生成更多 Token，让模型投入更多资源来推导最终答案。简单来说，如果把生成 1 个 Token 看作消耗 1 份“算力”，那么生成几十个 Token 就意味着消耗几十份“算力”。这里的“算力”（Compute）可以有多种理解，但总体上是指模型在推理期间执行的计算工作量。

![非推理型 LLM 只输出答案。尽管输出中可能带有推理文字或“答案是……”之类的前缀，但推理并不是一个独立的阶段。](../site/assets/agai_0307.png)

***图 3-7.** 非推理型 LLM 只输出答案。尽管输出中可能带有推理文字或“答案是……”之类的前缀，但推理并不是一个独立的阶段。*

推理型模型尤为典型：模型在推导答案时会生成更多用于“思考”的中间 Token（见图 3-8）。

![每生成一个 Token 都需要消耗计算资源，生成的 Token 越多，累计消耗的算力就越大](../site/assets/agai_0308.png)

***图 3-8.** 每生成一个 Token 都需要消耗计算资源，生成的 Token 越多，累计消耗的算力就越大*

背后的核心逻辑在于：生成的 Token 越多，最终的表现往往越好。当然，并不是随便生成一堆随机 Token 就能得到更好的输出；这些生成的 Token 必须言之有物，比如挖掘出原问题中更多的内在关联，或是提出新的思考角度。

换句话说，这相当于给了推理型 LLM 更充裕的“思考”时间（见图 3-9）。

![总体而言，生成答案时投入的计算资源越多，模型表现就越好](../site/assets/agai_0309.png)

***图 3-9.** 总体而言，生成答案时投入的计算资源越多，模型表现就越好*

总而言之，训练时计算侧重于扩展预训练与后训练阶段投入的资源（如数据和算力），而测试时计算则侧重于扩展推理阶段投入的资源（如算力），如图 3-10 所示。

![从训练时计算向测试时计算的转变，意味着重心转向了推理阶段，而不再仅仅聚焦于预训练和微调阶段](../site/assets/agai_0310.png)

***图 3-10.** 从训练时计算向测试时计算的转变，意味着重心转向了推理阶段，而不再仅仅聚焦于预训练和微调阶段*

那么，业界为何会从扩展训练时计算转向扩展测试时计算？答案就藏在 Scaling Laws 之中。

### Scaling Laws

模型规模（如算力、数据集规模和参数量）与模型性能之间的关系可以用 Scaling Laws 来描述。这类规律通常呈幂律（Power Law）形式：增加其中一个变量（如算力），会带动另一个变量（如性能）按比例变化。

在这些幂律关系中，性能提升往往遵循边际收益递减规律：算力每翻一倍，带来的性能增益都会比上一次翻倍时更小。

绘制在常规坐标系中，该曲线会逐渐趋于平缓；若将横纵坐标均换为*双对数坐标*（Log-Log Scale），幂律关系便呈一条直线，便于跨多个数量级直观观测和对比变化趋势（见图 3-11）。

![与右侧的双对数坐标相比，左侧的常规坐标在数值较大时很难清晰呈现算力与性能之间的关系](../site/assets/agai_0311.png)

***图 3-11.** 与右侧的双对数坐标相比，左侧的常规坐标在数值较大时很难清晰呈现算力与性能之间的关系*

在训练时计算领域，最具影响力的是 Kaplan 和 Chinchilla 这两项 Scaling Laws。[^2]<sup>,</sup>[^3]

Jared Kaplan 等人发现，增加算力、数据集规模和参数量时，模型性能会按前文所述的幂律形式可预测地提升，同时伴随边际收益递减。在算力预算固定的前提下，该研究给出的最优策略是优先扩大模型规模，并在不过拟合的范围内尽可能增加训练数据。图 3-12 对 Kaplan 论文原图做了标注以展示这一规律，其中数据、参数量与算力三者需保持合理配比。

继 Kaplan 之后，Chinchilla Scaling Laws 得出了相似结论，进一步印证了上述幂律关系，但同时也指出当时的主流模型普遍欠训练：在固定算力预算下，采用参数量更小的模型并配以规模大得多的训练数据，效果反而更优。

![根据 Kaplan Scaling Laws，在所耗算力、Token 数量与参数量之间取得平衡，往往能带来最佳性能](../site/assets/agai_0312.png)

***图 3-12.** 根据 Kaplan Scaling Laws，在所耗算力、Token 数量与参数量之间取得平衡，往往能带来最佳性能*

这两项定律都表明，要想获得最优性能，算力、数据和模型规模这三个要素应当协同放大。

然而，幂律决定了边际收益终将递减。2024 年以来，LLM 研究界已明显感受到这一瓶颈：尽管算力、数据和模型规模仍在稳步增长，性能收益却难以同步攀升。如图 3-13 所示，单纯堆叠预训练规模很可能已逼近上限。当然，这一判断以模型架构未发生重大变革为前提；在算力、数据和参数规模之外，仍有其他路径可继续提升模型性能。

![常规坐标清晰地表明：要想获得同等幅度的性能提升，需要持续投入越来越庞大的算力](../site/assets/agai_0313.png)

***图 3-13.** 常规坐标清晰地表明：要想获得同等幅度的性能提升，需要持续投入越来越庞大的算力*

为此，研究者不得不另辟蹊径，测试时计算顺理成章地成为继续扩展 LLM 能力的首选方向。尽管测试时计算领域的 Scaling Laws 研究尚处于早期阶段，但已有数项颇具代表性的工作对比了训练时计算与测试时计算的扩展规律。

首先，OpenAI 在一篇[技术博客](https://oreil.ly/NCPeQ)中指出，增加测试时计算对性能的提升效果，有望与增加训练时计算比肩。文中将训练时计算界定为投入更多强化学习（RL）训练，将测试时计算界定为在推理时花更多时间思考。

图 3-14 对 OpenAI 文章中的配图做了标注，展示了两者相似的扩展曲线。值得注意的是，OpenAI 认为测试时计算的扩展潜力甚至可能超越训练时计算。

![左图展示了增加训练时计算的效果，右图展示了增加测试时计算的效果，表明测试时计算有望展现出与训练时计算相似的扩展规律（源自 OpenAI）](../site/assets/agai_0314.png)

***图 3-14.** 左图展示了增加训练时计算的效果，右图展示了增加测试时计算的效果，表明测试时计算有望展现出与训练时计算相似的扩展规律（源自 OpenAI）*

其次，Andy L. Jones 在论文“Scaling Scaling Laws with Board Games”[^4]中，使用不同规模的算力训练 *AlphaZero* 对弈六贯棋（Hex）[^5]。六贯棋是一种双人棋盘游戏，对局双方轮流在六边形网格上落子，率先将棋盘相对两侧连成通路者获胜。AlphaZero 基于深度神经网络构建，在对局中结合树搜索算法推演候选走法。

在 Jones 的研究中，训练时计算对应增加模型的参数量以及延长训练轮数（Epoch）；相比之下，测试时计算则定义为加深树搜索的深度，从而权衡更多候选走法。图 3-15 概括了这两种方式。

![AlphaZero 通过 RL 训练学习下六贯棋，这一框架可以同时扩展训练时计算与测试时计算](../site/assets/agai_0315.png)

***图 3-15.** AlphaZero 通过 RL 训练学习下六贯棋，这一框架可以同时扩展训练时计算与测试时计算*

实验结果表明，这两类算力密切相关。在带标注的图 3-16 中，每条虚线代表达到特定 Elo 等级分所需的最低算力（Elo 是国际象棋等领域常用的等级分体系，根据历史战绩评估棋手实力）。由图可见，针对给定的目标 Elo 分数，训练时计算与测试时计算之间存在互补平衡：若要维持同一水平，削减其中一端算力，就必须相应增加另一端算力；同理，要追求最优表现，两端算力应同步扩展。

关于测试时计算 Scaling Laws 的各项研究一致表明，扩展测试时计算收益显著。受此推动，2024 至 2025 年间业界发生了一次范式转移，重心转向充分利用测试时计算的推理型模型。在此范式下，推理型模型不再一味堆叠训练时计算（预训练与微调），而是强调训练与推理的算力平衡。

![每条对角虚线代表一个固定的性能水平，可通过平衡训练时计算与测试时计算来达成](../site/assets/agai_0316.png)

***图 3-16.** 每条对角虚线代表一个固定的性能水平，可通过平衡训练时计算与测试时计算来达成*

> **[!NOTE] 注**
>
> 测试时计算并不局限于拉长单次思考链条，其本质是在推理阶段投入更多时间与算力。除了让模型“想得更久”，还可以并行生成多个候选答案并投票选出最优解；增加候选采样量同样扩展了推理预算，能够有效提升输出的稳定性与准确性。

## 测试时计算的分类

本章后续内容将聚焦于如何延展并优化 LLM 的思考过程，系统探讨扩展测试时计算的技术路径，涵盖搜索策略、奖励建模与自我改进等多种方法。[^6]

为了便于梳理脉络，可以将这些方法归纳为以下两大类，本章后续内容也将沿用这一分类框架：[^7]

- **基于验证器的搜索（Search against verifiers）**：对多个生成结果进行采样，并从中选出最佳答案
- **修改提议分布（Modifying proposal distribution）**：经过训练习得的“思考”过程

基于验证器的搜索围绕多次采样展开：先生成多份候选答案或推理轨迹（Reasoning Trace），再交由奖励模型（RM，亦称验证器）对候选答案及推理轨迹的质量打分，从中择优选取最终结果。

修改提议分布则通过微调模型或设计 Prompt，引导模型直接输出更高质量的推理步骤。所谓提议分布（Proposal Distribution），通常指预测下一位置候选词的 Token 概率分布；调整这一采样分布，即可让模型直接生成更深入的推理轨迹。与基于验证器的搜索类似，这类方法在训练阶段往往也会借助 RM 为更具潜力的推理轨迹打分。

图 3-17 概括了这两类方法的核心机制。

![基于验证器的搜索（左）会生成多条推理轨迹，并通常借助 RM 从中选出最佳答案；修改提议分布（右）则通常直接对模型进行微调。](../site/assets/agai_0317.png)

***图 3-17.** 基于验证器的搜索（左）会生成多条推理轨迹，并通常借助 RM 从中选出最佳答案；修改提议分布（右）则通常直接对模型进行微调。*

由于侧重于对生成结果进行采样，基于验证器的搜索属于*面向输出*的方法；而修改提议分布着力于模型训练或 Prompt 引导，因此属于*面向输入*的方法。图 3-18 展示了这两类技术之间的对应关系。

![修改提议分布（左）通常通过训练模型来实现，体现为模型习得的内生能力；基于验证器的搜索（右）则通过生成大量候选结果，再交由 RM（验证器）打分并择优输出。](../site/assets/agai_0318.png)

***图 3-18.** 修改提议分布（左）通常通过训练模型来实现，体现为模型习得的内生能力；基于验证器的搜索（右）则通过生成大量候选结果，再交由 RM（验证器）打分并择优输出。*

### 奖励模型

RM 用于为 LLM 生成的推理轨迹与最终答案打分。其具体实现形式多样，常见的是微调后的 LLM 或规则系统：前者适合评判推理轨迹的质量，而单元测试等规则系统则适合校验最终输出。

这两类测试时计算方法主要使用以下两种验证器：

- 结果监督奖励模型（ORM）
- 过程监督奖励模型（PRM）

顾名思义，ORM 只评判 LLM 的最终结果，忽略中间的任何推理步骤。如图 3-19 所示，在评估最终答案的质量时，ORM 既不考虑生成了多少条推理轨迹，也不关心这些轨迹本身的质量。

PRM 则关注通向结果的推导过程，在推理型模型中即导出最终答案的各个推理步骤。图 3-20 展示了如何用一个或多个 PRM 评估各推理步骤的质量。不过，PRM 未必会考量最终答案本身，因此实际工程中往往会将 PRM 与 ORM 结合使用。

![ORM 只评判最终输出，不评判中间推理步骤](../site/assets/agai_0319.png)

***图 3-19.** ORM 只评判最终输出，不评判中间推理步骤*

![PRM 只评判中间推理步骤，不评判最终输出](../site/assets/agai_0320.png)

***图 3-20.** PRM 只评判中间推理步骤，不评判最终输出*

为了更直观地说明推理步骤，不妨沿用本章开头的例子，向推理型 LLM 提问：“我看到 6 只火烈鸟，飞走了 2 只，1 只躲到了树后。现在我能看到几只？”如图 3-21 所示，推理步骤即模型在作答前生成的中间思考环节；由于不同模型的输出详略程度不一，具体推理步数也因模型而异。

图中每个 PRM 会分别针对特定推理步骤打分，随后将各步得分汇总。虽然第一步推导无误，但推理步骤 2 出现偏差，被 PRM 评为低分；紧接着下一步及时纠正了这一错误，因而重新获得高分。

![每个推理步骤均可由 RM 单独评判](../site/assets/agai_0321.png)

***图 3-21.** 每个推理步骤均可由 RM 单独评判*

至于随后如何利用这些分数来评判答案质量或筛选最佳答案，则取决于具体采用哪一类测试时计算方法。

### Prompt 工程

前文部分示例默认非推理型 LLM 也能输出推理轨迹（思考过程）。这一点在“基于验证器的搜索”中尤为突出：模型需要先采样出大量推理轨迹与候选答案，再从中筛出最优解。

那么，非推理型 LLM 究竟是如何输出推理轨迹的？

Prompt 工程在其中扮演了关键角色，核心技术便是思维链（CoT）。[^8] 这是最早在未经专门推理训练的 LLM 上激发出推理能力的技术之一。

CoT Prompt 通过在指令中明确要求模型阐述推导过程来激发推理。LLM 极擅长依循示例作答：只要在 Prompt 中给出期望的推理范式，模型大概率就会依样复现（见图 3-22）。这种在 Prompt 中嵌入示范样本的做法，通常称为单样本 Prompt（One-Shot Prompting）或少样本 Prompt（Few-Shot Prompting）：前者仅提供一个示例来演示目标任务或行为；后者则提供两个及以上示例，便于模型归纳潜在模式，准确率通常也更高。

![单样本学习示例：向 LLM 提供一个示范如何开展推理的例子](../site/assets/agai_0322.png)

***图 3-22.** 单样本学习示例：向 LLM 提供一个示范如何开展推理的例子*

我们可以用第 2 章创建的 `LLM` 类来演示这一行为。首先加载该 LLM：

```python
from illustrated_agents.chapters.ch2 import LLM
 
# Gemma 3 12B（原生不支持思考模式或工具调用）
llm = LLM(model="gemma3:12b", temperature=1)
```

注意，这里我们将 `temperature` 设为 1，以便模型每次生成不同的答案，供后续采样使用。如果将其设为 0，无论运行多少次，输出结果都会完全一致。

加载完成后，先向 LLM 输入一道谜题，并在示例中示范简明扼要的作答风格。如前所述，这属于少样本学习，即通过示例向模型约定预期的回复形式：

```python
# 单样本 Prompt 示例
prompt_example = "I saw 6 flamingos. 2 flew away. 1 hid behind a tree. How many 
can I see? Be concise."
prompt_answer = "3"
         
# 要向模型提问的问题
query = "I saw 9 penguins. 2 slid in the water and disappeared from sight  
while 4 waddled up from the shore. How many can I see?"
     
# 消息列表
messages = [
    {"role": "user", "content": prompt_example},
    {"role": "assistant", "content": prompt_answer},
    {"role": "user", "content": query},
]
         
# 生成回复
response = llm.generate(messages)
print(response)
```

运行结果如下：

```python
Response(
    content='7\n',
    reasoning=None,
    tool_call=None,
    metadata={'model': 'gemma3:12b', 'prompt_tokens': 82, 'completion_tokens': 3}
)
```

结果模型答错了！由于缺少充分的推理过程，LLM 未能仔细推演谜题逻辑便直接给出了答案。

接下来换一种做法：不再使用简短的答案示例，而是改用详尽的解答示例来示范期望的推理过程：

```python
pprompt_example = "I saw 6 flamingos. 2 flew away. 1 hid behind a tree. 
How many can I see?"
prompt_answer = "You saw 6 flamingos 2 flew away. 6 - 2 = 4. 
Then, 1 flamingo hid. You see now 4 - 1 = 3."
 
# 消息列表
messages = [
    {"role": "user", "content": prompt_example},
    {"role": "assistant", "content": prompt_answer},
    {"role": "user", "content": query},
]
 
# 生成回复
response = llm.generate(messages)
print(response)
```

运行结果如下：

```python
Response(
  content="Okay, let's break it down:\n\n
*   You started with 9 penguins.\n
*   2 slid into the water and disappeared: 9 - 2 = 7\n
*   4 waddled up from the shore: 7 + 4 = 11\n\nYou can see **11** penguins!",
  reasoning=None,
  tool_call=None,
  metadata={'model': 'gemma3:12b', 'prompt_tokens': 117, 'completion_tokens': 70}
)
```

这次答对了！仅仅是给模型示范了该如何推理，它就能依样画葫芦，展开清晰的推理过程。

这一过程还可以进一步简化：完全省去推理步骤示例，直接在问题后面加上一句“Let’s think step-by-step.”（让我们一步步思考）。[^9] 这属于零样本 Prompt（Zero-Shot Prompting），无需提供任何示例，在部分模型上同样能够奏效。

> **[!NOTE] 注**
>
> 一般而言，零样本 Prompt 的效果不及单样本 Prompt，单样本 Prompt 又不及少样本 Prompt。提供示例虽能更稳妥地引导模型，但即便不给示例，模型仍有望展现出相似的推理行为。

对非推理型 LLM 而言，Prompt 之所以独具魅力，是因为这类模型的参数深处其实已经潜藏了推理能力，关键就在于如何设计巧妙的 Prompt 把这些能力激发出来。

下面测试一下，仅在 Prompt 末尾加上一句“Let’s think step-by-step”，能否复现刚才的推理效果：

```python
# 采用零样本 CoT Prompt 的消息列表
messages = [{"role": "user", "content": query + " Let's think step by step."}]
 
# 生成回复
response = llm.generate(messages)
print(response)
```

运行结果如下：

```python
Response(
  content="Okay, let's break this down step by step:\n\n
1. **Start:** You initially see 9 penguins.\n\n
2. **Penguins disappear:** 2 penguins slid into the water and 
are no longer visible. So, 9 - 2 = 7 penguins.\n\n
3. **Penguins appear:** 
4 penguins waddled up from the shore, and you can now see them. 
So, 7 + 4 = 11 penguins.\n\n**Answer:** You can now see 11 penguins.\n",
  reasoning=None,
  tool_call=None,
  metadata=
  {
    'model': 'gemma3:12b', 'prompt_tokens': 51, 'completion_tokens': 112
  }
)
```

同样答对了！这样一来，无需费心编写大量示例，只需在 Prompt 末尾追加一句“Let’s think step-by-step”即可。同理，要开启 `TinyAgent` 的推理能力，只需把这句引导思考的 Prompt 加入任务描述：

```python
from illustrated_agents.chapters.ch2 import TinyAgent
 
agent = TinyAgent(llm=llm)
response = agent.run(query + " Let's think step by step.")
```

在第 6 章中，我们会更深入地运用零样本 CoT 的思路：要求模型分别使用独立的 `THOUGHT` 和 `ANSWER` 字段来输出推理过程与最终答案，从而开启结构化推理。

在测试时计算中，高度依赖类 CoT Prompt 技术的一大类别就是“基于验证器的搜索”。借助 CoT 采样多条推理轨迹，可以有效规避单次推理的不稳定性。

## 基于验证器的搜索

基于验证器的搜索涵盖一类采样择优技术：先生成多个候选答案或多条推理轨迹，再逐一评估以筛出最优解。其中的打分组件通常称为*奖励模型*（RM），亦称*验证器*。不过，从接下来的第一个示例可以看到，这类技术并非都必须依赖 RM。

基于验证器的搜索本身未必能赋予模型新的推理能力，其运行机制更接近非人类的程序化搜索：通过程序遍历大量候选答案，并筛选出得分最高的结果。因此，下文介绍的这类技术与多数投票（Majority Voting）、树搜索等传统算法颇有相通之处。

如图 3-23 所示，基于验证器的搜索通常包含以下三个步骤：

1. 采样多个推理过程和/或候选答案。
2. 由奖励模型（验证器）对生成的输出进行打分。
3. 根据得分选出最佳答案。

验证器通常是一个经过微调的 LLM，专门用于评判结果（ORM）或评判过程（PRM）。这里的“微调”既可以通过实际的模型训练来实现，也可以像前面演示的那样，通过设计包含少样本示例的专用 Prompt 来实现。

为了针对同一问题采样出足够多样的思考过程和答案，LLM 可以调整温度（`temperature`）参数。LLM 中的温度参数通过改变下一个 Token 的概率分布来控制输出的随机性。如图 3-24 所示，低温会聚焦于高概率 Token，倾向于生成相似的文本；高温则会释放随机性，生成更具创意、差异更大的文本。

![基于验证器的搜索三步流程](../site/assets/agai_0323.png)

***图 3-23.** 基于验证器的搜索三步流程*

![温度较高时，LLM 更易生成多样化的输出；温度较低时，生成结果往往趋于一致](../site/assets/agai_0324.png)

***图 3-24.** 温度较高时，LLM 更易生成多样化的输出；温度较低时，生成结果往往趋于一致*

引入验证器的一大优势在于，无需重新训练或微调负责作答的基座 LLM。同时，测试时计算的规模也可灵活伸缩：增加采样数量即可放大算力投入，减少采样数量则能控制开销。

### 自洽性

基于验证器的搜索中，最早期的代表方法之一是*自洽性*（Self-Consistency），该方法实际上无需借助 RM 或验证器。[^10] 它按预设数量采样多个候选答案，再通过多数投票选出出现频次最高的答案（见图 3-25）。

![自洽性会采样多条思考过程与答案，并选出出现频次最高的答案](../site/assets/agai_0325.png)

***图 3-25.** 自洽性会采样多条思考过程与答案，并选出出现频次最高的答案*

为了生成多条不同的推理轨迹和答案，通常会把较高的温度参数与类 CoT Prompt 结合使用（也可以动态变换温度值来引入更丰富的随机性）。如此一来，只需生成更多带有推理步骤的候选答案，就能轻松扩展自洽性方法的计算规模。

下面结合代码演示具体实现。这里准备了一道排座逻辑谜题交由模型推理：连续调用模型 10 次，每次均可生成不同的推理轨迹与答案；同时要求模型将最终答案输出在 `Answer:` 之后，以便从推理文本中提取答案并统计各结果出现的频次：

```python
from collections import Counter
 
answers = []
for _ in range(10):
    query = """Six friends (Maarten, Ilse, Sarah, Jor, Irene, and Chris) 
    are sitting in a row.
 
- Sarah is in seat 3.
- Chris is sitting at one of the ends of the row.
- Jor is sitting immediately to the right of Chris.
- Ilse is sitting exactly in the middle of Sarah and Maarten.
- Irene is not sitting next to Sarah.
- Maarten is sitting somewhere to the left of Irene.
 
In which seat is Maarten sitting?
Let's think step by step and give back your answer only after 'Answer:'.
"""
 
    # 生成回复
    messages = [{"role": "user", "content": query},]
    response = llm.generate(messages)
    answer = response.content.split("Answer:")[-1].replace("\n", "").strip()
    answers.append(answer)
 
Counter(answers)
```

运行结果如下：

```python
Counter({'5': 4, '1': 3, '4': 1, '2': 2})
```

出现频次最高的答案是 5（即正确答案）。虽然单次采样中模型偶尔会答错，但多次运行并汇总投票后，最终命中正确答案的概率显著提升。

> **[!NOTE] 注**
>
> 自洽性挑选的只是高频答案而非严格意义上的最优答案，但实际效果却出人意料地稳健。原因在于，对大量候选结果采样能有效滤除低频出现的偶然错误。不过，面对 LLM 本身极少能答对的高难度任务，自洽性也很难改善输出质量。
>
> 上述代码示例恰好印证了这一点：这道谜题正处于该模型的能力边界上。实测表明，模型整体倾向于答出正确结果（5），但偶尔也会出现错误答案占多数的情况。由于温度参数设为 1，每次运行代码得到的分布都会有所差异。

### Best-of-N 采样

使用验证器的一种常见且直观的方法叫做 Best-of-N 采样（从 N 个采样候选中择优）。[^11] 在该方法中，LLM 通常采用较高或动态变化的温度生成 N 个候选答案以保证多样性，随后由验证器对每个答案逐一评估，并选出得分最高的一个。

按所采用的 RM 类型划分，Best-of-N 采样主要分为以下两种形式：

- **结果监督奖励模型（ORM）**：仅使用验证器（如 LLM、单元测试、编译器）对最终答案打分，并选出得分最高的答案。
- **过程监督奖励模型（PRM）**：仅使用验证器对推理过程（思考步骤）打分。当同一个问题包含多条推理轨迹时，会对每条轨迹的步骤打分并取均值，最终选出推理轨迹得分最高的那个答案。

图 3-26 概括了这两种方案。关于 RM 构建与训练的更多细节，可参阅 Cameron R. Wolfe 撰写的[奖励模型专题文章](https://oreil.ly/qtXRw)。

![Best-of-N 采样可单独或组合使用 ORM（左）与 PRM（右）](../site/assets/agai_0326.png)

***图 3-26.** Best-of-N 采样可单独或组合使用 ORM（左）与 PRM（右）*

下面通过具体示例演示如何验证 LLM 输出并采样择优。任务是让模型编写一个将罗马数字（如 `IV`）转换为整数（如 `4`）的函数。校验生成代码的方式有多种，例如调用另一个 LLM、运行单元测试或检查代码能否编译通过，具体取决于手头的可用条件。编译检查虽是很好的第一步，但无法校验业务逻辑是否正确。假设手头已有一组测试用例，便可编写一个简明的验证函数来统计用例通过率：

```python
test_cases = [
    ("III", 3),
    ("IV", 4),
    ("IX", 9),
    ("LVIII", 58),
    ("MCMXCIV", 1994),
    ("MMMCMXCIX", 3999),
    ("", 0),
    ("IIII", 0),       # 无效：连续四个相同字符
    ("VV", 0),         # 无效：V 不能重复
    ("IC", 0),         # 无效：I 只能放在 V 或 X 左侧做减法
    ("ABC", 0),        # 无效：包含非罗马数字字符
    ("MMMM", 0),       # 无效：超出 3999 上限
]
 
 
def verify(answer):
    try:
        # 提取生成的函数
        namespace = {}
        exec(answer, namespace)
        fn = namespace["roman_to_int"]
 
        # 在测试用例上评估该函数
        score = sum(fn(inp) == expected for inp, expected in test_cases) / len
        (test_cases)
        return score
    except Exception:
        # 若代码不是合法的 Python 代码则返回 0
        return 0.0
```

借助这组测试用例，即可运行与前文自洽性示例类似的采样循环：

```python
responses = []
for _ in range(10):
    # 要向模型提问的问题
    query = """Write a Python function `roman_to_int(s)` that converts a Roman 
    numeral 
string to an integer. The function should:
- Handle standard Roman numerals from 1 to 3999.
- Correctly handle subtractive notation (e.g., IV=4, IX=9, XL=40, XC=90, CD=400, 
CM=900).
- Return 0 for invalid inputs (empty string, non-Roman characters, or invalid 
patterns 
  like "IIII" or "VV").
 
Give only the function definition, no explanation or markdown formatting."""
 
    # 生成回复
    response = llm.generate([{"role": "user", "content": query}])
 
    # 验证回复并计算得分
    score = verify(response.content)
 
    # 保存回复及其得分
    responses.append((response.content, score))
 
# 获取最高分及对应的答案
best_answer, best_score = max(responses, key=lambda x: x[1])
 
# 查看所有得分
[response[1] for response in responses]
```

运行上述代码后，模型会生成 10 个候选答案，并逐一交由 `verify` 函数评判。实测各候选答案的得分如下：

```python
[0.6666666666666666,
 0.5833333333333334,
 0.9166666666666666,
 0.9166666666666666,
 0.8333333333333334,
 0.75,
 0.9166666666666666,
 0.9166666666666666,
 1.0,
 0.25]
```

可以看到，我们只找到了一个完全正确的答案。如果没有 `verify` 函数，也不做多次采样，模型大概率无法一次性答对。

Best-of-N 采样的优势在于验证器的编排方式极为灵活。例如，可以引入 PRM 为每个候选答案赋予权重，再对重复出现的相同答案计算加权总分。图 3-27 展示了这种加权 Best-of-N 采样的工作流程。

![加权 Best-of-N 采样引入 PRM 对每次输出的推理过程进行评判](../site/assets/agai_0327.png)

***图 3-27.** 加权 Best-of-N 采样引入 PRM 对每次输出的推理过程进行评判*

## 修改提议分布

扩展测试时计算的第二大类方法是“修改提议分布”，这也是当前构建推理型 LLM 的主流路线。该路线不再依赖验证器在生成结果中搜索正确的推理步骤（*面向输出*），而是直接通过训练让模型内化高阶推理能力（*面向输入*）。回顾前文，无论是 PRM 还是 ORM，本质上都是在评判 LLM 已经生成的输出：前者评估推理轨迹，后者评估最终答案。

“修改提议分布”中的“分布”，即采样 Token 时所依据的概率分布。当向 LLM 输入一个问题时（见图 3-28），模型会预测下一位置候选 Token 的概率分布以供采样，最常见的解码策略是直接选取概率最高的 Token。

![每个 LLM 都会生成 Token 概率分布；仔细审视这些候选 Token，可以将它们归为“直接输出答案”或“开启推理”两类](../site/assets/agai_0328.png)

***图 3-28.** 每个 LLM 都会生成 Token 概率分布；仔细审视这些候选 Token，可以将它们归为“直接输出答案”或“开启推理”两类*

但在这个概率分布中，部分候选 Token 并非直接给出答案，而是开启推理链条的起点。如图 3-29 所示，若采样到直接作答的 Token，模型随后会立即生成停止符（Stop Token）；反之，若采样到开启推理的 Token，模型便会顺势完成后续推演，直至导出最终答案。因此，这两类 Token 可分别视为“答案” Token 与“推理” Token。

![强制 LLM 选择开启句子的 Token 而非直接作答的 Token，往往能激发出初步的推理行为](../site/assets/agai_0329.png)

***图 3-29.** 强制 LLM 选择开启句子的 Token 而非直接作答的 Token，往往能激发出初步的推理行为*

修改提议分布（即 Token 概率分布），本质上是让模型重排候选词的概率顺序，使“推理” Token 以更高概率被采样选中（见图 3-30）。

![修改提议分布本质上是对候选 Token 重新排序，让 LLM 更倾向于选择能够展开一定推理过程的 Token](../site/assets/agai_0330.png)

***图 3-30.** 修改提议分布本质上是对候选 Token 重新排序，让 LLM 更倾向于选择能够展开一定推理过程的 Token*

我们可以通过训练 LLM 来修改或重排这一概率分布。最常用的两种训练方法是：

- **监督微调（SFT）**：通过监督微调让模型模仿推理行为，即要求 LLM 复现预先准备好的推理轨迹。模型通过学习去逼近训练数据中蕴含的推理模式。
- **强化学习（RL）**：让 LLM 借助奖励机制自行探索推理路径。在训练过程中，每当生成高质量的回复就能获得正向奖励，LLM 由此自主摸索出有效的推理策略。

换言之，SFT 类似于记忆与唤醒机制，能够唤醒模型内部习得的推理模式以稳定输出；RL 则赋予模型自主探索与泛化的能力。

### 监督微调

赋予 LLM 推理能力最直接的手段是 SFT。沿用第 2 章介绍的微调范式，训练时会向模型输入包含用户问题、推理轨迹与最终答案的三元组数据。

SFT 原理虽直观，但收集海量高质量推理轨迹的门槛极高：这类数据通常依赖人工编写与标注，样本规模动辄高达数十万条。

#### Flan-PaLM

在类 CoT 数据上应用 SFT 的一个早期代表案例是 Flan-PaLM 论文。[^12] Chung 等人采用的核心微调方法叫做 Flan（即 Fine-tuning language models，微调语言模型；注意不要与早期的 FLAN 模型混淆），[^13] 该方法使用丰富的指令模板在超过 1,800 项任务上对 LLM 进行了微调。

在其中的若干项任务里，研究者加入了带有 CoT 轨迹标注的样本供模型训练，涵盖算术推理、多跳推理（Multi-Hop Reasoning）以及自然语言推断（判断给定陈述的真假）等任务。

如图 3-31 所示，训练数据同时包含推理类样本和非推理类样本，且每类都兼顾了不带示例（零样本）和带有示例（少样本）的形式。Chung 等人对包括 5,400 亿参数的 PaLM 在内的多款 LLM 进行了微调，并统一为微调后的模型加上了“Flan”前缀。

![Flan-PaLM 通过在多样化数据集上进行 SFT 构建而成](../site/assets/agai_0331.png)

***图 3-31.** Flan-PaLM 通过在多样化数据集上进行 SFT 构建而成*

由于在训练数据池中混入了 CoT 数据，训练出的模型更容易在 Prompt（例如“let’s think step-by-step”）的引导下展现出推理能力。

这是通过 SFT 强化 LLM 推理能力的早期探索。不过，研究者使用的数据集仍以非推理样本为主，只是混入了部分推理轨迹来提升综合表现（例如将直白的一问一答样本与包含思考示例的复杂问答样本结合起来）。尽管该模型能在恰当的 Prompt 引导下展现出 CoT 能力，但就当时的形态而言，将其称为真正的“推理型模型”还为时尚早。

下面进一步探讨专注于为模型注入原生推理能力的 SFT 变体方案。

#### s1：极简测试时扩展

自 Flan-PaLM 之后，LLM 推理技术受到了越来越广泛的关注。然而，构建高质量推理数据集依然棘手，因为通常需要人工标注员为海量问答对逐一撰写思考过程。训练数据动辄数十万条，为每条样本补充推理轨迹的成本十分高昂。

论文“s1: Simple test-time scaling”证明，仅凭小规模数据集即可训练出推理型 LLM。[^14] 该研究仅用 1,000 条配对推理轨迹的问题微调 Qwen2.5 32B-Instruct，便使模型展现出稳定的推理能力。

与 Flan-PaLM 不同，他们引入了特殊 Token 来显式分隔思考阶段与作答阶段：思考阶段以 `<|im_start|>think` 开启，随后的最终答案则以 `<|im_start|>answer` 开启（见图 3-32）。

![仅使用小至 1,000 条样本的数据集，也能训练出推理型模型](../site/assets/agai_0332.png)

***图 3-32.** 仅使用小至 1,000 条样本的数据集，也能训练出推理型模型*

利用特殊 Token 将思考过程与最终答案分隔开来，已经成为近期各大主流 LLM（如 Qwen3 和 [GPT-OSS](https://oreil.ly/7jGhk)）普遍采用的标准做法。[^15]

在此基础上，作者还进一步探索了测试时扩展机制，通过以下两种方式主动控制测试时计算的规模：

- 强行终止模型的思考过程
- 当模型试图结束思考时，多次追加“Wait”（等等）来拉长思考过程

借助这两种手段，研究者得以系统探索测试时扩展规律及其在不同任务上的性能影响。图 3-33 对该论文中的原图做了标注，直观展示了如何通过截断与延长思考过程来研究测试时扩展。

![引导模型继续生成可延展推理深度，进而提升模型性能](../site/assets/agai_0333.png)

***图 3-33.** 引导模型继续生成可延展推理深度，进而提升模型性能*

呼应前文提到的 OpenAI 实验，s1 论文在扩展测试时计算上得出了相似的结论：投入的测试时计算越多，模型表现就越好。

### 强化学习

第 2 章曾介绍过基于可验证奖励的强化学习（RLVR）如何利用可验证奖励更新模型权重，以及 DeepSeek 所采用的群组相对策略优化（GRPO）算法。本节将剖析这套机制在实际训练中的运作方式，看它如何促成推理能力作为涌现特性自发产生。

#### 基于 DeepSeek-R1-Zero 的推理

*DeepSeek-R1-Zero* 是迈向 DeepSeek-R1 的重要实验性前身。该模型以 *DeepSeek-V3-Base* 为起点，未在大规模推理数据集上做任何 SFT，完全依靠 RL 激发出推理能力。

训练时采用了一段自定义 System Prompt 来约定回复格式：思考过程包裹在 `<think>` 与 `</think>` 之间，最终答案包裹在 `<answer>` 与 `</answer>` 之间（见图 3-34）。值得注意的是，该 System Prompt 仅约定了标签格式，并未限定具体的推理形式，推理过程完全留给 LLM 在训练中自行探索。

![训练期间用于引导 DeepSeek-V3-Base 的 System Prompt](../site/assets/agai_0334.png)

***图 3-34.** 训练期间用于引导 DeepSeek-V3-Base 的 System Prompt*

DeepSeek 沿用了第 2 章介绍的两项规则奖励：一是准确性奖励（Accuracy Reward），要求得出正确答案；二是格式奖励（Format Reward），要求规范使用 `<think>` 和 `<answer>` 标签。

图 3-35 展示了这两项奖励及整体训练流程，所用的训练算法正是第 2 章介绍过的 GRPO。

![DeepSeek-R1-Zero 的训练流程](../site/assets/agai_0335.png)

***图 3-35.** DeepSeek-R1-Zero 的训练流程*

需要再次强调的是，奖励信号只判断格式是否合规以及最终输出是否正确；至于中间如何通过推理一步步得出答案，全靠模型自己去领悟。

在围绕类 CoT 行为给出这些间接奖励后，模型自行发现：更长、更深入的推理过程往往能推导出更准确的答案。图 3-36 对原论文配图做了标注，清晰地呈现出模型在训练过程中如何自发生成越来越长的推理轨迹。

![[DeepSeek-R1 论文](https://arxiv.org/pdf/2501.12948)中的带标注配图，表明模型自主领悟到了“更长的回复往往更准确”](../site/assets/agai_0336.png)

***图 3-36.** [DeepSeek-R1 论文](https://arxiv.org/pdf/2501.12948)中的带标注配图，表明模型自主领悟到了“更长的回复往往更准确”*

这张图同样印证了测试时扩展的有效性：模型在训练中学会了通过拉长回复长度来主动扩展测试时计算。

不过，该模型依然存在一个明显的短板：由于跳过了 SFT 直接进入 RL，模型遭遇了“冷启动”（Cold Start）问题。在缺乏初始示范引导的情况下，模型开始在推理轨迹中混杂多种语言（例如把英语和法语掺在一起），而且由于缺少突显答案的 Markdown 排版，输出的可读性很差。

这一考量颇具启发性：研究团队默认推理轨迹不仅要能帮模型改善输出，还应当便于人类用户阅读。当然，人类无法直接读懂的推理形式（比如潜空间推理）也大有探讨价值，本章稍后就会展开介绍。

#### DeepSeek-R1

汲取了 DeepSeek-R1-Zero 的经验教训后，作者设计了以下五个训练步骤来打造 DeepSeek-R1：[^16]

1. 防止冷启动
2. 面向推理的 RL
3. 拒绝采样（Rejection Sampling）
4. SFT
5. 面向全场景的 RL

第 1 步，为克服冷启动问题，先用约 5,000 条包含长 CoT 轨迹的高质量样本对 DeepSeek-V3-Base 做微调（见图 3-37）。这一 SFT 冷启动阶段为后续 RL 训练奠定了可靠起点，有效改善了输出可读性与单语种一致性。不妨将这一步产出的中间模型记为 DeepSeek-V3-1。

![先执行小规模 SFT 以避免冷启动问题](../site/assets/agai_0337.png)

***图 3-37.** 先执行小规模 SFT 以避免冷启动问题*

第 2 步，沿用 DeepSeek-R1-Zero 的思路，通过 GRPO 对 DeepSeek-V3-1 做强化训练；同时新增一项语言一致性奖励，进一步抑制推理轨迹中的语种混杂现象，确保模型始终使用目标语种思考（见图 3-38）。产出的 DeepSeek-V3-2 与 DeepSeek-R1-Zero 一样属于纯推理导向模型，优缺点同样鲜明：擅长攻克复杂推理任务，但在翻译、写作等无需深度推理的通用任务上表现欠佳。不过，在绝大多数深度推理场景下，其性能均优于 DeepSeek-R1-Zero，其余任务也与之持平。

![训练第一版推理型模型的流程](../site/assets/agai_0338.png)

***图 3-38.** 训练第一版推理型模型的流程*

第 3 步，发挥 DeepSeek-V3-2 在推理任务上的优势，用其生成合成推理数据，再借助 RM（基于 DeepSeek-V3-Base）筛选出高质量推理轨迹。

同时，为了让模型兼顾写作、翻译等非推理任务，团队又利用 DeepSeek-V3-Base 采样了一批以非推理场景为主的训练数据。

两部分数据汇总后，共构建出 80 万条兼具推理与非推理场景的高质量样本（见图 3-39）。

![通过采样推理轨迹与非推理数据，构建出 80 万条高质量样本](../site/assets/agai_0339.png)

***图 3-39.** 通过采样推理轨迹与非推理数据，构建出 80 万条高质量样本*

第 4 步，使用这 80 万条样本对基座模型 DeepSeek-V3-Base 重新执行 SFT，既规避了冷启动问题，又让模型充分习得高质量推理轨迹（见图 3-40）。这一步产出的便是第一版 DeepSeek-R1。

![通过 SFT 步骤构建出第一版 DeepSeek-R1](../site/assets/agai_0340.png)

***图 3-40.** 通过 SFT 步骤构建出第一版 DeepSeek-R1*

最后是第 5 步，对第一版 DeepSeek-R1 执行全场景 RL 训练，使其能够自主演化推理轨迹，而非单纯模仿微调数据。同时，为对齐人类偏好，训练中额外引入了面向有用性（Helpfulness）与无害性（Harmlessness）的奖励信号（见图 3-41），并要求模型对推理过程加以概括，以保障输出的可读性。

![结合 RL 与多项奖励信号训练出最终版 DeepSeek-R1](../site/assets/agai_0341.png)

***图 3-41.** 结合 RL 与多项奖励信号训练出最终版 DeepSeek-R1*

至此便得到了最终版 DeepSeek-R1。值得注意的是，整条训练流水线的前三个步骤，完全是在为后续微调 DeepSeek-V3 构造高质量合成数据。

总而言之，DeepSeek-R1 的核心诞生路径是：先在 DeepSeek-V3-Base 上进行 SFT，随后结合格式奖励、准确性奖励与人类偏好奖励执行 GRPO 训练。

### 原生推理

前文介绍了 SFT 与 RL 的多种训练方案。那么模型习得推理能力后，在实际推理时该如何调用？这就要用到前文微调示例与第 2 章均提及的关键机制：聊天模板（Chat Template）。

下面以 Gemma 4 E4B 模型为例来说明。在不考虑工具调用的情况下，它的聊天模板会用到以下几个核心特殊 Token：

- **`<bos>`**：标识序列的起始位置。
- **`<|turn>system`**：标识 System Prompt 的开始。
- **`<|turn>user`**：标识用户轮次的开始。
- **`<|turn>model`**：标识模型轮次的开始。
- **`<turn|>`**：标识当前轮次的结束。
- **`<|think|>`**：在系统轮次中加入该 Token 即可开启推理；移除该 Token 则关闭推理。

与 DeepSeek-R1 类似，Gemma 4 在训练阶段同样引入了这些特殊 Token，用以区分用户输入轮次与模型作答轮次。前文调用 Ollama 时，框架已按聊天模板自动封装了请求；若跳过自动解析，不妨直接查看底层拼接出的原始输入结构。

Gemma 4 E4B 模型期望接收如下格式的聊天模板，以此区分不同角色并开启思考模式：

```python
<bos><|turn>system
<|think|>
SYSTEM PROMPT<turn|>
<|turn>user
USER PROMPT<turn|>
<|turn>model
```

可以看到，系统、用户和模型各自拥有独立的对话轮次。在系统轮次中加入 `<|think|>` Token 即可开启思考模式；如果想关闭思考模式，只需去掉该 Token 即可。

向模型发起提问时，实际发送的原始 Prompt 格式如下：

```python
<bos><|turn>system
<|think|>
You are a helpful assistant<turn|>
<|turn>user
I saw 6 flamingos. 2 flew away. 1 hid behind a tree. How many can I see?
<turn|>
<|turn>model
```

随后，模型会按如下结构返回回复：

```python
<|channel>thought
You started with 6, but 2 flew away, leaving 4 behind. Out of those 4, 
1 is hiding behind a tree, so you can only actually see 3.
<channel|>
You can see **3** flamingos
```

由此可见，前文训练与微调阶段注入的推理能力，在部署调用时均通过模型专属的 Prompt 模板激活。由于模型已在训练期内化了大量 CoT 样本，推理时无需再靠手写 CoT 等 Prompt “技巧”去额外诱导。

## 推理研究的前沿方向

LLM 的推理能力已开始突破纯文本的局限，逐步融合更多模态、更先进的模型架构，以及更抽象的信息表征形式。

本节重点探讨推动 LLM 推理持续演进的三个前沿方向：

- **多模态 LLM 推理（Reasoning in multi-modal LLMs）**：推理型 LLM 学会结合文本以外的其他模态（如图像、音频和视频）开展推理
- **高效推理（Efficient reasoning）**：致力于在降低计算开销的同时提升或保持推理质量
- **潜空间推理（Reasoning in latent space）**：模型以高度压缩、抽象且往往是非文本的形式开展思考，从而提炼出更深层的洞见

### 多模态 LLM 推理

充当 Agentic 系统核心大脑的 LLM，其推理对象远不止纯文本，往往还需要构思网页设计方案或解读图像内容。跨模态信息处理要求模型具备不同于纯文本场景的推理机制。第 9 章将详细介绍赋予 LLM 多模态能力的各类方法；尽管多模态扩展往往能自然延伸出一定的推理表现，但若缺乏专门的多模态推理落地训练，模型在复杂多模态推理任务上的性能通常会大打折扣。

与单模态 LLM 一致，强化多模态推理同样沿用前文介绍的技术路线，包括设计 Prompt、基于验证器的搜索，以及结合 SFT 或 RL 修改提议分布。

多模态场景下常用的思维链方案是多模态思维链（MCoT）。与传统 CoT 不同，MCoT 采用两阶段框架融合文本与视觉信息（见图 3-42）：第一阶段结合原始文本与视觉输入，生成显式的推理依据（Rationale）；第二阶段将该推理依据拼接到原始文本之后，连同同一份视觉输入再次送入模型，推导出最终答案。两个阶段采用相同的模型架构，分别利用标注好的推理依据数据与答案数据通过 SFT 独立训练。

![利用 SFT 分两步采样与推导多模态推理结果的流程](../site/assets/agai_0342.png)

***图 3-42.** 利用 SFT 分两步采样与推导多模态推理结果的流程*

Llava-Chain-of-Thought 进一步探索了如何通过 SFT 引导视觉语言模型开展逐步推理。该工作调用 GPT-4o 基于输入图像构造合成数据，将推理过程拆解为四个结构化阶段：问题概述（Summary）、图像描述（Caption）、逻辑推理（Reasoning）与最终作答（Answer）。将不同层次的思考环节显式解耦，有助于减少模型在推导中的差错。如图 3-43 所示，团队利用由此构建的 10 万条标注数据对视觉 LLM Llama 3.2v 进行了微调。

![Llava-Chain-of-Thought 基于合成数据集训练而成](../site/assets/agai_0343.png)

***图 3-43.** Llava-Chain-of-Thought 基于合成数据集训练而成*

延续多阶段训练思路的还有 Reason-RFT。这是一种面向视觉推理的强化微调（Reinforcement Fine-Tuning）方案，整体路线与 DeepSeek-R1 的两阶段范式高度契合，旨在将基座视觉 LLM 升级为推理型视觉 LLM：第一步用 CoT 数据执行 SFT，激活模型的基础视觉推理能力；第二步引入 RL 强化推理能力的泛化性。与包含代码准确性奖励的 DeepSeek-R1 不同，Reason-RFT 重点针对视觉任务设计了以下三类奖励（见图 3-44）：

- **数学类奖励（Mathematical）**：为数值型答案打分：完全匹配给予高分，存在微小误差则给予较低分数
- **函数类奖励（Function-based）**：对比预测的变换步骤与目标变换步骤，按完全匹配、部分匹配和仅函数名匹配赋予不同权重的奖励，例如对比 *rotate(cube, 90°)* 与 *rotate(cube, 45°)*
- **离散值奖励（Discrete-valued）**：针对类别型或整数型答案采用二值打分，仅在完全匹配时给予奖励

![两阶段训练方案：先利用推理轨迹进行 SFT（左），再结合格式与准确性奖励进行 RL（右）](../site/assets/agai_0344.png)

***图 3-44.** 两阶段训练方案：先利用推理轨迹进行 SFT（左），再结合格式与准确性奖励进行 RL（右）*

由此可见，多模态 LLM 激发推理能力的底层方法与纯文本 LLM 一脉相承，关键在于针对多模态场景重新构造 CoT 训练数据；毕竟现有 CoT 数据集大多仅包含纯文本输入，缺乏跨模态样本。

### 高效推理

扩展测试时计算能显著提升模型性能，已成为当前扩展 LLM 能力的主攻方向；但动辄多生成数千个 Token 或并行搜索多条推理路径，算力开销往往十分高昂。因此，业界愈发关注如何借助精炼推理与自适应计算，以更低开销换取同等水平的性能增益，其核心落点通常是压缩推理轨迹长度。前文介绍 DeepSeek-R1 时提到的推理轨迹持续拉长现象便是典型例证：若缺乏额外约束，推理型 LLM 在 RL 训练中很容易倾向于生成过度冗长的推理轨迹。

缩短推理长度最直接的手段就是改进 Prompt。传统的类 CoT Prompt 技术强调详尽的逐步推演，很容易产生冗长、昂贵且夹杂大量冗余信息的推理轨迹。受人类打草稿认知过程的启发，草稿链（CoD）另辟蹊径，采用了一种更高效的策略：只记录简明扼要的中间思考草稿。[^17]

图 3-45 对比了常规 Prompt、CoT 与 CoD 所采用的 System Prompt。可以看到，CoD 的指令设计与 CoT 十分相似，只是额外要求将每一步推理浓缩为不超过 5 个词的草稿。这一词数上限也可按需调整，CoD 作者将“5 个词”作为引导模型精简推理的经验准则，而非严格执行的硬性约束。

![标准 Prompt、CoT 与 CoD 的对比](../site/assets/agai_0345.png)

***图 3-45.** 标准 Prompt、CoT 与 CoD 的对比*

与 CoT 相比，CoD 生成的推理轨迹更简短精炼，同时保持了相当的性能水平（见图 3-46）。

不过，在 CoD 中很难精准拿捏“压缩冗余表述”与“保持推理准确率”之间的平衡；而且与传统 CoT 详尽直白的推理轨迹相比，这种高度浓缩的草稿对人类用户来说也更难读懂。

推理轨迹的长度也可在训练阶段直接调控。这类模型常称为 Token 预算感知型（Token-Budget-Aware）LLM，经训练后能根据输入问题的复杂程度自适应调节推理轨迹长度；此外，也可通过引入专门的长度奖励，引导模型倾向于生成更简短的推理轨迹。

![CoT 与 CoD 推理过程的对比](../site/assets/agai_0346.png)

***图 3-46.** CoT 与 CoD 推理过程的对比*

如图 3-47 所示，在 RL 中引入长度奖励的核心思路通常是：奖励简短且正确的回答，惩罚冗长或错误的回答，以此实现高效推理。通常情况下，简短且正确的回答所获得的奖励会高于冗长但正确的回答。

![长度奖励设计示例：惩罚过长的推理轨迹，奖励简短精炼的推理轨迹](../site/assets/agai_0347.png)

***图 3-47.** 长度奖励设计示例：惩罚过长的推理轨迹，奖励简短精炼的推理轨迹*

目前已有不少方案引入了长度奖励。例如，闭源多模态模型 Kimi k1.5 在 RL 训练中对简短且正确的回答给予额外奖励，而对冗长且错误的回答施以最重惩罚。[^18] 不过，训练初期直接施加长度约束会拖慢收敛速度，团队因此采用逐步预热（Warm Up）长度惩罚的策略加以缓解。又如 O1-Pruner 将模型输出长度与参考模型的常规长度对比，按两者差值计算奖励：[^19] 偏长则惩罚，持平则不变，偏短则给予高额奖励；同时结合动态准确性奖励加以平衡，使简短且正确的回答能拿高分，而面对确需深度推演的难题时，较长但正确的回答同样能获得高额奖励。此外，推理型模型 L1 则在训练时预先指定思考的 Token 预算（如“思考 30 个 Token”），[^20] 模型需同时保证答案正确且贴合目标长度才能获得奖励。

另一些模型则从不同角度控制推理开销：直接为推理能力设置*开关*，支持按需开启或彻底关闭推理。典型代表是 [2025 年 4 月](https://oreil.ly/7csxg)发布的 Qwen3 系列模型，发布时在同参数规模下达到了业界领先（SOTA）水平。[^21] Qwen3 引入了思考模式（`/think`）与非思考模式（`/no_think`）两类特殊 Token，分别基于带 CoT 与不带 CoT 的数据训练而成。这种机制亦称*混合推理*（Hybrid Reasoning）：思考模式会展开额外的推理步骤，非思考模式则跳过推理，如传统 LLM 一般直接输出最终答案，相当于可随时按需启停思考过程。

### 潜空间推理

前文探讨的 CoT 均为显式推理：如同一边解题一边出声推演，推理型 LLM 通过可见的 Token“自言自语”，便于外界追踪其逻辑脉络。但人类思考时并不会将所有念头都诉诸语言，大量推演往往在脑海中默想完成。受此启发，一项颇具前景的前沿方向应运而生：借助潜空间推理将 LLM 的显式 CoT 内化。在该范式下，隐藏表征（Hidden Representation）取代了显式的 CoT 步骤；模型不再生成可见的推理文本，而是完全在自身的潜空间（犹如意念层面）中完成推演，省去冗长的推理轨迹，从输入问题直接跃迁至最终答案，将全部推理过程隐于幕后。

剖析潜空间推理之前，不妨先回顾常规的 CoT 推理流程。如图 3-48 所示，CoT 推理从输入问题出发，以自回归方式逐个生成 Token，并持续将新生成的 Token 追加至输入序列末尾：每轮前向计算后，模型基于最后一层隐藏状态（Last Hidden State）采样出下一个输出 Token，再将该 Token 与既有输入一并重新映射为词嵌入（Embedding）。换言之，最后一层隐藏状态仅用于解码出下一个离散 Token。

![CoT 推理流程及数据在模型内部的流转回顾](../site/assets/agai_0348.png)

***图 3-48.** CoT 推理流程及数据在模型内部的流转回顾*

潜空间推理的早期代表方案之一是连续思维链（Chain-of-Continuous-Thought），该方法省去了“解码为离散 Token 再重新嵌入”的环节，直接在最后一层隐藏状态上执行连续运算。[^22] 如图 3-49 所示，模型不再将新输出 Token 转为词嵌入后拼接到输入末尾，而是直接把计算出的最后一层隐藏状态作为下一步的输入。为区分思考阶段与作答阶段，该方法引入了 `<bot>`（思考开始，Beginning of Thought）和 `<eot>`（思考结束，End of Thought）两个特殊 Token。在循环复用最后一层隐藏状态期间，模型在触达 `<eot>` 前不会输出任何文本 Token；触达 `<eot>` 后，既可按需继续生成可见的中间推理步骤，也可直接输出最终答案。

![Chain-of-Continuous-Thought 不生成可见的推理 Token，而是直接复用最后一层隐藏状态在潜空间中完成推理](../site/assets/agai_0349.png)

***图 3-49.** Chain-of-Continuous-Thought 不生成可见的推理 Token，而是直接复用最后一层隐藏状态在潜空间中完成推理*

基于自蒸馏的连续思维链（CODI）进一步拓展了这一思路，通过同步训练教师 LLM 与学生 LLM 来实现知识迁移。[^23] 其中，教师 LLM 在带标注的显式 CoT 数据集上训练，以交叉熵损失（Cross-Entropy Loss）学习完整的推理文本，输出推理轨迹与正确答案；学生 LLM 则遵循类似 Chain-of-Continuous-Thought 的机制，不生成任何显式 CoT 文本，直接在最后一层隐藏状态上推进推演。随后，训练框架比对教师与学生模型的输出结果并引入蒸馏损失项，从而将教师模型习得的显式 CoT 能力以隐式形态迁移给学生 LLM（见图 3-50）。

![CODI 同步训练教师 LLM 与学生 LLM 以融合显式与隐式 CoT 的流程](../site/assets/agai_0350.png)

***图 3-50.** CODI 同步训练教师 LLM 与学生 LLM 以融合显式与隐式 CoT 的流程*

潜空间推理是一个相当年轻的领域，几乎每天都有新技术涌现。其中一个很有意思的议题是：结合用户的实际查看需求，该如何在 LLM 的隐式思考与显式类 CoT 行为之间取得平衡？能够亲眼看到模型的推理过程无疑是一大优势，能让调试排错轻松许多；但潜空间推理往往效率更高，而且不会把 LLM 的思维束缚在自然语言文本的框架内。试想一下，如果 LLM 不再用自然语言文字思考，而是直接用符号语言、甚至纯粹在潜空间中通过数学方程来推演，将会带来怎样的可能。

## 本章小结

本章系统探讨了 LLM 如何构建高阶推理能力。首先梳理了算力重心从训练时计算转向测试时计算的范式转移，其中扩展推理能力是核心支柱，在形式上常表现为或短或长的 CoT 轨迹。围绕扩展测试时计算，本章剖析了两大技术路径：一是“基于验证器的搜索”，借助[自洽性](https://oreil.ly/BJB2Z)与 [Best-of-N 采样](https://oreil.ly/V0qiw)等策略动态扩充候选输出并择优筛选；二是“修改提议分布”，通过训练或微调让模型直接生成高阶推理轨迹，具体涵盖 SFT（如 Flan-PaLM、s1）与 RL（如 DeepSeek-R1-Zero、DeepSeek-R1）两类方案。

在本章末尾，我们还展望了推理型 LLM 的几个前沿研究方向，包括潜空间推理、高效推理以及多模态推理方法。

接下来的三章将以推理型 LLM 为底座，逐步叠加各项核心能力，直至构建出完整的 Agent。第 4 章探讨如何为模型引入记忆机制以追踪历史动作；第 5 章演示如何接入外部工具并梳理工具调用的最佳实践；第 6 章则将各模块融会贯通，依托高阶推理能力实现 Agent 的任务规划与反思，推理型 LLM 的核心作用也将在这一环节充分彰显。

[^1]: Kahneman, Daniel. *Thinking, Fast and Slow*. (Macmillan, 2011)（中译本：《思考，快与慢》）。
[^2]: Kaplan, Jared et al. 2020. “Scaling Laws for Neural Language Models,” *arXiv*, 2001.08361.
[^3]: Hoffmann, Jordan et al. 2022. “Training Compute-Optimal Large Language Models.” *arXiv*, 2203.15556.
[^4]: Jones, Andy L. 2021. “Scaling Scaling Laws with Board Games,” *arXiv*, 2104.03113.
[^5]: Silver, David et al. 2018. “A General Reinforcement Learning Algorithm That Masters Chess, Shogi, and Go Through Self-play,” *Science*, 362.6419:1140-1144.
[^6]: Qu, Xiaoye et al. 2025. “A Survey of Efficient Reasoning for Large Reasoning Models: Language, Multimodality, and Beyond,” *arXiv*, 2503.21614.
[^7]: Snell, Charlie et al. 2024. “Scaling LLM Test-Time Compute Optimally Can Be More Effective Than Scaling Model Parameters,” *arXiv*, 2408.03314.
[^8]: Wei, Jason et al. 2022. “Chain-of-Thought Prompting Elicits Reasoning in Large Language Models,” *NIPS ’22: Proceedings of the 36th International Conference on Neural Information Processing Systems*, 24824-24837.
[^9]: Kojima, Takeshi et al. 2022. “Large Language Models Are Zero-Shot Reasoners,” *NIPS ’22: Proceedings of the 36th International Conference on Neural Information Processing Systems*: 22199-22213.
[^10]: Wang, Xuezhi et al. 2022. “Self-Consistency Improves Chain of Thought Reasoning in Language Models,” *arXiv*, 2203.11171.
[^11]: Lightman, Hunter et al. 2023. “Let’s Verify Step by Step,” *The Twelfth International Conference on Learning Representations*.
[^12]: Chung, Hyung Won et al. 2024. “Scaling Instruction-Finetuned Language Models,” *Journal of Machine Learning Research*, 25(70): 1-53.
[^13]: Wei, Jason et al. 2021. “Finetuned Language Models Are Zero-Shot Learners,” *arXiv*, 2109.01652.
[^14]: Muennighoff, Niklas et al. 2025. “s1: Simple Test-Time Scaling,” *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing*.
[^15]: Yang, An et al. 2025. “Qwen3 Technical Report,” *arXiv*, 2505.09388.
[^16]: Guo, Daya et al. 2025. “DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning,” *arXiv*, 2501.12948.
[^17]: Xu, Silei et al. 2025. “Chain of Draft: Thinking Faster by Writing Less,” *arXiv*, 2502.18600.
[^18]: Kimi Team et al. 2025. “Kimi k1.5: Scaling Reinforcement Learning with LLMs,” *arXiv*, 2501.12599.
[^19]: Luo, Haotian et al. 2025. “O1-Pruner: Length-Harmonizing Fine-Tuning for O1-Like Reasoning Pruning,” *arXiv*, 2501.12570.
[^20]: Aggarwal, Pranjal, and Sean Welleck. 2025. “L1: Controlling How Long a Reasoning Model Thinks With Reinforcement Learning,” *arXiv*, 2503.04697.
[^21]: Yang, An et al. 2025. “Qwen3 Technical Report,” *arXiv*, 2505.09388.
[^22]: Hao, Shibo et al. 2024. “Training Large Language Models to Reason in a Continuous Latent Space,” *arXiv*, 2412.06769.
[^23]: Shen, Zhenyi 2025. “CODI: Compressing Chain-of-Thought into Continuous Space via Self-Distillation,” *arXiv*, 2502.21074.

---

## 配套代码与实战 Notebook

### 配套 Jupyter Notebooks

#### `chapter03.ipynb`（[查看 Notebook 原文件](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents/blob/main/chapter03/chapter03.ipynb) | [在 Colab 中运行](https://colab.research.google.com/github/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents/blob/main/chapter03/chapter03.ipynb)）

#### 第 3 章 · 推理型 LLM

> 探索推理机制

###### **[可选]** - 在 Google Colab 上安装依赖包 <img src="https://upload.wikimedia.org/wikipedia/commons/d/d0/Google_Colaboratory_SVG_Logo.svg" width=100>

若在 Google Colab（或其他云端平台）中运行本 Notebook，请**取消注释并运行**下方任一代码块以安装本章依赖。若打算调用云端模型 API，只需运行紧接着的这个代码块：

```python
# %%capture
# !pip install illustrated-agents
```

---

💡 **注**：如果你想配合 `ollama` 使用 GPU，需要先选择 GPU 运行时。在 Google Colab 中，依次点击 **Runtime > Change runtime type > Hardware accelerator > GPU > GPU type > T4**（代码执行程序 > 更改运行时类型 > 硬件加速器 > GPU > T4）。

随后，**取消注释**并运行以下代码块：

---

```python
# !apt-get install -y zstd > /dev/null 2>&1 && curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > /dev/null 2>&1 & sleep 3 && ollama pull gemma4:e4b && ollama pull gemma3:12b &
```

##### 选择 LLM

每章开头，先选定本章要使用的 LLM：

```python
from illustrated_agents.chapters.ch2 import LLM

# Gemma 3 12B（原生不支持思考模式或工具调用）
llm = LLM(model="gemma3:12b", temperature=1)
```

如果你想换用其他 LLM，下面提供了几种本地和云端的配置方案供参考：

```python
# # llama.cpp
# llm = LLM(model="gemma-3-12B-it-Q4_K_M", base_url="http://127.0.0.1:8080", temperature=1)

# # LM Studio
# llm = LLM(model="gemma-3-12b-it", base_url="http://127.0.0.1:1234/v1", temperature=1)

# # OpenRouter
# import os
# llm = LLM(model="google/gemma-3-12b-it", base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"], temperature=1)
```

注意，这里将 `temperature` 设为 1，以便模型每次生成不同的答案供后续采样使用；若设为 0，无论重复运行多少次，输出都会完全一致。
配置完成后，先向 LLM 输入一道谜题，并在示例中示范简明扼要的作答风格。如正文所述，这属于少样本学习，即通过示例向模型约定预期的回复形式。

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

##### 1 - 思维链（CoT）

本章正文介绍了赋予 LLM 推理能力的多种途径。正文以模型训练方案为主，而本 Notebook 将重点演示如何通过 Prompt 激发推理：模型训练耗时长且算力开销高昂（往往需要多张 GPU），借助 Prompt 演示核心机制能够更直观、轻量地呈现其运作原理。

下面将演示为非推理型模型引入*推理*能力的多种方法。这里暂不将这些机制直接集成到 `TinyAgent` 中（第 6 章会专门探讨如何为 Agent 接入完整推理流程），本章主要聚焦于如何通过 Prompt 与微调激发模型自身的推理行为。


![../images/ch3.png](../site/assets/companion/ch3.png)

在深入探索 CoT 之前，我们先从一个基础的单样本/少样本学习示例入手：向 LLM 提供一组或多组 `user`/`assistant` 角色的对话示例，示范你期望看到的行为。

首先设想一下，如果给 LLM 看的示例都是直接给出简短答案，看到这种模式后，LLM 通常也会依样画葫芦：

```python
from rich import print

# 少样本 Prompt 示例
prompt_example = "I saw 6 flamingos. 2 flew away. 1 hid behind a tree. How many can I see? Be concise."
prompt_answer = "3"

# 要向模型提问的问题
query = "I saw 9 penquins. 2 slid in the water and disappeared from sight whilst 4 waddled up from the shore. How many can I see?"

# 消息列表
messages = [
    {"role": "user", "content": prompt_example},
    {"role": "assistant", "content": prompt_answer},
    {"role": "user", "content": query},
]

# 生成回复
response = llm.generate(messages)
print(response)
```

然而模型答错了：它未做任何推演便直接给出了答案。借助 CoT，只需在示例中展示期望的推导方式即可激发推理行为。下方的 `prompt_answer` 给出了完整的推理示范，模型参考该示例后，通常会先输出推理步骤，再给出最终答案：

```python
prompt_example = "I saw 6 flamingos. 2 flew away. 1 hid behind a tree. How many can I see?"
prompt_answer = "You saw 6 flamingos 2 flew away. 6 - 2 = 4. Then, 1 flamingo hid. You see now 4 - 1 = 3."

# 消息列表
messages = [
    {"role": "user", "content": prompt_example},
    {"role": "assistant", "content": prompt_answer},
    {"role": "user", "content": query},
]

# 生成回复
response = llm.generate(messages)
print(response)
```

这次答对了！可以看到，模型在给出最终答案前先主动展开了逐步推理。

##### 2 - 零样本 CoT

编写示例不仅消耗大量 Token，还要求示例与当前问题高度契合，实际场景中未必总能满足这一条件。更简便的做法是在输入末尾直接追加一句 Prompt “Let's think step by step”（让我们一步步思考）来激发推理。较新的模型在训练阶段已接触过大量推理数据，只需这样简单引导一句，便能促使其展开更深入的推演：

```python
# 采用零样本 CoT Prompt 的消息列表
messages = [{"role": "user", "content": query + " Let's think step by step."}]

# 生成回复
response = llm.generate(messages)
print(response)
```

模型再次输出了更详尽的推理过程，并得出了正确答案！

在 `TinyAgent` 中，我们同样可以采用这种零样本 CoT 方式来激发推理行为：

```python
from illustrated_agents.chapters.ch2 import TinyAgent

agent = TinyAgent(llm=llm)
response = agent.run(query + " Let's think step by step.")
```

```python
print(response)
```

##### 3 - 自洽性

自洽性按预设数量采样多个候选答案，再通过多数投票选出出现频次最高的答案。为了生成多样化的推理轨迹与候选答案，通常会将较高的温度参数与类 CoT Prompt 结合使用。

下面结合代码演示具体实现。这里准备了一道排座逻辑谜题交由模型推理：连续调用模型 10 次，每次均可生成不同的推理轨迹与答案；同时要求模型将最终答案输出在 `Answer:` 之后，以便从推理文本中提取答案并统计各结果出现的频次：

> **注**：受本地硬件性能影响，连续运行模型 10 次可能需要较长时间；如果耗时过久，可以直接跳过这一步。

```python
from collections import Counter

# 自洽性需要采样多样性，这里显式设置 temperature=1。
llm = LLM(model="gemma3:12b", temperature=1)

answers = []
for _ in range(10):
    query = """Six friends (Maarten, Ilse, Sarah, Jor, Irene, and Chris) are sitting in a row.

- Sarah is in seat 3.
- Chris is sitting at one of the ends of the row.
- Jor is sitting immediately to the right of Chris.
- Ilse is sitting exactly in the middle of Sarah and Maarten.
- Irene is not sitting next to Sarah.
- Maarten is sitting somewhere to the left of Irene.

In which seat is Maarten sitting?
Let's think step by step and give back your answer only after 'Answer:'.
"""

    # 生成回复
    messages = [{"role": "user", "content": query},]
    response = llm.generate(messages)
    answer = response.content.split("Answer:")[-1].replace("\n", "").strip()
    answers.append(answer)

Counter(answers)
```

上述代码示例直观展现了自洽性的特点：这道题恰好处于当前模型的能力边界上。实测中，模型整体倾向于答出正确结果（5），但偶尔也会出现错误答案占多数的情况。由于温度参数设为 1，每次运行的结果分布都会有所波动；即便最终投票选出了错误答案也属正常，这恰恰说明该问题正处于模型的能力临界点上。

测试过程中，模型常常在 1 号座位与 5 号座位之间摇摆，可见自洽性虽有增益，但绝非万能方案。

不妨换用其他问题自行测试，观察自洽性能否带来改善。实际体验不难发现，该方法的稳定性有限；若模型单次答对的概率本就偏低，多次采样的算力开销也会相当可观。

##### 4 - Best-of-N

使用验证器的一种常见且直观的方法是 Best-of-N 采样：LLM 通常采用较高或动态变化的温度生成 N 个候选答案以保证多样性，再交由验证器逐一评估，从中选出得分最高的结果。

下面通过具体示例演示如何验证 LLM 输出并采样择优。任务是让模型编写一个将罗马数字（如 `IV`）转换为整数（如 `4`）的函数。假设手头已有一组测试用例，便可编写一个简明的验证函数来统计用例通过率：

```python
test_cases = [
    ("III", 3),
    ("IV", 4),
    ("IX", 9),
    ("LVIII", 58),
    ("MCMXCIV", 1994),
    ("MMMCMXCIX", 3999),
    ("", 0),
    ("IIII", 0),       # 无效：连续四个相同字符
    ("VV", 0),         # 无效：V 不能重复
    ("IC", 0),         # 无效：I 只能放在 V 或 X 左侧做减法
    ("ABC", 0),        # 无效：包含非罗马数字字符
    ("MMMM", 0),       # 无效：超出 3999 上限
]


def verify(answer):
    try:
        # 提取生成的函数
        namespace = {}
        exec(answer, namespace)
        fn = namespace["roman_to_int"]

        # 在测试用例上评估该函数
        score = sum(fn(inp) == expected for inp, expected in test_cases) / len(test_cases)
        return score
    except Exception:
        # 若代码不是合法的 Python 代码则返回 0
        return 0.0
```

借助这组测试用例，即可运行与前文自洽性示例类似的采样循环。

> **注**：受本地硬件性能影响，连续运行模型 10 次可能需要较长时间；如果耗时过久，可以直接跳过这一步。

```python
responses = []
for _ in range(10):
    # 要向模型提问的问题
    query = """Write a Python function `roman_to_int(s)` that converts a Roman numeral 
string to an integer. The function should:
- Handle standard Roman numerals from 1 to 3999.
- Correctly handle subtractive notation (e.g., IV=4, IX=9, XL=40, XC=90, CD=400, CM=900).
- Return 0 for invalid inputs (empty string, non-Roman characters, or invalid patterns 
  like "IIII" or "VV").

Give only the function definition, no explanation or markdown formatting."""

    # 生成回复
    response = llm.generate([{"role": "user", "content": query}])

    # 验证回复并计算得分
    score = verify(response.content)

    # 保存回复及其得分
    responses.append((response.content, score))

# 获取最高分及对应的答案
best_answer, best_score = max(responses, key=lambda x: x[1])

# 查看所有得分
[response[1] for response in responses]
```

可以看到，我们只找到了 1 个完全正确的答案。如果没有 `verify` 验证函数，也不做多次采样，模型大概率无法一次性答对。

##### 5 - 原生推理

上一章已经介绍过原生推理的核心机制：如今许多 LLM 无需特殊 Prompt 引导便“自带”推理能力！如正文所述，这类模型在训练阶段已习得在一对特殊 Token 之间展开思考过程。例如，下面即将调用的模型采用了如下 Prompt 模板：

<pre style="background:#1e1e1e; color:#d4d4d4; padding:16px; border-radius:8px; overflow-x:auto; font-size:13px; line-height:1.8;">
<span style="color:#f97583;">&lt;|turn&gt;system</span>
<span style="color:#4DDC52;">&lt;|think|&gt;</span><span style="background:#D7D7D7; color:#000000; padding:1px 6px; border-radius:3px;">SYSTEM_PROMPT</span><span style="color:#f97583;">&lt;turn|&gt;</span>
<span style="color:#f97583;">&lt;|turn&gt;user</span>
<span style="background:#D7D7D7; color:#000000; padding:1px 6px; border-radius:3px;">USER_PROMPT</span><span style="color:#f97583;">&lt;turn|&gt;</span>
<span style="color:#f97583;">&lt;|turn&gt;model</span>
</pre>

下面加载支持该模板的 Gemma 4 E4B 模型：

```python
# 通过 OpenAI 兼容 API 调用 Ollama
llm = LLM(model="gemma4:e2b", think=True)
```

在底层实现中，LLM 推理引擎会自动完成 Prompt 模板拼接。因此只需告知推理引擎（本例为 Ollama）开启思考模式，引擎便会自动注入 `<|think|>` Token。

```python
# 要向模型提问的问题
query = "I saw 9 penquins. 2 slid in the water and disappeared from sight whilst 4 waddled up from the shore. How many can I see?"

# 生成回复
response = llm.generate([{"role": "user", "content": query}])
print(response)
```

可以看到，`reasoning` 字段已被自动解析提取出来。在 LLM 发展早期，开发者必须小心翼翼地手动拼接 Prompt 模板，确保格式与模型作者约定的规范分毫不差。如今这项繁琐工作已由推理框架与服务商统一接管，省去了手动拼装模板的麻烦。

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

#### 本章构建成果

没有新增代码！

准确地说，`TinyAgent` 本身无需任何代码改动。Gemma 3 12B 的推理能力仅靠修改 Prompt 即可激发；而用于指示推理服务（Ollama）注入 `<|think|>` Token 的 `think` 参数，也已在第 2 章中实现完毕。

本章重点聚焦于如何借助 Prompt 激发模型推理，以及如何调用 Gemma 4 E2B 实现开箱即用的原生推理。

#### 下一步计划

在下一章中，我们将探讨如何为 `TinyAgent` 引入记忆机制，进一步增强它的能力！

---

> [← 第 2 章 大语言模型](./02-large-language-models.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#03-reasoning-llms) · [术语表](../glossary.md) · [第 4 章 记忆与上下文工程 →](./04-memory.md)
