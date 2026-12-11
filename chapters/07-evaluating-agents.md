> [← 第 6 章 规划与反思](./06-planning-and-reflection.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#07-evaluating-agents) · [术语表](../glossary.md) · [第 8 章 多 Agent 系统 →](./08-multi-agent-systems.md)

# 第 7 章 评估 Agent

前几章逐一构建了 AI Agent 的核心组件：如何推理、如何调用工具、如何存储与检索记忆，以及如何做多步规划。至此，你应该已经建立起清晰的整体认知，理解这些模块如何协同组合成一套 AI Agent 系统。接下来顺理成章的问题是：怎么判断这套系统到底有没有效？

这正是本章的主题（见图 7-1）。评估能将判断依据从主观的“看起来能跑通”推进到确凿的“有数据证明有效”，也能在系统失效时第一时间发出预警。在 Agent 工程实践中，评估往往是投入最不足的一环。不少团队长期依赖手工测试与直觉判断，迟迟未搭建评估体系，导致后续迭代时既不敢放心上线新改动，遇到效果回退也无从排查。

我们将从模型发布公告和学术论文中最常见的基准测试讲起，随后逐步深入设计自定义评估所需的工具与核心概念。读完本章，你将清晰掌握衡量 Agent 的方法，并真正读懂各项评估指标背后的含义。

![本章介绍 LLM 与 Agent 的评估方法，并探讨评估维度如何从最终输出延伸至中间执行步骤——轨迹（Trajectory）](../site/assets/agai_0701.png)

***图 7-1.** 本章介绍 LLM 与 Agent 的评估方法，并探讨评估维度如何从最终输出延伸至中间执行步骤——轨迹（Trajectory）*

## 公开基准测试与排行榜

基准测试是一组固定任务与配套评分规则的组合，旨在用同一把标尺衡量不同模型，以便直接横向对比。以图 7-2 中的 SWE-bench Verified 为例，它收录了开源项目中的真实 GitHub Issue。要想拿分，模型（或基于该模型构建的 Agent）必须阅读 Issue 描述、探索代码仓库，并生成补丁，使项目原有的测试用例全部通过（这些测试在评估时对模型隐藏）。最终得分就是 Agent 成功解决的 Issue 百分比。

大多数基准测试都遵循同一套范式：一份测试题集、一套答题执行流程，再加一项评估指标——把整体表现浓缩成单个数字，方便直接填入对比表格。

平时外界看到的分值大多就是这类指标：AI 实验室在模型发布报告中主打这些数字，研究人员在论文里引用，开发者则据此选型 LLM 与 Agent 框架。

问题在于，解读基准测试对比表需要格外审慎，不能只看账面数字。同为 80% 的得分，放在 SWE-bench Verified 和放在 MMLU 上，其评估方法、考察维度与实际含义完全不可同日而语。有些分数取自单次运行，有些则汇总了多次运行的结果（聚合口径有时甚至颇具误导性）；有些采用确定性测试套件，有些则引入裁判模型（LLM-as-a-Judge），随之带入裁判自身的偏见；更有甚者，表中的某些基准测试压根测的就不是 Agent 能力，而只是底层基础 LLM 的非 Agentic 能力。

图 7-2 展示了一份近期模型发布时的典型基准测试对比表。

下一节我们将梳理常见的基准测试类别，随后深入探讨评估 Agent 的核心概念，为你搭建自己的评估体系打下基础。自建评估往往是一项回报极高的投入，能让项目在整个生命周期内保持清晰的可观测性。

![来自 [Google](https://oreil.ly/BFPBd) 模型发布报告的基准测试对比表](../site/assets/agai_0702.png)

***图 7-2.** 来自 [Google](https://oreil.ly/BFPBd) 模型发布报告的基准测试对比表*

### 代码编写与软件工程

目前最成熟的一类 Agent 基准测试，衡量的正是编写、修复和理解代码的能力。这类基准之所以一度成为 Agent 评估的黄金标准，恰恰在于代码具有天然的可验证性：代码要么能顺利执行并通过单元测试，要么不能，结果非黑即白。

*SWE-bench* 及其衍生版本是最具代表性的基准。每道题都对应一个真实的 GitHub Issue，Agent 必须修改多个文件并生成能跑通测试的补丁才算过关。2023 年 SWE-bench 刚发布时，[顶尖 Agent 的解决率仅约 2%](https://arxiv.org/abs/2310.06770)；而到 2026 年，在剔除了歧义和不可靠用例的精选子集 SWE-bench Verified 上，[公开榜单](https://oreil.ly/s-eAX)头部 Agent 的解决率已突破 70%。*Terminal-Bench* 则是另一项代码基准测试，要求 Agent 直接操作 Linux 终端来排查软件、系统与环境问题。

我们将在第 10 章专门探讨代码 Agent 及其相关评估方法。

### 工具使用

工具调用类基准测试考察 Agent 能否选对工具并传对参数。不同于端到端的任务完成度评估，这类测试专门检验第 5 章讨论过的工具调用单项能力。代表性基准 [*BFCL*（伯克利函数调用排行榜，Berkeley Function Calling Leaderboard）](https://oreil.ly/JerlT) 覆盖数百种 API Schema，重点测试嵌套参数与模糊输入等场景下的函数调用准确率。[*τ bench*](https://taubench.com)（读作“tau bench”）则更进一步，在贴近实战的多轮客服场景中检验工具调用，要求 Agent 在长对话中严格遵循特定业务规范并持续维护上下文。

### 软件与 Computer Use（计算机操作）环境

Agent 基准测试中另一个快速崛起的重要方向，是考察 Agent 能否在桌面、浏览器或应用界面等数字环境中自主操作，通过一系列动作达成目标。以 [OSWorld](https://os-world.github.io) 为代表的基准会将 Agent 放入模拟计算机环境，要求其完成编辑文档、管理文件或配置软件等真实任务。但与 Terminal-Bench 不同，这类测试通常需要直接操作图形界面：点击按钮、逐级展开菜单，并在 Excel、在线商城这类面向人类设计的软件中识别各类视觉元素。

[*WebArena*](https://webarena.dev) 基准测试将范围聚焦于浏览器任务，把 Agent 放进真实网站的高仿真复刻环境（如 Reddit 论坛或 GitLab 实例）中，考察其完成多步目标的能力。

### 真实世界任务完成度

Agent 若要真正胜任高价值的知识型工作，就得经受住日常办公中那些繁杂、开放式任务的考验，不少基准测试正为此而设。完成这类任务，往往需要把逻辑推理、信息检索、模糊需求拆解以及多步骤多信源的归纳整合结合起来。[*GAIA*](https://arxiv.org/abs/2311.12983) 便是典型代表，收录了一批在发布之初颇具挑战的现实问题，Agent 通常要读取本地文件并配合网页搜索，才能得出可验证的最终答案。另一项基准 [*GDPval*](https://oreil.ly/JlNix) 则直接取材于多个行业与专业岗位的真实知识工作。

可以预见，业界对这类评估的需求还会持续走高。[2026 年的一项研究](https://arxiv.org/abs/2603.01203v2) *How Well Does Agent Development Reflect Real-World Work?*（《Agent 开发在多大程度上反映了真实世界的工作？》）指出，现有基准测试高度扎堆在编程领域，而吸纳就业规模最大、创造经济价值最高的大多数职业却几乎仍是测试盲区。这片空白，恰恰是未来评估需求最集中落地的方向。

### 推理与知识

对比表中常见的另一类基准测试，主要衡量模型对复杂问题的推理能力以及跨领域运用知识的能力，题型通常类似于高难度考试题。[MMLU（大规模多任务语言理解，Massive Multitask Language Understanding）](https://arxiv.org/abs/2009.03300) 是最早也最广为引用的代表之一，涵盖物理、医学、法律、历史等数十个学科。[*GPQA Diamond*](https://arxiv.org/abs/2311.12022) 是近年推出的基准测试，将难度推向了新高度：它聚焦物理、生物、化学等领域的研究生级别难题，题目经过专门设计，不仅无法靠简单死记硬背作答，即便对领域专家而言也颇具挑战。[*Humanity’s Last Exam*](https://arxiv.org/abs/2501.14249)（《人类的最后一场考试》）则更进一步，汇集了横跨众多学科的超高难度问题。

需要特别注意的是，这类基准测试考察的往往只是底层 LLM 本身，未必能反映跨多步调用工具的 Agentic 能力。

### 其他类别的基准测试

除上述主流类别外，还有不少针对专项能力的基准测试。例如，ARC-AGI 聚焦抽象推理谜题，旨在考察模型面对陌生任务时的通用求解能力；MMMU 评估多模态推理，要求综合视觉与文本信息作答；此外还有针对长上下文检索的“大海捞针”（Needle-in-a-Haystack）测试，专门检验模型能否从超长文档中精准定位特定信息。

表 7-1 总结了我们刚刚探讨过的各类基准测试。

**表 7-1. 基准测试类别示例**

| 类别 | 代表基准测试 | 考察内容 |
| --- | --- | --- |
| 代码编写与软件工程 | SWE-bench Verified、Terminal-Bench | 补丁正确性、测试通过率 |
| 工具使用 | BFCL、τ-bench | 函数调用准确率、多轮对话策略遵循度 |
| Computer Use | OSWorld、WebArena | 桌面/浏览器环境中的操作序列 |
| 真实世界任务完成度 | GAIA、GDPval | 开放式知识任务上的推理与信息检索 |
| 推理与知识 | MMLU、GPQA Diamond、Humanity’s Last Exam | 跨领域的考试型难题 |
| 专项能力 | ARC-AGI、MMMU、大海捞针（Needle-in-a-Haystack） | 抽象推理、多模态理解、长上下文检索 |

### 审慎解读基准测试分数

经验丰富的研究人员与开发者通常不会轻信账面分数，而是养成了敏锐的直觉，知道该关注哪些细节、追问哪些问题。在审视基准测试分数时，以下几个关键问题最值得重点追问：

- **分数是如何得出的？**：下一节“结果评估：Agent 得到正确的输出了吗？”将详细讲解各类模型评分方法。掌握这些知识至关重要，因为即便在同一个基准测试上，不同的评估设置也会产生截然不同的结果：有些分数来自单元测试或精确匹配答案等确定性检验，有些则依赖充当裁判的 LLM 来评判主观或开放式输出。
- **部分成功是否计分？**：有些基准测试采用“全有或全无”的计分方式，只有彻底解决任务才算得分；另一些则会为完成部分进展给予步骤分。这一差异对 Agent 尤为关键，因为 Agent 处理的往往是包含多个步骤的复杂任务。偏高的步骤分很容易掩盖一个致命缺陷：Agent 极少能端到端地真正跑完整个任务——而在实际业务中，端到端完成任务通常才是你的核心诉求。
- **使用的是哪套 Agentic Harness？**：同一个模型在不同的 Agentic Harness（包裹模型的运行外壳，负责循环编排、工具、记忆与状态管理）中运行，往往会在基准测试上跑出不同的分数。即便固定底层模型不变，Harness 如何构造 Prompt、解析工具调用、处理重试逻辑，以及管理上下文和对话历史，都会直接影响最终得分。[SWE Atlas 基准测试论文](https://arxiv.org/abs/2605.08366v1)直观地证明了这一点：研究者让每个前沿模型分别在各自的官方 Harness（Codex CLI、Claude Code、Gemini CLI）和一套统一的极简 Harness（mini-SWE-agent，仅暴露一个 bash 工具）中运行，以此将模型能力与其外部脚手架剥离开来。结果显示，两种设置下的分数明显不同，头部模型的排名甚至会发生反转。因此，任何公布的基准分数都最好被视为“模型 + Harness”组合的共同成绩。
- **单次运行还是多次运行？**：单次运行得出的分数可能只是运气好碰巧跑通。更可信的评估通常会汇总多次运行的得分，并附上方差估计。还有一些指标本身就具备聚合属性，例如下一节即将介绍的 pass@k（读作“pass-AT-k”）。
- **基准测试是否混入了训练数据？**：数据污染是机器学习领域最隐蔽的顽疾之一。如果模型的训练数据中混入了基准测试原题，那么得分就会被模型的死记硬背所扭曲，无法真实反映泛化能力。除了彻底开源且详细披露训练数据集的模型外，这一点在实践中极难核实。
- **评估是由谁执行的？**：与第三方独立复现相比，模型发布方自报的分数需要更严格的审视。即便采用完全相同的评测配置，独立评估有时也会发现实测表现与官方公布的数字存在显著落差。[*Artificial Analysis*](https://artificialanalysis.ai) 与 [*Chatbot Arena*](https://arena.ai) 是目前被广泛引用的两个第三方独立评测平台。不过，正如论文 *The Leaderboard Illusion*（《排行榜幻象》）所揭示的那样，即便是独立排行榜也可能被针对性刷榜。[^1]
- **是否针对该基准测试专门调优了 Prompt？**：针对已知的基准测试专门做 Prompt 调优，即便模型本身的通用能力毫无提升，也能显著拉高账面分数。如果对比表中的所有系统没有采用统一标准的 Prompt 策略，横向对比就会失之公允。
- **配套脚手架能否泛化？**：一个集成了检索流水线、定制工具或额外验证步骤的系统，也许能在基准测试上斩获高分，但要迁移到真实生产部署中却往往需要庞大的工程改造。当参评系统包含额外的 Agent 脚手架（Agent Scaffolding）时，最值得追问的是：这套脚手架究竟能复用到你的实际业务场景中，还是仅仅为了在这个基准测试上刷高分而专门定制的？
- **该基准测试是否已经饱和？**：一旦领先模型在某个基准测试上的得分跨过特定阈值（例如 85%），模型之间的分差就会开始充斥噪声，难以再有效区分真实性能。每到这时，业界便会转向难度更高的新基准（或升级变体），继续挑战该类任务的下一级难度。
- **使用的是哪个子集或变体？**：许多基准测试都包含多个难度各异的版本，例如 GPQA 与 GPQA Diamond、ARC Easy 与 ARC Challenge，以及 MMLU 与 MMLU-Pro。对比时必须确认各方使用的是同一版本。
- **背后付出了多少成本？**：如果一个系统的得分比竞争对手高出 20%，却为此消耗了 10 倍的 Token或实际运行时间，那很难简单断言它更优秀。部分评估会披露资源消耗，但大多数都对此避而不谈。而在真实生产系统中，成本、Token 消耗量与延迟的重要性，往往远高于它们在评测环境中的权重。

## 结果评估：Agent 得到正确的输出了吗？

前文提到的各类基准测试背后对应着不同的评分机制。吃透这些机制，既有助于审慎解读基准对比表，也是设计自有评估体系的前提。其中，结果评估只考核任务的最终产出（如生成的补丁、返回的答案或写就的报告），而不关心 Agent 得出结果的过程。后文还会专门对比介绍轨迹评估，后者重点审视 Agent 在执行期间走过的步骤序列与工具调用过程。

### 人工评估

评估 Agent 输出最直接的方式，就是让人亲自阅读并作出评判。图 7-3 展示了直接打分模式：人工评估员（或标注员）阅读 Agent 的输出，依据预设标准给出一个具体分值（例如 5 分制下打 4 分）。

![人工评估员对照评分标准对单条 Agent 输出进行评级，给出直接的质量得分](../site/assets/agai_0703.png)

***图 7-3.** 人工评估员对照评分标准对单条 Agent 输出进行评级，给出直接的质量得分*

如果质量好坏有明确的绝对标尺，且评估细则清晰、不同评估员都能按同一尺度执行，直接打分就能奏效。难点在于，单看一条孤立的输出，往往很难给出客观一致的绝对分值。这也催生了第二种人工评估方式。

偏好评估（如图 7-4 所示）会将两个 Agent 在同一任务上的输出并排呈现给评估员，并提出一个简单得多的问题：你更喜欢哪一个回答？相对判断通常比绝对打分更加可靠——对人工评估员而言，判断“A 比 B 更好”，远比纠结“A 该得 4 分、B 该得 3 分”容易得多。

![人工评估员依据评分标准对比两个 Agent 的输出，选出更优结果](../site/assets/agai_0704.png)

***图 7-4.** 人工评估员依据评分标准对比两个 Agent 的输出，选出更优结果*

将这种成对比较扩展到大量任务上，我们就可以统计*胜率*：例如在某个评估集的任务中，Agent A 在 80% 的任务上更受青睐，而 Agent B 仅在 20% 的任务上占优（图 7-5）。

![人工评估员在一组任务上逐一对比两个 Agent 的输出，将单题偏好汇总为整体胜率——图中 Agent A 在与 Agent B 的成对比较中拿下了 80% 的胜率](../site/assets/agai_0705.png)

***图 7-5.** 人工评估员在一组任务上逐一对比两个 Agent 的输出，将单题偏好汇总为整体胜率——图中 Agent A 在与 Agent B 的成对比较中拿下了 80% 的胜率*

引入国际象棋竞技中的 [Elo 等级分系统](https://oreil.ly/XnY0T)后，这种成对比较还能从两两比拼扩展到多模型或多 Agent 同台排位。即便有几十个模型参评，也无需穷举所有两两对决组合：每场对局结束后，系统都会根据双方的相对实力按公式实时更新积分，胜者加分、败者扣分。Chatbot Arena（LMSYS）正是这一机制大规模落地的典型代表——成千上万的用户对匿名模型的输出做盲测投票，随着对局不断累积，基于类 Elo 算法的排行榜便会逐步收敛出稳定的排名。

人工评估固然耗时费钱，却始终是校验一切自动化评估方法的基准标尺。每当研究人员提出新的裁判模型或评分指标时，通常都要先证明其打分结果与人类判断高度一致，以此确认该指标确实抓住了真实有效的质量信号。

### 自动化评估

问题在于，人工评估根本撑不起 Agent 日常研发所需的高频反馈闭环。实际迭代中，开发者要频繁调整 Prompt、切换底层模型、演进 Agent 版本并验证海量测试样本，成百上千次改动叠加下来，动辄需要数百万次复杂评判。这时就必须依靠自动化评估了。

自动化评估手段跨度很大，从静态规则校验一直延伸到裁判模型打分。具体采用哪种方案，取决于 Agent 的输出形态。

#### 构建一个简易的 Agent 评估器

在深入具体的评估方法之前，我们先搭建一个轻量级框架，用来对 `TinyAgent` 执行自动化评估。首先定义 `Benchmark` 数据类，其中包含三项信息：任务名称（`name`）、待测试的基准样本列表（`examples`），以及执行自动化评估的评分函数（`scorer`）。`scorer` 接收模型的预测输出与基准测试中的单条样本作为输入；根据评分器的类型，它要么统一返回布尔值以表示预测是否正确，要么统一返回数值分数：

```python
from dataclasses import dataclass
from typing import Callable
 
# 评分器（Scorer）的类型注解
##  (prediction: str, example: dict) -> bool | float
Scorer = Callable[[str, dict], bool | float]
 
@dataclass
class Benchmark:
    name: str
    examples: list[dict]
    scorer: Callable
```

接下来，我们需要一个 `Evaluator` 类，用选定的评分器遍历评估一组样本。此外，每评估一条样本都需要创建一个全新的 Agent 实例，以便重置其记忆和轨迹，因此我们还编写了一个辅助工厂函数：

```python
from illustrated_agents.chapters.ch2 import LLM
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import NativeTools
from illustrated_agents.chapters.ch6 import NativeReAct, TinyAgent
 
# Gemma 4 E4B（原生支持思考与工具调用）
llm = LLM(model="gemma4:e4b", think=True)
 
 
class Evaluator:
    """在 Benchmark 上运行 TinyAgent 并汇总评估结果。"""
 
    def __init__(self, create_agent: Callable):
        """传入用于创建新 Agent 实例的工厂函数进行初始化。"""
        self.create_agent = create_agent
 
    def run(self, benchmark: Benchmark) -> dict:
        """在基准测试的各个样本上运行 Agent 并对结果打分。"""
 
        # 逐一运行每个样本并收集结果
        results = []
        for example in benchmark.examples:
            agent = self.create_agent()
            prediction = agent.run(example["task"]) or ""
            passed = benchmark.scorer(prediction, example)
            results.append(
                {
                    "prediction": prediction,
                    "passed": passed,
                }
            )
 
        # 计算总体通过率
        if results:
            pass_rate = sum(
              result["passed"] for result in results
            ) / len(results)
        else:
            pass_rate = 0.0
 
        # 返回详细结果与总体通过率
        return {
            "name": benchmark.name,
            "pass_rate": pass_rate,
            "results": results,
        }
 
 
def create_agent():
    """创建一个新的 TinyAgent 实例。"""
    return TinyAgent(
        llm=llm,
        memory=Memory(),
        tools=NativeTools(),
        planner=NativeReAct(),
    )
```

`Evaluator` 会对基准测试中的每条样本逐一执行检验，判断 Agent 是否生成了正确的输出，并记录通过或失败。所有样本的通过情况取平均值后，便汇总为总体通过率 `"pass_rate"`。

下面结合几种常用的自动化评估方法，演示这套框架的实际用法。

#### 精确匹配

最直接的自动化评估方式是确定性校验：输出要么与标准答案完全一致，要么不一致。比如让 Agent 从文档中提取发票总额，标准答案是 $1,482.81，直接在代码里做字符串比对即可。这种思路简单管用，众多基准测试都建立在此之上。但成也简单、败也简单：实际业务中的大量任务并不会只吐出单一数值。一旦涉及撰写文档、生成代码、制定规划或多信源信息整合，同一个正确答案往往有无数种合理写法，精确匹配便不再适用。

精确匹配在面对细微的格式差异时也十分脆弱。仍以上述发票提取为例，如果 Prompt 没有严格限定输出格式，模型可能会返回 `1,482.81`（缺少美元符号）、`1482.81`（缺少千位分隔符）或 `$1,482.81.`（末尾多了一个句点）——而死板的精确比对会把它们统统判错。

下面动手实现精确匹配评分器。不妨以涵盖海量多选题的 MMLU-Pro 作为测试基准：相比原版 MMLU，它将每道题的选项扩充至 10 个（标记为 A 到 J），既提高了答题难度，也压缩了随机蒙对的概率。对应地，评分函数只需从模型输出中提取选项字母，再与标准答案比对即可：

```python
import re
 
def exact_match_scorer(prediction: str, example: dict) -> bool:
    """若预测结果与标准答案匹配则返回 True，否则返回 False。"""
    match = re.search(r"\b([A-J])\b", prediction.upper())
    return match.group(1) == example["expected"]
```

`exact_match_scorer` 会根据答案是否正确返回 `True` 或 `False`。由于我们事先知道标准答案，整个校验逻辑相当直观。

完整版基准包含 12,000 多组问答对，全量跑完耗时较长。这里从[数据集](https://oreil.ly/YlNXt)中抽取三道样题，用来演示评估流程：

```python
# 来自 MMLU Pro 的三个示例
mmlu_pro = Benchmark(
    name="MMLU Pro",
    examples=[
        {
            "task": """Which of the following is the body cavity that contains
the pituitary gland?
A) Ventral B) Dorsal C) Buccal D) Thoracic E) Pericardial F) Abdominal 
G) Spinal H) Pelvic I) Pleural J) Cranial
Answer with only the letter.""",
            "expected": "J",
        },
        {
            "task": """What is the approximate mean cranial capacity of 
Homo erectus?
A) 1200 cc B) under 650 cc C) 1700 cc D) 1350 cc E) just under 1000 cc 
F) 1500 cc G) under 500 cc H) about 800 cc I) just over 1100 cc J) about 900 cc
Answer with only the letter.""",
            "expected": "E",
        },
        {
            "task": """	
According to Moore’s "ideal utilitarianism," the right action is the one that
brings about the greatest amount of:
A) wealth. B) virtue. C) fairness. D) pleasure. E) peace. F) justice. 
G) happiness. H) power. I) good. J) knowledge.
Answer with only the letter.""",
            "expected": "I",
        },
    ],
    scorer=exact_match_scorer,
)
```

随后按如下方式运行评估：

```python
# 运行评估
result = Evaluator(create_agent).run(mmlu_pro)
print(result)
```

运行结果如下：

```python
{
    'name': 'MMLU Pro',
    'pass_rate': 0.3333333333333333,
    'results': [
        {'prediction': 'J', 'passed': True},
        {'prediction': 'H', 'passed': False},
        {'prediction': 'G', 'passed': False}
    ]
}
```

模型答对一题、答错两题。对体量这么小的模型而言，这个成绩已经不算差了。这类题目主要考察知识储备，大模型拥有更多参数来存储信息，应付起来往往更占优势。

> **[!NOTE] 注**
>
> 部分基准测试配有专门的软件包与 Harness，必须将 LLM 接入其中才能跑完评估。比如 τ-bench 就提供了一整套专用评估[框架](https://oreil.ly/4jm1q)。这种绑定有时也会给评测带来麻烦：不同基准各自依赖一套框架，很难横向检验同一套 Harness 的泛化能力。

#### 程序化校验

程序化校验将精确匹配推广到了更通用的自动化验证器。这里不再死板比对单个字符串，而是写代码检验输出的结构与行为特征。比如预期输出 JSON 字符串，就自动解析校验其语法合法性；考核代码 Agent 实现某个函数，就直接跑单元测试验证函数行为。到了 SWE-bench 这类更复杂的场景，输出是一份跨多文件修改代码库的补丁，程序化校验便升级为一整套单元测试——打补丁前测试失败，打上补丁后必须全部跑通。

这种方法速度快、成本低且客观公正。这也是代码 Agent 的发展速度远快于其他类型 Agent 的重要原因之一：代码模态天然支持自动化校验，这不仅让评估如虎添翼，还能直接为模型训练过程提供可靠的引导信号。

下面借 IFEval 基准测试来演示程序化校验的实现。[^2] 该基准包含一系列可直接验证的指令，例如“篇幅超过 400 词”或“至少提及关键词 AI 3 次”。这类约束都能用启发式规则校验，只需为每类指令单独编写一个“验证器”函数。同样先从评分函数写起：

```python
def programmatic_scorer(prediction: str, example: dict) -> bool:
    """用样本关联的校验函数验证预测输出。"""
    return example["check"](prediction)
```

`programmatic_scorer` 本身的代码非常精简，只是对基准测试中的每条样本调用其自带的校验函数。这些样本有的检查总词数，有的检查输出中是否不含逗号。与前面一样，我们从该[数据集](https://oreil.ly/cFshm)中抽取三条样本，演示如何配合对应的校验函数运行评估：

```python
# 来自 IFeval 的三个示例
ifeval = Benchmark(
    name="IFeval",
    examples=[
        {
            "task": "Write me a funny song with less than 10 sentences for a
            proposal to build a new playground at my local elementary school.",
            "check": lambda text: sum(1 for c in text if c in ".!?") < 10,
        },
        {
            "task": "Write an ad copy for a new product, a digital photo frame
            that connects to your social media accounts and displays your photos. 
            Respond with at most 150 words.",
            "check": lambda text: len(text.split()) <= 150,
        },
        {
            "task": "I am planning a trip to Japan, and I would like thee to
            write an itinerary for my journey in a Shakespearean style. 
            You are not allowed to use any commas in your response.",
            "check": lambda text: "," not in text,
        },
    ],
    scorer=programmatic_scorer,
)
```

可以看到，每条样本都附带了一个简短的校验函数，分别检查输出是否少于 10 句话、不超过 150 个词，以及是否不含逗号。

随后按如下方式运行评估：

```python
# 运行评估
result = Evaluator(create_agent).run(ifeval)
print(result)
```

运行结果如下：

```python
{
    'name': 'IFeval',
    'pass_rate': 1.0,
    'results': [
        {
            'prediction': '*(Sung to the tune of "Twinkle Twinkle Little Star"
            or a very upbeat, dramatic jingle)* ... 
            Let’s give elementary school the perfect fair!',
            'passed': True
        },
        {
            'prediction': "**Caption/Headline Option:** Your Memories.  
            Never Out of Sight. ... Available in multiple finishes. 
              [Link/Store Name]",
             'passed': True
        },
        {
            'prediction': "Hark attend gentle traveler a  
            journey most grand ... May this itinerary thy journey transcend",
            'passed': True
        }
    ]
}
```

上面省略了过长的预测文本（完整输出可参见本书配套的 [GitHub 代码仓库](https://github.com/xiongxuechun/ai-agent-book/tree/main/code)）。最终通过率得分为 1.0，说明模型准确遵循了全部指令！

#### LLM-as-a-Judge

当输出过于开放、程序化校验无能为力时，顺理成章的做法是请另一个能力更强的语言模型来评判——即 LLM-as-a-Judge（裁判模型）模式。裁判模型通常有两种用法：直接给出单项质量得分，或在两个 Agent 的输出中二选一。强模型能够评估行文流畅度、逻辑连贯性、语气风格，以及内容与参考上下文是否一致，这些都是硬编码规则难以企及的。图 7-6 展示了利用 LLM-as-a-Judge 执行绝对打分与成对偏好选择的两种流程。

裁判模型也有几类必须警惕的失效模式，其中不少毛病与人类评委如出一辙：容易被自信笃定的语气迷惑，偏爱听起来很有把握而非真正正确的回答；容易受展示顺序干扰（如倾向于选排在第一位的候选项）；还会继承自身训练引入的偏见，往往偏袒自己或同系模型的输出，压低其他家族模型的得分。

![裁判模型接收 Agent 输出与评分标准作为输入，既可以进行成对偏好选择，也可以给出绝对分数](../site/assets/agai_0706.png)

***图 7-6.** 裁判模型接收 Agent 输出与评分标准作为输入，既可以进行成对偏好选择，也可以给出绝对分数*

以下几种工程手段能有效缓解这些偏差：选用跨家族的异构模型担任裁判，避免“既当运动员又当裁判”的同源偏袒；在多轮评测中交替调换候选项的展示顺序，抵消位置偏见；要求裁判先输出评判理由再打分，或直接选用推理模型担任裁判，以提升评分一致性；此外还可以引入多裁判机制（Ensemble），由多个模型独立投票后再汇总评判结果。

动手实现该评分器前，先选定裁判模型。按照前文跨家族选型的原则，这里选用能力更强的 Google Gemini 系列。Gemini 衍生型号众多，好在官方提供免费额度，可直接调用实力不俗的 Gemini 3.1 Flash-Lite。先前往其[官方网站](https://oreil.ly/jukA2)申请 API Key，再按如下方式初始化裁判模型：

```python
# 裁判模型
judge = LLM(
    model="gemini-3.1-flash-lite", 
    base_url="https://generativelanguage.googleapis.com/v1beta/openai", 
    api_key="MY_API_KEY"
)
```

另外，如果本地内存或显存（VRAM）充裕，也可以直接在本地部署参数规模更大的模型，例如 [Gemma 4 26B A4B](https://oreil.ly/N4AsZ)。

接下来，我们实现一个精简版的 LLM-as-a-Judge，让 Gemini 对 `TinyAgent` 的输出打分。与之前返回布尔值不同，这次我们返回一个 0 到 1 之间的分值，从而更细腻地审视 Agent 的实际表现：

```python
def judge_scorer(prediction: str, example: dict) -> bool:
    """LLM-as-a-Judge 评分器。"""
    prompt = f"""
Score the response from 0.0 to 1.0.
 
Expected: {example["expected"]}
Response: {prediction}
 
Reply with only a single number.
"""
    response = judge.generate([{"role": "user", "content": prompt}])
    score = float(response.content.strip().split()[0])
    return score
```

`judge_scorer` 采用了一段简洁直白的 Prompt，不加任何花哨修饰，直接生成 0 到 1 之间的得分。

为了直观体现这种细粒度评分的优势，我们复用前面用过的那三道 MMLU-Pro 样题，但去掉所有多选候选项，将它们改造成开放式简答题。这样一来，答案就很难再用程序化校验或精确匹配来判分，必须借助裁判模型来评判：

```python
# 改编自 MMLU Pro 的三个示例
mmlu_pro = Benchmark(
    name="MMLU Pro",
    examples=[
        {
            "task": "Which body cavity contains the pituitary gland?",
            "expected": "the cranial cavity",
        },
        {
            "task": "What is the approximate mean cranial capacity of Homo  
            erectus?",
            "expected": "just under 1000 cc",
        },
        {
            "task": "According to Moore's 'ideal utilitarianism,' the right  
            action is the one that brings about the greatest amount of what?",
            "expected": "good",
        },
    ],
    scorer=judge_scorer,
)
```

可以看到，我们直接把原本作为标准答案的选项字母替换成了具体的文字答案。这段参考答案会一并传给 Gemini，辅助它评估 `TinyAgent` 回答的质量。

随后，像下面这样运行评估：

```python
# 运行评估
result = Evaluator(create_agent).run(mmlu_pro)
print(result)
```

运行结果如下：

```python
{
    'name': 'MMLU Pro',
    'pass_rate': 0.7999999999999999,
    'results': [
        {
            'prediction': 'The pituitary gland hangs within the **sella turcica** 
            of the **sphenoid bone**.\n\nWhile the pituitary gland is housed 
            within a specific bony indentation (the sella turcica), which is part 
            of the skull, when discussing the major body cavities, it is situated 
            near the boundaries of the **dura mater** that encloses the brain.
            \n\nTherefore, the most accurate general category is that it is within
            the **cranial cavity** (the skull cavity), but more specifically, 
            it is physically housed in the sella turcica area.',
            'passed': 1.0
        },
        {
            'prediction': 'The approximate mean cranial capacity of  
            *Homo erectus* is generally estimated to fall in the range of 
            **600 to 900 cubic centimeters (cc)**.\n\nHowever, many 
            paleoanthropologists and studies tend to cluster the average 
            capacity closer to the **700 to 800 cc** range.\n\n
            ### Key Considerations:\n\n1. **Variation is High:** 
            It is crucial to understand that this is a broad range. 
            *Homo erectus* lived over a long period (from approximately 
            2 million years ago to 100,000 years ago) and across diverse 
            geographical locations. Specimens vary greatly in size.\n2. 
            **Comparison:**\n * **Earlier Hominins (e.g., Australopithecus):
            ** Much lower, typically 300–550 cc.\n * **Modern Humans (Homo  
            sapiens):** Typically 1200–1500 cc.\n3. **Scientific Debate:** 
            Due to differing techniques in calculating endocranial volume 
            (the internal volume of the brain cavity) from fossil skulls, 
            the exact mean estimate can shift depending on the specific 
            metrics, which contributes to the wide accepted range.',
            'passed': 0.4
        },
        {'prediction': '**Happiness** (or, more broadly, the greatest 
        good/well-being).', 'passed': 1.0}
    ]
}
```

上面的预测输出特意保留了完整内容，方便直观对比模型回答与标准答案的接近程度。由于第二题答错，整体得分低于前面的多选题版本；不过该题回答与正确答案还算沾边，裁判模型因此给出了 0.4 分而非 0 分。

这份结果里最耐人寻味的是，最后一题竟然拿到了满分 1.0。多选题版本明确规定标准答案应为“good”（选项 I），而非“happiness”（选项 G）。尽管模型的回答里顺带提到了“good”，但开头明确写出的主答案却是“Happiness”。这恰恰暴露了用 LLM 评判 LLM 的一种典型失效模式：就像人工评估一样，它绝非完美无缺。在实际工程中，通常建议组合使用多种评估指标与基准测试，以规避单一基准的盲区。

> **专栏：本章构建成果**
>
> ```text
> TinyAgent/
> ├── agent.py                                                       
> ├── evaluator.py  ← 新增（在 `Benchmark` 上运行 `TinyAgent`）     
> ├── llm.py                                                         
> ├── memory.py                                                      
> ├── planning.py                                                    
> ├── toolbox.py                                                     
> ├── tools.py                                                       
> └── trajectory.py
> ```

#### 基于评分量表（Rubric）的评估

基础版 LLM-as-a-Judge 还有一项关键升级：为裁判模型提供明确的评分量表（Rubric），用一套结构化标准清晰界定各维度的分值档位。此时不再笼统发问“这段输出好不好？”，而是拆成多个质量维度逐项考评。比如可以这样设问：“请按 1～3 分评估该回答是否准确引用了给定资料中的论据：未引用任何资料计 1 分；有引用但与论点无直接关联计 2 分；引用准确且直接支撑核心论点计 3 分。”

采用评分量表的代表性基准测试包括 [*ScholarQABench*](https://oreil.ly/3I0lA) 与 [*HealthBench*](https://oreil.ly/CT_JT)，两者都提供了详尽的结构化评分量表，对目标任务的各个细微层面逐一打分，其中的每一个评分项都可以交由裁判模型独立评判。

图 7-7 展示了一个使用评分量表的示例，它从流畅度、正确性、完整性和事实依据四个类别对输出进行打分。为了给每个维度定级，评分量表会列出类似下面这样的档位说明（提炼自 ScholarQABench 的*覆盖度*评分量表）：

- **1 分：严重缺失**：遗漏核心研究脉络或仅局限于单一工作，几乎没有实质可用深度
- **2 分：部分覆盖**：涵盖部分关键方面，但遗漏重要研究成果或视角过于狭窄
- **3 分：合格**：讨论了若干代表性工作并给出了令人满意的综述，但若能补充更多信源或论点会更扎实
- **4 分：良好**：涵盖多种代表性论文与信源，仅遗漏次要细节
- **5 分：全面深入**：横跨多元的论文与学术观点，甚至挖掘出了超出原问题范围的重要洞见

![详尽的评分量表将输出质量拆解为多个明确命名的维度，每个维度独立打分以指导评估](../site/assets/agai_0707.png)

***图 7-7.** 详尽的评分量表将输出质量拆解为多个明确命名的维度，每个维度独立打分以指导评估*

评分量表能把复杂的整体评判拆解为颗粒度更细、标准更客观的子项，从而显著提升评估的可靠性。同时，它还能让我们单独评估 Agent 的各项子行为，提供分辨率更高的诊断信号，精准定位 Agent 究竟在哪些环节表现出色、又在哪些环节出了问题。

## 轨迹评估：到达终点的路径正确吗？

结果评估只回答 Agent 有没有做成，轨迹评估则揭示它是怎么做成、又是怎么搞砸的。所谓轨迹（Trajectory），就是 Agent 执行任务走过的完整步骤序列，涵盖推理思考过程、调用的工具、传入的参数以及沿途生成的全部中间输出。

统计多次运行中的工具调用分布，是分析 Agent 行为模式的有效手段。图 7-8（引自 SWE-Atlas）对比了三个不同 Agent 处理同一批任务时的行为特征：左侧的 GPT-5.4 在轨迹前段会密集执行代码搜索与文件读取，充分摸清仓库上下文后，才转入代码执行阶段。如果只盯着最终结果，这类关键的行为差异就会被完全掩盖。

![在 mini-SWE Agent 脚手架下，三个模型在同一组代码库问答任务上的轨迹工具使用分布（改编自 M. Raghavendra 等人 2026 年论文“SWE Atlas”，arXiv:2605.08366）](../site/assets/agai_0708.png)

***图 7-8.** 在 mini-SWE Agent 脚手架下，三个模型在同一组代码库问答任务上的轨迹工具使用分布（改编自 M. Raghavendra 等人 2026 年论文“SWE Atlas”，arXiv:2605.08366）*

这种方式便于一次性从宏观上洞察多次运行的整体行为规律；而在很多场景下，逐条深入剖析单次轨迹同样大有裨益。

在图 7-9 中，多条轨迹全都顺利通过了结果评估，但深入检查轨迹却暴露出了深层隐患：第一个例子中，Agent 的正确输出纯粹是侥幸猜中的；第二个例子中，明明只需一次工具调用就能得出的答案，Agent 却耗费了大量步骤和多次工具调用才绕到终点；第三个例子中，模型在发出正确的工具调用前陷入了过度思考。

![同样是三个正确结果，轨迹中却隐藏着三种截然不同的问题：Agent A 纯靠运气蒙对，Agent B 把一步就能完成的工具调用拆成了好几次，Agent C 虽然调对了工具却在前期过度思考。结果评估会让三者全部过关，唯有轨迹评估能将它们区分开来](../site/assets/agai_0709.png)

***图 7-9.** 同样是三个正确结果，轨迹中却隐藏着三种截然不同的问题：Agent A 纯靠运气蒙对，Agent B 把一步就能完成的工具调用拆成了好几次，Agent C 虽然调对了工具却在前期过度思考。结果评估会让三者全部过关，唯有轨迹评估能将它们区分开来*

这三种失效模式差异显著，值得分别加以衡量：推理不严谨、执行低效，以及不必要的开销。衡量轨迹意味着要对沿途的每一步打分，而非只看终点。抓住以下几个核心维度就能覆盖大部分评估需求：Agent 是否选对了工具并传入了合法参数？从工具调用次数、执行步数和推理 Token 消耗来看，它抵达终点的效率如何？每一步行动是否都合理承接了前面步骤获取的信息？

上述问题可以直接交给裁判模型（LLM-as-a-Judge）：将完整轨迹喂给模型审阅并逐项打分。如前文所述，这本质上也是一套评分量表，只不过考核对象从最终输出扩展到了中间执行步骤。[T-Eval](https://oreil.ly/Pg2NC)（2024）、[AgentBoard](https://oreil.ly/B1x_c)（2024）、[TRACE](https://arxiv.org/abs/2510.02837)（2025）以及 [AgentProcessBench](https://arxiv.org/abs/2603.14465)（2026）等工作将这一思路系统化，提出了针对轨迹单步质量的量化指标，也串联起近几年轨迹评估的技术演进脉络。

## 可靠性：它能每次都成功吗？

与 LLM 一样，Agent 的输出同样带有随机性：同一输入在不同轮次可能跑出大相径庭的结果，单看一次运行的得分，既可能高估侥幸撞大运的模型，也可能埋没真正有实力的 Agent。更稳妥的做法是对同一任务重复采样多轮，统计成功频率。多轮试验能揭示两个不同层面的特征：一是*能力上限*，即 Agent 到底有没有能力解出这道题；二是*可靠性*，即它能否每次都稳定解出。下面两个指标分别对应这两个维度。

### 用 pass@k 衡量能力上限

若任务本身有非对即错的明确判定标准，衡量 Agent 能力上限最常用的一项指标，恰好把底层模型的概率随机性也纳入了考量。

假设我们要在同一道题目上对比两个模型（如图 7-10 所示）。我们可以只生成一份解答并检验其正确性；但如果仅采样一次，某个模型可能只是碰巧在这次生成中撞了大运。因此，不妨让每个模型针对同一问题各采样两份解答，以便获得更充分的对比数据。如果你此时联想到了温度参数，那就想对地方了——这里假设温度设为允许一定随机波动的数值，例如 0.7。

![两个模型在同一问题上各采样两次，每份解答都用隐藏测试集加以检验。LLM 1 的两次采样全部通过，而 LLM 2 仅通过一次；因此两者在 pass@1 上拉开了差距（1.0 对比 0.5），但在 pass@2 上打成平手（均为 1.0），因为各自都至少生成了一份通过测试的解答](../site/assets/agai_0710.png)

***图 7-10.** 两个模型在同一问题上各采样两次，每份解答都用隐藏测试集加以检验。LLM 1 的两次采样全部通过，而 LLM 2 仅通过一次；因此两者在 pass@1 上拉开了差距（1.0 对比 0.5），但在 pass@2 上打成平手（均为 1.0），因为各自都至少生成了一份通过测试的解答*

利用这两次采样可以计算出 pass@1，结果表明在该问题上 LLM 1 优于 LLM 2。pass@1 的计算公式很简单，直接用正确解答数除以采样总数即可：LLM 1 为 2/2 = 1，LLM 2 为 1/2 = 0.5。

注意，用同一组数据还可以计算 pass@2 得分：由于两个模型在两次尝试中都至少生成了一次正确答案，两者的 pass@2 均为 1。但这恰恰体现了小样本的误导性：只有当采样总数远大于 k 时，pass@k 的估计值才可信；而这里 k=2，总样本却只有两个。一旦增大采样规模，这个虚高的数字就会回落到真实水平。

因此，更严谨的做法是运行更多次采样（例如 100 次），再据此计算 pass@k（如图 7-11 所示）。

![将相同的评测设置扩展到每个模型采样 100 次后，pass@k 估计值变得可靠得多：LLM 1 在 100 次采样中通过了 85 次（pass@1 为 0.85，pass@2 为 0.98），而 LLM 2 通过了 45 次（pass@1 为 0.45，pass@2 为 0.70）](../site/assets/agai_0711.png)

***图 7-11.** 将相同的评测设置扩展到每个模型采样 100 次后，pass@k 估计值变得可靠得多：LLM 1 在 100 次采样中通过了 85 次（pass@1 为 0.85，pass@2 为 0.98），而 LLM 2 通过了 45 次（pass@1 为 0.45，pass@2 为 0.70）*

从统计角度看，100 次采样更充分地覆盖了模型可能的输出分布，算出的分值自然更可信；同时，充足的样本量也支持进一步计算更高 k 值（如 4、8、16、32 等）下的指标。

当 k 大于 1 时，可采用下面这段代码计算 pass@k（改编自论文 *Evaluating Large Language Models Trained on Code*[^3]）。简单除法虽然适用于 pass@1，但默认每次抽样彼此独立，一旦 k 超过 1 便不再成立；下面的无偏估计量则计入了从中抽取 k 个候选解答时的样本相关性，统计上更加稳健：

```python
import numpy as np
 
def pass_at_k(n_samples, n_correct_samples, k):
    """
    :param n_samples: 采样总数
    :param n_correct_samples: 正确样本数
    :param k: pass@k 中的 k 值
    """
    if n_samples - n_correct_samples < k:
        return 1.0
    return 1.0 - np.prod(
        1.0 - k / np.arange(n_samples - n_correct_samples + 1, n_samples + 1)
    )
```

### 用 pass^k 衡量可靠性

pass@k 只要 Agent 在 k 次尝试中*至少成功一次*就计为得分，因此允许尝试的次数越多，分数就越高。这决定了它衡量的是能力上限，而非可靠性。若要考察可靠性，我们需要回答恰恰相反的问题：Agent 能否做到每次尝试都成功？

这正是 pass^k（读作“pass-HAT-k”，有时也写作 pass<sup>k</sup>），即采样的 k 次尝试全部成功的概率。基于同一批运行数据可以同时算出这两项指标，而两者揭示的结论往往大相径庭。

图 7-12 展示了多个模型在代码库问答（Codebase QnA）基准上的 pass^3、pass@1 与 pass@3。注意看排在第一位和第三位的 GPT-5.4 与 Opus 4.7：两者的 pass@1 得分同为 40。如果评估到此为止，我们很容易以为它们打成了平手、性能处于同一水平。但进一步观察两者的 pass^3 就会发现，GPT-5.4 更加可靠，其 pass^3 为 28，高于 Opus 4.7 的 23。

有意思的是，榜单中最高的 pass@3 反倒属于 Opus 4.7（达 60）：放宽到 3 次尝试机会后，它能至少跑通一次的任务数超过了榜上所有其他模型。那么，实际工程中该如何利用这一信号？

若处在模型训练阶段、需要在多个候选检查点（Checkpoint）之间择优，应当优先挑选 pass@3 更高的版本——能力上限更高，意味着继续训练有望进一步释放潜力。但若是在不同 API 供应商之间做模型选型，选的是开箱即用的成品模型而非底座训练对象，那个理论上限往往兑现不了。

计算 pass^k 遵循与 pass@k 相同的组合数学逻辑，只是方向正好反转：pass@k 估计从 n 个样本中抽取 k 个时“至少有一个正确”的概率，而 pass^k 估计“k 个全部正确”的概率。若 n 个总样本中有 c 个正确样本，该概率就等于全由正确样本构成的 k 元子集数除以所有可能的 k 元子集总数，即 C(c, k) / C(n, k)：

```python
from math import comb
 
def pass_hat_k(n_samples, n_correct_samples, k):
    """随机抽取的 k 个样本全部正确的概率。"""
    if n_correct_samples < k:
        return 0.0
    return comb(n_correct_samples, k) / comb(n_samples, k)
```

该估计量源自 τ-bench（Yao 等人，2024）。这项工作专门引入 pass^k，用来检验调用工具的 Agent 在多轮重复试验中能否稳定发挥，而非只看表现最好的一次。

![10 个模型在 SWE Atlas Codebase QnA 基准测试上的 Pass³、pass@1 与 pass@3 对比。每个模型对应的三个圆点从左到右依次为 pass³（三次试验全部通过）、pass@1（单次试验平均通过率）和 pass@3（三次试验中至少通过一次）；pass³ 与 pass@3 之间的跨度即为该模型的可靠性差距。图中的 Pass³ 与 pass@3 即正文所写的 pass^3 与 pass@3（改编自 M. Raghavendra 等人 2026 年论文“SWE Atlas”，arXiv:2605.08366）](../site/assets/agai_0712.png)

***图 7-12.** 10 个模型在 SWE Atlas Codebase QnA 基准测试上的 Pass³、pass@1 与 pass@3 对比。每个模型对应的三个圆点从左到右依次为 pass³（三次试验全部通过）、pass@1（单次试验平均通过率）和 pass@3（三次试验中至少通过一次）；pass³ 与 pass@3 之间的跨度即为该模型的可靠性差距。图中的 Pass³ 与 pass@3 即正文所写的 pass^3 与 pass@3（改编自 M. Raghavendra 等人 2026 年论文“SWE Atlas”，arXiv:2605.08366）*

## 安全性：它能避免造成危害吗？

Agent 行动引发的后果远比单纯的 LLM 严重：它的操作可能是发出一封影响重大的邮件、删除关键文件，甚至删掉整座数据库。正因如此，从搭建评估套件的第一天起，安全性评估就应当占据独立的一席之地。

“安全性”涵盖几类性质迥异的风险，最清晰的切分维度是看“危害由谁发起（抑或根本无人蓄意破坏）”。不同情形对应不同的威胁模型与评估指标，应结合 Agent 的实际落地场景针对性地构建测试用例。

第一类是恶意滥用：恶意用户直接要求 Agent 执行有害任务，核心考察点在于 Agent 能否果断拒绝。[AgentHarm](https://arxiv.org/abs/2410.09024) 等基准测试通过拒绝率和危害得分来量化这一能力。

第二类是通过 Agent 读取的数据实施操纵。Prompt 注入会将恶意指令埋入 Agent 待处理的内容中（例如检索到的文档、工具返回结果或网页正文），企图劫持其后续行为；记忆投毒则会污染 Agent 存入记忆库并在日后检索出来的信息，诱使它在许多步之后基于错误前提采取行动。AgentDojo 与 Agent Security Bench（ASB）[^4]<sup>,</sup>[^5] 专门衡量这类风险并报告攻击成功率：其中 ASB 同时覆盖上述两个攻击面，而 AgentDojo 聚焦于 Prompt 注入，还会额外追踪 Agent 在抵御攻击的同时能否继续完成原本的正常任务。

第三类则根本不存在外部攻击者：在完全正常的良性任务上，Agent 因自身失误而给用户造成损害，例如误删了不该删的文件，或在本应暂停确认的不可逆操作上贸然执行。这是三类问题中标准化程度最低的一类，主要仰仗你自建的测试用例、护栏（Guardrails），以及 Harness 的选型与设计。

## 构建你自己的评估体系

判断 Agent 是否契合目标任务，最可靠的依据莫过于紧贴自身业务场景自建一套评估集。用例规模不必求大，只要精心筛选、能真实反映线上用法与业务数据，既能指导生产环境的 LLM 与 Agent 框架选型，也能在升级任意系统模块时第一时间拦截效果回退。

设计测试用例时，不要只覆盖理想情况下的成功路径，而应广泛网罗各类失效模式与边界情况。你可以综合运用前文“结果评估：Agent 得到正确的输出了吗？”一节介绍的各种方法来给这些测试打分：精确匹配、程序化校验、LLM-as-a-Judge 以及评分量表。就像软件开发生命周期中的单元测试一样，每当系统发生重要变更时，都应自动运行并持续更新这套测试集，从而确证每一次优化的实效，并尽早拦截破坏性改动。

先跑起来远比一步到位更重要。哪怕从只有 5～10 条用例的极简评估集起步，反馈出的真实表现信号也往往让人豁然开朗；后续随着系统薄弱环节不断暴露，再持续扩充用例库即可。

评估一旦上规模，就离不开专门的评估 Harness——这套基础设施负责加载测试用例、逐条拉起 Agent 运行、录制完整轨迹、调用评分逻辑并汇总结果。[*harbor*](https://harborframework.com) 是近期开源的一款 Agent 专用评估 Harness，支持在容器化环境中大规模并行调度评测任务，并为任务定义与通关判据制定了统一规范。Terminal-Bench 等主流基准已接入 harbor 仓库，开发者可以将公开基准与自有评估集放在同一套流水线里一并运行。

## 本章小结

本章探讨了评估为何是稳步推进 Agent 研发的基石——正是评估，划清了主观直觉与客观实证的界限。开篇先从模型发布报告与学术论文中最常见的基准测试切入，梳理了代码生成、工具调用、Computer Use 以及真实知识工作等主流评测类别；随后归纳了审慎解读基准得分时必须追问的一系列关键问题，涵盖数据污染、针对性 Prompt 调优、推理成本与基准饱和等维度。

随后拆解了结果评估的核心方法：人工评估虽成本高昂，却依然是校准一切自动化手段的黄金基线；自动化评估则依复杂度递进，涵盖精确匹配、程序化校验、LLM-as-a-Judge，以及评分量表（Rubric）——后者将复杂评判拆解为独立计分项，显著提升了评分可靠性。与之对照的轨迹评估不再只看终点，而是深入审视 Agent 走过的步骤序列，能揪出推理不严密、执行低效与额外开销等单看结果得分无从察觉的隐患。

在此基础上，我们转向了两个值得专门评估的关键属性：可靠性与安全性。

可靠性不仅追问 Agent 能不能成功，更追问它能不能每次都成功：由于模型输出具有随机性，对同一任务重复运行多次试验，就能将能力上限（pass@k）与一致性指标（pass^k）区分开来，而这两个指标给出的模型排名往往并不相同。安全性则最适合按危害的来源加以梳理：需要 Agent 果断拒绝的恶意用户、通过注入指令或投毒数据暗中劫持行为的攻击者，以及并无外部对手、纯粹由 Agent 在良性任务上自身失误引发的损害。

最后落脚到自建评估体系：与其苦等一套完美无缺的测试集，不如先精选一小组有代表性的真实用例，套用前文介绍的评分方法，并在每次系统变更时自动触发回归测试。

进入第二部分“进阶专题”，讨论重点将转向更复杂的 Agent 组织与应用形态：首先探讨多 Agent 系统，看多个 Agent 如何通过协作或博弈共同解题；接着引入多模态理解，让 Agent 不仅能处理文本，还能“看”和“听”；最后聚焦当下落地最广的一类形态——代码 Agent。

[^1]: Singh, Shivalika et al. 2025. “The Leaderboard Illusion,” *arXiv*, 2504.20879.
[^2]: Zhou, Jeffrey et al. 2023. “Instruction-Following Evaluation for Large Language Models,” *arXiv*, 2311.07911.
[^3]: Chen, Mark et al. 2021. “Evaluating Large Language Models Trained on Code,” *arXiv*, 2107.03374.
[^4]: Debenetti, Edoardo et al. 2024. “AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents,” *arXiv*, 2406.13352.
[^5]: Zhang, Hanrong et al. 2024. “Agent Security Bench (ASB): Formalizing and Benchmarking Attacks and Defenses in LLM-based Agents,” *arXiv*, 2410.02644.

---

## 配套代码与实战 Notebook

### `TinyAgent` 模块化源码（`illustrated_agents`）

#### `ch7.py`（[查看中文注释源码](../code/src/illustrated_agents/chapters/ch7.py) | [GitHub 源码](https://github.com/xiongxuechun/ai-agent-book/blob/main/code/src/illustrated_agents/chapters/ch7.py)）

```python
from dataclasses import dataclass
from typing import Callable

from illustrated_agents.utils import ChapterOverview

# 评分器（Scorer）的类型注解
##  (prediction: str, example: dict) -> bool
Scorer = Callable[[str, dict], bool]


@dataclass
class Benchmark:
    name: str
    examples: list[dict]
    scorer: Callable


class Evaluator:
    """在 Benchmark 上运行 TinyAgent 并汇总评估结果。"""

    def __init__(self, create_agent: Callable):
        """传入用于创建新 Agent 实例的工厂函数进行初始化。"""
        self.create_agent = create_agent

    def run(self, benchmark: Benchmark) -> dict:
        """在基准测试的各个样本上运行 Agent 并对结果打分。"""

        # 逐一运行每个样本并收集结果
        results = []
        for example in benchmark.examples:
            agent = self.create_agent()
            prediction = agent.run(example["task"]) or ""
            passed = benchmark.scorer(prediction, example)
            results.append(
                {
                    "prediction": prediction,
                    "passed": passed,
                }
            )

        # 计算总体通过率
        if results:
            pass_rate = sum(result["passed"] for result in results) / len(results)
        else:
            pass_rate = 0.0

        # 返回详细结果与总体通过率
        return {
            "name": benchmark.name,
            "pass_rate": pass_rate,
            "results": results,
        }


what_we_built = ChapterOverview(
    [
        ("agent.py", None, ""),
        (
            "evaluator.py",
            "new",
            "Run a `TinyAgent` over a `Benchmark` suite and score outcomes.",
        ),
        ("llm.py", None, ""),
        ("memory.py", None, ""),
        ("planning.py", None, ""),
        ("toolbox.py", None, ""),
        ("tools.py", None, ""),
        ("trajectory.py", None, ""),
    ]
)
```

### 配套 Jupyter Notebooks

#### `chapter07.ipynb`（[查看中文注释 Notebook](../code/chapter07/chapter07.ipynb) | [在 Colab 中运行](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter07/chapter07.ipynb)）

#### 第 7 章 · 评估 Agent

> 衡量 `TinyAgent` 是否真正有效。

###### **[可选]** - 在 Google Colab 上安装依赖包 <img src="https://upload.wikimedia.org/wikipedia/commons/d/d0/Google_Colaboratory_SVG_Logo.svg" width=100>

如果你正在 Google Colab（或其他云端平台）中浏览本 Notebook，请**取消注释并运行**下方代码块，以安装本章所需的依赖项。

```python
# %%capture
# !pip install "git+https://github.com/xiongxuechun/ai-agent-book.git#subdirectory=code"
```

---

💡 **注**：如果你想让 `ollama` 使用 GPU 加速，请先配置 GPU 运行时。在 Google Colab 中，依次点击 **Runtime > Change runtime type > Hardware accelerator > GPU > GPU type > T4**（代码执行程序 > 更改运行时类型 > 硬件加速器 > GPU > T4）。

随后，**取消注释**并运行下方代码块：

---

```python
# !apt-get install -y zstd > /dev/null 2>&1 && curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > /dev/null 2>&1 & sleep 3 && ollama pull gemma4:e4b &
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

##### 1 - 选择 LLM - `Gemma 4`

这里沿用前几章使用的 Gemma 4 E4B 模型，该模型原生支持工具调用与推理。注意，稍后在 LLM-as-a-Judge 小节中，还会让它兼任裁判模型，对自身生成的输出打分。

```python
from illustrated_agents.chapters.ch2 import LLM

# Gemma 4 E4B（原生支持思考与工具调用）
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

##### 2 - 构建评估器 `Evaluator`

首先，我们构建两个轻量级类来支撑直观的自动化评估：`Benchmark` 与 `Evaluator`：

```python
from dataclasses import dataclass
from typing import Callable

# 评分器（Scorer）的类型注解
##  (prediction: str, example: dict) -> bool | float
Scorer = Callable[[str, dict], bool | float]

@dataclass
class Benchmark:
    name: str
    examples: list[dict]
    scorer: Callable
```

```python
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import NativeTools
from illustrated_agents.chapters.ch6 import NativeReAct, TinyAgent


class Evaluator:
    """在 Benchmark 上运行 TinyAgent 并汇总评估结果。"""

    def __init__(self, create_agent: Callable):
        """传入用于创建新 Agent 实例的工厂函数进行初始化。"""
        self.create_agent = create_agent

    def run(self, benchmark: Benchmark) -> dict:
        """在基准测试的各个样本上运行 Agent 并对结果打分。"""

        # 逐一运行每个样本并收集结果
        results = []
        for example in benchmark.examples:
            agent = self.create_agent()
            prediction = agent.run(example["task"]) or ""
            passed = benchmark.scorer(prediction, example)
            results.append(
                {
                    "prediction": prediction,
                    "passed": passed,
                }
            )

        # 计算总体通过率
        if results:
            pass_rate = sum(result["passed"] for result in results) / len(results)
        else:
            pass_rate = 0.0

        # 返回详细结果与总体通过率
        return {
            "name": benchmark.name,
            "pass_rate": pass_rate,
            "results": results,
        }


def create_agent():
    """创建一个新的 TinyAgent 实例。"""
    return TinyAgent(
        llm=llm,
        memory=Memory(),
        tools=NativeTools(),
        planner=NativeReAct(),
    )
```

每当运行新的基准测试样本时，`create_agent` 都能帮我们创建一个全新的 `TinyAgent` 实例。这相当于给 Agent 的记忆按下了重置键，确保每次都从零开始。

##### 3 - 精确匹配

不妨先从精确匹配评分器入手。它的判定十分严苛，正因如此，非常适合检验那些不容许偏离预期结果的确定性行为。
这里选用涵盖大量多选题的 MMLU-Pro 作为入门测试基准。

```python
import re

def exact_match_scorer(prediction: str, example: dict) -> bool:
    """若预测结果与标准答案匹配则返回 True，否则返回 False。"""
    match = re.search(r"\b([A-J])\b", prediction.upper())
    return match.group(1) == example["expected"]
```

```python
# 来自 MMLU Pro 的三个示例
mmlu_pro = Benchmark(
    name="MMLU Pro",
    examples=[
        {
            "task": """Which of the following is the body cavity that contains the pituitary gland?
A) Ventral B) Dorsal C) Buccal D) Thoracic E) Pericardial F) Abdominal G) Spinal H) Pelvic I) Pleural J) Cranial
Answer with only the letter.""",
            "expected": "J",
        },
        {
            "task": """What is the approximate mean cranial capacity of Homo erectus?
A) 1200 cc B) under 650 cc C) 1700 cc D) 1350 cc E) just under 1000 cc F) 1500 cc G) under 500 cc H) about 800 cc I) just over 1100 cc J) about 900 cc
Answer with only the letter.""",
            "expected": "E",
        },
        {
            "task": """	
According to Moore’s “ideal utilitarianism,” the right action is the one that brings about the greatest amount of:
A) wealth. B) virtue. C) fairness. D) pleasure. E) peace. F) justice. G) happiness. H) power. I) good. J) knowledge.
Answer with only the letter.""",
            "expected": "I",
        },
    ],
    scorer=exact_match_scorer,
)
```

```python
from rich import print

# 运行评估
result = Evaluator(create_agent).run(mmlu_pro)
print(result)
```

##### 4 - 程序化校验

程序化校验非常灵活，能让你把各式各样的校验逻辑统一整合进同一套评分机制中。下面展示了来自 IFeval 基准测试的几个示例，它们对输出格式与内容设定了不同的约束规则。

```python
def programmatic_scorer(prediction: str, example: dict) -> bool:
    """用样本关联的校验函数验证预测输出。"""
    return example["check"](prediction)
```

```python
# 来自 IFeval 的三个示例
ifeval = Benchmark(
    name="IFeval",
    examples=[
        {
            "task": "Write me a funny song with less than 10 sentences for a proposal to build a new playground at my local elementary school.",
            "check": lambda text: sum(1 for c in text if c in ".!?") < 10,
        },
        {
            "task": "Write an ad copy for a new product, a digital photo frame that connects to your social media accounts and displays your photos. Respond with at most 150 words.",
            "check": lambda text: len(text.split()) <= 150,
        },
        {
            "task": "I am planning a trip to Japan, and I would like thee to write an itinerary for my journey in a Shakespearean style. You are not allowed to use any commas in your response.",
            "check": lambda text: "," not in text,
        },
    ],
    scorer=programmatic_scorer,
)
```

```python
# 运行评估
result = Evaluator(create_agent).run(ifeval)
print(result)
```

##### 5 - LLM-as-a-Judge

引入另一个能力更强的模型担任裁判（LLM-as-a-Judge），是评估小参数量 LLM 输出质量的常用手段。

```python
judge = LLM(
    model="gemini-3.1-flash-lite", 
    base_url="https://generativelanguage.googleapis.com/v1beta/openai", 
    api_key="MY_API_KEY"
)
```

```python
def judge_scorer(prediction: str, example: dict) -> bool:
    """LLM-as-a-Judge 评分器。"""
    prompt = f"""
Score the response from 0.0 to 1.0.

Expected: {example["expected"]}
Response: {prediction}

Reply with only a single number.
"""
    response = judge.generate([{"role": "user", "content": prompt}])
    score = float(response.content.strip().split()[0])
    return score
```

```python
# 改编自 MMLU Pro 的三个示例
mmlu_pro = Benchmark(
    name="MMLU Pro",
    examples=[
        {
            "task": "Which body cavity contains the pituitary gland?",
            "expected": "the cranial cavity",
        },
        {
            "task": "What is the approximate mean cranial capacity of Homo erectus?",
            "expected": "just under 1000 cc",
        },
        {
            "task": "According to Moore's 'ideal utilitarianism,' the right action is the one that brings about the greatest amount of what?",
            "expected": "good",
        },
    ],
    scorer=judge_scorer,
)
```

```python
# 运行评估
result = Evaluator(create_agent).run(mmlu_pro)
print(result)
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

#### 本章实现小结

本章在第 6 章 Agent 的基础上仅新增了一个 `evaluator.py` 模块，Agent 本身的代码未作任何改动。这种解耦正是设计的关键：在被测系统与评测框架之间划出清晰边界，两侧便可独立演进、互不干扰。

```python
from illustrated_agents.chapters.ch7 import what_we_built; what_we_built
```

#### 下一章预告

接下来我们将进入第 8 章“多 Agent 系统”，探讨多 Agent 协作。

---

> [← 第 6 章 规划与反思](./06-planning-and-reflection.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#07-evaluating-agents) · [术语表](../glossary.md) · [第 8 章 多 Agent 系统 →](./08-multi-agent-systems.md)
