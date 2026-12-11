> [← 第 5 章 工具使用、工具学习与协议](./05-tool-use.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#06-planning-and-reflection) · [术语表](../glossary.md) · [第 7 章 评估 Agent →](./07-evaluating-agents.md)

# 第 6 章 规划与反思

第 3 章介绍了推理型 LLM 及其构建复杂思维链的能力。高阶推理解锁了 Agentic 系统不可或缺的一项核心行为：规划行动，并对执行过程加以反思。

Agent 本质上是多步执行系统，通常需要先规划后续行动序列才能达成目标。假设要求 Agent 为代码库开发某项功能，完成该任务的典型步骤包括：

1. 明确需求
2. 分析现有代码库
3. 设计功能方案
4. 编写代码实现功能
5. 测试新功能
6. 更新文档

要落实上述步骤，Agent 首先必须明确全局任务，并持续追踪当前状态。规划机制既能固化这一执行套路，又能让 Agent 在必要时动态调整计划。毕竟没有计划，Agent 根本无从判断下一步该做什么。

计划中的各个步骤往往需要反复执行，例如每次遇到 Bug 时，Agent 都要重新修改代码并运行测试。迭代循环同样是构成 Agent 的基础要素。因此，初始计划必须保持弹性，一旦计划本身或执行过程受阻便能及时调整。也正因如此，复盘已完成的工作并审视改进空间，直接决定了 Agent 能否真正发挥自主性。规划与反思相辅相成，二者构成的反馈闭环能有效防止系统陷入局部最优。

本章将深入剖析 Agent 的规划与反思机制，探讨如何借助二者统筹多步行动，并在逐步执行的过程中持续优化决策行为。至此，我们将拼上单体 Agent 架构的最后一块核心拼图（图 6-1）。

![规划是单体 Agent 的最后一个核心组件](../site/assets/agai_0601.png)

***图 6-1.** 规划是单体 Agent 的最后一个核心组件*

## 规划

第 3 章探讨了推理与扩展思考如何大幅提升 LLM 的能力上限，并简要提及了一项关键特性：高阶推理使 LLM 能够预先规划自身行为。要让推理型 LLM 高效开展规划，业界已发展出多种成熟方法。

### 任务拆解

规划的第一步是将初始请求拆分为多个子任务。就像本章开头的例子那样，当你要求 Agent 开发某项功能时，它会把这一请求切分成若干更小的可执行任务。这一过程称为*任务拆解*，能帮 Agent 化繁为简。[^1] 图 6-2 展示了推理型 LLM 制定计划的示例，其中每个任务下还可以进一步划分出一组待完成的子任务。

![推理型 LLM 将用户请求转化为结构化的分步计划](../site/assets/agai_0602.png)

***图 6-2.** 推理型 LLM 将用户请求转化为结构化的分步计划*

计划中的任务与子任务还可以标明推理型 LLM 待调用的工具。如图 6-3 所示，Agent 先拟定全局计划，再调用工具逐一处理各项任务或子任务。以向代码库添加新功能为例，Agent 制定了三步计划：第一步是分析现有代码库，通过工具调用检索源码，梳理代码逻辑并提炼核心特性；完成后按需更新计划，再继续推进下一步任务。

![将规划与工具使用相结合：Agent 将目标拆解为多步执行计划](../site/assets/agai_0603.png)

***图 6-3.** 将规划与工具使用相结合：Agent 将目标拆解为多步执行计划*

#### 思维链

要做好任务拆解，除了配备推理型 LLM，另一大关键在于 Prompt 工程。第 3 章曾从推理轨迹（即采样多步“思考”）的视角介绍过几种方案，其中最常用的生成手段便是思维链（CoT）。CoT 的核心是引导 LLM 分步求解问题：既可以在上下文中给出示范样本（少样本 Prompt），也可以直接追加一句“让我们一步一步思考（Let’s think step-by-step）”（零样本 Prompt）。这种逐层推进的推导本质上就是任务拆解：原始请求经由前后依赖的多段推理步骤依次求解（图 6-4），从而将复杂问题转化为环环相扣的推理子步骤。

![CoT 通过提示 LLM“一步一步思考”，在推理步骤中完成任务拆解](../site/assets/agai_0604.png)

***图 6-4.** CoT 通过提示 LLM“一步一步思考”，在推理步骤中完成任务拆解*

CoT 的设计初衷是让模型“出声思考”，借此扩展测试时计算（Test-Time Compute）以提升性能。不过，这套“思考”机制同样可以直接服务于规划环节。例如，要求推理型 LLM 制定计划并在指令末尾加上“一步一步思考”时，模型会先推演解决原始请求所需的各个步骤。以下是 LLM 据此生成最终计划的推理过程：

```python
User: Add a new feature to my existing codebase. Let's think step-by-step.
 
LLM (CoT): 
First, I need to clarify the requirements. What kind of feature is needed?
Second, I should analyze the existing codebase to understand the architecture.
Third, I need to design the feature and make sure nothing is left out.
Fourth, I should implement the feature in the existing codebase but without 
changing its original functionality.
Fifth, I must test the feature thoroughly through unit and integration tests.
Finally, I need to update the documentation to explain how the new feature works.
 
LLM (Plan):
The plan will be as follows:
 
[ ] Clarify requirements
[ ] Analyze the existing codebase
[ ] Design the feature
[ ] Implement the feature
[ ] Test the feature
[ ] Update documentation
```

可见 CoT 十分灵活，不仅能让模型“出声思考”，还可作为通用的任务拆解手段。

自 CoT 提出以来，业界衍生出诸多变体，旨在面向任务拆解构建更高阶的推理过程。例如自洽性（Self-Consistency）与思维树（Tree of Thoughts）等技术[^2]<sup>,</sup>[^3]，会从 LLM 中采样多条 CoT 推理路径并择优录取。如图 6-5 所示，原始任务被拆解为多个“思考”节点（同样可视作子任务），系统再从众多候选分支中筛选出最优组合。

![处理请求的四种方式：常规 Prompt、CoT、自洽性与思维树](../site/assets/agai_0605.png)

***图 6-5.** 处理请求的四种方式：常规 Prompt、CoT、自洽性与思维树*

自洽性同样像 CoT 一样将原始任务拆分为子任务，但会并行采样多条差异化的推理路径，再通过投票选出一致性最高的答案。相比之下，思维树打破了单向线性的 CoT 结构，转而向外探索多条推理分支（每个节点对应一项子任务或一步“思考”）。如第 3 章所述，此时可配合奖励模型，利用束搜索（Beam Search）或蒙特卡洛树搜索（MCTS）等算法寻优。

#### 显式规划

在规划场景中，有一种类似 CoT 的任务拆解技术表现尤为出色，那就是最少到最多（Least-to-Most，LtM）Prompt。[^4] LtM 于 2022 年提出，它在 CoT 的基础上更进一步：先把原问题拆解为一系列子问题，再逐个击破。与 CoT 不同的是，每解决一个子问题，系统都会把它的解答重新输入给 LLM，辅助求解下一个子问题（图 6-6）。

![CoT 生成的是线性推理轨迹，而最少到最多 Prompt 则显式拆解问题并依序求解子问题](../site/assets/agai_0606.png)

***图 6-6.** CoT 生成的是线性推理轨迹，而最少到最多 Prompt 则显式拆解问题并依序求解子问题*

与 CoT Prompt 类似，LtM 先把原问题拆解为一组层层递进的子问题，第二步再按序逐一求解。两者的核心区别在于：LtM 会将前序子问题的答案显式注入后续 Prompt，作为求解下一道子问题的已知条件。

图 6-7 展示了一个更具体的实例。模型没有直接硬解原题，而是分两个阶段执行：

- **问题化简（Problem reduction）**：将原始问题拆解为一组易于处理的子任务。
- **依序求解子问题（Sequentially solve subquestions）**：按顺序逐一求解子任务。每完成一个子任务，就把前一个子问题的题面与答案追加到上下文中。

![在数学应用题上使用最少到最多 Prompt，通过逐步求解子问题得出最终答案](../site/assets/agai_0607.png)

***图 6-7.** 在数学应用题上使用最少到最多 Prompt，通过逐步求解子问题得出最终答案*

要引导模型表现出这种行为，通常会采用少样本 Prompt：向 LLM 提供若干示例，演示如何拆解初始任务并逐一求解。

在规划场景下，还有一种面向任务拆解的零样本方法——规划与求解（Plan-and-Solve）Prompt。[^5] 该方法是零样本 CoT 的直接扩展：不再简单提示“让我们一步一步思考”，而是要求 LLM 先拟定一份计划，再按步骤求解问题（图 6-8）。整个流程分为两步，与我们在第 3 章探讨过的“先思考、后作答”模式颇为相似：

- **面向推理生成的 Prompt（Prompting for reasoning generation）**：引导模型先生成一份计划，再逐步求解问题以落实该计划。
- **答案提取（Answer extraction）**：对上一步的输出加以整理，提取出最终答案。

![在数学题上使用规划与求解 Prompt，规划与执行在同一个推理步骤内完成](../site/assets/agai_0608.png)

***图 6-8.** 在数学题上使用规划与求解 Prompt，规划与执行在同一个推理步骤内完成*

不难发现，上述 Prompt 依然沿用了问答（Q/A）格式。这种写法在 LLM 发展早期十分普遍：早期模型主要围绕文本续写训练，必须借助格式引导才能明确当前任务是回答问题。这类 Prompt 激发出的输出，本质上与如今推理型 LLM 的“思考”过程异曲同工；只不过在普通 LLM 上，这一推导是隐式穿插在正文生成中的，同样行之有效。如今大多数 LLM 已无需繁琐指令或特制 Prompt，就能直接给出相当周密的计划。但如第 3 章所述，模型底层通常仍需使用包含 CoT 或规划推演的语料进行训练，才能真正掌握高效的推理与规划能力。

### 行动序列规划

最少到最多 Prompt 和规划与求解 Prompt 都能将问题拆解为子任务并按序求解。这类方法对单次调用的 LLM 十分奏效，却还不足以支撑需要连续自主行动的 Agent。具体而言，Agent 明确目标（及子目标）后，还需编排出一套行动序列，驱动系统从当前状态逐步迁移至目标状态。这一过程称为*行动序列规划*（Action Sequencing），它不仅要求顶层计划周密，还需要落地步骤足够高效。

以编程 Agent 为例，系统必须决策出最优的行动顺序。倘若跳过阅读现有代码库这一步直接动手写代码，不仅执行效率大打折扣，还极易产生重复造轮子的冗余实现。为减少资源开销并缩短执行耗时，Agent 必须围绕顶层计划编排出一套严谨合理的行动序列。

本节将探讨几种行动序列规划方法，其中的核心要素包括类 CoT 推理以及对行动先后顺序的统筹规划。

理想的 Agent 不仅要能制定计划，还要在逐个攻克子任务的同时动态更新自身状态（图 6-9）。仅靠最少到最多 Prompt 或规划与求解 Prompt 难以胜任这一诉求，我们需要引入更精细的调控机制。

这类技术的核心思路是：Agent 借助底层 LLM 的推理能力，根据前序步骤产生的新信息动态调整计划。这也解释了为什么 Agent 在生成初始计划后，能够自主推进后续行动。

![Agent 中的行动序列规划：Agent 在迭代循环中交替生成思考、行动与观察结果](../site/assets/agai_0609.png)

***图 6-9.** Agent 中的行动序列规划：Agent 在迭代循环中交替生成思考、行动与观察结果*

#### 借助 Prompt 实现推理与行动交替

在前面的例子中，我们分别探讨过如何用 CoT 激发推理能力，以及如何让 LLM 执行行动（如第 5 章讨论过的 Toolformer）。这种推理与行动彼此割裂的状态如图 6-10 所示。

![在 ReAct 出现之前，推理与行动一直被视为两项彼此独立的能力](../site/assets/agai_0610.png)

***图 6-10.** 在 ReAct 出现之前，推理与行动一直被视为两项彼此独立的能力*

然而，推理与行动彼此割裂，会导致 Agent 难以持续迭代。为拟定初始计划并动态更新行动序列，业界普遍采用 ReAct（Reason and Act，推理与行动）框架[^6]。CoT 将推理耦合在单次规划内部，而 ReAct 则将推理与规划解耦：一方面借鉴 CoT 完成思考推导，另一方面借助工具调用执行外部动作。如图 6-11 所示，ReAct 将推理过程与具体任务动作交替穿插，构建出“边想边做”的闭环迭代，由此催生出第一代真正支撑 AI Agent 自主运行的系统架构。

![ReAct 将推理与行动融为一体，使 LLM 能够生成推理轨迹、执行行动并观察结果](../site/assets/agai_0611.png)

***图 6-11.** ReAct 将推理与行动融为一体，使 LLM 能够生成推理轨迹、执行行动并观察结果*

推理与行动交替进行，构成了一个反馈闭环，让模型在*思考*—*行动*—*观察结果*的流程中不断循环。在每一轮循环中，系统都会要求模型将文本输出拆分为三个部分：

- **思考（Thought）**：针对当前局面的推理步骤
- **行动（Action）**：待执行的一组操作（例如调用工具）
- **观察结果（Observation）**：针对行动执行结果的推理步骤

具体做法是通过 Prompt 指示模型按这三个独立部分输出内容（图 6-12）。注意，实践中通常会附上包含“思考、行动、观察结果”完整循环的少样本示例，确保 LLM 严格遵循预期格式。

![只要模型具备较强的指令遵循能力，直接通过 Prompt 就能启用 ReAct](../site/assets/agai_0612.png)

***图 6-12.** 只要模型具备较强的指令遵循能力，直接通过 Prompt 就能启用 ReAct*

这类 Prompt 是 ReAct Agent 的核心机制，负责引导 LLM 进入“思考—行动—观察结果”的循环模式（图 6-13）。在思考与观察结果的持续交替中，LLM 得以规划下一步行动、检验执行输出并按需纠偏；一旦达成预设目标，模型便主动终止循环。

理论上，ReAct Agent 可以连续运行数百轮循环；但当上下文窗口趋于饱和时，系统仍须留存前序步骤与执行结果，才能保障任务顺利推进。因此，面对动辄跨越数十乃至上百步的长程任务，记忆组件不可或缺，第 4 章探讨的上下文工程更是其中的重中之重。

![基于 ReAct 框架的两轮 THOUGHT/ACTION/OBSERVATION 循环](../site/assets/agai_0613.png)

***图 6-13.** 基于 ReAct 框架的两轮 THOUGHT/ACTION/OBSERVATION 循环*

为直观展示 ReAct 的运行机制，同时补齐让 `TinyAgent` 具备完整自主性的最后一块拼图，下面动手编写代码实现。ReAct 的核心在于通过精细的 Prompt 设计，将 LLM 的输出约束到 `THOUGHT`（思考）、`ACTION`（行动）与 `OBSERVATION`（观察结果）的循环轨道上。为此，先构建 `ReAct` 类，作为接入 `TinyAgent` 的首个规划器：

```python
import re
from illustrated_agents.chapters.ch2 import Response
 
class ReAct:
    """ReAct 模块。"""
 
    def __init__(self, max_steps: int = 10):
        """初始化 ReAct 模块。
 
        参数:
            max_steps: 允许执行的最大 ReAct 步数。
        """
        self.max_steps = max_steps
 
    @property
    def prompt(self) -> str:
        return """
# ReAct (Reason and Act)
 
You are a ReAct agent that performs exactly ONE step per turn.
 
## ReAct Format
 
You use the following format for each step:
 
THOUGHT: [Your reasoning about what to do next]
ACTION:
{
    "tool": "a_tool_name",
    "kwargs": {"param": "value"},
}
 
An observation will be provided after each action. You do not generate the 
observation yourself.
 
## ReAct Completion
 
To provide the final answer to the task, use an action blob with "tool": 
"final_answer" tool. 
It is the only way to complete the task, else you will be stuck on a loop. 
So your final output should look like this:
 
ACTION:
{
    "tool": "final_answer",
    "kwargs": "insert your final answer here"
}
 
Use the `final_answer` tool when you are completely done with all subtasks and 
have the final answer ready.
You can also use `final_answer` to directly reply to a user's question without 
using any other tools.
 
"""
 
    def parse(self, response: Response) -> Response:
        """将 ReAct 格式的响应解析为 THOUGHT 与 ACTION 两部分。"""
        text = response.content
 
        # 各段落对应的正则表达式模式
        patterns = {
            "THOUGHT": r"THOUGHT:\s*(.+?)(?=ACTION:|OBSERVATION:|$)",
            "ACTION": r"ACTION:\s*(.+?)(?=THOUGHT:|OBSERVATION:|$)",
        }
 
        # 使用正则表达式提取各个段落
        result = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, text, re.DOTALL)
            result[key] = match.group(1).strip() if match else ""
 
        # 更新 Response 对象，仅保留提取出的行动内容
        response.content = result["ACTION"]
        response.reasoning = result["THOUGHT"]
        return response
```

代码篇幅看似不短，但 `ReAct` 类底层其实只做了三件事：

1. `max_steps` 参数决定了 `TinyAgent` 在自主执行过程中最多允许运行多少步。Agent 依然可以提前主动结束，但这一上限能防止它陷入死循环。
2. `.prompt` 属性的用法与 `Tools` 类如出一辙，负责向模型提供充足的上下文，说明如何按 ReAct 模式运行。它具体规定了 ReAct 的输出格式（`## ReAct Format`）以及提交最终答案的方式（`## ReAct Completion`）。注意，这里的 ReAct 实现假定行动通过第 5 章的 `Tools` 类触发，而非 `NativeTools` 类。
3. `.parse` 方法负责将 `THOUGHT`/`ACTION` 文本段落拆解为独立字段，分别填入 `Response.reasoning` 与 `Response.content`。回想第 5 章的内容：由于 `Tools` 类采用基于 Prompt 的工具调用而非原生工具调用，它默认从 `Response.content` 字段读取工具调用信息。

定义好 `ReAct` 类后，接下来将其接入 `TinyAgent`，组装出完整的自主 Agent。赋予 Agent 完全自主性的最核心机制，说穿了其实就是一个 `for` 循环！纵观当下能力各异的现代 Agent，底层运行逻辑归根结底都是在循环调用 LLM，直至模型自行决定退出循环。

借助 ReAct 框架，我们将 `for` 循环规范为 `THOUGHT`、`ACTION`、`OBSERVATION` 三步结构，确保模型既有明确目标，又有清晰的执行路径。将其集成至 `TinyAgent` 主要涉及三处改动：

- 将 ReAct 指令拼入 System Prompt。
- 在 `.run` 方法中加入*自主运行*循环。
- 将 LLM 的响应解析为 `THOUGHT` 与 `ACTION` 两部分。

更新后的 `TinyAgent` 代码如下所示（新增代码已做高亮标示）：

```python
from illustrated_agents.chapters.ch2 import Response, Trajectory
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import Tools
 
 
class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""
 
    def __init__(self, llm: LLM, memory: Memory, tools: Tools, planner: ReAct):
        self.llm = llm
        self.memory = memory
        self.tools = tools
        self.planner = planner
 
        self.trajectory = Trajectory()
 
        # 组装包含所有组件的 System Prompt
        system_prompt = "You are a helpful assistant.\n\n"
        system_prompt += self.planner.prompt
        system_prompt += self.tools.prompt
        self.memory.add("system", system_prompt)
 
    def run(self, task: str) -> str:
        """让 Agent 执行指定任务。"""
        self.memory.add("user", task)
        self.trajectory.initialize(task)
 
        # *自主运行*循环
        for step in range(self.planner.max_steps):
            result = self._step()
            if result is not None:
                return result
 
       return "Max steps reached without completion."
 
    def _step(self) -> str | None:
        """执行单个步骤。"""
        # THOUGHT：生成响应并存入记忆
        response = self.llm.generate(
            self.memory.get_messages(), tools=self.tools.schemas
        )
        self.memory.add(
            "assistant", response.content, tool_call=response.tool_call
        )
 
        # 解析工具调用
        response = self.planner.parse(response)
        response = self.tools.parse(response)
 
        # ANSWER：停止机制
        if self.tools.is_done(response):
            self.trajectory.add(response)
            return response.content
 
        return self._execute_action(response)
 
    def _execute_action(self, response: Response) -> None:
        """执行工具行动。"""
 
        # ACTION：执行工具
        result = self.tools.execute(response)
 
        # OBSERVATION：将工具执行结果存入记忆并记录
        role, observation = self.tools.observation(result)
        self.memory.add(role, observation)
        self.trajectory.add(response, observation)
 
        return None
```

我们特意标出了新增代码，由此不难看出：从支持工具调用的 LLM 跨越到自主 Agent，所需改动其实微乎其微。

现在来测试一下这个 Agent，让它组合使用多个工具来回答问题。我们从简单的算术入手，为它配备加法（`add`）、乘法（`multiply`）和减法（`subtract`）三个工具：

```python
from illustrated_agents.chapters.ch2 import LLM
from illustrated_agents.toolbox import add, multiply, subtract
 
# Gemma 3 12B（不支持原生思考或原生工具调用）
llm = LLM(model="gemma3:12b")
 
# 工具
tools = Tools()
tools.add_tool("add", add, "add(a: str, b: str)")
tools.add_tool("subtract", subtract, "subtract(a: str, b: str)")
tools.add_tool("multiply", multiply, "multiply(a: str, b: str)")
 
# 记忆
memory = Memory()
 
# ReAct 规划器
react = ReAct(max_steps=10)
 
# 创建 Agent
agent = TinyAgent(llm=llm, tools=tools, memory=memory, planner=react)
 
# 需要推理的多步任务
agent.run("What is (4.6 + 6.685) x 4, and then subtract 3.14 from the result?")
```

运行结果如下：

```python
'42.0'
```

完全正确！

虽然答案算对了，但我们更关心 Agent 的完整轨迹（Trajectory）：它有没有按顺序逐个调用工具，并在算出答案后主动停止？把轨迹打印出来一探究竟：

```python
print(agent.trajectory.runs)
```

输出如下：

```python
[
    {
        'query': 'What is (4.6 + 6.685) x 4, and then subtract 3.14 
        from the result?',
        'steps': [
            Step(
                thought='First, I need to add 4.6 and 6.685. 
                Then, I need to multiply the result by 4. 
                Finally, I need to subtract 3.14 from that final result.',
                action={'tool': 'add', 'kwargs': {'a': '4.6', 'b': '6.685'}},
                observation='OBSERVATION: 11.285',
                answer=None,
                metadata=None
            ),
            Step(
                thought="Now that I've added 4.6 and 6.685, which resulted in 
                11.285, I need to multiply this by 4.",
                action={
                  'tool': 'multiply', 
                  'kwargs': {'a': '11.285', 'b': '4'},
    },
                observation='OBSERVATION: 45.14',
                answer=None,
                metadata=None
            ),
            Step(
                thought='I have now multiplied 11.285 by 4, obtaining 45.14. 
                The final step is to subtract 3.14 from this result.',
                action={
                  'tool': 'subtract', 'kwargs': {'a': '45.14', 'b': '3.14'}
                  },
                  observation='OBSERVATION: 42.0',
                  answer=None,
                  metadata=None
              ),
              Step(
                  thought="I've completed all the necessary calculations. 
                  I added 4.6 and 6.685, multiplied the result by 4, and then 
                  subtracted 3.14. The final answer is 42.0.",
                  action=None,
                  observation=None,
                  answer='42.0',
                  metadata=None
              )
          ]
      }
  ]
```

从轨迹可以看出，Agent 一共执行了四步：

- **add**：Agent 在第一轮 `THOUGHT` 字段中就已经拟好了完整的执行计划，第一步便是将两个数相加。
- **multiply**：回顾上一步的计算结果，继续推进下一步乘法。
- **subtract**：回顾上一步的计算结果，继续推进下一步减法。
- **返回最终答案（Returned the final answer）**：Agent 确认所有必要计算均已完成，于是调用 `final_answer` 工具返回最终结果。

引入 ReAct 框架后，我们便集齐了构建自主系统、支撑其独立采取行动的全部核心组件：

- **推理型 LLM（Reasoning LLM）**：充当 Agent 的大脑，具备高阶决策与规划能力
- **工具（Tools）**：用于与 Agent 所处的环境交互
- **记忆（Memory）**：防止 LLM 遗忘先前的行动与观察结果
- **规划（Planning）**：通过任务拆解制定计划，并借助 ReAct 等框架驱动自主行为

将上述组件整合到同一套系统中，并赋予其持续循环运行的能力（例如外层套一个 `while` 循环或 `for` 循环），一个完整的 Agent 便宣告成型。图 6-14 直观呈现了该系统的整体架构，并给出了各核心模块的构建示例。

![行动序列规划使 LLM 能够围绕问题持续迭代，直至圆满解决](../site/assets/agai_0614.png)

***图 6-14.** 行动序列规划使 LLM 能够围绕问题持续迭代，直至圆满解决*

第 5 章介绍的工具调用还局限于单轮交互，而 ReAct 这类框架将其升级为多轮交互流程，让 Agent 得以充分联动记忆、工具与规划三大能力。

#### 借助监督微调实现推理与行动交替

类 ReAct 框架在行动序列规划中应用广泛。但正如工具一章所言，Prompt 工程只是调控 LLM 行为的起点。像 ReAct 这类纯靠 Prompt 驱动的方案，往往必须在上下文中塞入少样本示例才能稳住输出格式，既额外消耗上下文 Token，又难以一次调优到位。为此，FireAct 率先提出利用 ReAct 轨迹数据微调模型，将 ReAct 范式直接内化到小参数量 LLM 的权重之中[^7]。该方法思路简洁，主要分为两步。

第一步，调用 LLM（GPT-4）针对多个数据集中的问题生成不同类型的轨迹（如 CoT 与 ReAct）。背后的核心逻辑在于不同问题适用不同的求解策略：无需 Agentic 行为的简单问题只靠类 CoT 推理即可解答，而涉及多轮交互的问题则需借助 ReAct 框架求解。如图 6-15 所示，各类问题分别套用不同的 Prompt 模板来生成轨迹，涵盖 CoT、ReAct 以及 Reflexion（在循环中引入反馈机制的 ReAct 扩展框架）[^8]。例如，经由 ReAct 生成的轨迹包含连续交替的思考、行动与观察结果，并以最终答案收尾。

![仅保留正确结果，基于 ReAct 轨迹开展监督微调（SFT）](../site/assets/agai_0615.png)

***图 6-15.** 仅保留正确结果，基于 ReAct 轨迹开展监督微调（SFT）*

生成的轨迹随后作为训练语料，用于微调参数量更小的语言模型。微调前，所有轨迹需统一转换为标准的 ReAct 格式：例如 CoT 会被改写为单轮 ReAct 轨迹，其中“思考”对应中间推理步骤，“行动”直接输出最终答案；由于仅执行单轮，因此不含“观察结果”。格式对齐后，这批数据便可用于微调小模型（Llama 2）。作者对比了全量微调与低秩适配（LoRA，仅更新极少部分参数）两种方案[^9]。实验表明，基于轨迹微调的效果优于纯靠 Prompt 驱动的 ReAct 框架；更关键的是，推理阶段无需再塞入少样本示例来引导 ReAct 循环，既提升了推理效率，又避免了无谓消耗上下文窗口。

#### 借助强化学习实现推理与行动交替

如第 5 章所述，SFT 的一大局限在于 LLM 只是在模仿示范数据，而非从交互经验中自适应演进；由于缺乏主动探索环境的能力，模型往往只能收敛到次优策略。相比之下，强化学习（RL）能让 LLM 借助反馈信号持续打磨策略，突破单纯的行为模仿。模型执行动作后获取奖励，并在试错中不断迭代策略，从而主动探索外部环境。

从 RL 视角改造 ReAct 的代表性工作是基于探索的轨迹优化（Exploration-based Trajectory Optimization，ETO）[^10]。与 FireAct 不同，ETO 利用 RL 激励 LLM 主动探索并优化轨迹，而非机械模仿既有样本。ETO 同样分为两步。

第一步，作者使用 ReAct 数据对 LLM（Llama-2-7B Chat）做 SFT，[^11] 训练出一个具备基础规划能力的基座 Agent。所用数据集涵盖需要多步规划与连续行动的任务，例如 ALFWorld——这是一个模拟日常家居场景的纯文本环境，要求 Agent 完成诸如“*把番茄洗净并放到台面上*”或“*借着台灯查看闹钟*”之类的具体任务。

下面是一段直接取自 ALFWorld 的完整交互与行动示例：

```python
You are in the middle of a room. Looking quickly around you, you see a safe 1, 
a shelf 4, a drawer 2, a bed 1, a drawer 1, a shelf 5, a shelf 2, a sidetable 2, 
a shelf 3, a drawer 3, a shelf 1, a sidetable 1, a desk 1, and a garbagecan 1. 
 
Your task is to: examine an alarmclock with the desklamp. 
 
> go to desk 1
You arrive at loc 8. On the desk 1, you see a pen 1, a bowl 1, a alarmclock 2, 
a pencil 2, a pencil 3, a creditcard 3, a book 1, a alarmclock 3, a keychain 3, 
and a book 2.
 
> take alarmclock 2 from desk 1
You pick up the alarmclock 2 from the desk 1.
 
> go to sidetable 2
You arrive at loc 1. On the sidetable 2, you see a desklamp 1, and 
an alarmclock 1.
 
> use desklamp 1
You won!
```

如图 6-16 所示，初始模型使用成功的 ReAct 轨迹（包含任务描述及对应的 ReAct 执行过程，见上例）做微调。作者把这一 SFT 阶段称为行为克隆（Behavior Cloning），因为该技术旨在引导 LLM 模仿数据中呈现的行为，而非让它自行摸索出正确答案。正因如此，在这一语境下 SFT 也常被称为模仿学习（Imitation Learning）。

第二步是交替执行探索与训练的迭代流程（图 6-17）。探索阶段，基座 Agent 与环境交互并尝试求解给定任务；系统从新生成的 ReAct 轨迹中提取失败样本，再与同任务下预先收集的成功轨迹组装成正负样本对。训练阶段，采用直接偏好优化（DPO）算法在这些成对轨迹上进一步微调 LLM[^12]，拉高成功轨迹的生成概率、压低失败轨迹的生成概率。换言之，Agent 通过对比成败轨迹之间的差异信息来持续更新策略。

![SFT 让模型学会模仿训练数据中展示的行为](../site/assets/agai_0616.png)

***图 6-16.** SFT 让模型学会模仿训练数据中展示的行为*

![ETO 中 RL 的两个阶段：探索与优化](../site/assets/agai_0617.png)

***图 6-17.** ETO 中 RL 的两个阶段：探索与优化*

前文已多次印证，“先 SFT、后 RL”是一套极为高效的模型训练范式：先以 SFT 打底，让 LLM 掌握规范的行为模式与输出格式；再依托 RL 的探索与利用（Exploration and Exploitation）机制自主试错、持续拔高能力上限。

引入 SFT 或 RL（乃至二者结合）的一大收益，在于彻底摆脱了对 ReAct Prompt 的依赖。此前我们依靠特定的 Prompt 模板（`THOUGHT`/`ACTION`/`OBSERVATION`）拼装出类 ReAct 行为；尽管凭借 LLM 出色的指令遵循能力可以跑通这套结构，但该方案相当脆弱，还会占用可观的 System Prompt 篇幅。通过训练让模型原生具备这项能力才是治本之策。得益于前面搭好的基础组件，接下来可以直接调用新一代 LLM（以 Gemma 4 为代表）的原生 ReAct 能力。

第一步是挑选一个真正支持原生推理与原生工具调用的模型。我们在前几章一直使用的是 Gemma 4 E4B，这里继续选用它：

```python
from illustrated_agents.chapters.ch2 import LLM
 
# Gemma 4 E4B（支持原生思考与原生工具调用）
llm = LLM(model="gemma4:e4b", think=True)
```

此前我们实现的循环包含以下三个环节：

- **THOUGHT**：针对当前局面的推理步骤
- **ACTION**：待执行的单个操作（例如调用工具）
- **OBSERVATION**：生成的观察结果（通常为工具的输出）

但在引入原生工具调用后，就不再需要显式的 `ACTION` 段落；在引入原生推理后，也不再需要显式的 `THOUGHT` 段落。我们可以将原有实现分别替换为以下机制：

- **THOUGHT**：替换为 `Response.reasoning` 与 `NativeReAct`
- **ACTION**：替换为 `Response.tool_call` 与 `NativeTools`
- **OBSERVATION**：替换为通过 `Response.observation` 将工具输出写入记忆（对应消息角色为 `tool`）

前面已经实现了 `NativeTools`，这里只需再编写一个 `NativeReAct` 类。该类实质上剔除了原有 `ReAct` 类中的全部附加逻辑：既然模型原生支持工具调用与推理，就无需再维护专属的 ReAct Prompt，也省去了按 `THOUGHT`/`ACTION`/`OBSERVATION` 解析文本的步骤，只需限定最大执行步数即可：

```python
from illustrated_agents.chapters.ch6 import ReAct
 
class NativeReAct(ReAct):
    """使用 LLM 原生推理替代文本解析的 ReAct 模块。"""
 
    @property
    def prompt(self) -> str:
        return ""
 
    def parse(self, response):
        return response
```

余下的核心逻辑就是一个 `for` 循环，在每一步直接启用模型的原生推理与原生工具调用。LLM 会自主决定何时调用何种工具，直至不再发起工具调用时退出循环。由于模型在 SFT 与 RL 阶段已针对 ReAct 范式做过专门训练，这套执行逻辑早已内化于模型权重中。

这意味着模型在每一步都可以自由选择执行以下哪种操作：

- **推理（Reasoning）**：结果保存在 `Response.reasoning` 中
- **工具调用（Tool calling）**：结果保存在 `Response.tool_call` 中
- **给出最终答案（Providing a final answer）**：结果保存在 `Response.content` 中

所需组件已经全部就绪，下面直接通过示例来演示：

```python
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import NativeTools
from illustrated_agents.chapters.ch6 import TinyAgent
from illustrated_agents.toolbox import add, multiply, subtract
 
# 注册工具
tools = NativeTools()
tools.add_tool("add", add, "add(a: str, b: str)")
tools.add_tool("subtract", subtract, "subtract(a: str, b: str)")
tools.add_tool("multiply", multiply, "multiply(a: str, b: str)")
 
# 记忆
memory = Memory()
 
# ReAct 规划器
react = NativeReAct(max_steps=10)
 
# 创建 Agent
agent = TinyAgent(llm=llm, tools=tools, memory=memory, planner=react)
 
# 需要推理的多步任务
agent.run("What is (4.6 + 6.685) x 4, and then subtract 3.14 from the result?")
```

运行结果如下：

```python
'The result is 42.0.'
```

结果依旧准确无误，此时 `TinyAgent` 已能以原生模式运行 ReAct。下面打印完整轨迹，查看底层的实际执行过程：

```python
for index, step in enumerate(agent.trajectory.runs[0]["steps"]):
    print(f"-- Step {index+1} ---")
    if step.action:
        print(f"Tool: {step.action}")
    else:
        print(f"Answer: {step.answer}")
```

输出如下：

```python
[
  {
       'query': 
'What is (4.6 + 6.685) x 4, and then subtract 3.14 
from the result?',
      'steps': [
           Step(
              thought='1.  Calculate `(4.6 + 6.685)`.\n
2. Multiply the result of step 1 by `4`.\n3.  
Subtract `3.14` from the result of step 2.
...
Since I cannot execute all steps at once, 
I must start with the first step.',
                action={'tool': 'add', 'kwargs': {'a': '4.6', 'b': '6.685'}},
                observation='11.285',
                 answer=None,
                 metadata=None
             ),
             Step(
                 thought='',
                action={
                  'tool': 'multiply', 
                  'kwargs': {'a': '11.285', 'b': '4'}
    },
                observation='45.14',
                answer=None,
                metadata=None
             ),
            Step(
                    thought='',
                action={
                   'tool': 'subtract', 
                   'kwargs': {'a': '45.14', 'b': '3.14'}
     },
                observation='42.0',
                answer=None,
                metadata=None
             ),
             Step(
                 thought='...
Since all calculations have been performed and the final result is available,
I can now answer the user\'s question with the final value.',
                action=None,
                observation=None,
                answer='The result is 42.0.',
                 metadata={
                   'model': 'gemma4:e4b', 'prompt_tokens': 325,
                   'completion_tokens': 267
                    }
          )
          ]
      }
]
```

仔细观察这几步，你会发现它与先前的 ReAct 循环如出一辙：

- **第 1 步（Step 1）**：推理、调用工具（`add`）并获取观察结果
- **第 2 步（Step 2）**：调用工具（`multiply`）并获取观察结果
- **第 3 步（Step 3）**：调用工具（`subtract`）并获取观察结果
- **第 4 步（Step 4）**：推理并给出*最终答案*

尽管整体结构与 `THOUGHT`/`OBSERVATION`/`ACTION` 循环类似，但它在中间连续调用工具时省去了显式推理步骤。不同 LLM 的具体行为习惯各有差异，但归根结底都逃不出这类循环范式。

> **专栏：本章构建成果**
>
> ```text
> TinyAgent/
> ├── agent.py ← 已更新（用 for 循环实现自主运行！）
> ├── llm.py
> ├── memory.py
> ├── planning.py  ← 新增（加入 ReAct 框架）
> ├── toolbox.py
> ├── tools.py
> └── trajectory.py
> ```

至此，`TinyAgent` 的核心底座已全部搭建完毕。先从基于 Prompt 的方案入手，再过渡到模型原生能力，有助于彻底厘清 Agent 的底层运行机理；倘若一开始就直接调用原生接口，内部诸多机制难免沦为难以窥探的黑盒。

## 持续自我改进的 Agent

随着 AI Agent 不断演进，系统不再单纯依赖离线训练或外部奖励模型来提升性能，而是越来越多地借助自生成的反馈闭环，在执行动作的同时持续自我调优。反馈机制既能防止 Agent 陷入局部最优，又能为探索更优解提供有效线索。但在工程实践中，不同反馈信号的含金量参差不齐；况且 LLM 在推理阶段参数固定不变，要在运行时实现持续自我改进绝非易事。本节将探讨 AI Agent 在与环境交互的过程中，如何审视自身行为并实现持续改进。

### 反思

Agent 从环境获取的反馈通常有别于过程反馈。环境反馈直接与具体动作绑定：“*执行 X（行动）时，环境返回 Y（反馈）。*”而本节探讨的反馈通常称为“反思”，强调其本质上属于模型内部的内省机制：由 LLM 批判性地审视自身的输出结果与推导过程，通过复盘过往失误汲取经验。当然，这种内省机制同样可以与外部反馈源协同工作。

本节介绍的方法均基于 Prompt 技术构建，因此实现起来相对直观。

#### Self-Refine

Self-Refine（自我精炼）是一套简洁优雅的反馈驱动 Prompt 框架[^13]，由 LLM 自行生成反馈并迭代打磨输出结果。其核心思路十分直观：让 LLM 兼任审稿人，在多轮修改中逐步完善答案，恰如人类写作时“先出初稿、再反复润色”的思维习惯。

在该框架中，LLM 先生成一份初始答案，随后审视并挑出自身输出中的不足（反馈阶段）；接着基于这一步反思，修改并完善答案（精炼阶段）。如此往复循环，直至达到停止条件（例如达到预设步数上限，或触发由 LLM 判定的终止机制）。图 6-18 展示了“反馈”与“精炼”交替推进的循环流程。

![Self-Refine 的核心步骤：由同一个 LLM 持续打磨自己生成的输出](../site/assets/agai_0618.png)

***图 6-18.** Self-Refine 的核心步骤：由同一个 LLM 持续打磨自己生成的输出*

初始输出、反馈意见以及精炼后的输出全部出自同一个 LLM，*Self-Refine* 因此得名。图 6-19 展示了原论文中的一个示例：生成初始输出后，模型进入“先给出反馈、再输出修订版”的迭代循环。

![Self-Refine 论文中的示例：LLM 从一段初始生成结果出发，持续迭代修改并完善内容](../site/assets/agai_0619.png)

***图 6-19.** Self-Refine 论文中的示例：LLM 从一段初始生成结果出发，持续迭代修改并完善内容*

不难发现，Self-Refine 完全围绕单体 LLM 润色自身文本输出而设计，尚未延伸至 Agentic 系统。下文将探讨 ReAct 如何引入类似的反馈机制来优化 Agentic 轨迹。

#### Reflexion

为了向 Agent 注入反思能力，Reflexion 做出了更为深入且成效显著的探索。[^14] 在这套 Prompt 框架中，Agent 会结合内部与外部反馈，用自然语言对先前的任务执行过程展开反思。作者在框架中设计了三个核心角色：

- **执行器 LLM（Actor LLM）**：基于 ReAct 范式运行的 LLM，负责根据观察结果与轨迹数据执行具体行动，可视为 Agent 的主“大脑”。
- **评估器 LLM（Evaluator LLM）**：负责评估当前轨迹以及执行器 LLM 生成结果的质量。
- **自我反思 LLM（Self-Reflection LLM）**：结合完整轨迹（含评估器 LLM 的输出），生成更加细致、有针对性的反馈建议。

如图 6-20 所示，执行器 LLM 基于 ReAct Agent 构建，负责将初始任务转化为具体动作并与环境交互，期间产生的观察结果全部计入完整轨迹。随后，评估器 LLM 围绕“*执行器 LLM 做得怎么样？*”对轨迹表现进行评判，输出一个标量奖励值。最后，当前轨迹连同该奖励值一并传入自我反思 LLM，由其复盘成败得失并提炼出反思总结，供执行器 LLM 在下一轮尝试中参考。

这一循环持续推进，直到评估器 LLM 认定执行器 LLM 给出的答案准确无误为止。

这三个 LLM 各司其职，分别承担了执行行动（执行器）、判定终止（评估器）与提供反思反馈（自我反思器）的关键职责。串联起三者的是不同形态的记忆机制：当前执行轨迹保存在短期记忆（会话记忆）中，而从历次轨迹中提炼出的反思经验则沉淀到长期记忆里。

![Reflexion 流程通过三个独立的 LLM 角色（执行器、评估器、自我反思）持续迭代优化行动](../site/assets/agai_0620.png)

***图 6-20.** Reflexion 流程通过三个独立的 LLM 角色（执行器、评估器、自我反思）持续迭代优化行动*

上述组件协同工作，使 Reflexion Agent 能够用自然语言对轨迹中的观察结果展开反思，并将这些经验保存在情景记忆中，指导后续尝试做出更优决策。

借助 Self-Refine 与 Reflexion，开发者可以快速为 Agent 赋予基础的反思能力。业界还有不少思路相近的 Prompt 方案，例如 CRITIC[^15]：模型先生成初始输出，再调用搜索引擎等外部工具查证补充信息，据此修正原有答案。可见，反馈机制是反思型 Agent 的核心支柱；而正如 Reflexion 框架所示，反馈信号既可源自模型内部自省，也可取自外部环境交互。

不过，与前文介绍的各类 Prompt 方案一样，这类方法仅靠上下文指令引导 Agent 模拟特定行为，并未将反思能力真正写入模型参数。下文将探讨如何通过模型微调，把反思机制内化为 Agent 的原生本能。

### 自我改进

行为反思只是 Agent 迈向持续自我演进的第一步。仅靠 Prompt 层面的启发式引导还远远不够，真正实现持续进化离不开更底层的机制变革。研究表明，在构建集反思、推理与任务生成于一体的自驱闭环时，引入 RL 能在极少依赖人工标注数据的前提下，释放出近乎无上限的自我提升潜力。

早期研究已开始探索多轮试错与策略更新，以此模拟或应用 RL 机制，例如引入额外内省步骤来迭代优化输出的 RISE[^16]。近期的 R-Zero 与测试时强化学习（Test-Time Reinforcement Learning，TTRL）等方案则更进一步：由模型自产训练数据，并在审视与修正自身输出的过程中借助 RL 持续演进。下文将具体剖析这类方法如何利用 RL 实现持续自我进化。

#### 测试阶段强化学习

想要构建能广泛泛化到新场景的 Agentic 轨迹标注数据，不仅难度极高，而且耗费大量人力，成本高昂。这也促使业界探索如何让 LLM 自主学习，而非纯粹依赖标注数据引路。自我博弈（Self-Play）与自主积累经验本就是 RL 的核心思想，但以往通常仍需收集监督数据（如“问题 / 推理过程 / 答案”三元组），而在复杂的大规模真实场景中，这类数据极难获取。这成了制约 LLM 自我改进的一大瓶颈。

TTRL 框架提出在测试阶段利用 RL 动态更新模型[^17]。借此，模型在推理期不再是参数冻结的静态系统，而是能在与环境交互时边执行边学习，全程无需人工监督数据。不同于依赖外挂记忆模块留存经验的方案，TTRL 直接通过 RL 更新模型权重。

TTRL 的执行流程共分四步。第一步，针对给定请求做重复采样，生成多个候选输出。作者将温度系数设为 0.6，对每个请求生成 16 条响应，确保候选结果之间具备足够的差异度；实验涵盖了多个主流模型家族，包括 Qwen（如 Qwen2.5-7B）、LLaMA（如 LLaMA-3.1-8B-Instruct）、Mistral（如 Mistral-8b-Instruct-2410）以及 DeepSeek（如 DeepSeek-R1-LLaMa-8B）。第二步，采用多数投票策略，从 16 条生成输出中选出最优答案。第三步，根据每条输出与投票胜出答案的一致性计算奖励值。第四步，将算出的奖励作为群组相对策略优化（GRPO）这一 RL 算法的训练信号，让模型在与环境交互的过程中自我提升。图 6-21 展示了采样、多数投票与奖励计算的完整流程。

![在 TTRL 中，模型对采样出的多个答案运行 GRPO，并以出现频次最高的答案作为训练监督信号](../site/assets/agai_0621.png)

***图 6-21.** 在 TTRL 中，模型对采样出的多个答案运行 GRPO，并以出现频次最高的答案作为训练监督信号*

不难发现，前几章其实已分别介绍过上述各个环节：多数投票是扩展测试时计算、提升输出质量的常用策略，而 GRPO 则是带监督 RL 的主流算法。TTRL 将二者巧妙结合，利用自产的奖励信号替代人工标注数据，使模型得以在与环境交互的过程中自主学习。

当然，多数投票在原理上并非万无一失，票数占优的答案未必一定正确。作者指出，RL 的奖励信号本就允许存在一定模糊性：适度的不确定性反而能促使模型继续探索，而非一味利用既有策略，从而防止陷入局部最优。同理，即便多数票选出的答案有误，乃至所有候选预测全数答错，那些偏离多数票的错误输出仍会拿到负奖励。论文将这一现象称为“幸运命中（Lucky Hit）”：尽管奖励的推导基准有误，但施加在这些错误答案上的负向惩罚依然属于有效的“正确”信号（图 6-22）。

![TTRL 中的“幸运命中”：即便出现频次最高的答案本身有误，由此产生的负向奖励依然是有效的正确信号](../site/assets/agai_0622.png)

***图 6-22.** TTRL 中的“幸运命中”：即便出现频次最高的答案本身有误，由此产生的负向奖励依然是有效的正确信号*

得益于这一精巧设计，TTRL 能够在遇到新问题时边推理边微调模型，实现即时自适应。从本质上看，它就是一种聚焦于推理期学习的在线 RL 方法。

#### R-Zero

R-Zero 对“无需标注数据、让推理型 LLM 自主演化”这一思路做了进一步探索。[^18] 该技术引入两个角色各异的独立模型，让它们在相互出题与解题的博弈中协同演化。两个模型均从同一个基座模型初始化而来，分别扮演挑战者（Challenger）与解题者（Solver）。作者在 Qwen3 系列与 Llama-3.1 系列模型上开展了实验。[^19]<sup>,</sup>[^20]

挑战者的职责是构造能难住解题者的合成问题；解题者则与 TTRL 类似，针对问题生成多个候选答案，并通过多数投票选出最优解。在此过程中，系统根据解题者反馈的信号计算奖励，采用 RL（GRPO 算法）训练挑战者。

这一阶段会生成以下几项奖励与惩罚信号：

- **不确定性奖励（Uncertainty reward，取值介于 0 到 1 之间）**：衡量解题者在所有采样答案中稳定得出正确答案的把握程度，本质上取决于解题者的回答与最高频答案一致的比例。这项奖励旨在引导挑战者生成“有难度但仍可解”的问题。
- **重复惩罚（Repetition penalty，取值介于 0 到 1 之间）**：确保挑战者生成多样化的问题；否则它会反复围绕同一道难题打转。
- **格式奖励（Format reward，取值为 0 或 1）**：根据挑战者是否严格将生成的问题包裹在 `<question>` 与 `</question>` 标签之间来发放奖励。
- **综合奖励（Composite reward，取值介于 0 到 1 之间）**：发放给挑战者的最终奖励，由不确定性奖励减去重复惩罚得出，并将下限截断为 0。

在此阶段，系统仅训练挑战者，解题者则冻结参数，只作为微调挑战者时的奖励模型（图 6-23）。

![通过不断向解题者构造高难度问题来训练挑战者，能否难住解题者即为其奖励信号](../site/assets/agai_0623.png)

***图 6-23.** 通过不断向解题者构造高难度问题来训练挑战者，能否难住解题者即为其奖励信号*

挑战者训练完毕后，系统从挑战者中采样一批问题组成数据集，转而训练解题者。每道题都会输入解题者采样多个回答，并根据多数投票结果做难度过滤：如果题目太难（一致的正确回答寥寥无几）或太简单（几乎所有回答都一致正确），就将其剔除。这一筛选步骤把训练重心聚焦在“难度恰到好处”的问题上，显著提升了训练数据的质量。

随后，系统在这批精选出的高难度问题数据集上微调解题者，训练算法同样采用 GRPO。与挑战者相比，解题者的奖励机制大幅简化，只取 0 或 1 两个值：与 TTRL 一样，只要答对就给予可验证奖励 1，答错则为 0。如图 6-24 所示，这一过程要简洁得多，与 TTRL 如出一辙。

![通过解答挑战者生成的难题来训练解题者，能否顺利答对即为其训练监督信号](../site/assets/agai_0624.png)

***图 6-24.** 通过解答挑战者生成的难题来训练解题者，能否顺利答对即为其训练监督信号*

两个阶段结合在一起，便构成了协同演化系统：挑战者不断抛出更难的问题，解题者的解题能力随之水涨船高；反过来，挑战者又必须进一步适应，构思出更具挑战性的新题，如此循环往复。这套机制的精妙之处在于奖励的不对称设计：挑战者获得的是连续奖励（0 到 1 之间的综合不确定性得分），以此激励它生成恰好处在能力边界上的难题；而解题者获得的是二元奖励（0 或 1），以此督促它精准无误地算出答案。这种不对称性让挑战者得以自由探索不同难度区间，同时保证解题者在作答时严谨、确定。图 6-25 展示了挑战者与解题者交替训练的闭环。

![挑战者与解题者交替迭代训练；双方各求制胜，在对抗激励下形成良性博弈](../site/assets/agai_0625.png)

***图 6-25.** 挑战者与解题者交替迭代训练；双方各求制胜，在对抗激励下形成良性博弈*

撰写本书时，TTRL 与 R-Zero 仍属新兴前沿探索，但在构建自进化 Agent 方面已展现出巨大潜力。这类技术有望促成新一轮范式转移：不再局限于“预训练 + SFT + RL”的传统离线流水线，而是将训练重心推向无标注数据与推理运行期。图 6-26 勾勒了从传统“SFT + RL”范式一路演进至测试时训练（Test-Time Training）新范式的技术脉络。

![测试时训练将更多算力向推理期倾斜，便于直接扩展现有模型的能力上限](../site/assets/agai_0626.png)

***图 6-26.** 测试时训练将更多算力向推理期倾斜，便于直接扩展现有模型的能力上限*

## 小结

本章探讨了 LLM 如何预先规划行为，并在计划执行过程中复盘已采取的动作。我们首先介绍了如何利用任务拆解将复杂问题化整为零、逐个击破，并剖析了如何将类 CoT 技术应用于显式规划；随后围绕主流的 ReAct 框架，从 Prompt 工程、SFT 与 RL 三个维度阐述了 Agent 编排并执行行动序列的实现路径。ReAct 补齐了赋予 Agent 自主性的最后一块关键拼图：依托此类循环框架，模型能够自主决策循环推进的步数以及终止时机。

在此基础上，本章进一步探讨了如何引导 Agent 反思自身的行动序列，由此步入持续自我改进的正向循环。无论对单体 LLM 还是 Agent 而言，反思都是防止求解方案与推理路径陷入局部最优的关键机制。最后，我们介绍了一种前沿范式：让 Agent 在与环境交互时边执行边学习。这种测试时训练范式有望将 Agent 的任务性能与泛化能力推向全新高度。

下一章将系统介绍评估 Agent 的各类方法。由于 Agent 的行为模式往往复杂多变，评估 Agent 的难度远高于评估单体 LLM。届时我们将详细探讨评估 Agent 及 Agentic 系统时需要重点关注的维度。

[^1]: Huang, Xu et al. 2024. “Understanding the Planning of LLM Agents: A Survey,” *arXiv,*2402.02716.
[^2]: Wang, Xuezhi et al. 2022. “Self-consistency Improves Chain of Thought Reasoning in Language Models,” *arXiv,*2203.11171.
[^3]: Yao, Shunyu et al. 2023. “Tree of Thoughts: Deliberate Problem Solving with Large Language Models,” *Advances in Neural Information Processing Systems,* 36: 11809-11822.
[^4]: Zhou, Denny et al. 2022. “Least-to-Most Prompting Enables Complex Reasoning in Large Language Models,” *arXiv,*2205.10625.
[^5]: Wang, Lei et al. 2023. “Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning by Large Language Models,” *arXiv,*2305.04091.
[^6]: Yao, Shunyu et al. 2022. “ReAct: Synergizing Reasoning and Acting in Language Models,” *The Eleventh International Conference on Learning Representations*.
[^7]: Chen, Baian et al. 2023. “FireAct: Toward Language Agent Fine-Tuning,” *arXiv,*2310.05915.
[^8]: Shinn, Noah et al. 2023. “Reflexion: Language Agents with Verbal Reinforcement Learning,” *Advances in Neural Information Processing Systems,* 36: 8634-8652.
[^9]: Hu, Edward J. et al. 2022. “LoRA: Low-Rank Adaptation of Large Language Models,” *The Tenth International Conference on Learning Representations*.
[^10]: Song, Yifan et al. 2024. “Trial and Error: Exploration-based Trajectory Optimization for LLM Agents,” *arXiv,*2403.02502.
[^11]: Touvron, Hugo et al. 2023. “Llama 2: Open Foundation and Fine-tuned Chat Models,” *arXiv,*2307.09288.
[^12]: Rafailov, Rafael et al. 2023. “Direct Preference Optimization: Your Language Model Is Secretly a Reward Model,” *Advances in Neural Information Processing Systems,* 36: 53728-53741.
[^13]: Madaan, Aman et al. 2023. “Self-Refine: Iterative Refinement with Self-Feedback,” *Advances in Neural Information Processing Systems,* 36: 46534-46594.
[^14]: Shinn, Noah et al. 2023. “Reflexion: Language Agents with Verbal Reinforcement Learning,” *Advances in Neural Information Processing Systems,* 36: 8634-8652.
[^15]: Gou, Zhibin et al. 2023. “CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing,” *arXiv,*2305.11738.
[^16]: Qu, Yuxiao et al. 2024. “Recursive Introspection: Teaching Language Model Agents How to Self-Improve,” *Advances in Neural Information Processing Systems,* 37: 55249-55285.
[^17]: Zuo, Yuxin et al. 2025. “TTRL: Test-Time Reinforcement Learning,” *arXiv,*2504.16084.
[^18]: Huang, Chengsong et al. 2025. “R-Zero: Self-Evolving Reasoning LLM from Zero Data,” *arXiv,*2508.05004.
[^19]: Yang, An et al. 2025. “Qwen3 Technical Report,” *arXiv,*2505.09388.
[^20]: Dubey, Abhimanyu et al. 2024. “The Llama 3 Herd of Models,” *arXiv*, 2407.

---

## 配套代码与实战 Notebook

### `TinyAgent` 模块化源码（`illustrated_agents`）

#### `ch6.py`（[查看中文注释源码](../code/src/illustrated_agents/chapters/ch6.py) | [GitHub 源码](https://github.com/xiongxuechun/ai-agent-book/blob/main/code/src/illustrated_agents/chapters/ch6.py)）

```python
import re
from illustrated_agents.chapters import ch5
from illustrated_agents.chapters.ch2 import LLM, Response, Trajectory
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import Tools
from illustrated_agents.utils import DiffViewer, CodeAnnotator, ChapterOverview


class ReAct:
    """ReAct 模块。"""

    def __init__(self, max_steps: int = 10):
        """初始化 ReAct 模块。

        参数:
            max_steps: 允许执行的最大 ReAct 步数。
        """
        self.max_steps = max_steps

    @property
    def prompt(self) -> str:
        return """
# ReAct (Reason and Act)

You are a ReAct agent that performs exactly ONE step per turn.

## ReAct Format

You use the following format for each step:

THOUGHT: [Your reasoning about what to do next]
ACTION:
{
    "tool": "a_tool_name",
    "kwargs": {"param": "value"},
}

An observation will be provided after each action. You do not generate the observation yourself.

## ReAct Completion

To provide the final answer to the task, use an action blob with "tool": "final_answer" tool. 
It is the only way to complete the task, else you will be stuck on a loop. 
So your final output should look like this:

ACTION:
{
    "tool": "final_answer",
    "kwargs": "insert your final answer here"
}

Use the `final_answer` tool when you are completely done with all subtasks and have the final answer ready.
You can also use `final_answer` to directly reply to a user's question without using any other tools.

"""

    def parse(self, response: Response) -> Response:
        """将 ReAct 格式的响应解析为 THOUGHT 与 ACTION 两部分。"""
        text = response.content

        # 各段落对应的正则表达式模式
        patterns = {
            "THOUGHT": r"THOUGHT:\s*(.+?)(?=ACTION:|OBSERVATION:|$)",
            "ACTION": r"ACTION:\s*(.+?)(?=THOUGHT:|OBSERVATION:|$)",
        }

        # 使用正则表达式提取各个段落
        result = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, text, re.DOTALL)
            result[key] = match.group(1).strip() if match else ""

        # 更新 Response 对象，仅保留提取出的行动内容
        response.content = result["ACTION"]
        response.reasoning = result["THOUGHT"]
        return response


class NativeReAct(ReAct):
    """使用 LLM 原生推理替代文本解析的 ReAct 模块。"""

    @property
    def prompt(self) -> str:
        return ""

    def parse(self, response: Response) -> Response:
        return response


class PlanAndSolve(ReAct):
    """为 LLM 提供创建与更新自身计划工具的 ReAct 规划器。"""

    def __init__(self, tools: Tools, max_steps: int = 10):
        """初始化 PlanAndSolve 规划器。

        参数:
            tools: 用于挂载 `update_plan` 与 `mark_done` 的工具注册表。
            max_steps: 允许执行的最大 ReAct 步数。
        """
        super().__init__(max_steps)
        self.plan: list[dict] = []

        tools.add_tool(
            "update_plan",
            self.update_plan,
            "Create or overwrite the plan with a list of sub-tasks: update_plan(items: list[str])",
        )
        tools.add_tool(
            "mark_done",
            self.mark_done,
            "Mark a sub-task complete by 1-based index: mark_done(index: int)",
        )

    @property
    def prompt(self) -> str:
        return super().prompt + (
            "\n## Planning\n\n"
            "For non-trivial tasks, call `update_plan` first to outline your approach, "
            "then `mark_done` as you complete each sub-task. Revise the plan with "
            "`update_plan` whenever new information changes what is needed.\n"
        )

    def update_plan(self, items: list[str]) -> str:
        """用新的子任务列表替换当前计划。"""
        self.plan = [{"task": item, "done": False} for item in items]
        return f"Plan updated:\n{self._render()}"

    def mark_done(self, index: int) -> str:
        """按从 1 开始的索引将指定子任务标记为已完成。"""
        self.plan[index - 1]["done"] = True
        return f"Plan:\n{self._render()}"

    def _render(self) -> str:
        return "\n".join(
            f"{'[x]' if item['done'] else '[ ]'} {i + 1}. {item['task']}"
            for i, item in enumerate(self.plan)
        )


class Reflexion:
    """定期审视近期步骤并注入纠偏建议的反思器。"""

    def __init__(self, llm: LLM, interval: int = 3):
        """初始化 Reflexion 反思器。

        参数:
            llm: 用于生成评判反馈的 LLM。
            interval: 每隔 `interval` 步执行一次反思。
        """
        self.llm = llm
        self.interval = interval

    def reflect(self, memory: Memory, step: int) -> None:
        """审视近期步骤，并向记忆中注入一条用于纠偏的用户消息。"""
        if step == 0 or step % self.interval:
            return
        critique = self.llm.generate(
            [
                {
                    "role": "system",
                    "content": "Critique the agent's recent steps and suggest a course correction.",
                },
                *memory.get_messages()[-6:],
            ]
        )
        memory.add("user", f"[Reflection] {critique.content}")


class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""

    def __init__(self, llm: LLM, memory: Memory, tools: Tools, planner: ReAct):
        self.llm = llm
        self.memory = memory
        self.tools = tools
        self.planner = planner

        self.trajectory = Trajectory()

        # 组装包含所有组件的 System Prompt
        system_prompt = "You are a helpful assistant.\n\n"
        system_prompt += self.planner.prompt
        system_prompt += self.tools.prompt
        self.memory.add("system", system_prompt)

    def run(self, task: str) -> str:
        """让 Agent 执行指定任务。"""
        self.memory.add("user", task)
        self.trajectory.initialize(task)

        # *自主运行*循环
        for step in range(self.planner.max_steps):
            result = self._step()
            if result is not None:
                return result

        return "Max steps reached without completion."

    def _step(self) -> str | None:
        """执行单个步骤。"""
        # THOUGHT：生成响应并存入记忆
        response = self.llm.generate(
            self.memory.get_messages(), tools=self.tools.schemas
        )
        self.memory.add(
            "assistant", response.content, tool_call=response.tool_call
        )

        # 解析工具调用
        response = self.planner.parse(response)
        response = self.tools.parse(response)

        # ANSWER：停止机制
        if self.tools.is_done(response):
            self.trajectory.add(response)
            return response.content

        return self._execute_action(response)

    def _execute_action(self, response: Response) -> None:
        """执行工具行动。"""

        # ACTION：执行工具
        result = self.tools.execute(response)

        # OBSERVATION：将工具执行结果存入记忆并记录
        role, observation = self.tools.observation(result)
        self.memory.add(role, observation)
        self.trajectory.add(response, observation)

        return None


what_we_built_native = ChapterOverview(
    [
        ("agent.py", None, ""),
        ("llm.py", None, ""),
        ("memory.py", None, ""),
        ("planning.py", "new", "Added the `NativeReAct` class"),
        ("toolbox.py", None, ""),
        ("tools.py", None, ""),
        ("trajectory.py", None, ""),
    ]
)


what_we_built = ChapterOverview(
    [
        ("agent.py", "updated", "Autonomy with a for-loop and ReAct planner."),
        ("llm.py", None, ""),
        ("memory.py", None, ""),
        ("planning.py", "new", "Added the ReAct (Reason and Act) framework"),
        ("toolbox.py", None, ""),
        ("tools.py", None, ""),
        ("trajectory.py", None, ""),
    ]
)


tinyagents_diff = DiffViewer(
    ch5.TinyAgent, TinyAgent, "ch5.TinyAgent", "ch6.TinyAgent"
)


react_prompt_annotated = CodeAnnotator(
    ReAct.prompt,
    annotations={
        (6, 7): "Main explanation of the ReAct framework.",
        12: "<b>THOUGHT</b> - reasoning about next step.",
        (13, 18): "<b>ACTION</b> - tool call format.",
        19: "<b>OBSERVATION</b> - provided after action.",
        (
            26,
            30,
        ): "<b>ACTION</b> - Final answer format - must be used to complete the task.",
    },
)


react_parse_annotated = CodeAnnotator(
    ReAct.parse,
    annotations={
        (
            6,
            9,
        ): """Extracts the <b>THOUGHT</b> and <b>ACTION</b> sections from the response. 
        Note that we stop at <b>OBSERVATION</b> to avoid hallucinated observations.""",
        (14, 15): """Searches for all matches using regular expressions (regex). 
        The re.DOTALL flag allows . to match newlines and re.IGNORECASE makes the search case-insensitive. 
        If a match is found, it extracts and trims the content; otherwise, it assigns an empty string.""",
    },
)

tinyagent_init_annotated = CodeAnnotator(
    TinyAgent.__init__,
    annotations={
        (
            11,
            12,
        ): "We added the prompt of the ReAct module to the system prompt and follow it up with the tools prompt.",
    },
)

tinyagent_run_annotated = CodeAnnotator(
    TinyAgent.run,
    annotations={
        3: "The initial task is immediately added to memory as a user message so that the Agent can reference it during the loop.",
        (
            7,
            8,
        ): "The `Autonomy` (ReAct) loop where the agent performs steps until completion or max steps reached.",
    },
)

tinyagent_step_annotated = CodeAnnotator(
    TinyAgent._step,
    annotations={
        (4, 5): "A response is generated and added to memory and trajectory.",
        8: "The output needs to be parsed into THOUGHT and ACTION using the ReAct parser.",
        (
            12,
            14,
        ): "We check if the `Response` contains a tool call that signals completion (final_answer). If so, we return the final answer and end the loop. The step is also saved to the trajectory.",
        16: "If the `Response` contains a tool call, execute it.",
    },
)

tinyagent_action_annotated = CodeAnnotator(
    TinyAgent._execute_action,
    annotations={
        5: "The tool call is executed using the `Tools` class which looks up the tool in the registry and calls it.",
        (
            8,
            9,
        ): "The result of the tool execution is stored as an observation in memory. This way, the LLM can reference the observation in the next step.",
        10: "The step is also saved to the trajectory with the observation.",
    },
)
```

### 配套 Jupyter Notebooks

#### `chapter06.ipynb`（[查看中文注释 Notebook](../code/chapter06/chapter06.ipynb) | [在 Colab 中运行](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter06/chapter06.ipynb)）

#### 第 6 章 · 规划

> 借助原生工具调用与推理赋予 `TinyAgent` 自主性

###### **[可选]** - 在 Google Colab 上安装依赖包 <img src="https://upload.wikimedia.org/wikipedia/commons/d/d0/Google_Colaboratory_SVG_Logo.svg" width=100>

如果你在 Google Colab（或其他云端平台）中打开本 Notebook，请**取消注释并运行**以下任一代码块来安装本章所需的依赖。若使用云端模型服务商，只需运行下面这段代码：

```python
# %%capture
# !pip install "git+https://github.com/xiongxuechun/ai-agent-book.git#subdirectory=code"
```

---

💡 **注**：如果你想配合 `ollama` 使用 GPU，请先切换为 GPU 运行时。在 Google Colab 中，依次前往 **Runtime > Change runtime type > Hardware accelerator > GPU > GPU type > T4**。

随后**取消注释**并运行下方代码块：

---

```python
# !apt-get install -y zstd > /dev/null 2>&1 && curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > /dev/null 2>&1 & sleep 3 && ollama pull gemma4:e4b &
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

##### 1 - 选择 LLM - `Gemma 3`

与前几章一样，第一步仍是选定基座 LLM。本 Notebook 将探讨如何为不支持原生工具调用与原生推理的 LLM 赋予自主运行能力，因此全程选用不具备原生工具调用能力的 Gemma 3。

```python
from illustrated_agents.chapters.ch2 import LLM

# Gemma 3 12B（不支持原生思考或原生工具调用）
llm = LLM(model="gemma3:12b")
```

如果你想换用其他部署方式或云端服务，这里也提供了几个本地与云端选项供你尝试：

```python
# # llama.cpp
# llm = LLM(model="gemma-3-12B-it-Q4_K_M", base_url="http://127.0.0.1:8080")

# # LM Studio
# llm = LLM(model="gemma-3-12b-it", base_url="http://127.0.0.1:1234/v1")

# # OpenRouter
# import os
# llm = LLM(model="google/gemma-3-12b-it", base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
```

##### 2 - 引入**自主性（`Autonomy`）**

在上一章中，我们为 `TinyAgent` 加入了 `Tools` 模块。本章将探讨如何赋予它更强的自主性：

![../images/ch6.png](../site/assets/companion/ch6.png)

在本 Notebook 中，我们将实现一个支持行动序列规划的核心模块——Reason and Act（ReAct）。

##### 3 - Reason and Act（ReAct）

如正文中所述，自主性通常依托任务拆解或规划机制落地。下面借助 ReAct 框架赋予 `TinyAgent` 自主运行能力，具体将构建包含以下三个环节的循环：

* `THOUGHT`（思考） - 针对当前状态的推理步骤
* `ACTION`（行动） - 待执行的操作（例如调用工具）
* `OBSERVATION`（观察结果） - 执行动作后所得的观察结果（通常为工具输出）

注意，本例中的 `OBSERVATION` 由外部代码直接构造注入，而非交由 LLM 生成，从而大幅简化示例代码的实现逻辑。

ReAct 主要依靠 Prompt 工程引导 LLM 按规范输出，`ReAct` 类也围绕以下三项核心职责展开：

* `system_prompt`（代码中实现为 `prompt` 属性） - 定义 ReAct 格式规范的 Prompt
* `parse_react`（代码中实现为 `parse` 方法） - 解析并分离 LLM 输出的 `THOUGHT` 与 `ACTION`，供后续执行工具调用
* `format_observation`（由 `Tools` 模块配合完成） - 基于工具返回结果构造 `OBSERVATION`

我们要求 `TinyAgent` 在每一步都必须输出 `ACTION`；若当前已无需调用外部工具，可直接返回如下特殊动作来收尾：

* `"final_answer"` - 以文本形式输出最终答案，并**终止** `TinyAgent` 的循环运行

```python
import re
from illustrated_agents.chapters.ch2 import Response

class ReAct:
    """ReAct 模块。"""

    def __init__(self, max_steps: int = 10):
        """初始化 ReAct 模块。

        参数:
            max_steps: 允许执行的最大 ReAct 步数。
        """
        self.max_steps = max_steps

    @property
    def prompt(self) -> str:
        return """
# ReAct (Reason and Act)

You are a ReAct agent that performs exactly ONE step per turn.

## ReAct Format

You use the following format for each step:

THOUGHT: [Your reasoning about what to do next]
ACTION:
{
    "tool": "a_tool_name",
    "kwargs": {"param": "value"},
}

An observation will be provided after each action. You do not generate the observation yourself.

## ReAct Completion

To provide the final answer to the task, use an action blob with "tool": "final_answer" tool. 
It is the only way to complete the task, else you will be stuck on a loop. 
So your final output should look like this:

ACTION:
{
    "tool": "final_answer",
    "kwargs": "insert your final answer here"
}

Use the `final_answer` tool when you are completely done with all subtasks and have the final answer ready.
You can also use `final_answer` to directly reply to a user's question without using any other tools.

"""

    def parse(self, response: Response) -> Response:
        """将 ReAct 格式的响应解析为 THOUGHT 与 ACTION 两部分。"""
        text = response.content

        # 各段落对应的正则表达式模式
        patterns = {
            "THOUGHT": r"THOUGHT:\s*(.+?)(?=ACTION:|OBSERVATION:|$)",
            "ACTION": r"ACTION:\s*(.+?)(?=THOUGHT:|OBSERVATION:|$)",
        }

        # 使用正则表达式提取各个段落
        result = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, text, re.DOTALL)
            result[key] = match.group(1).strip() if match else ""

        # 更新 Response 对象，仅保留提取出的行动内容
        response.content = result["ACTION"]
        response.reasoning = result["THOUGHT"]
        return response
```

上述代码涉及不少细节，下面从最核心的 Prompt 入手逐一拆解。由于 ReAct 本质上是一套 Prompt 驱动机制，这段经反复调试打磨而成的 Prompt 便是整个实现的关键所在，内部划分为多个区块来严格约束 `TinyAgent` 的输出行为。下方代码附有逐段批注以标明设计要点（后续即便微调措辞，整体结构也保持不变）：

```python
from illustrated_agents.chapters.ch6 import react_prompt_annotated; react_prompt_annotated
```

`parse` 方法则负责把包含 `THOUGHT` 和 `ACTION` 的字符串切分为两个独立字段：

```python
from illustrated_agents.chapters.ch6 import react_parse_annotated; react_parse_annotated
```

---

💡 **注 1**：实际执行时，`response.content` 仅保留 `ACTION` 字段，因为触发工具调用与返回最终答案只需读取该部分；`THOUGHT` 字段仅服务于过程可解释性，不直接参与后续执行。

💡 **注 2**：采用正则表达式（`re`）解析文本绝非最稳健的工程方案。一旦 LLM 出现拼写偏差（例如将 "*THOUGHT:*" 误写为 "*THOUGH:*"），正则匹配便会失效。这里之所以刻意保留这种极简写法，是为了在剥离冗余代码、直击核心原理的同时，直观暴露出纯文本解析的脆弱性；倘若编写上百行容错代码来加固解析器，反而会冲淡教学示例的焦点。这一短板也恰好印证了原生工具调用为何更为稳健：模型在训练阶段已习得触发工具调用的专用特殊 Token，能大幅压低格式出错率，代价则是内部机制相对更像“黑盒”。随后的 `chapter06_native_react.ipynb` 将完整演示如何基于模型原生能力重构这一流程。

---

##### 4 - 更新 `agent.py`

我们需要对 `TinyAgent` 类做几处贯穿全局的改动，主要包括：

* `__init__` —— 将 `ReAct` 模块的 Prompt 拼入 System Prompt
* `run` —— 让 `TinyAgent` 循环运行多步，最大步数由 `ReAct` 定义
* `_step` —— 执行 `ReAct` 循环中的单个步骤（**THOUGHT** / **ACTION** / **OBSERVATION**）
* `_execute_action` —— 解析并执行 **ACTION** 步骤中的工具调用

```python
from illustrated_agents.chapters.ch2 import Response, Trajectory
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import Tools


class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""

    def __init__(self, llm: LLM, memory: Memory, tools: Tools, planner: ReAct):
        self.llm = llm
        self.memory = memory
        self.tools = tools
        self.planner = planner

        self.trajectory = Trajectory()

        # 组装包含所有组件的 System Prompt
        system_prompt = "You are a helpful assistant.\n\n"
        system_prompt += self.planner.prompt
        system_prompt += self.tools.prompt
        self.memory.add("system", system_prompt)

    def run(self, task: str) -> str:
        """让 Agent 执行指定任务。"""
        self.memory.add("user", task)
        self.trajectory.initialize(task)

        # *自主运行*循环
        for step in range(self.planner.max_steps):
            result = self._step()
            if result is not None:
                return result

    def _step(self) -> str | None:
        """执行单个步骤。"""
        # THOUGHT：生成响应并存入记忆
        response = self.llm.generate(
            self.memory.get_messages(), tools=self.tools.schemas
        )
        self.memory.add(
            "assistant", response.content, tool_call=response.tool_call
        )

        # 解析工具调用
        response = self.planner.parse(response)
        response = self.tools.parse(response)

        # ANSWER：停止机制
        if self.tools.is_done(response):
            self.trajectory.add(response)
            return response.content

        return self._execute_action(response)

    def _execute_action(self, response: Response) -> None:
        """执行工具行动。"""

        # ACTION：执行工具
        result = self.tools.execute(response)

        # OBSERVATION：将工具执行结果存入记忆并记录
        role, observation = self.tools.observation(result)
        self.memory.add(role, observation)
        self.trajectory.add(response, observation)

        return None
```

由于本次改动涉及多处逻辑，直接查看代码差异（diff）不够直观。下面从 `__init__` 入手，逐个方法拆解具体的改造细节：

```python
from illustrated_agents.chapters.ch6 import tinyagent_init_annotated; tinyagent_init_annotated
```

接着看 `run` 方法，其中包含两步关键逻辑：

```python
from illustrated_agents.chapters.ch6 import tinyagent_run_annotated; tinyagent_run_annotated
```

再看承担核心处理逻辑的 `_step` 方法，现在它的结构非常清晰：

```python
from illustrated_agents.chapters.ch6 import tinyagent_step_annotated; tinyagent_step_annotated
```

最后，`_execute_action` 方法负责处理 **ACTION** 步骤：

```python
from illustrated_agents.chapters.ch6 import tinyagent_action_annotated; tinyagent_action_annotated
```

我们也可以一次性对比与上一章的全部代码差异。由于引入了 `for` 循环，这次的改动幅度比前几章略大一些：

```python
from illustrated_agents.chapters.ch6 import tinyagents_diff; tinyagents_diff
```

所有步骤都已梳理清楚，现在就来实例化基于 ReAct 的 `TinyAgent`，看看它能否真正自主完成任务！

##### 6 - 运行自主 `TinyAgent`

```python
from illustrated_agents.toolbox import add, multiply, subtract

# 注册工具
tools = Tools()
tools.add_tool("add", add, "add(a: str, b: str)")
tools.add_tool("subtract", subtract, "subtract(a: str, b: str)")
tools.add_tool("multiply", multiply, "multiply(a: str, b: str)")

# 记忆
memory = Memory()

# ReAct 规划器
react = ReAct(max_steps=10)

# 创建 Agent
agent = TinyAgent(llm=llm, tools=tools, memory=memory, planner=react)

# 需要推理的多步任务
agent.run("What is (4.6 + 6.685) x 4, and then subtract 3.14 from the result?")
```

若选用 **Gemma 3 12B**，上述代码应当已顺利跑通：模型按序完成了全部计算子任务，并返回最终解答。下面检查整个过程共执行了多少步：

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(agent.trajectory)
```

```python
from rich import print

print(agent.trajectory.runs)
```

在本例中，`TinyAgent` 依次调用了 3 个工具，随后生成包含计算结果的最终回复。按照惯例，最后查看一下 Agent 记忆模块中留存的完整消息记录：

```python
from rich import print
print(agent.memory.messages)
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

#### 本章构建成果

本节揭示了赋予 `TinyAgent` 自主性的核心机制：一个由 ReAct 框架驱动的 `for` 循环。尽管结构精简，这套循环却足以支撑复杂的多步任务执行。如正文所述，工程上并不总是需要手写显式的 ReAct Prompt，因为新一代模型在训练阶段大多已将这套行为模式内化至权重中；但亲手从零搭建一遍完整流程，能帮助我们透彻掌握 LLM 支撑自主循环的底层实现逻辑。

```python
from illustrated_agents.chapters.ch6 import what_we_built; what_we_built
```

#### 接下来

请继续打开 `chapter06_native_react.ipynb`，演示如何基于模型的原生工具调用与原生推理能力重构上述 ReAct 循环。

#### `chapter06_native_react.ipynb`（[查看中文注释 Notebook](../code/chapter06/chapter06_native_react.ipynb) | [在 Colab 中运行](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter06/chapter06_native_react.ipynb)）

#### 第 6 章 · 原生 ReAct

> 赋予 `TinyAgent` 更强的自主性

###### **[可选]** - 在 Google Colab 上安装依赖包 <img src="https://upload.wikimedia.org/wikipedia/commons/d/d0/Google_Colaboratory_SVG_Logo.svg" width=100>

如果你在 Google Colab（或其他云端平台）中打开本 Notebook，请**取消注释并运行**以下任一代码块来安装本章所需的依赖。若使用云端模型服务商，只需运行下面这段代码：

```python
# %%capture
# !pip install "git+https://github.com/xiongxuechun/ai-agent-book.git#subdirectory=code"
```

---

💡 **注**：如果你想配合 `ollama` 使用 GPU，请先切换为 GPU 运行时。在 Google Colab 中，依次前往 **Runtime > Change runtime type > Hardware accelerator > GPU > GPU type > T4**。

随后**取消注释**并运行下方代码块：

---

```python
# !apt-get install -y zstd > /dev/null 2>&1 && curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > /dev/null 2>&1 & sleep 3 && ollama pull gemma4:e4b &
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

##### 1 - 选择 LLM - `Gemma 4`

与前几章一样，第一步仍是选定基座 LLM。本 Notebook 将探讨如何为原生支持工具调用与推理的 LLM 赋予自主运行能力，因此全程选用兼具这两项原生能力的 Gemma 4。

```python
from illustrated_agents.chapters.ch2 import LLM

# Gemma 4 E4B（支持原生思考与原生工具调用）
llm = LLM(model="gemma4:e4b", think=True)
```

如果你想换用其他部署方式或云端服务，这里也提供了几个本地与云端选项供你尝试：

```python
# # llama.cpp
# llm = LLM(model="gemma-4-e4B-it-Q4_K_M", base_url="http://127.0.0.1:8080")

# # LM Studio
# llm = LLM(model="gemma-4-e4b-it", base_url="http://127.0.0.1:1234/v1")

# # OpenRouter
# import os
# llm = LLM(model="google/gemma-4-31b-it", base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
```

##### 2 - 原生工具调用与原生推理下的**自主性（`Autonomy`）**

在上一节 Notebook 中，我们通过显式串联 `THOUGHT`、`OBSERVATION` 与 `ACTION` 链条，赋予了 `TinyAgent` 自主运行能力。对于未专门针对此类自主行为训练过的模型，这套方案足以跑通；但其脆弱性也十分明显：必须依赖正则表达式提取各段文本，再驱动底层代码执行动作。手动解析 JSON 或 XML 虽有助于拆解底层实现原理，但在实际工程中极易出错。

好在如今可以直接选用针对推理与工具调用专门训练过的新一代模型，正如第 5 章接入原生工具调用、第 3 章接入原生推理那样。下面演示这些将 ReAct 能力内化至权重的新模型，如何以隐式机制替代 `chapter06.ipynb` 中的显式模板。

此前实现的循环包含以下三步：

* `THOUGHT`（思考） - 针对当前状态的推理步骤
* `ACTION`（行动） - 待执行的操作（例如调用工具）
* `OBSERVATION`（观察结果） - 执行动作后所得的观察结果（通常为工具输出）

引入原生工具调用后，不再需要显式的 `ACTION` 字段；引入原生推理后，也不再需要显式的 `THOUGHT` 字段。原有各环节可分别替换为：

* `THOUGHT` -> 替换为 `Response.reasoning` 与 `NativeReAct`
* `ACTION` -> 替换为 `Response.tool_call` 与 `NativeTools`
* `OBSERVATION` -> 替换为通过 `memory.add("tool", observation)` 将工具输出写入记忆模块

下面先从 `NativeReAct` 开始实现：

##### 3 - “构建” `NativeReAct`

既然可以用模型原生能力取代显式的 `THOUGHT` / `ACTION` / `OBSERVATION` 文本标签，原有的 `ReAct` 模块便不再需要了。事实上，唯一需要保留的功能只有单次运行的最大步数限制：既无需在 Prompt 中指导模型按 `THOUGHT` / `ACTION` / `OBSERVATION` 格式输出，也无需编写解析逻辑。因此，新建的 `NativeReAct` 类无需对 `Response` 做任何后处理，`.prompt` 属性直接置空即可：

```python
from illustrated_agents.chapters.ch6 import ReAct

class NativeReAct(ReAct):
    """使用 LLM 原生推理替代文本解析的 ReAct 模块。"""

    @property
    def prompt(self) -> str:
        return ""

    def parse(self, response):
        return response
```

代码到此即告完成。启用原生推理与原生工具调用无需再编写任何额外逻辑，余下这点轻量级的衔接工作已由 `NativeReAct` 与 `NativeTools` 悉数接管。

##### 4 - 纯原生版 `TinyAgent`

纯原生版 `TinyAgent` 的调用方式与此前完全一致，只需将 `Tools` 替换为 `NativeTools`、将 `ReAct` 替换为 `NativeReAct`。首先初始化 `TinyAgent`：

```python
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import NativeTools
from illustrated_agents.chapters.ch6 import TinyAgent

from illustrated_agents.toolbox import add, multiply, subtract

# 注册工具
tools = NativeTools()
tools.add_tool("add", add, "add(a: str, b: str)")
tools.add_tool("subtract", subtract, "subtract(a: str, b: str)")
tools.add_tool("multiply", multiply, "multiply(a: str, b: str)")

# 记忆
memory = Memory()

# ReAct 规划器
react = NativeReAct(max_steps=10)

# 创建 Agent
agent = TinyAgent(llm=llm, tools=tools, memory=memory, planner=react)
```

接着运行与 `chapter06.ipynb` 中完全相同的测试任务：

```python
# 需要推理的多步任务
agent.run("What is (4.6 + 6.685) x 4, and then subtract 3.14 from the result?")
```

可以看到，此次返回的解答明显更加详尽。考虑到 Gemma 4 的综合性能显著优于 Gemma 3，且针对 Agentic 循环做过专门训练，这一表现也在情理之中。下面对比原生支持工具调用与推理的模型和非原生模型在底层消息结构上的差异：

```python
from rich import print

print(agent.trajectory.runs)
```

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(agent.trajectory)
```

再检查记忆模块，观察工具调用在底层消息列表中的具体交互格式：

```python
print(agent.memory.messages)
```

注意，模型在 `assistant` 消息中通过额外的 `tool_calls` 字段携带参数来调用指定工具；而我们则将工具的输出写入专门的 `tool` 角色消息中，让模型知晓该次工具调用产生的结果——这在机制上与显式 ReAct 中的 `OBSERVATION` 步骤完全等价：


```json
[
    ...
    {
        'role': 'assistant',
        'content': '',
        'tool_calls': [
            {
                'id': 'call_8sezthoj',
                'function': {'arguments': '{"a":"45.14","b":"3.14"}', 'name': 'subtract'},
                'type': 'function',
                'index': 0
            }
        ]
    },
    {'role': 'tool', 'content': '42.0'},
    ...
]
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

#### 本章构建成果

在本章中，我们从显式的 `ReAct` 循环平滑演进到了隐式的原生循环！得益于我们在前几章早已铺垫好各项原生能力，这里只需极少量改动便水到渠成：

```python
from illustrated_agents.chapters.ch6 import what_we_built_native; what_we_built_native
```

#### 接下来

至此，一套能够自主运行的 Agent 已经成型。后续章节还将继续为其拓展更多高阶能力；但在那之前，下一章将率先切入另一项核心工程议题——系统评估，全面剖析评测单体 LLM 与 Agent 的各类方法。

---

> [← 第 5 章 工具使用、工具学习与协议](./05-tool-use.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#06-planning-and-reflection) · [术语表](../glossary.md) · [第 7 章 评估 Agent →](./07-evaluating-agents.md)
