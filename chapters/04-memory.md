> [← 第 3 章 推理型大语言模型](./03-reasoning-llms.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#04-memory) · [术语表](../glossary.md) · [第 5 章 工具使用、工具学习与协议 →](./05-tool-use.md)

# 第 4 章 记忆与上下文工程

在增强型 LLM 新增的各类模块中，记忆是让 LLM 蜕变为 Agent 的关键组件。LLM 本身非常“健忘”，既记不住过往对话，也无法获知自己执行过的历史操作。在本地直接加载基础 LLM 时，如果不显式接入记忆机制，模型连用户的名字也记不住。相比之下，日常使用的 ChatGPT、Claude 等托管服务并非裸模型，而是集成了记忆与工具等模块的增强系统。图 4-1 通过基础 LLM 的交互示例直观展示了这种“健忘”特性：LLM 本质上是无状态的，调用之间不会持久化保留任何信息。

![未做额外处理的裸 LLM 具有“健忘”特性，无法跨会话保留信息](../site/assets/agai_0401.png)

***图 4-1.** 未做额外处理的裸 LLM 具有“健忘”特性，无法跨会话保留信息*

近年来，工具调用、推理模型与多 Agent 协作备受关注。这些方向固然关键，但记忆的价值同样不可低估：没有记忆，个人助手 Agent 就记不住历史对话；编码 Agent 就无法掌握整个代码库的全貌；Agent 甚至会忘记某项操作已经执行过，进而陷入无休止的重复。

记忆很难用单一概念界定。狭义来看，记忆是指 Agent 运行期间产生的全部历史信息；本章则采取更广义的视角：记忆不仅包含 Agent 过往执行的操作，还涵盖环境交互之外的外部信息。例如，编码 Agent 的记忆既包括修复 Bug 时执行的操作记录，也包括托管在外部的项目文档与 Issue 页面。

记忆不仅意味着回忆已有信息，也包括存储新产生的信息。因此，我们经常需要做出权衡：该存哪些信息、怎么存？该唤醒哪些记忆，又该遗忘或删除哪些内容？这些方法与取舍都会深刻影响 Agent 的行为表现。如图 4-2 所示，更新与调用记忆是一个持续迭代的过程，需要妥善处理各类中间信息。

![Agentic 系统中的记忆不局限于对话本身，还可以涵盖用户查询、最终回答，以及执行过程中的中间步骤及其输出](../site/assets/agai_0402.png)

***图 4-2.** Agentic 系统中的记忆不局限于对话本身，还可以涵盖用户查询、最终回答，以及执行过程中的中间步骤及其输出*

借助记忆机制，Agent 能够记录过往的错误与失败经历，在后续处理同类任务时更加高效。即便底层 LLM 本身保持不变，Agent 也能通过与环境交互并保存反馈，利用不断积累的经验约束自身行为，实现持续学习与演进。因此，记忆机制与具体应用场景紧密耦合，工程实现上不仅要决定*记住什么*，还要决定*如何存储与调取*。

本章将系统探讨各类记忆模块，从短期记忆、长期记忆，一直延伸到基于检索增强生成（RAG）与 Agentic RAG 构建的外部记忆机制。如图 4-3 所示，记忆是整个 Agent 的基石；如果转头就忘，工具调用与任务规划便无从谈起。

![没有记忆，工具使用与规划就无从谈起；这两项能力都依赖记忆模块在长链路执行过程中追踪行为轨迹。](../site/assets/agai_0403.png)

***图 4-3.** 没有记忆，工具使用与规划就无从谈起；这两项能力都依赖记忆模块在长链路执行过程中追踪行为轨迹。*

## 记忆的类型

Agent 的设计通常以人类行为为蓝本，因此 LLM 的记忆体系也大多沿用了人类认知的记忆分类。人类记忆的细分形式十分繁杂，此处无需逐一展开；论文 *Cognitive Architectures for Language Agents*（《语言智能体的认知架构》）归纳了 Agent 中最常见的四类外部记忆：用于短期处理的**工作记忆**，以及长期记忆的三种形态——**情景记忆**、**语义记忆**与**程序性记忆**。[^1]

*工作记忆*是一种容量有限的*短期记忆*，用于临时缓存决策与推理所需的信息。在 LLM 场景下，工作记忆对应跨多次调用持续传递的数据，具体表现为不断回传给模型的对话历史。

*长期记忆*则包含以下三种形态：

- **情景记忆（Episodic memory）**：负责记录过去发生的具体事件与亲身经历（比如你上一次生日派对的情景）。对 Agent 而言，这通常对应它目前已执行的具体行动及其结果。
- **语义记忆（Semantic memory）**：负责存储关于客观世界的通用知识（比如法国的首都是哪里）。对 Agent 而言，这通常表现为查询维基百科等外部知识库，或检索当前正在处理的代码库。
- **程序性记忆（Procedural memory）**：负责保存“如何做事”的技能与模式（比如如何用 Python 编写代码）。对 Agent 而言，这类记忆既可以是隐含在模型权重中的知识（也称参数化记忆），也可以是跨调用持久生效的 System Prompt。

图 4-4 给出了一个具体示例，展示单次 Agent 会话中如何区分与调用这几类记忆。

![在与 LLM 交互时，记忆可划分为四种不同类型：工作记忆、程序性记忆、情景记忆与语义记忆](../site/assets/agai_0404.png)

***图 4-4.** 在与 LLM 交互时，记忆可划分为四种不同类型：工作记忆、程序性记忆、情景记忆与语义记忆*

如前所述，模型自身还具备*参数化记忆*（Parametric Memory）。[^2] 即便不外挂任何记忆模块，经过预训练的 LLM 也能留存相当规模的知识。例如询问法国的首都是哪里，绝大多数模型都能准确答出“巴黎”，因为这一知识已编码在模型权重中，推理时由模型直接提取。从技术上讲，通过监督微调（SFT）也能向模型参数灌注新知识，但这一方向尚不成熟，可靠性有限：事前很难把控哪些信息会被精确记忆，哪些又会在生成时发生失真重构。

尽管这几类记忆在概念上界限分明，底层存储却未必严格隔离。具体采用何种方案取决于工程实现：既可以混存于同一数据池，也可以拆分至不同数据库，供特定任务与操作按需检索。

## 短期记忆

Agent 的短期记忆保存着近期交互的相关信息，通常包括正在进行的用户对话以及 LLM 刚刚产生的行为记录。没有短期记忆，LLM 或 Agent 就不知道前面聊过什么，无法留存任何上下文信息。

下面结合示例具体说明。首先向第 2 章构建的 Agent 发送一条基础输入：

```python
from illustrated_agents.chapters.ch2 import LLM, TinyAgent
 
# Gemma 3 12B（无原生思考或工具调用能力）
llm = LLM(model="gemma3:12b")
 
# 运行一次查询
ch_2_agent = TinyAgent(llm=llm)
response = ch_2_agent.run("Hi! We are Maarten and Jay, authors of 
'An Illustrated Guide to AI Agents'.")
```

接着追问一句，看看这个 Agent 是否还记得刚才那轮交互：

```python
response = ch_2_agent.run("Hi! What are our names?")
print(response)
```

输出结果如下：

```python
"I do not know what your name is, as you have not told me!"
```

可见 Agent 并不记得用户的名字。如果每次仅携带当前查询直接调用 LLM，模型都会从零开始推理；开发者必须借助前几章介绍的消息列表结构，自行补齐历史上下文。

下面先从最基础的记忆注入方式入手：在消息列表中追踪完整的对话历史。

### 对话记忆

LLM 的对话历史将作为生成后续回复的上下文。如图 4-5 所示，对话历史通常组织为结构化的消息列表，明确区分 System Prompt、用户查询和 LLM 的回答。在这段示例对话中，用户透露了一条个人信息：自己非常喜欢火烈鸟。

![使用 JSON 表示对话历史的示例](../site/assets/agai_0405.png)

***图 4-5.** 使用 JSON 表示对话历史的示例*

如图 4-6 所示，每当用户或助手产生新回复，消息列表就会随之更新，并在下一轮请求时整体作为输入回传给 LLM。当用户提问“我最喜欢的动物是什么？”（`What is my favorite animal?`）时，模型并非自主回忆起了过往交互，而是接收了包含“用户喜欢火烈鸟”这一线索的完整对话历史。换言之，LLM 并未真正“记住”历史对话，只是由外部系统将过往记录显式拼接到 Prompt 中重新告知模型。

![将完整的对话历史与当前查询一并输入给 LLM](../site/assets/agai_0406.png)

***图 4-6.** 将完整的对话历史与当前查询一并输入给 LLM*

下面将 `Memory` 模块集成到 `TinyAgent` 中加以验证。该模块实现十分简洁，底层就是一个字典列表，用于记录每条消息的角色（`role`）与内容（`content`），结构与图 4-5 完全一致：

```python
class Memory:
    """用于存储对话历史的简易记忆模块。"""
 
    def __init__(self):
        self.messages = []
 
    def add(
        self, role: str, content: str, tool_call: dict | None = None, **kwargs
    ) -> None:
        """向记忆中添加一条消息。"""
        message = {"role": role, "content": content}
 
        # 工具调用
        if tool_call:
            message["tool_calls"] = [tool_call]
 
        # 将消息追加到记忆列表中
        self.messages.append(message)
 
    def get_messages(self) -> list[dict]:
        """获取所有消息。"""
        return self.messages
```

`Memory` 模块提供两个方法：`.add` 用于添加新消息，`.get_messages` 用于读取全部消息。注意，我们还预留了记录工具调用（`tool_call`）的参数，第 5 章探讨 LLM 如何调用工具时会用到它。

在 `TinyAgent` 中，不同角色的消息按如下方式写入记忆：

- LLM 的回复：`memory.add("assistant", LLM_RESPONSE)`
- 用户的查询：`memory.add("assistant", USER_QUERY)`

要在 `TinyAgent` 中接入 `Memory` 模块，只需先将其初始化，并在需要记录角色和内容时调用 `.add`；之后每当向 LLM 发起请求时，调用 `.get_messages` 取出完整的对话历史即可。以下是更新后的 `TinyAgent` 代码（留意其中新增的记忆相关逻辑）：

```python
from illustrated_agents.chapters.ch2 import Trajectory
 
class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""
 
    def __init__(self, llm: LLM, memory: Memory):
        self.llm = llm
        self.memory = memory
        self.tools = None  # 第 5 章：添加工具
        self.planner = None  # 第 6 章：添加规划
 
        self.trajectory = Trajectory()
 
    def run(self, task: str) -> str:
        """让 Agent 执行指定任务。"""
        self.memory.add("user", task)
        self.trajectory.initialize(task)
 
        return self._step()
 
    def _step(self) -> str:
        """执行单个步骤。"""
        # 生成回复并写入记忆
        response = self.llm.generate(self.memory.get_messages())
        self.memory.add("assistant", response.content)
        self.trajectory.add(response)
        return response.content
 
    def _execute_action(self, action: str) -> str | None:
        """执行工具行动。"""
        # 占位实现——将在后续章节中完善
        return f"Executed action: {action}"
```

在 `run` 与 `_step` 方法中，程序通过 `self.memory.add` 记录对话历史，再调用 `self.memory.get_messages()` 将完整上下文传给 LLM。

下面连续调用新版 Agent 两次，并用刚才相同的问题测试历史对话追踪效果：

```python
# 为 Agent 挂载记忆模块
memory = Memory()
agent_with_memory = TinyAgent(llm=llm, memory=memory)
 
# 第一次查询
first_response = agent_with_memory.run("Hi! We are Maarten and Jay, authors of 
'An Illustrated Guide to AI Agents'.")
 
# 第二次查询
second_response = agent_with_memory.run("Hi! What are our names?")
print(second_response)
```

输出结果如下：

```python
"Your names are **Maarten and Jay**."
```

这次成功答出了名字！当然，这并非 LLM 自身记住了名字，而是外部代码将上一轮对话重新传入了上下文。打印完整的对话历史即可印证这一点：

```python
agent_with_memory.memory.get_messages()
```

输出结果如下：

```python
[
  {'role': 'user',
   'content': "Hi! We are Maarten and Jay, authors of 
   'An Illustrated Guide to AI Agents'."},
  {'role': 'assistant',
   'content': 'Hi Maarten and Jay! It\'s great to "meet" you.\n\n
   **"An Illustrated Guide to AI Agents"** sounds like a fascinating 
   and very timely topic. Are you:\n\n
   * **Looking for feedback** on the book\'s content or structure?\n*'},
   {'role': 'user', 'content': 'Hi! What are our names?'},
   {'role': 'assistant', 'content': 'Your names are **Maarten and Jay**.'}
 ]
```

以上正是传给 LLM 的完整消息列表，模型由此获得了作答所需的全部上下文。实现虽然简单，但 Agent 已经具备了基础的记忆能力。

不过，绝大多数 LLM 的上下文窗口容量有限，单次可处理的 Token 总数存在上限。如图 4-7 所示，输入 Token 与输出 Token 均计入这一窗口额度。

![上下文窗口定义了 LLM 单次可处理的最大 Token 数，而上下文长度则指输入、生成输出或两者合计的实际长度](../site/assets/agai_0407.png)

***图 4-7.** 上下文窗口定义了 LLM 单次可处理的最大 Token 数，而上下文长度则指输入、生成输出或两者合计的实际长度*

该示例中，简短的一问一答在 8,192 个可用 Token 中仅占用了 13 个。如图 4-8 所示，上下文窗口仍留有大量余量，可用于补充背景信息，或容纳第 3 章介绍的推理 Token。

![整个上下文窗口需要同时容纳输入 Token 与输出 Token](../site/assets/agai_0408.png)

***图 4-8.** 整个上下文窗口需要同时容纳输入 Token 与输出 Token*

但随着对话不断拉长，累积的 Token 数量也会水涨船高。如图 4-9 所示，一旦对话历史庞大到装不进上下文窗口，生成的回答就可能被半途截断，甚至导致 LLM 根本无法处理整个 Prompt。

![如果总长度超出上下文窗口，LLM 生成的输出可能会被截断；如果仅输入部分就已超出窗口上限，模型将完全无法生成输出](../site/assets/agai_0409.png)

***图 4-9.** 如果总长度超出上下文窗口，LLM 生成的输出可能会被截断；如果仅输入部分就已超出窗口上限，模型将完全无法生成输出*

此外，Prompt 承载的信息越多，LLM 的注意力就越难兼顾所有细节。[^3] 因此，工程上不能无限制地将全部对话历史直接拼入 Prompt，而需借助特定策略，在不耗尽上下文窗口的前提下向模型提供有效的历史上下文。

### 截断

第一种短期记忆优化策略非常直观：随消息增长执行滑动截断（Trimming）。一旦消息总量超出上下文窗口上限，便直接剔除最早的若干轮交互，直至剩余内容足以装入窗口。如图 4-10 所示，这种粗粒度的裁剪会丢弃大量早期记录，其中很可能包含与后续查询高度相关的关键信息。

![高效的短期记忆管理可仅保留最近几轮交互，无需维护完整的对话历史](../site/assets/agai_0410.png)

***图 4-10.** 高效的短期记忆管理可仅保留最近几轮交互，无需维护完整的对话历史*

得益于前文 `Memory` 模块已完成核心封装，只需极少代码即可实现截断策略。通过继承 `Memory` 类复用原有功能，并重写 `add` 方法，即可限制仅保留最近两轮对话（每轮由一条用户消息与一条助手消息组成）：

```python
class TrimmingMemory(Memory):
    """仅保留最近两轮用户/助手对话的记忆模块。"""
 
    def add(self, role: str, content: str, **kwargs) -> None:
        # 先调用父类（Memory）的方法添加新消息
        super().add(role, content, **kwargs)
 
        # 随后保留系统消息以及最近两轮对话（共 4 条消息）
        system = [
            message for message in self.messages if message["role"] == "system"
        ]
        turns = [
            message for message in self.messages if message["role"] != "system"
        ]
        self.messages = system + turns[-4:]
```

下面运行示例，测试连续提问四轮时的记忆状态：

```python
from illustrated_agents.chapters.ch4 import TinyAgent
 
# 创建 Agent
memory = TrimmingMemory()
agent = TinyAgent(llm=llm, memory=memory)
 
# 运行几轮交互
response_1 = agent.run("Hi! I'm reading 'An Illustrated Guide to AI Agents'.")
response_2 = agent.run("There are many flamingos in this book, why?")
response_3 = agent.run("What is 1+1?")
response_4 = agent.run("What is 2+2?")
```

接着像之前一样检查记忆中的消息内容：

```python
print(agent.memory.get_messages())
```

输出结果如下：

```python
[
        {'role': 'user', 'content': 'What is 1+1?'},
        {
            'role': 'assistant',
            'content': "1 + 1 = 2\n\nIt's a classic! 😊"
        },
        {'role': 'user', 'content': 'What is 2+2?'},
        {'role': 'assistant', 'content': '2 + 2 = 4! \n\n
        Just keeping the math train rolling, I see! 😉}
    ]
```

该策略仅保留最近两轮消息，能将记忆开销压至最低，但也容易丢失对话早期的关键信息。需要注意，保留下来的消息中偶尔仍会出现前面聊到的书籍或火烈鸟：只要助手在历次回复中持续提及这些内容，早期信息便会借由助手的输出一轮轮传递下来：

- 第 1 轮：无历史记忆
- 第 2 轮：保有第 1 轮的记忆
- 第 3 轮：保有第 1 轮和第 2 轮的记忆
- 第 4 轮：保有第 2 轮和第 3 轮的记忆

由于 Agent 内部维护的记忆可能经过裁剪或加工，在执行轨迹中完整记录原始对话便尤为重要。运行以下代码，即可查看涵盖第 1 至第 4 轮全部交互的完整轨迹视图：

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(agent.trajectory)
```

在后续章节中你会看到，`user`（用户）与 `assistant`（助手）角色并不总是严格交替出现。自主性更强的 Agent（详见第 6 章）往往会连续多轮只产生 `assistant` 角色的消息。

### 摘要压缩

另一种常见技术是调用另一个 LLM 对历史对话做摘要压缩。每结束一轮对话，就由同一个（或另一个）LLM 将其提炼成简短摘要，并合并到整场对话的总摘要中（如图 4-11 所示）。

![每轮对话都可以提炼为简短摘要并合并成一份总摘要，从而大幅缩短完整对话历史的长度](../site/assets/agai_0411.png)

***图 4-11.** 每轮对话都可以提炼为简短摘要并合并成一份总摘要，从而大幅缩短完整对话历史的长度*

如图 4-12 所示，生成的摘要将与当前查询一并传入 LLM 作答。随着多轮摘要不断叠加，长远来看仍可能占满上下文窗口，但膨胀速度远低于直接拼接原始对话历史。为防止超限，还可以对累积的摘要做二次提炼，不过过度压缩原始上下文同样存在丢失关键信息的风险。

![将完整对话历史的摘要传给 LLM，可以更高效地利用上下文窗口](../site/assets/agai_0412.png)

***图 4-12.** 将完整对话历史的摘要传给 LLM，可以更高效地利用上下文窗口*

逐轮追加并非摘要压缩的唯一实现方式。除了每次仅拼接最新一轮问答的摘要，也可以每隔五轮对话批量汇总一次；或者只维护一份全局摘要，在每轮交互后交由 LLM 增量更新。图 4-13 展示了结合近期原文的折中方案：将第 1 至第 5 轮早期对话压缩为摘要，同时完整保留第 6 轮最新对话的原始内容。

![也可以只对部分早期对话做摘要压缩，在历史信息（已压缩）与近期信息（未压缩）之间取得平衡](../site/assets/agai_0413.png)

***图 4-13.** 也可以只对部分早期对话做摘要压缩，在历史信息（已压缩）与近期信息（未压缩）之间取得平衡*

下面通过一个简化示例演示具体实现。这里构建一个 `SummarizationMemory` 模块，在每轮对话结束后调用 LLM 更新摘要。示例假定每条 `user` 消息后总紧跟一条 `assistant` 消息，并借用 `system` 角色专门存放滚动摘要，以便与 `user` 和 `assistant` 之间的常规消息隔离：

```python
class SummarizationMemory(Memory):
    """借助 LLM 将历史对话轮次压缩为滚动摘要的记忆模块。"""
 
    def __init__(self, llm: LLM):
        super().__init__()
        self.llm = llm
 
    def add(self, role: str, content: str, **kwargs) -> None:
        # 先调用父类（Memory）的方法添加新消息
        super().add(role, content, **kwargs)
 
        # 每完成一轮对话后，更新滚动摘要
        if role == "assistant":
            # 将已有摘要与新增的对话轮次拆分开
            summary = ""
            conversation = ""
            for message in self.messages:
                if message["role"] == "system":
                    summary = message["content"]
                else:
                    conversation += f"{message['role']}: {message['content']}\n"
 
            # 让 LLM 结合新对话扩充并更新摘要
            prompt = f"""Update the summary with the new conversation.
 
Summary: {summary}
 
Conversation:
{conversation}
Output the updated summary only."""
            response = self.llm.generate([{"role": "user", "content": prompt}])
            self.messages = [{"role": "system", "content": response.content}]
```

摘要任务可交由任意 LLM 执行；为便于演示，这里直接复用前文的模型实例，并向 Agent 发起提问：

```python
# 创建 Agent
memory = SummarizationMemory(llm=llm)
agent = TinyAgent(llm=llm, memory=memory)
 
# 运行一次查询
response = agent.run("Hi, my name is Sarah. Why are flamingos pink?")
```

Agent 会正常返回回答，但这条原始回复并不会原样保存在记忆中，因为在执行 `.run` 期间，系统已自动对历史对话完成了摘要压缩。查看此时的记忆内容：

```python
print(agent.memory.get_messages())
```

输出结果如下：

```python
[
    {
        'role': 'system',
        'content': 'Sarah asked why flamingos are pink. The assistant explained  
        that flamingos are not born pink; they are born with grey or white 
        feathers. They turn pink due to carotenoid pigments found in their diet 
        of shrimp, algae, and brine flies. These pigments are absorbed and 
        deposited into their feathers, causing the pink coloration.
        The intensity of the pink depends on the amount of 
        carotenoid-rich food they consume.'
    }
]
```

此时记忆列表中仅剩一条承载对话摘要的 `system` 消息。随着后续对话推进，该摘要会持续滚动更新。若需回溯未经压缩的完整交互过程，仍可调用 `TrajectoryViewer`：

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(agent.trajectory)
```

上述示例的实现虽然简单，但在生产环境中妥善维护对话历史并不容易，核心在于厘清当前场景真正依赖哪些信息：是完整的历史记录、最近的几轮交互，还是提炼后的摘要？短对话直接保留完整历史即可，但面对长链路的动作序列时往往难以为继。第 10 章将进一步探讨如何针对代码生成等垂直场景定制摘要压缩策略。

## 长期记忆

随着对话不断拉长、Agent 执行的操作日益增多，长期记忆的需求也随之凸显。长期记忆的价值不仅在于留存历史对话，还在于接入私有数据或外部领域知识。工程实现上，长期记忆通常需要维护一个或多个外部数据库，以供按需检索补充信息。数据库中既可保存 Agent 过往的执行轨迹与状态（情景记忆），也可存放与 Agent 行为无关的应用背景知识（语义记忆），例如企业内部文档。

### 检索增强生成

要赋予 Agent（乃至任何 LLM）长期记忆，最常见的方法当属 RAG。[^4] RAG 通常包含两个阶段：*数据导入*（Ingestion）与*推理*（Inference）。

在数据导入阶段，外部数据（通常为非结构化文本）会被编码为数值表示并存入数据库（见图 4-14）。这一步依赖专门的嵌入模型（Embedding Model），将文本映射为表征输入语义的数值向量（即嵌入向量，Embedding）。经过训练，嵌入模型会将语义相近的词句映射到向量空间中相近的位置。该外部数据库由此充当 LLM 的长期记忆，支持按需检索相关信息。

![RAG 的第一步是将输入数据转换为数值信息（称为嵌入或向量），并存入向量数据库](../site/assets/agai_0414.png)

***图 4-14.** RAG 的第一步是将输入数据转换为数值信息（称为嵌入或向量），并存入向量数据库*

RAG 的推理阶段分为四步。第 1 步，使用与数据导入阶段相同的嵌入模型，将用户查询编码为向量；第 2 步，将查询向量与外部数据库中的向量进行比对，检索出最相关的数据条目。

在 RAG 系统中，“相关性”有多种衡量方式。本例中，相关性定义为查询向量与外部文档向量之间的相似度。除纯向量语义匹配外，工程上也可采用混合检索方案，将向量检索与词袋（Bag-of-Words）等传统关键词检索结合使用。[^5]

第 3 步，将检索到的相关条目与用户查询拼接到同一 Prompt 中，为生成阶段注入参考上下文，引导 LLM 基于这些背景资料推导答案。第 4 步，模型基于增强后的 Prompt 生成最终输出。只要注入的上下文准确且相关，生成的回答通常就会更加精准可靠。图 4-15 展示了 RAG 推理阶段的完整四步流程。

RAG 常用于缓解模型的幻觉（Hallucination），即 LLM 以高度确信的口吻输出错误回答的现象。向模型注入可靠的外部事实依据后，模型“凭空捏造”信息的概率便会显著降低。

![完整的检索（步骤 2）增强（步骤 3）生成（步骤 4）流水线](../site/assets/agai_0415.png)

***图 4-15.** 完整的检索（步骤 2）增强（步骤 3）生成（步骤 4）流水线*

下面为 `TinyAgent` 接入 RAG 能力。第一步是选定用于将查询编码为向量的嵌入模型。这里选用 Google DeepMind 开源的 3.08 亿参数模型 [EmbeddingGemma](https://oreil.ly/lViWi)，并封装 `EmbeddingModel` 类以实现文档向量化：

```python
import json
import urllib.request
 
 
class EmbeddingModel:
    """生成嵌入向量。"""
 
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
    ):
        """使用指定的模型名称初始化嵌入模型。"""
        self.model = model
        self.base_url = base_url
 
    def embed(self, text: str) -> list[float]:
        """将文本转换为数值向量。"""
        # 向兼容 OpenAI 格式的 /embeddings 接口发送 POST 请求
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps({"model": self.model, "input": text}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as resp:
            response = json.loads(resp.read())
 
        # 提取并返回嵌入向量
        return response["data"][0]["embedding"]
```

由于 Ollama 同样支持本地运行嵌入模型，我们可以沿用此前封装 `LLM` 类时的接口调用结构。

下面通过示例对单条句子执行向量化编码：

```python
# 初始化 EmbeddingGemma
embedding_model = EmbeddingModel(model="embeddinggemma")
 
# 测试嵌入模型
output = embedding_model.embed("Dolphins are amazing!")
output
```

输出结果如下：

```python
[-0.21747557818889618,
 -0.01567786931991577,
 0.03601466864347458,
 -0.0049857525154948235,
...
 0.027807850390672684,
 -0.005654981359839439,
 -0.02514023706316948,
 0.0022561103105545044,
 -0.001453613629564643]
```

对任意输入，该模型都会输出一个 768 维向量，各维度的取值介于 -1 到 1 之间。借助这些向量即可度量不同文档之间的相似度，最常用的指标是余弦相似度（Cosine Similarity）。余弦相似度衡量两个嵌入向量在向量空间中的夹角，夹角越小，语义相似度越高；计算时先求两向量的点积，再除以各自模长的乘积进行归一化。

下面通过代码实际验证：

```python
# 生成嵌入向量
embedding_a = embedding_model.embed("I love flamingos.")
embedding_b = embedding_model.embed("Dolphins use echolocation.")
embedding_c = embedding_model.embed("Flamingos are pink birds.")
 
# 计算 A 与 B 之间的余弦相似度
dot_ab = sum(x * y for x, y in zip(embedding_a, embedding_b))
norm_a = sum(x * x for x in embedding_a) ** 0.5
norm_b = sum(x * x for x in embedding_b) ** 0.5
similarity_ab = dot_ab / (norm_a * norm_b)
 
# 计算 A 与 C 之间的余弦相似度
dot_ac = sum(x * y for x, y in zip(embedding_a, embedding_c))
norm_c = sum(x * x for x in embedding_c) ** 0.5
similarity_ac = dot_ac / (norm_a * norm_c)
 
print(f"Similarity between A and B: {similarity_ab}")
print(f"Similarity between A and C: {similarity_ac}")
```

输出结果如下：

```python
"""
Similarity between A and B: 0.3546779285862413
Similarity between A and C: 0.6386974942657335
"""
```

不出所料，“*I love flamingos.*”（我喜欢火烈鸟）与“*Flamingos are pink birds.*”（火烈鸟是粉红色的鸟）之间的相似度，明显高于它与“*Dolphins use echolocation.*”（海豚利用回声定位）之间的相似度。正是借助余弦相似度完成向量比对，我们才能从文档库中筛选出最契合用户查询的内容。

基于这一原理，接下来我们要实现的 `RAGMemory` 类主要包含以下五个步骤：

1. 对 Agent 无法直接访问的所有外部文档生成嵌入向量。
2. 对用户的查询生成嵌入向量。
3. 比对嵌入向量，构建相似度矩阵。
4. 返回相似度最高的若干篇文档。
5. 将这些文档拼接到 Prompt 中。

具体类实现如下：

```python
from illustrated_agents.chapters.ch4 import Memory
 
class RAGMemory(Memory):
    """基于 RAG 的长期记忆模块。"""
 
    def __init__(self, embedding_model: EmbeddingModel, documents: list[str]):
        super().__init__()
        self.embedding_model = embedding_model
        self.documents = documents
        self.embeddings = [embedding_model.embed(doc) for doc in documents]
 
    def add(self, role: str, content: str, **kwargs) -> None:
        # 在存入记忆前，用检索到的上下文增强用户查询
        if role == "user":
            context = "\n".join(self.search(content))
            content = f"""Context:
{context}
 
Question: {content}"""
        super().add(role, content, **kwargs)
 
    def search(self, query: str) -> list[str]:
        """返回与查询最相似的前 k 篇文档。"""
        query_embed = self.embedding_model.embed(query)
        scores = [self._cosine(query_embed, embed) for embed in self.embeddings]
        ranked = sorted(
          range(len(scores)), key=lambda i: scores[i], reverse=True
        )
        return [self.documents[index] for index in ranked[:3]]
 
    def _cosine(self, a: list[float], b: list[float]) -> float:
        """计算两个嵌入向量之间的余弦相似度。"""
        dot = sum(x * y for x, y in zip(a, b))
        norm = (sum(x * x for x in a) ** 0.5) * (sum(x * x for x in b) ** 0.5)
        return dot / norm
```

下面进行实战测试。首先准备一组 `TinyAgent` 本身无法直接获知的外部文档；此处仅以简短条目作为示例，实际生产环境中可扩展至成千上万篇文档：

```python
from illustrated_agents.chapters.ch4 import TinyAgent
 
# 载入外部文档初始化 RAGMemory
documents = [
    "Sarah works as a marine biologist studying coral reefs.",
    "Sarah lives in Lisbon, Portugal.",
    "Sarah's favorite hobby is rock climbing.",
    "Sarah favorite animal is flamingos.",
    "Sarah speaks fluent Spanish and Portuguese.",
    "Ilse is a software engineer at a renewable energy startup.",
    "Ilse lives in Amsterdam, the Netherlands.",
    "Ilse plays the cello in a local string quartet.",
    "Ilse's favorite author is Brandon Sanderson.",
    "Ilse's favorite animal is dolphins.",
]
memory = RAGMemory(documents=documents, embedding_model=embedding_model)
 
# 创建 Agent 并运行查询
agent = TinyAgent(llm=llm, memory=memory)
response = agent.run("What is Sarah's favorite animal?")
print(response)
```

我们提的问题是“Sarah 最喜欢的动物是什么？”（`What is Sarah's favorite animal?`）。只有真正拿到了上面那些外部文档，`TinyAgent` 才可能答出这道题：

```python
"Sarah's favorite animal is flamingos."
```

完全正确！接下来检查一下记忆模块，看看底层究竟发生了什么：

```python
print(agent.memory.get_messages())
```

输出结果如下：

```python
[
    {
        'role': 'user',
        'content': "Context:\nSarah favorite animals are flamingos.\n
        Sarah's favorite hobby is rock climbing.\nIlse's favorite animals 
        are dolphins.\n\nQuestion: What is Sarah's favorite animal?"
    },
    {'role': 'assistant', 'content': "Sarah's favorite animal is flamingos."}
]
```

可以看到，系统召回了相似度排名前三的文档作为上下文。这既是 RAG 的优势，也是其局限所在：按需检索虽能大幅压缩传入模型的上下文体积，却无法保证召回内容的质量始终达标。在工程实践中，可以额外设定最低相似度阈值，仅保留得分达标的文档，而非无视绝对分值强行截取前三项。

至此，`TinyAgent` 已具备多种形态的记忆机制。下面简要梳理本章截至目前构建的模块。

> **专栏：本章构建成果**
>
> ```text
> TinyAgent/                                                           
> ├── agent.py ← 已更新（将 `Memory` 集成到 `TinyAgent` 中）     
> ├── llm.py   ← 已更新（新增用于生成嵌入向量的 `EmbeddingModel`）   
> ├── memory.py  ← 新增（实现了短期记忆与长期记忆模块）      
> └── trajectory.py
> ```

> **专栏：MemoryBank**
>
> 在聊天机器人的 RAG 应用中，MemoryBank 提供了一种颇具启发性的思路：它不再仅靠对话历史这种短期机制，而是借助外部数据库构建长期机制，让 LLM 能够按需唤起相关记忆。[^6] 模型在历次对话中积累的经历会存入独立的数据库，供后续检索调取。它与常规 RAG 的最大区别在于引入了一套动态更新机制，能够持续演进并有选择地保留重要记忆。
>
> 该机制借鉴了艾宾浩斯遗忘曲线（Ebbinghaus Forgetting Curve）理论，使 MemoryBank 兼具记忆“遗忘”与“强化”能力。遗忘曲线刻画了人类记忆随时间衰减的速率：记忆留存通常呈指数级下降，若不及时巩固，每日约会遗忘所学内容的一半。如同备考复习，对抗遗忘的经典策略是高频主动回忆，即间隔重复（Spaced Repetition），能够显著放缓知识的衰减速率。图 4-16 展示了知识衰减规律及间隔重复的巩固效果。
>
> MemoryBank 吸收了这一理论，根据每条知识在对话中被访问与否，动态更新 LLM 的长期记忆。具体而言，某条记忆一旦在对话中被检索并派上用场，它在 MemoryBank 中的留存时间就会延长；反之，如果某条记忆长期无人问津，最终就有可能被彻底清除。
>
> ![遗忘曲线理论示意图：间隔重复与主动检索能显著延缓知识衰减](../site/assets/agai_0416.png)
>
> ***图 4-16.** 遗忘曲线理论示意图：间隔重复与主动检索能显著延缓知识衰减*
>
> 作者在系统中设计了几种不同形态的记忆：
>
> 如图 4-17 所示，这几种记忆共同构成了 MemoryBank，从中可以看到 LLM 如何提炼过往事件摘要并逐步勾勒用户画像。
>
> 事件摘要与原始对话轮次均会被编码为嵌入向量，以便高效检索；用户画像则持续动态更新，并固定作为附加背景传入模型。图 4-18 展示了整套流水线的全局架构。收到新查询后，系统先将其向量化，召回相关的历史对话轮次与事件摘要，并一并读取用户画像。被命中的历史对话轮次会同步上调记忆强度，降低后续被清理的概率。最后，召回的上下文与当前查询共同输入 LLM 以生成回答。
>
> 这种记忆架构充分体现了类 RAG 应用潜在的复杂性——不同业务场景往往需要搭配截然不同的记忆形态与摘要策略。正因如此，业界衍生出了 GraphRAG、多模态 RAG（Multi-modal RAG）等众多变体，每种方案都有各自的权衡考量。相比之下，前文演示的基础实现由于逻辑直白，通常被称为基础 RAG（Vanilla RAG）或朴素 RAG（Naive RAG）。
>
> ![MemoryBank 维护着由 LLM 生成的过往事件摘要与用户画像信息](../site/assets/agai_0417.png)
>
> ***图 4-17.** MemoryBank 维护着由 LLM 生成的过往事件摘要与用户画像信息*
>
> ![将 MemoryBank 应用于 RAG 的完整流程](../site/assets/agai_0418.png)
>
> ***图 4-18.** 将 MemoryBank 应用于 RAG 的完整流程*

### Agentic RAG

在基础 RAG 中，向量数据库可视为 LLM 的长期记忆；但 LLM 只能被动*接收*外部检索好的相关片段，对检索什么内容毫无能动性（Agency）。

而在 Agentic RAG 中，核心主体由裸 LLM 变为 Agent：外部数据库被封装为可按需调用的工具，由 Agent 自主掌控检索内容。Agent 通常挂载一个或多个外部知识库，重新掌握了检索决策的能动性。如图 4-19 所示，Agent 会先自主选择目标数据源并发起检索，再根据返回结果判断是直接生成回答，还是发起新一轮检索以补充上下文。

![Agentic RAG](../site/assets/agai_0419.png)

***图 4-19.** Agentic RAG*

在单 Agent 系统中，Agentic RAG 充当路由层：面对多个外部知识源，由 Agent 自主决定调用哪一个或哪几个。从架构上看，检索不再是 LLM 生成前的固定前置步骤，所有知识源与数据库均被封装为工具交由 Agent 调度。此外，Agentic RAG 也无需拘泥于仅用原始查询发起检索；如图 4-20 所示，Agent 可以先检索某一知识库提取关键线索，再基于新线索跨库发起二次检索。

![由单个 Agent 统一调控多个检索流程的 Agentic RAG](../site/assets/agai_0420.png)

***图 4-20.** 由单个 Agent 统一调控多个检索流程的 Agentic RAG*

Agentic RAG 并不局限于单 Agent 架构。在多 Agent RAG 系统中，多个 Agent 均可从外部数据源提取信息。常见模式是由一个能力更强的主控 Agent 统筹协调多个轻量级检索 Agent，各检索 Agent 分别专精于提取特定领域信息或对接特定知识源（见图 4-21）。需要注意，外部知识源不限于向量数据库，也可以是网页搜索，或是调用 Slack、Gmail 等外部服务 API。

![由多个 Agent 协同调控不同检索流程的 Agentic RAG](../site/assets/agai_0421.png)

***图 4-21.** 由多个 Agent 协同调控不同检索流程的 Agentic RAG*

换言之，将向量数据库挂载为工具后，检索不再是单次静态调用；Agent 可以动态决定查询语义记忆的轮次，直至收集到足以作答的上下文。对比前文表述可以看到，传统 RAG 的行为主体是“LLM”，而 Agentic RAG 的行为主体则是“Agent”，这一差异直观体现了系统在调度检索能力时的能动性与自主性（Autonomy）。

单 Agent 与多 Agent 架构各有利弊，选型时需紧密结合具体业务场景。工程实践中，建议优先以单 Agent 系统作为基线方案，尽可能控制架构复杂度。表 4-1 归纳了这两类架构的主要优缺点。

**表 4-1. 不同 RAG 系统的优缺点对比**

|  | 单 Agent RAG | 多 Agent RAG |
| --- | --- | --- |
| 优势 | *成本效益高*——所需的 API 调用次数更少。
*系统更简单*——依赖项更少，便于调试排查。 | *模块化强*——可选用专用的小型 LLM，且易于按需替换。
*准确率上限更高*——多个 Agent 可以互相提供反馈并交叉校验幻觉。 |
| 劣势 | *单点故障风险*——缺乏外部反馈，错误容易层层累积放大。
*准确率上限较低*——数据源和检索结果过多时，容易撑满上下文窗口。 | *成本更高*——需要并行运行多个 Agent，推高推理开销。
*复杂度高*——更难定位错误源头，也更难理清局部错误对全局流程的影响。 |

下面结合该领域具有代表性的论文与工程实现，剖析典型 Agentic RAG 系统的工作机制。

> **[!NOTE] 注**
>
> Agentic RAG 的完整代码实现收录于本书配套 [GitHub 代码仓库](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents) 的 Notebook 中。由于当前的 `TinyAgent` 尚未实现自主执行循环，相关实战 Notebook 将安排在第 6 章之后；届时各核心模块将完成整合，使 Agent 具备一定程度的自主性。
>
> 此外，如前文所述，Agentic RAG 高度依赖工具调用机制，这部分内容将在第 5 章深入展开。

#### A-MEM

A-MEM 是一种很有新意的 Agentic RAG 方案，这套 Agentic 记忆系统的设计灵感源自著名的卡片盒笔记法（Zettelkasten）。[^7] 卡片盒笔记法围绕三大核心要素展开：原子性（Atomicity）、超文本笔记（Hypertextual Notes）与个性化（Personalization）。

所谓原子性，是指每张卡片（Zettel，即单条笔记）只应记载一个独立的知识单元（称为一个“原子”）。例如，某张卡片只简要记录“记忆在 Agentic 系统中是如何工作的”。

超文本笔记则强调卡片之间彼此引用，相互阐释或延展内容。例如，上述关于 Agent 记忆的卡片可与介绍 RAG 的卡片建立链接，因为二者同属记忆机制范畴，存在明确关联。图 4-22 展示了原子性与超文本笔记的结合方式：各原子卡片通过链接交织成知识网络，逐步聚合成更高层级的主题簇，进而形成贴合特定认知脉络的个性化知识结构。

![在卡片盒笔记法中，每张卡片只聚焦单一主题（原子性），并可指向其他相关卡片（超文本笔记）](../site/assets/agai_0422.png)

***图 4-22.** 在卡片盒笔记法中，每张卡片只聚焦单一主题（原子性），并可指向其他相关卡片（超文本笔记）*

A-MEM 将卡片盒笔记法的理念引入 Agentic 记忆体系，通过构建彼此关联的笔记网络来管理记忆。在 Agent 语境下，每条笔记都代表一段独立记忆，包含以下五项内容：

- 与环境发生的一轮原始*交互*（即单个对话/行动轮次）
- 该轮交互的*时间戳*
- 由 LLM 生成、用于捕捉核心概念的*关键词*
- 由 LLM 生成、用于对交互归类的*标签*
- 由 LLM 生成的*上下文描述*

通过将记录粒度锁定在“单轮交互”这一最小单元上，A-MEM 严格践行了原子性原则。随后，系统会对笔记信息做向量化编码，以便日后快速检索相关内容（见图 4-23）。注意，除时间戳外的其余字段会拼接在一起，为整条笔记（记忆）生成单一的嵌入向量；而时间戳则作为元数据保留下来，供结构化查询使用。

![A-MEM 笔记的原子性：每条笔记只包含单轮交互，并由嵌入模型统一编码为向量](../site/assets/agai_0423.png)

***图 4-23.** A-MEM 笔记的原子性：每条笔记只包含单轮交互，并由嵌入模型统一编码为向量*

该方案直接将生成的笔记嵌入向量作为笔记的核心标识符之一。为建立新笔记与既有记忆之间的关联，系统会计算新笔记向量与全部历史记忆的相似度，先召回 Top-K 条候选记忆，再交由 LLM 判定其中哪些候选记忆应与新记忆建立链接。

新记忆入库并完成链接后，系统还会引导 LLM 根据新增内容反向更新关联旧记忆的标签、关键词与描述。由此形成双向演进机制：新记忆与既有记忆建立连接，既有记忆的表征也随新信息的注入同步刷新。图 4-24 展示了这一以记忆笔记构建、持续动态演进的数据库架构。

![A-MEM 将每条笔记的嵌入向量融入这套类 RAG 流水线，依次完成搜索、检索、更新与新增笔记](../site/assets/agai_0424.png)

***图 4-24.** A-MEM 将每条笔记的嵌入向量融入这套类 RAG 流水线，依次完成搜索、检索、更新与新增笔记*

借助这套 Agentic RAG 系统，Agent 可随时检索 A-MEM 中与当前查询相关的历史记忆。笔记间的链接关系也会在检索阶段发挥作用：Agent 除获取直接命中的笔记外，还可进一步调取与该笔记相连的全部关联笔记。

上述架构再次印证了 Agent 记忆系统与人类认知机理的呼应关系：人类存储与调用知识的方式，持续为 Agentic 记忆系统的设计提供重要启发。

#### Search-o1

近期另一项代表性的 Agentic RAG 方案是 Search-o1，该方法在推理轨迹的生成过程中按需检索并嵌入相关上下文，以进一步增强推理模型的能力。[^8] 不同于先完成检索、拼入输入 Prompt 后再启动生成，Search-o1 允许 LLM *在推理过程中*随时发起检索。二者的核心差异在于：前者是在推理前向模型注入外部信息，后者则是由模型在思考阶段按需调取信息。具体实现上，Agent 通过输出 `<|begin_search_query|>` 与 `<|end_search_query|>` 特殊 Token 触发搜索，再用 `<|begin_search_result|>` 与 `<|end_search_result|>` 封装检索返回的结果。图 4-25 展示了这一推理期 Agentic RAG 机制。

![在推理阶段按需调用 Agentic RAG 以增强推演质量，并输出最终回答](../site/assets/agai_0425.png)

***图 4-25.** 在推理阶段按需调用 Agentic RAG 以增强推演质量，并输出最终回答*

借助同步检索工具与结构化模型调用，将 RAG 融入推理过程后，模型就能在思考中反复打磨推理链条，直到对最终结论有充分把握为止。这种动态机制与常规 Agentic RAG 明显不同：它可以在单次生成流程内部自主闭环完成，而不必在外部拆成多次独立的模型调用循环。

不过，若将召回的原始文档直接拼接进推理轨迹，会带来明显的副作用：原始文档往往篇幅冗长且夹杂无关噪声，容易打断连贯的推理流程。为此，Search-o1 引入了文档内推理（Reason-in-Documents）模块。该模块结合搜索查询、召回文档与当前推理轨迹，将冗杂的原始文本提炼为聚焦主线的推理步骤。具体而言，系统会调用 Agent 自身的推理模型对召回文档先行提纯，使其与当前的推理脉络保持一致。

在常规 Agentic RAG 中，检索出的信息只是原样拼接到上下文里，并不关心后续究竟该*如何*消化这批信息；而让同一个推理型 LLM 先把外部资料加工成契合当前推理轨迹的形态，就能保持整条思考链路的连贯性。图 4-26 展示了 Search-o1 系统的整体架构。

![Search-o1 利用 LLM 压缩检索结果，剔除冗余干扰，生成更精炼高效的上下文](../site/assets/agai_0426.png)

***图 4-26.** Search-o1 利用 LLM 压缩检索结果，剔除冗余干扰，生成更精炼高效的上下文*

这套机制通常用于访问长期记忆或外部语义记忆，为解答复杂查询补充背景知识。例如，面对“火烈鸟为什么是粉红色的？”这一查询，模型会在推理途中先检索维基百科。首轮结果表明，这一现象源于特定食物中的某种色素。模型将该线索纳入推理，随后发现仍需核实具体成分，便向另一外部数据库（如 arXiv）发起第二轮检索，最终确认该色素是丰年虾中常见的类胡萝卜素。

通过这种“边推理、边检索、边压缩”的迭代机制，模型可以在获取外部信息的当下即时展开推演，无需预先将所有潜在相关的资料一次性堆入上下文。

## 上下文工程

前文探讨了语义记忆、工作记忆等多种为 Agent 补充上下文的记忆形态。实际上，可注入 Agent 的上下文来源远不止这些，常见维度还包括：

- **系统提示词（System prompt）**：为 Agent 设定的核心背景与行为准则，规定了它应当如何行事（程序性记忆）
- **对话历史（Conversation history）**：既包含用户与助手之间的往来对话，也涵盖 LLM 的内部思考过程（工作记忆）
- **过往经验（Past experiences）**：记录工具调用过程中产生的具体事件、行动或观察结果，以及与用户相关的事实信息（情景记忆）
- **检索信息（Retrieved information）**：通常存放在向量数据库中、通过类 RAG 技术按需调取的外部知识（语义记忆）

当然，上面列出的并非全部。随着 LLM 与 Agent 技术不断发展，可接入的信息源也在日益丰富。我们可以为 Agent 汇集各式各样的信息源，引导它生成符合预期的回答。如图 4-27 所示，用户输入的查询或 Prompt，其实只是 LLM 完整上下文当中的一个子集。

![可输入给 LLM 的各类信息源概览（非穷尽列举）](../site/assets/agai_0427.png)

***图 4-27.** 可输入给 LLM 的各类信息源概览（非穷尽列举）*

完整的上下文送入 LLM 后，模型会随之输出一串 Token。从这个视角看，我们可以把 LLM 抽象成一个函数：接收若干输入 Token（即上下文），经过内部计算后生成输出 Token。要想针对特定任务优化输出 Token，无非有两条路径：要么通过训练或微调来优化 LLM 本身，要么直接优化输入端——也就是优化上下文（见图 4-28）。

![要想获得更优质的输出，既可以优化输入 Token，也可以打造更强大的 LLM。在这一视角下，LLM 可视为待优化函数的一部分。](../site/assets/agai_0428.png)

***图 4-28.** 要想获得更优质的输出，既可以优化输入 Token，也可以打造更强大的 LLM。在这一视角下，LLM 可视为待优化函数的一部分。*

换言之，提升输出质量（输出 Token）既可以从模型侧入手（训练或微调 LLM），也可以从输入侧入手（打磨送入 LLM 的上下文）。这种通过精心编排与优化输入 Token 来争取最佳输出质量的实践，就叫做*上下文工程*（Context Engineering）。从形式化角度看，它的目标是为特定任务寻找最优上下文配置，从而最大化 LLM 的输出质量。[^9] 如图 4-29 所示，传统的 Prompt 工程侧重于打磨系统和用户的 Prompt 本身，而上下文工程则着眼于全局，致力于优化送入模型的整套上下文。

![Prompt 工程致力于将最相关的信息提供给 LLM](../site/assets/agai_0429.png)

***图 4-29.** Prompt 工程致力于将最相关的信息提供给 LLM*

如今模型的上下文窗口持续扩展，Google 的 [Gemini 1.5](https://oreil.ly/Dp4fx) 早在 2024 年 2 月就已支持 100 万 Token 的上下文窗口。这很容易让人产生一种直觉推论：上下文工程无非是将与任务相关的各类资料悉数填入超长上下文窗口；而既然窗口容量足以容纳整个数据库，RAG 似乎也就失去了存在意义。

2023 年至 2024 年初，评估长上下文 LLM 的常用基准是大海捞针（Needle-in-a-Haystack，NIAH）测试。[^10] 测试逻辑很直观：将一条随机事实（“针”）嵌入超长上下文（“大海”）的特定位置，要求模型准确检索出该语句。遍历不同的插入位置与上下文长度，即可度量 LLM 的长上下文检索能力。由于生成的可视化热力图直观醒目，Anthropic（Claude 2.1）与 Google（Gemini 1.5）等头部厂商均曾采用该基准展示长上下文性能。[^11]<sup>,</sup>[^12]

图 4-30 展示了一幅典型的大海捞针测试结果示意图。可以看到，随着上下文长度不断增加（如右上象限所示，即信息位于文档靠前位置且上下文总长度较大时），LLM 的检索准确率会出现明显滑坡。

![典型大海捞针测试的模拟结果示例：随着上下文窗口逐渐填满，检索准确率随之下降，且位于上下文中间区域的信息往往最难被准确找回。](../site/assets/agai_0430.png)

***图 4-30.** 典型大海捞针测试的模拟结果示例：随着上下文窗口逐渐填满，检索准确率随之下降，且位于上下文中间区域的信息往往最难被准确找回。*

然而，“大海捞针”终究只是一项单纯的检索任务，并不能反映更深层的长上下文理解能力——比如跨越数十万个 Token 进行综合推理。对于必须同时兼顾语义记忆、工作记忆等多种形态与不同长度上下文的 Agent 来说，这一局限性尤为突出。

此后，学界陆续推出了 RULER 等新一代基准测试，[^13] 引入多跳追踪（Multi-hop Tracing）与信息聚合（Aggregation）等任务，以评估简单检索之外的复杂长上下文能力。RULER 论文指出，许多在 NIAH 测试中表现优异的模型，在 RULER 基准上的性能均随上下文拉长而显著衰减。其他多项研究（如 Li, Tianle 等人 2024 年及 Levy, Mosh 等人 2024 年的工作）[^14]<sup>,</sup>[^15] 也得出了一致结论：盲目填满上下文窗口反而会损害模型性能。业界甚至将这一现象称为“上下文腐化”（Context Rot），[^16] 凸显了控制输入信息质量的重要性。况且，即便整个上下文窗口填入的都是高质量信息，LLM 也往往难以在海量细节中高效甄别重点。未来随着模型能力演进，这一瓶颈或许会有所缓解，但确保输入信息精炼且关键始终不可或缺。因此，必须对上下文窗口进行精细构建与管理，这也正是上下文工程的核心价值所在。

算力成本与推理延迟是管控上下文窗口的另一核心动因。理论上，确实可以将整个外部数据库、完整对话历史以及大量参考示例悉数填入 200 万 Token 的超长上下文；但底层 LLM 必须处理全部输入 Token，不仅会导致推理延迟急剧上升，更长的上下文还会显著增加显存（VRAM）开销，大幅推高服务成本。因此，不加筛选地向模型倾倒全部数据在工程上并不可行。

上下文工程的目标是在恰当的位置、以恰当的格式，将恰当的信息编排进模型的上下文窗口，在提供充足背景信息的同时避免干扰模型注意力。如图 4-31 所示，上下文工程并非设法填满窗口，而是有策略地筛选与组织信息。回到前文“LLM 即函数”的类比，上下文工程的本质就是优化输入 Token 序列，以产出质量最优的输出 Token。

![上下文工程讲究有策略地只将最相关的信息编排进上下文中](../site/assets/agai_0431.png)

***图 4-31.** 上下文工程讲究有策略地只将最相关的信息编排进上下文中*

输入过多或掺杂无关信息会推高算力开销并拉低输出质量；反之，若上下文匮乏或组织格式低效，LLM 又会因缺乏必要背景而难以准确理解任务。二者的核心在于精细权衡：提供恰到好处的相关信息，使模型达到最优表现。换言之，上下文工程本质上是一个系统架构问题，需要统筹多个动态环节，高效完成既有信息与新生成信息的追踪、存储和检索。

在推进上下文工程时，前文介绍的各类高效记忆管理技术都能直接派上用场。例如，MemoryBank 会动态调整每条记忆的权重，只为对话保留真正重要的历史沉淀；Search-o1 则会先压缩检索到的文档，滤除噪声，只把核心有效成分回传给推理链路。随着系统内的信息流日益复杂，这类动态记忆机制在上下文工程中将发挥极大价值。

### 多 Agent 系统中的上下文工程

第 8 章将深入探讨多 Agent 系统，即部署一组协同工作的 Agent 共同解决复杂问题（例如在深度调研 Agent 系统中配备专门的摘要 Agent）。在多 Agent 架构下，上下文工程的难度显著上升：系统不仅要管理主 Agent 的上下文，还需分别维护其余各个 Agent 的上下文；同时，Agent 之间的通信交互本身也构成了彼此共享上下文的一部分。

为管理复杂的上下文网络，可参考深度调研 Agent 的设计，引入轻量级 Agent 分担部分上下文负载。针对特定子任务，采用搭载小参数量 LLM 的轻量级 Agent 独立处理局部上下文，即可为主 Agent（又称编排 Agent）节省大量上下文空间与算力开销。这类专职化的小型 Agent 十分契合上下文工程的需求：局部上下文体量更小、更易管控，职责边界清晰，也更便于测试与调试。相比让单个 Agent 同时兼顾繁杂的任务与全局上下文，通过任务解耦实现分治往往能显著提升系统的稳健性。

### 优化上下文

本章前面探讨了管理 LLM 与 Agent 记忆及上下文的多种技术手段。决定向上下文中注入哪些内容、如何组织格式，是一项涉及多维度的工程问题，需要结合 Agent 架构的各个环节统筹考量。大多数上下文优化策略都建立在 Agent 记忆模块这一核心上下文来源之上，同时也涵盖 System Prompt 与工具定义（Tool Schema）的协同优化。

上下文优化的具体策略众多，下面重点剖析最常用的几类方案。

#### 上下文追踪与存储

在向 Agent 注入潜在相关的上下文之前，系统首先需要对这些信息进行追踪与持久化存储。前文探讨各类记忆形态时已覆盖了其中大部分机制，尤其是记录 Agent 历史操作的情景记忆。情景记忆虽然归属于长期记忆，但与对话历史紧密相关，因为 Agent 的执行轨迹通常直接记录在消息序列中。

上下文追踪并不局限于记录 Agent 的事件轨迹，还涵盖对外部知识源（如提供补充上下文的企业私有数据库）的统筹管理。构建这些知识源之前，需预先明确拟追踪的信息类型。这看似直观，实则可纳入追踪的维度相当广泛：

- **Agent 行为（Agent behavior）**：Agent（以及各 Subagent）的工具调用记录；工具输出与中间结果；Agent（及 Subagent）之间的交互；内部推理步骤；对话历史；失败与成功记录。
- **用户行为（User behavior）**：用户意图（显式请求与目标）；用户反馈（修改、批准、拒绝）。
- **知识源（Knowledge sources）**：用于保证可复现性与审计追踪的私有数据库快照；外部文档（通过 RAG、API 等方式接入）；*PLAN.md*、*REQUIREMENTS.md* 等结构化产物文件。
- **系统级信息（System-level）**：系统配置（LLM 超参数、可用工具列表等）；策略规范（护栏（Guardrails）、约束条件等）。

以上列出的只是可供追踪的部分典型示例。在实际落地时，并非每项信息都值得收集；与此同时，隐私合规与安全边界等额外约束也往往必须纳入其中。正如后文将看到的，系统化地追踪这些上下文信息，不仅有助于精准传达用户意图，更是调试排查复杂 Agent 系统的得力抓手。

#### 上下文筛选

各类数据库就绪后，优化上下文的首要环节是建立精准的上下文筛选机制。如前文所述，RAG 是筛选相关信息的典型技术手段。前文已介绍了若干 RAG 改进变体，下面进一步探讨如何直接提升检索筛选环节的精度。

在 RAG 中，原始文档通常会被切分为句子或段落等细粒度分块（Chunk），以隔离不同主题的信息。执行 RAG 流水线检索时，系统通常会返回一组候选文档分块。例如，在向量数据库中检索“气候变化的成因”，系统可能召回涉及温室气体、工业活动与森林砍伐的多篇文档；这些文档虽未必直接给出完整答案，但均与查询主题相关。

为优化这一筛选过程，我们可以引入重排序器（Reranker）对初步召回的文档集做二次精排。重排序器通常本身就是一个语言模型，它会同时接收用户查询与召回的候选文档，综合评估每篇文档与查询的相关性以及文档之间的关联度，对候选结果重新排序（见图 4-32）。由于只处理初筛召回的少量候选文档（而非整座数据库），重排序器得以结合每篇文档的完整上下文做深度比对；精排完成后，我们只需择优保留相关性最高的前几篇文档即可。

![重排序负责对初步召回的候选结果集做二次优选排序](../site/assets/agai_0432.png)

***图 4-32.** 重排序负责对初步召回的候选结果集做二次优选排序*

重排序广泛应用于搜索类场景。例如在深度调研任务中，Agent 需围绕特定课题检索并归纳最相关的学术论文；初筛阶段往往会命中数以千计的相关文献，借助重排序即可大幅收敛候选集合。

当然，重排序只是筛选和构造优质上下文的众多手段之一。我们还可以规范化输出结构，确保 Agent 的回复拆分为清晰的逻辑板块，只保留必要成分；同样地，也可以引入业务规则，为那些始终提供关键背景的信息赋予更高权重（作用类似于 System Prompt）。

此外，上下文筛选也包括“为特定的 Agent 匹配专属上下文”。通过在多个专职 Agent 之间实施上下文隔离，每个 Agent 只需聚焦局部子问题，避免受庞杂的全局上下文干扰。

#### 上下文压缩

上下文工程的核心目标，是在“放什么内容”与“放多少内容”之间找到最佳平衡点。因此，尽可能精简与压缩上下文（Context Compression）是一项至关重要的优化策略。

一种常见的压缩策略是本章开头介绍的摘要压缩，即调用 LLM 为对话历史提炼摘要。如前文 Search-o1 所示，这一思路同样可延伸至 RAG 流水线的输出端，利用 LLM 对召回的文档进行二次提炼与浓缩。

压缩上下文的另一重要路径是消除冗余。即便经过重排序，排名前五的候选结果仍可能高度雷同；将这些文档拼接在一起无法带来额外收益，反而会徒增上下文开销。因此，理想的结果集不仅要与查询高度相关，还应确保入选的每篇文档都能贡献增量信息，而非重复已有内容。

无论面对的是 RAG 流水线召回的文档还是其他检索片段，用来去重提纯的一项经典技术是最大边际相关性（MMR）。[^17] 该算法利用预先计算好的相关性向量与冗余度矩阵，在相关性与文档多样性之间实现动态平衡。

第一步，计算每篇召回文档的嵌入向量与查询嵌入向量之间的相似度，得到一个*相关性向量*（Relevance Vector），其中每个数值代表对应文档与当前查询的相似（相关）程度（见图 4-33）。

![计算查询嵌入向量与各召回文档嵌入向量之间的相似度，生成相关性向量](../site/assets/agai_0433.png)

***图 4-33.** 计算查询嵌入向量与各召回文档嵌入向量之间的相似度，生成相关性向量*

第二步，两两计算所有召回文档之间的相似度，构建*冗余度矩阵*（Redundancy Matrix），用于识别并剔除与已选文档高度重复的候选条目（见图 4-34）。

![两两计算所有召回文档嵌入向量之间的相似度，构建出冗余度矩阵](../site/assets/agai_0434.png)

***图 4-34.** 两两计算所有召回文档嵌入向量之间的相似度，构建出冗余度矩阵*

随后，结合相关性向量与冗余度矩阵执行迭代筛选，找出既与查询高度相关、又与其余召回文档存在显著差异的条目。其中的核心超参数是 lambda（λ），可通过调节该参数控制输出结果的多样性程度（分值越高表明多样性越强）。至此，图 4-35 所示 MMR 核心公式的各项要素均已齐备。

![MMR 的核心计算公式](../site/assets/agai_0435.png)

***图 4-35.** MMR 的核心计算公式*

下面逐步拆解具体计算过程。初始状态下尚未选入任何文档，首先直接选取相关性向量中得分最高的条目，即文档 1（对应本例中的索引 *i*）。接着，将相关性向量乘以 λ，以设定相关性相对于多样性的权重。随后，对文档 1 之外的其余候选文档，从上述加权得分中减去 (1 – λ) 与冗余度向量的乘积；该冗余度向量记录了各候选文档在冗余度矩阵中与已选文档（当前仅为文档 1）的最高相似度。如图 4-36 所示，最终综合得分最高的文档 3 入选，成为下一篇兼具相关性与多样性的文档。

![MMR 利用冗余度向量计算并选出下一篇兼具多样性与相关性的文档](../site/assets/agai_0436.png)

***图 4-36.** MMR 利用冗余度向量计算并选出下一篇兼具多样性与相关性的文档*

继续执行上述迭代：此时不再仅与文档 1 比对，冗余度向量会取各剩余候选文档与已选集合（文档 1 或文档 3）相似度的最大值。本例的目标是将最初的 5 篇候选文档精简至 3 篇，因此只需再执行一轮迭代选出第 3 篇文档即可结束。

和重排序一样，MMR 也只是压缩检索输出的代表性技术之一。我们不必事事都依赖 LLM 直接改写压缩召回文档，完全可以借助 MMR 这类算法直接跳过彼此过于雷同的文档；同理，也可以结合各类去重（Deduplication）技术，在送入上下文前先行剔除实质重复的内容。

#### 上下文排序

上下文中信息的排列顺序，对 Agent 的最终表现同样至关重要。早期针对 Prompt 中关键信息摆放位置的研究发现，LLM 往往对 Prompt 开头和末尾的内容赋予更高注意力，[^18] 因而经常漏掉夹在中间区域的信息——这一现象被称为“迷失在中间”（Lost-in-the-Middle）。图 4-37 直观展示了这一规律。

![源自论文《Lost in the Middle》的“迷失在中间”现象标注示意图](../site/assets/agai_0437.png)

***图 4-37.** 源自论文《Lost in the Middle》的“迷失在中间”现象标注示意图*

这种偏重首尾、忽略中间的倾向与人类认知规律高度吻合。心理学中的序列位置效应（Serial-Position Effect）指出，人类回忆序列信息时，通常对首位（首因效应，Primacy Effect）和末位（近因效应，Recency Effect）的条目记忆最深，而对中间条目的回忆效果最差。[^19] “迷失在中间”主要出现在长上下文而非短文本场景，因此合理的上下文工程能够有效规避这一问题。由此也可见，LLM 的诸多行为特征与人类的认知倾向颇为相似。

### 上下文即规范

推进上下文工程最关键的一环在于思维范式的转变：注入 Agent 的上下文本质上是一种沟通媒介，不仅面向 Agent，也面向团队协作者。具体而言，提供给 Agent 的整套上下文（涵盖用户查询、*PLAN.md*、*REQUIREMENTS.md* 以及代码库等）共同承载了开发者的工程意图。例如，由编码 Agent 独立创建并提交 PR（Pull Request）时，仅在事后审查代码变更是否完整远远不够；最初的查询与 *PLAN.md* 等上下文文件构成了该 PR 的原始需求规范（Specification），同样应纳入版本追踪。

从这一视角来看，Agent 的上下文即功能特性的需求规范。随着 Agent 自主性不断提升，通过输入上下文留存并追溯其行为背后的原始意图愈发重要。相比主要面向终端用户的 Prompt 工程，上下文工程是典型的面向开发者的工程实践，要求清晰界定 Agent 执行特定任务的动因，而这一动因的起点正是用户的真实意图。

换个角度来看：若将 LLM 视为函数，仅保存函数的输出结果却随手丢弃传入的输入参数，显然违背基本的工程常识。完整留存输入上下文不仅能保障结果的可复现性，也有助于团队协作沟通，使开发者能够清晰回溯 Agent 选择特定工具、执行路径与最终输出的原因。此外，这种意图层面的可观测性也是调试 Agent 的重要抓手。

“上下文即规范”的理念在垂直行业中同样具有广泛的应用价值。不同业务场景所需的上下文差异巨大，例如医疗健康与法律合规所需的背景知识截然不同。因此，上下文工程不存在通用的单一模板，开发者需要结合医疗病历数据、学术研究文献等行业专属知识源，针对具体领域构建适配的上下文体系。

## 本章小结

本章系统探讨了为 LLM 与 Agent 赋予记忆的各类方法。我们首先介绍了短期记忆的核心技术，包括如何追踪对话历史，以及如何通过截断与摘要压缩将其控制在易于管理的范围内。短期记忆虽然常常被人低估，却是构建一切智能系统记忆能力的基石。

随后，我们深入探讨了长期记忆，涵盖传统 RAG 扩展方案（如 MemoryBank）以及 Agentic RAG 代表性架构（如 A-MEM 与 Search-o1）。这些方案大多从人类记忆机制中汲取灵感，引入了记忆衰减机制以及重要信息的动态评估策略。

最后，本章探讨了记忆机制的进阶方向——上下文工程。工程重心已从早期的手工打磨单条 Prompt，演进为对整个上下文窗口的统筹规划。围绕上下文对 Agent 的核心价值，本章系统梳理了从追踪、筛选、压缩到排序的完整优化链路。

上下文远不止于用户的一句 Prompt，它囊括了前文讨论的所有记忆形态，甚至还能进一步容纳工具定义等更多要素。在第 5 章中，我们将探讨如何借助工具这一核心组件进一步拓展 LLM 与 Agent 的能力边界，并深入剖析工具调用的底层机制与最佳实践；到了第 6 章，我们还将探索 Agent 的规划与反思能力——在那里，记忆同样扮演着举足轻重的角色。

[^1]: Sumers, Theodore et al. 2023. “Cognitive Architectures for Language Agents,” *Transactions on Machine Learning Research*.
[^2]: Zhang, Zeyu et al. 2024. “A Survey on the Memory Mechanism of Large Language Model based Agents,” *ACM Transactions on Information Systems*, 43(6):1-47.
[^3]: Hsieh, Cheng-Ping et al. 2024. “RULER: What’s the Real Context Size of Your Long-Context Language Models?” *arXiv*, 2404.06654.
[^4]: Lewis, Patrick et al. 2020. “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,” *NIPS’20: Proceedings of the 34th International Conference on Neural Information Processing Systems*, 9459-9474.
[^5]: 词袋（Bag-of-Words）是一种稀疏文本表示方法，通过统计每个词在文本中出现的频次来表征文档。由于单篇文档通常只包含总词表中的极小一部分词，最终生成的矩阵中绝大多数元素都为零，因此是一个稀疏矩阵。
[^6]: Zhong, Wanjun et al. 2024. “MemoryBank: Enhancing Large Language Models with Long-Term Memory,” *Proceedings of the AAAI Conference on Artificial Intelligence*, 38(17).
[^7]: Xu, Wujiang et al. 2025. “A-Mem: Agentic Memory for LLM Agents,” *arXiv*, 2502.12110.
[^8]: Li, Xiaoxi et al. 2025. “Search-o1: Agentic Search-Enhanced Large Reasoning Models,” *arXiv*, 2501.05366.
[^9]: Mei, Lingrui et al. 2025. “A Survey of Context Engineering for Large Language Models,” *arXiv*, 2507.13334.
[^10]: Kamradt, Gregory. 2023. “Needle in a Haystack–Pressure Testing LLMs,” GitHub, *https://github.com/gkamradt/needle-in-a-haystack*.
[^11]: Anthropic. 2023. “Long Context Prompting for Claude 2.1,” Blog post, *https://www.anthropic.com/index/claude-2-1-prompting*.
[^12]: Gemini Team Google et al. 2024. “Gemini 1.5: Unlocking Multimodal Understanding Across Millions of Tokens of Context,” *arXiv*, 2403.05530.
[^13]: Hsieh, Cheng-Ping et al. 2024. “RULER: What’s the Real Context Size of Your Long-Context Language Models?” *arXiv*, 2404.06654.
[^14]: Li, Tianle et al. 2024. “Long-Context LLMs Struggle with Long In-Context Learning,” *arXiv*, 2404.02060.
[^15]: Levy, Mosh et al. 2024. “Same Task, More Tokens: The Impact of Input Length on the Reasoning Performance of Large Language Models,” *arXiv*, 2402.14848.
[^16]: Hong, Kelly et al. “Context Rot: How Increasing Input Tokens Impacts LLM Performance,” *Chroma*, July 2025. *https://research.trychroma.com/context-rot*.
[^17]: Carbonell, Jaime and Jade Goldstein. 1998. “The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries,” *Proceedings of the 21st Annual International ACM SIGIR Conference on Research and Development in Information Retrieval*.
[^18]: Liu, Nelson F. et al. 2023. “Lost in the Middle: How Language Models Use Long Contexts,” *arXiv*, 2307.03172.
[^19]: Murdock, Bennet B. Jr. 1962. “The Serial Position Effect of Free Recall,” *Journal of Experimental Psychology*, 64(5):482.

---

## 配套代码与实战 Notebook

### `TinyAgent` 模块化源码（`illustrated_agents`）

#### `ch4.py`（[查看源码文件](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents/blob/main/src/illustrated_agents/chapters/ch4.py)）

```python
import json
import urllib.request

from illustrated_agents.utils import CodeAnnotator, DiffViewer, ChapterOverview
from illustrated_agents.chapters.ch2 import LLM, Trajectory
from illustrated_agents.chapters import ch2


class EmbeddingModel:
    """生成嵌入向量。"""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
    ):
        """使用指定的模型名称初始化嵌入模型。"""
        self.model = model
        self.base_url = base_url

    def embed(self, text: str) -> list[float]:
        """将文本转换为数值向量。"""
        # 向兼容 OpenAI 格式的 /embeddings 接口发送 POST 请求
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps({"model": self.model, "input": text}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as resp:
            response = json.loads(resp.read())

        # 提取并返回嵌入向量
        return response["data"][0]["embedding"]


class Memory:
    """用于存储对话历史的简易记忆模块。"""

    def __init__(self):
        self.messages = []

    def add(
        self, role: str, content: str, tool_call: dict | None = None, **kwargs
    ) -> None:
        """向记忆中添加一条消息。"""
        message = {"role": role, "content": content}

        # 工具调用
        if tool_call:
            message["tool_calls"] = [tool_call]

        # 将消息追加到记忆列表中
        self.messages.append(message)

    def get_messages(self) -> list[dict]:
        """获取所有消息。"""
        return self.messages


class TrimmingMemory(Memory):
    """仅保留最近两轮用户/助手对话的记忆模块。"""

    def add(self, role: str, content: str, **kwargs) -> None:
        # 先调用父类（Memory）的方法添加新消息
        super().add(role, content, **kwargs)

        # 随后保留系统消息以及最近两轮对话（共 4 条消息）
        system = [
            message for message in self.messages if message["role"] == "system"
        ]
        turns = [
            message for message in self.messages if message["role"] != "system"
        ]
        self.messages = system + turns[-4:]


class SummarizationMemory(Memory):
    """借助 LLM 将历史对话轮次压缩为滚动摘要的记忆模块。"""

    def __init__(self, llm: LLM):
        super().__init__()
        self.llm = llm

    def add(self, role: str, content: str, **kwargs) -> None:
        # 先调用父类（Memory）的方法添加新消息
        super().add(role, content, **kwargs)

        # 每完成一轮对话后，更新滚动摘要
        if role == "assistant":
            # 将已有摘要与新增的对话轮次拆分开
            summary = ""
            conversation = ""
            for message in self.messages:
                if message["role"] == "system":
                    summary = message["content"]
                else:
                    conversation += f"{message['role']}: {message['content']}\n"

            # 让 LLM 结合新对话扩充并更新摘要
            prompt = f"""Update the summary with the new conversation.

Summary: {summary}

Conversation:
{conversation}
Output the updated summary only."""
            response = self.llm.generate([{"role": "user", "content": prompt}])
            self.messages = [{"role": "system", "content": response.content}]


class RAGMemory(Memory):
    """基于 RAG 的长期记忆模块。"""

    def __init__(self, embedding_model: EmbeddingModel, documents: list[str]):
        super().__init__()
        self.embedding_model = embedding_model
        self.documents = documents
        self.embeddings = [embedding_model.embed(doc) for doc in documents]

    def add(self, role: str, content: str, **kwargs) -> None:
        # 在存入记忆前，用检索到的上下文增强用户查询
        if role == "user":
            context = "\n".join(self.search(content))
            content = f"""Context:
{context}

Question: {content}"""
        super().add(role, content, **kwargs)

    def search(self, query: str) -> list[str]:
        """返回与查询最相似的前 k 篇文档。"""
        query_embed = self.embedding_model.embed(query)
        scores = [self._cosine(query_embed, embed) for embed in self.embeddings]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.documents[index] for index in ranked[:3]]

    def _cosine(self, a: list[float], b: list[float]) -> float:
        """计算两个嵌入向量之间的余弦相似度。"""
        dot = sum(x * y for x, y in zip(a, b))
        norm = (sum(x * x for x in a) ** 0.5) * (sum(x * x for x in b) ** 0.5)
        return dot / norm


class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""

    def __init__(self, llm: LLM, memory: Memory):
        self.llm = llm
        self.memory = memory
        self.tools = None  # 第 5 章：添加工具
        self.planner = None  # 第 6 章：添加规划

        self.trajectory = Trajectory()

    def run(self, task: str) -> str:
        """让 Agent 执行指定任务。"""
        self.memory.add("user", task)
        self.trajectory.initialize(task)

        return self._step()

    def _step(self) -> str:
        """执行单个步骤。"""
        # 生成回复并写入记忆
        response = self.llm.generate(self.memory.get_messages())
        self.memory.add("assistant", response.content)
        self.trajectory.add(response)
        return response.content

    def _execute_action(self, action: str) -> str | None:
        """执行工具行动。"""
        # 占位实现——将在后续章节中完善
        return f"Executed action: {action}"


what_we_built = ChapterOverview(
    [
        ("agent.py", "updated", "Integrated `Memory` into your `TinyAgent`."),
        ("llm.py", None, ""),
        ("memory.py", "new", "Track conversation history."),
        ("trajectory.py", None, ""),
    ]
)

what_we_built_lt = ChapterOverview(
    [
        ("agent.py", None, ""),
        (
            "llm.py",
            "updated",
            "Add `EmbeddingModel` to support long-term memory.",
        ),
        (
            "memory.py",
            "updated",
            "Add `RAGMemory` to the TinyAgent in the form of RAG.",
        ),
        ("trajectory.py", None, ""),
    ]
)


what_we_built_st = ChapterOverview(
    [
        ("agent.py", None, ""),
        ("llm.py", None, ""),
        (
            "memory.py",
            "updated",
            "Add `TrimmingMemory` and `SummarizationMemory`.",
        ),
        ("trajectory.py", None, ""),
    ]
)


tinyagent_annotated = CodeAnnotator(
    TinyAgent,
    annotations={
        14: "1. The user's query is added to the `Memory` module",
        22: "2. Based on the current memory, the LLM generates a response.",
        23: "3. The response of the LLM is added to the `Memory` module.",
    },
)


memory_annotated = CodeAnnotator(
    Memory,
    annotations={
        5: "We keep track of a list of messages where each message is a dict with 'role' and 'content'.",
        11: """Whenever we add a new message, we append it to the list of messages and define the 
        role (e.g., 'user' or 'assistant') and the content of the message.""",
        (
            14,
            16,
        ): "Tool calls are tracked if they exist. This will be important in Chapter 5 when we add tools to our agent.",
        (
            20,
            22,
        ): "To retrieve the conversation history, we simply return the list of messages stored in memory.",
    },
)

tinyagents_diff = DiffViewer(
    ch2.TinyAgent, TinyAgent, "ch2.TinyAgent", "ch4.TinyAgent"
)
```

### 配套 Jupyter Notebooks

#### `chapter04.ipynb`（[查看 Notebook 原文件](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents/blob/main/chapter04/chapter04.ipynb) | [在 Colab 中运行](https://colab.research.google.com/github/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents/blob/main/chapter04/chapter04.ipynb)）

#### 第 4 章：记忆与上下文工程

> 探索保存对话与上下文记忆的核心方法

###### **【可选】** - 在 Google Colab 上安装依赖包 <img src="https://upload.wikimedia.org/wikipedia/commons/d/d0/Google_Colaboratory_SVG_Logo.svg" width=100>

若在 Google Colab（或其他云端环境）中运行本 Notebook，请**取消注释并执行**下方任一代码块以安装本章依赖。若直接调用云端模型服务商的 API，仅需运行下方第一个代码块：

```python
# %%capture
# !pip install illustrated-agents
```

---

💡 **注**：如果你想在使用 `ollama` 时启用 GPU 加速，请先配置好 GPU 运行时。在 Google Colab 中，依次点击菜单栏的 **Runtime > Change runtime type > Hardware accelerator > GPU > GPU type > T4**（代码执行程序 > 更改运行时类型 > 硬件加速器 > GPU > T4）。

随后，**取消注释**并运行下方代码块：

---

```python
# !apt-get install -y zstd > /dev/null 2>&1 && curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > /dev/null 2>&1 & sleep 3 && ollama pull gemma3:12b &
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

##### 1 - 选择 LLM

在每一章的开头，首先选定所要使用的 LLM：

```python
from illustrated_agents.chapters.ch2 import LLM

# Gemma 3 12B（无原生思考或工具调用能力）
llm = LLM(model="gemma3:12b")
```

若需切换其他 LLM，可参考以下本地与云端备选配置：

```python
# # llama.cpp
# llm = LLM(model="gemma-3-12B-it-Q4_K_M", base_url="http://127.0.0.1:8080")

# # LM Studio
# llm = LLM(model="gemma-3-12b-it", base_url="http://127.0.0.1:1234/v1")

# # OpenRouter
# import os
# llm = LLM(model="google/gemma-3-12b-it", base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
```

##### 2 - 添加 **`Memory`**

在上一章中，我们探讨了如何借助各类推理引擎选定合适的 LLM。本章将进一步探讨如何为它赋予记忆：

![../images/ch4.png](../site/assets/companion/ch4.png)

到目前为止，我们构建的 `TinyAgent` 存在一个明显缺陷：它本身是无状态的，既不追踪也记不住之前的对话。下面用第 2 章构建的 Agent 演示一下这个问题：

```python
from rich import print
from illustrated_agents.chapters.ch2 import TinyAgent

ch_2_agent = TinyAgent(llm=llm)
response = ch_2_agent.run("Hi! We are Maarten and Jay, authors of 'An Illustrated Guide to AI Agents'.")
print(response)
```

再次提问模型是否记得用户名字时，模型似乎已完全遗忘。准确地说，模型并非“忘记”了名字，而是本次请求根本未包含该信息。每次直接调用 LLM 时，模型都会从零开始推理，需要由外部显式传入上下文；若不回传历史对话，模型便无从获知此前的交互内容。

```python
response = ch_2_agent.run("Hi! What are our names?")
print(response)
```

尽管轨迹（Trajectory）中确实记录了我们一开始报上名字的那轮交互，但 Agent 在推理时并不能访问这份轨迹信息：

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(ch_2_agent.trajectory)
```

##### 3 - **`Memory`** 模块

如正文所述，记忆机制的实现方式多样，复杂场景下的工程设计颇具挑战。本示例先从简入手，仅追踪对话历史。需要注意，`Memory` 与 `Trajectory` 的定位不同：`Memory` 会显式传入 LLM 供推理使用，而 `Trajectory` 则记录更完整的执行过程，供开发者调试与观测。

我们即将构建的 `Memory` 模块采用标准的 `messages` 列表结构来追踪对话：

```json
[
    {
        "role": "user",
        "content": "Hi! We are Maarten and Jay, authors of 'An Illustrated Guide to AI Agents'."
    },
    {
        "role": "assistant",
        "content": "Hi Maarten and Jay! It's wonderful to meet you."
    }
]
```

这个模块的逻辑非常直观：每当用户发起查询或 LLM 返回回复时，就把新消息追加到列表中。因此，只需寥寥数行代码即可实现 `Memory` 模块：

```python
class Memory:
    """用于存储对话历史的简易记忆模块。"""

    def __init__(self):
        self.messages = []

    def add(
        self, role: str, content: str, tool_call: dict | None = None, **kwargs
    ) -> None:
        """向记忆中添加一条消息。"""
        message = {"role": role, "content": content}

        # 工具调用
        if tool_call:
            message["tool_calls"] = [tool_call]

        # 将消息追加到记忆列表中
        self.messages.append(message)

    def get_messages(self) -> list[dict]:
        """获取所有消息。"""
        return self.messages
```

下面结合代码注释，逐一说明各个方法的职责：

```python
from illustrated_agents.chapters.ch4 import memory_annotated; memory_annotated
```

##### 4 - 更新 `agent.py`

接下来把 `Memory` 集成到 `TinyAgent` 中，并同步更新 `_step` 方法，按以下三个步骤追踪对话历史：

1. 将用户的查询写入 `Memory` 模块。
2. 基于当前记忆中的完整上下文，由 LLM 生成回复。
3. 将 LLM 的回复写入 `Memory` 模块。

```python
from illustrated_agents.chapters.ch2 import Trajectory

class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""

    def __init__(self, llm: LLM, memory: Memory):
        self.llm = llm
        self.memory = memory
        self.tools = None  # 第 5 章：添加工具
        self.planner = None  # 第 6 章：添加规划

        self.trajectory = Trajectory()

    def run(self, task: str) -> str:
        """让 Agent 执行指定任务。"""
        self.memory.add("user", task)
        self.trajectory.initialize(task)

        return self._step()

    def _step(self) -> str:
        """执行单个步骤。"""
        # 生成回复并写入记忆
        response = self.llm.generate(self.memory.get_messages())
        self.memory.add("assistant", response.content)
        self.trajectory.add(response)
        return response.content

    def _execute_action(self, action: str) -> str | None:
        """执行工具行动。"""
        # 占位实现——将在后续章节中完善
        return f"Executed action: {action}"
```

下面高亮标出这几个核心步骤：

```python
from illustrated_agents.chapters.ch4 import tinyagent_annotated; tinyagent_annotated
```

下面通过代码差异视图展示 `agent.py` 的具体改动（红色表示删除，绿色表示新增）：

```python
from illustrated_agents.chapters.ch4 import tinyagents_diff; tinyagents_diff
```

接下来，创建挂载了 `Memory` 的 `TinyAgent` 实例：

```python
# 为 Agent 挂载记忆模块
memory = Memory()
agent_with_memory = TinyAgent(llm=llm, memory=memory)
```

现在像刚才一样与模型对话，往记忆模块里写入第一轮交互：

```python
response = agent_with_memory.run("Hi! We are Maarten and Jay, authors of 'An Illustrated Guide to AI Agents'.")
print(response)
```

接入记忆模块后，继续基于首轮对话发起追问，验证模型能否准确答出名字：

```python
response = agent_with_memory.run("Hi! What are our names?")
print(response)
```

模型成功答出！这一效果正是通过持续累积并回传对话历史实现的。下面查看记忆模块的当前状态：

```python
agent_with_memory.memory.get_messages()
```

每当发起新提问时，上述完整消息列表都会一并传给 LLM，使模型看似“记住”了此前的对话。之所以给“记住”加上引号，是因为模型内部并未留存任何状态，只是由外部代码在每次请求时重新传入了历史对话。

执行轨迹（`Trajectory`）的结构与此前基本一致：`Trajectory` 负责按步记录模型的执行过程，结合 `Memory` 即可对照查看模型在推理时实际接收的上下文。

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(agent_with_memory.trajectory)
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

#### 本章构建成果

在本 Notebook 中，我们演示了如何为 `TinyAgent` 接入基础的 `Memory` 模块。目前框架中共包含三大核心组件（`LLM`、`Memory` 与 `TinyAgent`）：

```python
from illustrated_agents.chapters.ch4 import what_we_built; what_we_built
```

#### 后续步骤

接下来可按需选择学习路径：直接进入下一章（工具调用），或先实践本章配套的扩展 Notebook。
建议按以下顺序阅读本章扩展 Notebook：

* `chapter04_short_term_memory.ipynb`：演示短期记忆的多种优化方案，建议优先阅读。
* `chapter04_long_term_memory.ipynb`：演示如何基于 RAG 构建长期记忆。

下一章将进一步为 LLM 接入工具调用能力。尽管届时暂不涉及多步循环，但这是使 LLM 具备外部执行能力的关键第一步。

#### `chapter04_long_term_memory.ipynb`（[查看 Notebook 原文件](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents/blob/main/chapter04/chapter04_long_term_memory.ipynb) | [在 Colab 中运行](https://colab.research.google.com/github/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents/blob/main/chapter04/chapter04_long_term_memory.ipynb)）

#### 第 4 章：记忆与上下文工程

> 探索保存对话与上下文记忆的核心方法

###### **【可选】** - 在 Google Colab 上安装依赖包 <img src="https://upload.wikimedia.org/wikipedia/commons/d/d0/Google_Colaboratory_SVG_Logo.svg" width=100>

若在 Google Colab（或其他云端环境）中运行本 Notebook，请**取消注释并执行**下方任一代码块以安装本章依赖。若直接调用云端模型服务商的 API，仅需运行下方第一个代码块：

```python
# %%capture
# !pip install illustrated-agents
```

---

💡 **注**：如果你想在使用 `ollama` 时启用 GPU 加速，请先配置好 GPU 运行时。在 Google Colab 中，依次点击菜单栏的 **Runtime > Change runtime type > Hardware accelerator > GPU > GPU type > T4**（代码执行程序 > 更改运行时类型 > 硬件加速器 > GPU > T4）。

随后，**取消注释**并运行下方代码块：

---

```python
# !apt-get install -y zstd > /dev/null 2>&1 && curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > /dev/null 2>&1 & sleep 3 && ollama pull gemma3:12b && ollama pull embeddinggemma &
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

##### 1 - 选择 LLM

在每一章的开头，首先选定所要使用的 LLM：

```python
from illustrated_agents.chapters.ch2 import LLM

# Gemma 3 12B（无原生思考或工具调用能力）
llm = LLM(model="gemma3:12b")
```

若需切换其他 LLM，可参考以下本地与云端备选配置：

```python
# # llama.cpp
# llm = LLM(model="gemma-3-12B-it-Q4_K_M", base_url="http://127.0.0.1:8080")

# # LM Studio
# llm = LLM(model="gemma-3-12b-it", base_url="http://127.0.0.1:1234/v1")

# # OpenRouter
# import os
# llm = LLM(model="google/gemma-3-12b-it", base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
```

##### 2 - 接入 RAG

上一份短期记忆 Notebook 实现了截断与摘要压缩等短期记忆管理方案；本 Notebook 将进一步探讨如何基于 RAG 构建长期记忆。

首先封装 `EmbeddingModel` 类，通过兼容 OpenAI 格式的接口调用指定嵌入模型。本例选用 3.08 亿参数的嵌入模型 [EmbeddingGemma](https://ai.google.dev/gemma/docs/embeddinggemma)，参数规模远小于前文使用的 120 亿参数 LLM。

```python
import json
import urllib.request

class EmbeddingModel:
    """生成嵌入向量。"""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
    ):
        """使用指定的模型名称初始化嵌入模型。"""
        self.model = model
        self.base_url = base_url

    def embed(self, text: str) -> list[float]:
        """将文本转换为数值向量。"""
        # 向兼容 OpenAI 格式的 /embeddings 接口发送 POST 请求
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps({"model": self.model, "input": text}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as resp:
            response = json.loads(resp.read())

        # 提取并返回嵌入向量
        return response["data"][0]["embedding"]
```

随后初始化该类；由于底层后端同样基于 Ollama，我们可以直接沿用相同的本地服务地址。

```python
# 初始化 EmbeddingGemma
embedding_model = EmbeddingModel(model="embeddinggemma")

# 测试嵌入模型
output = embedding_model.embed("Dolphins are amazing!")
output
```

输出结果是一个包含 768 个数值的列表，各元素的取值介于 -1 到 1 之间。

借助这些向量即可度量不同文档之间的相似度，最常用的指标是余弦相似度（Cosine Similarity）。余弦相似度衡量两个嵌入向量在向量空间中的夹角，夹角越小，语义相似度越高；计算时先求两向量的点积，再除以各自模长的乘积进行归一化。

下面通过代码实际验证：

```python
from rich import print

# 生成嵌入向量
embedding_a = embedding_model.embed("I love flamingos.")
embedding_b = embedding_model.embed("Dolphins use echolocation.")
embedding_c = embedding_model.embed("Flamingos are pink birds.")

# 计算 A 与 B 之间的余弦相似度
dot_ab = sum(x * y for x, y in zip(embedding_a, embedding_b))
norm_a = sum(x * x for x in embedding_a) ** 0.5
norm_b = sum(x * x for x in embedding_b) ** 0.5
similarity_ab = dot_ab / (norm_a * norm_b)

# 计算 A 与 C 之间的余弦相似度
dot_ac = sum(x * y for x, y in zip(embedding_a, embedding_c))
norm_c = sum(x * x for x in embedding_c) ** 0.5
similarity_ac = dot_ac / (norm_a * norm_c)

print(f"Similarity between [bold]'I love flamingos.'[/bold] and [bold]'Dolphins use echolocation.'[/bold]: {similarity_ab}")
print(f"Similarity between [bold]'I love flamingos.'[/bold] and [bold]'Flamingos are pink birds.'[/bold]: {similarity_ac}")
```

基于这一原理，接下来我们要实现的 `RAGMemory` 类主要包含以下五个步骤：

1) 对 Agent 无法直接访问的所有外部文档生成嵌入向量（`__init__`）
2) 对用户的查询生成嵌入向量（`embedding_model.embed(query)`）
3) 比对嵌入向量，构建相似度矩阵（`.`）
4) 返回相似度最高的若干篇文档
5) 将这些文档拼接到 Prompt 中

```python
from illustrated_agents.chapters.ch4 import Memory

class RAGMemory(Memory):
    """基于 RAG 的长期记忆模块。"""

    def __init__(self, embedding_model: EmbeddingModel, documents: list[str]):
        super().__init__()
        self.embedding_model = embedding_model
        self.documents = documents
        self.embeddings = [embedding_model.embed(doc) for doc in documents]

    def add(self, role: str, content: str, **kwargs) -> None:
        # 在存入记忆前，用检索到的上下文增强用户查询
        if role == "user":
            context = "\n".join(self.search(content))
            content = f"""Context:
{context}

Question: {content}"""
        super().add(role, content, **kwargs)

    def search(self, query: str) -> list[str]:
        """返回与查询最相似的前 k 篇文档。"""
        query_embed = self.embedding_model.embed(query)
        scores = [self._cosine(query_embed, embed) for embed in self.embeddings]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.documents[index] for index in ranked[:3]]

    def _cosine(self, a: list[float], b: list[float]) -> float:
        """计算两个嵌入向量之间的余弦相似度。"""
        dot = sum(x * y for x, y in zip(a, b))
        norm = (sum(x * x for x in a) ** 0.5) * (sum(x * x for x in b) ** 0.5)
        return dot / norm
```

下面进行实战测试。首先准备一组 `TinyAgent` 本身无法直接获知的外部文档；此处仅以简短条目作为示例，实际生产环境中可扩展至成千上万篇文档。

```python
from illustrated_agents.chapters.ch4 import TinyAgent

# 载入外部文档初始化 RAGMemory
documents = [
    "Sarah works as a marine biologist studying coral reefs.",
    "Sarah lives in Lisbon, Portugal.",
    "Sarah's favorite hobby is rock climbing.",
    "Sarah favorite animals are flamingos.",
    "Sarah speaks fluent Spanish and Portuguese.",
    "Ilse is a software engineer at a renewable energy startup.",
    "Ilse lives in Amsterdam, the Netherlands.",
    "Ilse plays the cello in a local string quartet.",
    "Ilse's favorite author is Brandon Sanderson.",
    "Ilse's favorite animals are dolphins.",
]
memory = RAGMemory(documents=documents, embedding_model=embedding_model)

# 创建 Agent 并运行查询
agent = TinyAgent(llm=llm, memory=memory)
response = agent.run("What is Sarah's favorite animal?")
print(response)
```

```python
print(agent.memory.get_messages())
```

可以看到，系统召回了相似度排名前 3 的文档作为上下文。这既是 RAG 的优势，也是其局限所在：按需检索虽能大幅压缩传入模型的上下文体积，却无法保证召回内容的质量始终达标。在工程实践中，可以额外设定最低相似度阈值，仅保留得分达标的文档，而非无视绝对分值强行截取前 3 项。

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

#### 本章构建成果

在本章中，我们探讨了如何为 `TinyAgent` 接入 `Memory` 模块。目前框架中共包含三大核心组件（`LLM`、`Memory` 与 `TinyAgent`）：

```python
from illustrated_agents.chapters.ch4 import what_we_built_lt; what_we_built_lt
```

#### 后续步骤

下一章将进一步为 LLM 接入工具调用能力。尽管届时暂不涉及多步循环，但这是使 LLM 具备外部执行能力的关键第一步。

#### `chapter04_short_term_memory.ipynb`（[查看 Notebook 原文件](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents/blob/main/chapter04/chapter04_short_term_memory.ipynb) | [在 Colab 中运行](https://colab.research.google.com/github/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents/blob/main/chapter04/chapter04_short_term_memory.ipynb)）

#### 第 4 章：记忆与上下文工程

> 探索保存对话与上下文记忆的核心方法

###### **【可选】** - 在 Google Colab 上安装依赖包 <img src="https://upload.wikimedia.org/wikipedia/commons/d/d0/Google_Colaboratory_SVG_Logo.svg" width=100>

若在 Google Colab（或其他云端环境）中运行本 Notebook，请**取消注释并执行**下方任一代码块以安装本章依赖。若直接调用云端模型服务商的 API，仅需运行下方第一个代码块：

```python
# %%capture
# !pip install illustrated-agents
```

---

💡 **注**：如果你想在使用 `ollama` 时启用 GPU 加速，请先配置好 GPU 运行时。在 Google Colab 中，依次点击菜单栏的 **Runtime > Change runtime type > Hardware accelerator > GPU > GPU type > T4**（代码执行程序 > 更改运行时类型 > 硬件加速器 > GPU > T4）。

随后，**取消注释**并运行下方代码块：

---

```python
# !apt-get install -y zstd > /dev/null 2>&1 && curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > /dev/null 2>&1 & sleep 3 && ollama pull gemma3:12b &
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

##### 1 - 选择 LLM

在每一章的开头，首先选定所要使用的 LLM：

```python
from illustrated_agents.chapters.ch2 import LLM

# Gemma 3 12B（无原生思考或工具调用能力）
llm = LLM(model="gemma3:12b")
```

若需切换其他 LLM，可参考以下本地与云端备选配置：

```python
# # llama.cpp
# llm = LLM(model="gemma-3-12B-it-Q4_K_M", base_url="http://127.0.0.1:8080")

# # LM Studio
# llm = LLM(model="gemma-3-12b-it", base_url="http://127.0.0.1:1234/v1")

# # OpenRouter
# import os
# llm = LLM(model="google/gemma-3-12b-it", base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
```

在上一个基础 Notebook 中，我们结合不同推理引擎选定了 LLM，并接入了一个仅用于追踪对话历史的基础 `Memory` 模块。在本 Notebook 中，我们将进一步探索更多形态的短期记忆机制。

##### 2 - 添加 **`TrimmingMemory`**

第一种短期记忆优化策略非常直观：随消息增长执行滑动截断（Trimming）。一旦消息总量超出上下文窗口上限，便直接剔除最早的若干轮交互，直至剩余内容足以装入窗口。

得益于前文 `Memory` 模块已完成核心封装，只需极少代码即可实现截断策略。通过继承 `Memory` 类复用原有功能，并重写 `add` 方法，即可限制仅保留最近两轮对话（每轮由一条用户消息与一条助手消息组成）：

到目前为止，未挂载记忆的 `TinyAgent` 存在一个明显缺陷：它本身是无状态的，既不追踪也记不住之前的对话（正如第 2 章构建的 Agent 那样）：

```python
from illustrated_agents.chapters.ch4 import Memory

class TrimmingMemory(Memory):
    """仅保留最近两轮用户/助手对话的记忆模块。"""

    def add(self, role: str, content: str, **kwargs) -> None:
        # 先调用父类（Memory）的方法添加新消息
        super().add(role, content, **kwargs)

        # 随后保留系统消息以及最近两轮对话（共 4 条消息）
        system = [message for message in self.messages if message["role"] == "system"]
        turns = [message for message in self.messages if message["role"] != "system"]
        self.messages = system + turns[-4:]
```

下面连续发送几轮消息，验证 Agent 是否仅保留最近两轮对话：

```python
from illustrated_agents.chapters.ch4 import TinyAgent

# 创建 Agent
memory = TrimmingMemory()
agent = TinyAgent(llm=llm, memory=memory)

# 运行几轮交互
response_1 = agent.run("Hi! I'm reading 'An Illustrated Guide to AI Agents'.")
response_2 = agent.run("There are many flamingos in this book, why?")
response_3 = agent.run("What is 1+1?")
response_4 = agent.run("What is 2+2?")
```

接着像之前一样检查记忆中的消息内容：

```python
from rich import print
print(agent.memory.get_messages())
```

可以看到，记忆中确实只保留了最近两轮交互。这有助于将记忆开销压到最低，但也可能丢掉对话早期的重要信息。

与此同时，我们随时可以查看轨迹（`Trajectory`），其中依然保存着完整的对话过程：

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(agent.trajectory)
```

##### 3 - 添加 **`SummarizationMemory`**

另一种常见策略是调用 LLM 对历史对话执行摘要压缩：每结束一轮对话，即由同一个（或另一个）LLM 提炼摘要，并合并至整场对话的总摘要中。

摘要压缩有多种实现方式，例如对全部对话历史生成全局摘要，或仅压缩早期对话。本例直接复用同一 LLM 对全部对话历史维护滚动摘要，并借用 `system` 角色专门存放摘要内容，以便与 `user` 和 `assistant` 之间的常规消息隔离。

```python
class SummarizationMemory(Memory):
    """借助 LLM 将历史对话轮次压缩为滚动摘要的记忆模块。"""

    def __init__(self, llm: LLM):
        super().__init__()
        self.llm = llm

    def add(self, role: str, content: str, **kwargs) -> None:
        # 先调用父类（Memory）的方法添加新消息
        super().add(role, content, **kwargs)

        # 每完成一轮对话后，更新滚动摘要
        if role == "assistant":
            # 将已有摘要与新增的对话轮次拆分开
            summary = ""
            conversation = ""
            for message in self.messages:
                if message["role"] == "system":
                    summary = message["content"]
                else:
                    conversation += f"{message['role']}: {message['content']}\n"

            # 让 LLM 结合新对话扩充并更新摘要
            prompt = f"""Update the summary with the new conversation.

Summary: {summary}

Conversation:
{conversation}
Output the updated summary only."""
            response = self.llm.generate([{"role": "user", "content": prompt}])
            self.messages = [{"role": "system", "content": response.content}]
```

我们可以按如下方式使用 `SummarizationMemory`：

```python
# 创建 Agent
memory = SummarizationMemory(llm=llm)
agent = TinyAgent(llm=llm, memory=memory)

# 运行一次查询
response = agent.run("Hi, my name is Sarah. Why are flamingos pink?")
print(response)
```

此时记忆模块中的消息列表已经完成更新，只剩下一条存放摘要的 `system` 角色消息：

```python
print(agent.memory.get_messages())
```

接下来连续运行 Agent 几次，看看这份滚动摘要会如何变化。

```python
response = agent.run("Tell me about yourself.")
response = agent.run("What is your favorite color?")
response = agent.run("Are you fully autonomous?")
print(agent.memory.get_messages())
```

此时后续追问的新内容均已合并至滚动摘要中。

同样地，若需回溯未经压缩的完整执行轨迹：

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(agent.trajectory)
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

#### 本章构建成果

在本章中，我们探讨了如何为 `TinyAgent` 接入 `Memory` 模块。目前框架中共包含三大核心组件（`LLM`、`Memory` 与 `TinyAgent`）：

```python
from illustrated_agents.chapters.ch4 import what_we_built_st; what_we_built_st
```

#### 后续步骤

接下来可按需选择学习路径：直接进入下一章（工具调用），或继续阅读本章配套的另一份扩展 Notebook：

* `chapter04_long_term_memory.ipynb`：演示如何基于 RAG 构建长期记忆。

下一章将进一步为 LLM 接入工具调用能力。尽管届时暂不涉及多步循环，但这是使 LLM 具备外部执行能力的关键第一步。

---

> [← 第 3 章 推理型大语言模型](./03-reasoning-llms.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#04-memory) · [术语表](../glossary.md) · [第 5 章 工具使用、工具学习与协议 →](./05-tool-use.md)
