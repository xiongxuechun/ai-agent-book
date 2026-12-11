> [← 第 1 章 引言](./01-introduction.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#02-large-language-models) · [术语表](../glossary.md) · [第 3 章 推理型大语言模型 →](./03-reasoning-llms.md)

# 第 2 章 大语言模型

如第 1 章所述，大语言模型（LLM）驱动 Agent 从观察走向行动。图 2-1 展示了这一通用工作流，并用不同颜色区分了 Agent 与用户的交互区（左侧）和与环境的交互区（右侧）。

![Agent 充当用户与环境之间的桥梁](../site/assets/agai_0201.png)

***图 2-1.** Agent 充当用户与环境之间的桥梁*

不妨通过一个简单示例展开图中的循环：信息检索 Agent 借助网页搜索工具回答用户提问。

图 2-2 展示了具体的交互过程：

1. 用户向 Agent 提问。
2. Agent 调用网页搜索工具，从环境中获取信息。
3. 检索到的信息返回给 Agent，Agent 判断当前信息已足以回答用户的问题。
4. Agent 向用户输出最终回答。

![Agent 接收用户提问（左），调用网页搜索工具从环境中检索信息，再利用检索结果生成并返回回答（右）](../site/assets/agai_0202.png)

***图 2-2.** Agent 接收用户提问（左），调用网页搜索工具从环境中检索信息，再利用检索结果生成并返回回答（右）*

在基于 LLM 的 Agent 中，LLM 负责解析用户查询、选定行动方案、处理行动带来的环境反馈或观察结果，并向用户返回最终答复。

本章将剖析 LLM 的工作原理与构建过程，并面向不同背景的读者划分为上下两部分。

第一部分面向 Agent 开发者，从宏观层面概述 LLM：涵盖构建和分析 Agent 系统所需的核心直觉、能力边界与局限性，无需深究底层机制。

第二部分深入剖析模型内部结构与训练技术。这部分要求读者具备一定的机器学习基础，适合不仅想学会调用 LLM，更想探明其行为机理的读者。在排查 Agent 故障、开展模型选型或突破 Agent 能力上限时，这些底层认知大有裨益。

若你的重心在于构建 Agent，读完第一部分便已掌握所需知识，可直接进入下一章；待日后需要深究底层机制时，再回头阅读第二部分。

## 第一部分：大语言模型必备知识

语言模型是通过训练来预测和生成文本序列的系统。初学时，不妨先将其输入与输出看作词序列（更准确地说，是 Token 序列），其中每个 Token 可以是完整单词、子词片段、数字或标点符号。

### 输入与输出 Token

图 2-3 从输入与输出的视角展示了 LLM 的工作过程。输入文本（既可以是用户查询，也可以是环境反馈）首先被切分为 Token，随后送入语言模型。语言模型先生成第一个 Token，接着生成下一个，依此类推，直到输出完整回复。

![输入文本被切分为 Token（例如“flamingos”拆成“flamingo”和“s”两个 Token）后传入 LLM，LLM 按序逐个生成输出 Token，拼成最终回复](../site/assets/agai_0203.png)

***图 2-3.** 输入文本被切分为 Token（例如“flamingos”拆成“flamingo”和“s”两个 Token）后传入 LLM，LLM 按序逐个生成输出 Token，拼成最终回复*

生成输出文本的过程本质上是一个循环：模型每生成一个 Token，就将其追加到输入末尾，再重新处理这段新输入以生成下一个 Token。图 2-4 展示了其中的前两步。像这样将上一步的输出作为下一步输入的模型，称为*自回归模型*。

![模型根据输入 Token 生成“Flamingo”（第 1 步）；随后将该输出 Token 追加到输入末尾，继续生成下一个 Token“s”（第 2 步）](../site/assets/agai_0204.png)

***图 2-4.** 模型根据输入 Token 生成“Flamingo”（第 1 步）；随后将该输出 Token 追加到输入末尾，继续生成下一个 Token“s”（第 2 步）*

### 从语言建模到驱动 Agent

如前所述，驱动 Agent 的 LLM 起初只是通用语言模型。模型完成第一阶段训练后，得到的便是基座语言模型（Base Language Model）。但要胜任 Agent 的驱动核心，基座模型还需具备一系列特定能力。为此，模型研发团队会在随后的后训练（Post-Training）阶段继续训练 LLM，使其学会按特定格式解析输入并生成输出，进而支撑这些目标能力。

#### System Prompt（系统提示词）

语言模型通常由某个主体（如一家企业）负责部署，用来服务特定用户群体（如企业员工）。部署方需要一种机制来规定模型的预期行为，且这些规定的优先级必须高于终端用户的请求。

这正是 *System Prompt* 的职责：作为高优先级输入，它在模型读取任何用户 Token 之前便先行设定好行为准则。由于 System Prompt 作用于推理调用阶段而非训练阶段，部署方无需改动底层模型即可灵活定制其行为。

图 2-5 展示了将 System Prompt 拼接到用户消息开头的方式，并给出了用结构化标记区分输入与输出各部分的简单示例。图中的简化写法参考了 OpenAI 的 [Harmony 格式](https://oreil.ly/T-966)，2025 年发布的 OpenAI [GPT-OSS](https://oreil.ly/jGgkO) 等模型均采用这套规范。

![在完整输入送入 LLM 之前，前置在用户消息开头的 System Prompt 会约束模型的回复方式（此处指示模型“如实回答”）](../site/assets/agai_0205.png)

***图 2-5.** 在完整输入送入 LLM 之前，前置在用户消息开头的 System Prompt 会约束模型的回复方式（此处指示模型“如实回答”）*

#### 多轮对话

ChatGPT 等主流 LLM 系统通常将交互建模为用户与 AI 聊天机器人的多轮对话。借助这一结构，LLM 得以追踪长对话脉络，并在历史记录中区分每条消息的发言角色。第 4 章还会进一步探讨该机制：它也是为 LLM 提供对话记忆、使其回溯早期消息的基础手段。

#### 工具使用

对话格式还定义了语言模型执行行动的规范：LLM 按约定格式输出文本，指明要调用的软件函数；外层的 Agentic 软件封装层捕获这些特定模式后，代为执行对应的函数调用。可用函数清单通常写入 System Prompt，用于告知 LLM 当前可执行哪些行动。

第 5 章将专门讲解工具的定义、调用与输出处理。此处先行引入，旨在让你直观了解语言模型输入与输出文本的实际形态，看清它们如何支撑 LLM 驱动 Agent。

图 2-6 展示了一条传给 LLM 的消息示例，其中包含 System Prompt、多轮历史对话以及用户的最新提问。LLM 在回复时选择调用网页搜索工具，以检索回答该问题所需的信息。

![LLM 针对用户提问发出工具调用（携带结构化查询参数的 `web_search`），待工具执行完毕后再继续推进对话](../site/assets/agai_0206.png)

***图 2-6.** LLM 针对用户提问发出工具调用（携带结构化查询参数的 `web_search`），待工具执行完毕后再继续推进对话*

图中所示的全部输入文本都会先切分为 Token 再送入 LLM，而输出文本则由 LLM 每次一个 Token 逐步生成。

### TinyAgent

LLM 是 Agent 的大脑，也是 `TinyAgent` 首先要实现的核心组件。第一步是模型选型：综合硬件条件、应用场景与模型能力，市面上有数百款模型可选。Gemma 4 等新一代模型在训练阶段便内建了原生推理与工具调用能力，并提供适配不同硬件的参数规格。但本书不打算只演示开箱即用的原生推理与工具调用，还将带你从零实现这两项机制。

因此，全书将并行采用两种实现路径，分别从 Prompt 驱动与模型原生驱动两个视角演示上述能力。亲手用各类 Prompt 技术搭建一遍后，你就能透彻理解新一代模型究竟是如何习得原生推理与工具调用能力的。

基于这一思路，全书固定选用两款模型：一款完全不具备原生推理与工具调用能力（Gemma 3），另一款则专门针对推理与工具调用做过训练、擅长处理 Agentic 任务（Gemma 4）。两个系列均提供多种参数规格，通常参数规模越大，模型能力越强。本书选用 120 亿参数的 [Gemma 3 12B](https://oreil.ly/GTvvJ)，以及有效参数量为 40 亿的轻量版 [Gemma 4 E4B](https://oreil.ly/zhw45)。

#### 大语言模型

动手编写充当“大脑”的 LLM 核心类之前，先介绍与 LLM 交互的通用方式：OpenAI 接口规范（OpenAI-endpoint）。该规范统一了 LLM 推理的请求字段、参数与响应结构，确保每次调用都能拿到格式一致的返回结果。2022 年 OpenAI 发布 GPT 3.5 时，正式确立了这套解析 LLM 响应的行业标准。

调用该接口通常需要传入以下几项信息：

- **`base_url`**：托管 LLM 的服务地址（URL）
- **`api_key`**：访问托管 LLM 所需的密钥
- **`model`**：所调用的 LLM 模型名称
- **`messages`**：发送给 LLM 的对话消息

正式调用模型之前，需要先在本地拉起 LLM 推理服务。操作其实非常简单，目前已有多种成熟的本地模型下载与托管工具，主流方案包括 [Ollama](https://ollama.com)、[LMStudio](https://lmstudio.ai) 和 [llama.cpp](https://oreil.ly/XYUKj)。其中 Ollama 与 LMStudio 开箱即用，对开发者和非技术用户都很友好；llama.cpp 则更适合开发者深度定制。本书默认采用 Ollama，它会在本地 *http://localhost:11434/v1/* 暴露推理服务。当然，无论本地部署还是云端托管，只要推理引擎兼容 OpenAI 接口规范（主流引擎均已支持），都可以直接替换使用。

[安装好 Ollama](https://ollama.com/download) 后，执行以下命令即可下载所需模型：

```bash
ollama pull gemma4:e4b
ollama pull gemma3:12b
```

如前所述，每款 LLM 都有各自特定的 Prompt 模板，用来规定传入模型的文本格式。好在大多数推理引擎（如 Ollama）都提供了 `messages` 结构来自动完成格式转换，省去了逐一查阅各模型模板的麻烦。`messages` 是一种通用的对话组织格式，用来记录用户（`user`）与 LLM（`assistant`）之间的多轮问答。只要按 `messages` 结构与 LLM 交互，推理引擎就会自动将其转换为目标模型对应的 Prompt 模板。

下面按该结构调用 OpenAI 兼容接口并获取响应。响应体虽支持并行返回多条候选结果，但常规调用通常只生成一条，因此重点查看首条结果 `result["choices"][0]` 即可：

```python
import json
import urllib.request
 
# 构造请求数据
data = json.dumps(
    {
        "model": "gemma4:e4b",
        "messages": [{"role": "user", "content": "Hi! How's life?"}]
    }
).encode("utf-8")
 
# 发送 POST 请求
req = urllib.request.Request(
    url="http://localhost:11434/v1/chat/completions",
    data=data,
    headers={"Content-Type": "application/json"}
)
 
# 解析响应
with urllib.request.urlopen(req) as response:
    result = json.loads(response.read())
 
# 打印响应结果
print(result["choices"][0])
```

运行上述代码会输出如下结果：

```python
{
    'index': 0,
    'message': {
        'role': 'assistant',
        'content': "I\'m doing really well, thank you for asking! 😊\n\n
        How about you? What\'s going on with you today?", 
        'reasoning': 'Thinking Process:\n\n1.  
        **Analyze the Request:** The user said, "Hi! How\'s life?" This is a 
        casual, conversational greeting seeking an update or general positive 
        interaction.\n2.
        **Determine the Persona/Role:**  I am an AI assistant...'
    },
    'finish_reason': 'stop'
}
```

注意，受限于本书篇幅，我们对上面输出中的推理过程（`reasoning`）做了适当截断。正如第 3 章即将讲到的，引入推理能显著提升 LLM 的回复质量。

视底层 LLM 的能力而定，响应体除正文内容与推理过程外，还可能包含其他字段，例如支持工具调用的模型会单独返回工具调用字段。如前所述，现阶段暂不直接启用原生的工具调用与推理字段。这出于两方面考量，也契合本书吃透底层实现的设计初衷：

1. 直接调用现成的 `reasoning` 和 `tool_calls` 字段多少有些像“黑盒魔法”，无助于理解它们的底层生成与运作机制。相反，我们将带你通过 Prompt 技巧显式构建出这些能力。
2. 部分模型本身并不支持 `reasoning` 和 `tool_calls` 字段，但只要配合恰当的 Prompt 设计，照样能充当 Agent。因此，与其盲目依赖这些内置字段，不如先学会如何通过 Prompt 引导模型完成显式推理与工具调用。

在第 3 章（推理）和第 5 章（工具调用）中，我们都会先演示如何借助 Prompt 技巧实现这些能力，随后再剖析模型是如何原生支持它们的。

拿到模型输出后，我们定义一个 `Response` 数据类（dataclass），用来统一记录模型返回的 `content`、`reasoning`、`tool_call` 以及其他 `metadata`（元数据）：

```python
from dataclasses import dataclass
 
@dataclass
class Response:
    """LLM 调用返回的结构化响应。"""
 
    content: str = ""
    reasoning: str | None = None
    tool_call: dict | None = None
    metadata: dict | None = None
```

现阶段仅使用模型返回的 `content` 字段，以便后续演示如何让非推理模型同样表现出推理能力。为此，下面构建的 `LLM` 类专门提供了一个关闭原生思考模式的开关参数。同时，该类还会采集后端返回的元数据，包括模型名称（`"model"`）、输入 Prompt 的 Token 数（`"prompt_tokens"`）以及生成内容的 Token 数（`"completion_tokens"`）。

`LLM` 类底层依然直接调用 OpenAI 兼容接口，同时预先实现了工具注入、推理开关与字段提取等逻辑，为后续章节做好铺垫：

```python
import json
import urllib.request
 
class LLM:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "no_key",
        think: bool = False,
    ):
        """使用指定模型初始化 LLM。"""
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.think = think
 
    def generate(
        self, messages: list[dict], tools: list | None = None
    ) -> Response:
        """根据传入的消息列表生成 LLM 响应。"""
        # 构建请求体
        body = {
            "model": self.model,
            "messages": messages,
        }
 
        # 工具与推理配置
        if tools:
            body["tools"] = tools
        if not self.think:
            body["reasoning_effort"] = "none"
 
        # 向兼容 OpenAI 的 /chat/completions 接口发送 POST 请求
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(request) as response:
            data = json.loads(response.read())
 
        # 提取消息内容、tool_call 与元数据
        message = data["choices"][0]["message"]
        tool_calls = message.get("tool_calls")
        tool_call = tool_calls[0] if tool_calls else None
        metadata = {
            "model": data["model"],
            "prompt_tokens": data["usage"]["prompt_tokens"],
            "completion_tokens": data["usage"]["completion_tokens"],
        }
 
        # 封装为 Response 数据类返回
        return Response(
            content=message.get("content"),
            reasoning=message.get("reasoning"),
            tool_call=tool_call,
            metadata=metadata,
        )
```

代码中还预留了向 LLM 传入工具列表以及提取工具调用结果的逻辑，这些功能将在第 5 章深入展开。现在一步到位写好，后续章节就无需再回头修改这个类了。

最后，用更新后的 `LLM` 类调用模型，即可直接拿到结构化响应（此时仅提取正文回复）：

```python
# 使用更新后的类重新初始化 LLM
llm = LLM(model="gemma4:e4b")
 
# 生成 `Response` 数据类实例
response = llm.generate([{"role": "user", "content": "Hi! How's life?"}])
print(response)
```

输出结果如下：

```python
Response(
    content="Life is going well, thank you for asking! 
    I'm busy processing information and helping users like you, which is always 
    interesting. How about I ask you? How's life on your end? 😊",
        reasoning=None,
        tool_call=None,
        metadata={
            "model": "gemma4:e4b",
            "prompt_tokens": 16,
            "completion_tokens": 43,
        },
    )
```

`Response` 对象将贯穿整个 `TinyAgent`，用于统一封装和读取 LLM 输出。将其接入 Agent 之前，先来看如何追踪 Agent 的运行状态。

#### 单步与轨迹

我们正在构建的是一套 Agentic Harness，而任何 Harness 的关键职责之一，就是保障推理全过程的可观测与易调试。Agent 单次任务往往会连续执行多轮，中途难免出现工具调用异常；为了快速定位问题，必须完整留存模型此前执行过的全部操作。为此，我们引入 `Step` 数据结构，逐一记录 Agent 走过的每一步（包括工具执行后返回的观察结果）：

```python
from dataclasses import dataclass
 
@dataclass
class Step:
    """Agent 轨迹中的单个步骤。"""
 
    thought: str = ""
    action: dict | None = None
    observation: str | None = None
    answer: str | None = None
    metadata: dict | None = None
```

`Step` 的结构与 `Response` 十分接近，核心区别在于新增了 `answer` 和 `observation` 两个字段：`answer` 存放模型的最终回答，标志着当前轮次执行结束；`observation` 记录工具调用返回的结果。二者共同保存了 `TinyAgent` 运行期间产出的处理结果与环境反馈。此外，代码中用*行动*（action）命名工具调用，是为了与第 6 章即将深入展开的“思考 → 行动 → 观察”自主执行循环保持一致。

得出最终回答前，Agent 往往要历经多个步骤、执行不同行动。这一连串步骤构成的序列称为 Agent 的*轨迹*（Trajectory）。把完整轨迹记录下来，调试时便能顺着执行链路快速排查 Agent 在哪一步出错、因何失败。

下面构建的 `Trajectory` 类负责创建各个 `Step` 实例，并将 `TinyAgent` 运行过程中的相关信息填入其中：

```python
class Trajectory:
    """将 Agent 的执行过程记录为一系列运行记录。"""
    def __init__(self) -> None:
        self.runs: list[dict] = []
 
    def initialize(self, query: str) -> None:
        """使用给定查询注册一次新的运行。"""
        self.runs.append({"query": query, "steps": []})
 
    def add(self, response: Response, observation: str | None = None) -> None:
        """根据 Response 记录一个步骤，可选附带观察结果。"""
        # 记录思考过程（THOUGHT）
        step = Step(
            thought=response.reasoning or "",
            metadata=response.metadata,
        )
 
        # 记录行动与观察结果（ACTION/OBSERVATION）或最终回答（ANSWER）
        if observation is not None:
            step.action = response.tool_call
            step.observation = observation
        else:
            step.answer = response.content
            
        self.runs[-1]["steps"].append(step)
```

#### 更新 TinyAgent

最后，只需为 `TinyAgent` 补充几行代码，即可将充当大脑的 LLM 接入 Agent。注意，当前实现的仍是单步 Agent，尚不具备自主性（Autonomy）；自主决策与多步循环机制将在第 6 章引入并深入展开：

```python
class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""
 
    def __init__(self, llm: LLM):
        self.llm = llm
        self.memory = None  # 第 4 章：添加记忆模块
        self.tools = None  # 第 5 章：添加工具模块
        self.planner = None  # 第 6 章：添加规划模块
 
        self.trajectory = Trajectory()
 
    def run(self, task: str) -> str:
        """让 Agent 执行指定任务。"""
        self.trajectory.initialize(task)
        return self._step(task)
 
    def _step(self, task: str) -> str:
        """执行单个步骤。"""
        messages = [{"role": "user", "content": task}]
        response = self.llm.generate(messages)
        self.trajectory.add(response)
        return response.content
 
    def _execute_action(self, action: str) -> str | None:
        """执行工具行动。"""
        # 占位实现——将在后续章节中完善
        return f"Executed action: {action}"
```

> **专栏：辅助函数**
>
> 随着后续章节推进，有时每次迭代只会向 `TinyAgent` 新增一行代码；待 `TinyAgent` 的代码规模扩大后，这类细微变更很难凭肉眼快速识别。为此，配套的 [illustrated-agents 代码包](https://github.com/xiongxuechun/ai-agent-book/tree/main/code)提供了一组辅助函数，可直观对比同一个类（如 `TinyAgent`）在前后两个版本间的差异。这些函数均已内置在配套 GitHub 仓库的 Notebook 中，基本用法如下：
>
> ```python
> from illustrated_agents.chapters.ch2 import tinyagents_diff
> tinyagents_diff
> ```
>
> 你也可以用它对比同一个类在任意两个章节之间的演变，即便两个章节相隔甚远：
>
> ```python
> from illustrated_agents.chapters import ch1, ch6
> from illustrated_agents.utils import DiffViewer
>
> tinyagents_diff = DiffViewer(
>     ch1.TinyAgent, ch6.TinyAgent, 
>     "Chapter 1 - TinyAgent", "Chapter 6 - TinyAgent"
> )
> ```
>
> 为了测试代码是否正常工作，用更新后的 `LLM` 实例重新初始化 `TinyAgent` 并向它提一个问题：
>
> ```python
> agent = TinyAgent(llm=llm)
> response = agent.run("What is 2 + 2?")
> print(response)
> ```
>
> 输出结果如下：
>
> ```python
> "2 + 2 is 4."
> ```

输出了简洁直接的回答。

后续章节中，我们会频繁检视运行轨迹，排查问题并验证 `TinyAgent` 的行为是否符合预期。查看完整轨迹的方式如下：

```python
print(agent.trajectory.runs)
```

输出如下：

```python
[
  {
    'query': 'What is 2 + 2?',
    'steps': [
      Step(
        thought='',
        action=None,
        observation=None,
        answer='2 + 2 is 4.',
        metadata={
          'model': 'gemma4:e4b', 'prompt_tokens': 17, 'completion_tokens': 9
        }
      )
    ]
  }
]
```

目前的这个“Agent”本质上仍只是对 LLM 的裸调用，尚无任何扩展能力可言。要让它真正具备 Agent 的形态，还需在后续章节中逐步补齐核心模块：推理（第 3 章）、记忆（第 4 章）、工具（第 5 章）与规划（第 6 章）。

> **[!NOTE] 注**
>
> 一旦包含几十个步骤、多次工具调用和长篇推理过程，原始轨迹数据很快就会变得冗长杂乱。为此，我们编写了一个轻量级可视化辅助工具 `TrajectoryViewer`，能够清晰直观地展示轨迹中的各个组件。该工具同样收录在配套 [GitHub 仓库](https://github.com/xiongxuechun/ai-agent-book/tree/main/code)的 Notebook 中，并在每章 Notebook 的末尾按如下方式调用：
>
> ```python
> from illustrated_agents.utils import TrajectoryViewer
> TrajectoryViewer(agent.trajectory)
> ```

上面虽然涉及不少代码，但它们共同构成了 `LLM`、`Response`、`Step` 与 `Trajectory` 这套核心底座。后续章节将频繁复用这些基础组件，以统一规范 `TinyAgent` 的运行行为。

> **专栏：本章构建成果**
>
> ```text
> TinyAgent/
> ├── agent.py ← 更新（将 `LLM` 集成到 `TinyAgent` 中）
> ├── llm.py  ← 新增（适用于本地或云端模型的 LLM 封装类）
> └── trajectory.py  ← 新增（单步与轨迹追踪）
> ```

跑通 LLM 并将其接入 `TinyAgent` 后，接下来深入探究这些模型底层是如何训练出来的。

### 训练大语言模型

LLM 的训练主要分为预训练（Pre-training）与后训练两个阶段（图 2-7）。“语言模型”这一名称正源于预训练阶段：模型在此阶段执行的自然语言处理任务就是*语言建模*（Language Modeling）。

![LLM 训练的两个阶段：预训练产出基座模型，后训练通过监督微调（SFT）和强化学习（RL）产出最终模型](../site/assets/agai_0207.png)

***图 2-7.** LLM 训练的两个阶段：预训练产出基座模型，后训练通过监督微调（SFT）和强化学习（RL）产出最终模型*

#### 预训练：语言建模

语言建模的任务是向模型输入一段词序列（更准确地说是 Token 序列），让其预测下一个最可能出现的词。该阶段依赖海量训练数据，并消耗了整个训练流程中绝大部分算力。

预训练数据来自精心配比的多源语料，涵盖网页文本、技术书籍与开源代码，每类语料都经过严格的质量过滤与去重。训练时，我们从语料中截取一段段连续文本作为样本。如图 2-8 所示，将一段介绍大语言模型的文本片段送入模型时，先遮住末尾的 Token，仅提供前面的上下文序列，让模型预测下一个最可能出现的词。

![以“预测下一个 Token”为核心的预训练：模型尝试预测句中的下一个词，并根据预测误差更新模型权重](../site/assets/agai_0208.png)

***图 2-8.** 以“预测下一个 Token”为核心的预训练：模型尝试预测句中的下一个词，并根据预测误差更新模型权重*

训练初期，模型几乎每次都会预测错误，这正是参数迭代的起点。将错误预测值与真实目标词一并代入损失函数计算误差，并据此更新模型权重，就能提高下次预测命中的概率。如此迭代数十亿次后，最终产出*基座模型*。其中最具里程碑意义的代表是 OpenAI 于 2020 年发布的 GPT-3。此后，业界普遍引入后训练流程，大幅降低了模型对繁琐 Prompt 工程的依赖，使其行为更契合人类用户与 Agent 脚手架（Agent Scaffolding）的预期。

#### 后训练：监督微调

基座模型蕴藏着推理、摘要、翻译与代码生成等丰富的潜在能力，但往往要靠繁重的 Prompt 工程才能激发出来。后训练仅需规模小得多的样本集，即可定向打磨模型行为、充分释放这些能力。

后训练的第一步是 SFT，有时也称为指令微调（Instruction-Tuning），因为模型正是在这一阶段学会遵循 Prompt 中的指令。

如图 2-9 所示，每条 SFT 训练样本由一段 Prompt 和对应的补全回复（Completion）构成，用于向模型示范面对此类 Prompt 时的理想输出。其权重更新规则与预训练基本一致，唯一关键区别在于：Prompt Token 虽作为输入上下文送入模型，却被排除在损失计算之外，参数更新仅由回复部分的 Token 驱动。图中特意用不同颜色与边框区分了这两类 Token。

![SFT 使用“Prompt-补全回复”样本对训练模型。Prompt Token（浅紫色）作为上下文输入但不计入损失，只有补全回复的 Token（深紫色）参与训练——此处正确词应为“verify”，而模型预测了“flowers”，随后模型权重会据此更新。](../site/assets/agai_0209.png)

***图 2-9.** SFT 使用“Prompt-补全回复”样本对训练模型。Prompt Token（浅紫色）作为上下文输入但不计入损失，只有补全回复的 Token（深紫色）参与训练——此处正确词应为“verify”，而模型预测了“flowers”，随后模型权重会据此更新。*

SFT 阶段不可或缺，但仅靠它还不足以训练出一流模型。SFT 能教会模型遵循指令，却难以充分刻画人类的细致偏好：究竟怎样的回复才真正有用、准确且逻辑严密。紧随其后的 RL 阶段，正是用来引导模型朝这一目标演进。

#### 后训练：强化学习

在 SFT 中，训练数据直接给出了期望的标准输出；而 RL 采用了截然不同的训练范式，无需预先准备完整的目标回复，而是先对模型生成的回复进行质量评估并打分（该分值称为*奖励*，Reward），再依据奖励信号更新模型权重。

在 LLM 训练中，最常用的 RL 方法之一是*基于人类反馈的强化学习（RLHF）*。它依赖人类标注员或专门的*奖励模型*（Reward Model，其本身通常也是 LLM）给出的偏好评分。

如图 2-10 所示，单步 RLHF 训练中的一条样本通常包含一个 Prompt 以及对应的两条候选回复：一条是更受偏好的优选回复（Preferred），另一条则是被淘汰的劣选回复（Rejected）。

![模型生成多条候选回复，由人类评估员或基于人类偏好训练的奖励模型打分，随后模型朝生成高分回复的方向更新权重](../site/assets/agai_0210.png)

***图 2-10.** 模型生成多条候选回复，由人类评估员或基于人类偏好训练的奖励模型打分，随后模型朝生成高分回复的方向更新权重*

RLHF 的训练目标是更新模型参数，提高生成类似优选回复的概率，同时降低生成类似劣选回复的概率。这种方法能够精细打磨模型的各类行为，例如控制回复篇幅、调整措辞风格、引导生成安全合规的内容并规避有害输出等。

当前顶尖 LLM 后训练中广泛采用的另一类主流 RL 方法，是基于可验证奖励的强化学习（RLVR）。与 RLHF 一样，RLVR 也依据奖励分值更新模型；区别在于，其奖励信号直接来自对模型输出的自动化校验，例如检查输出是否遵循约定格式，或比对最终结果是否与已知标准答案一致（如数学题求解）。图 2-11 展示了两个基础验证器，直观体现了工业界 RLVR 验证器的核心思路。

![在 RLVR 中，输出结果是否正确由验证器自动判定，无需依赖人类偏好](../site/assets/agai_0211.png)

***图 2-11.** 在 RLVR 中，输出结果是否正确由验证器自动判定，无需依赖人类偏好*

本书后续多个章节还将深入探讨 RLVR 以及各类验证器的具体实现。

#### 群组相对策略优化（GRPO）强化学习算法

为便于直观理解 RLVR 的机制，不妨以训练模型求解数学题为例：假设已有一批数学题及每道题的标准答案，目标是训练模型算出正确结果，并按固定格式输出（例如某题答案为 42 时，输出 `<answer>42</answer>`）。

图 2-12 展示了一个由数学应用题及其标准答案组成的 RL 训练数据集示例。在单步 RLVR 训练中，我们取出一道题，连同格式要求一起传给模型。模型生成输出后，系统会自动验证其输出是否遵循了指定格式、最终是否算出了正确答案。随后从两个可验证的维度对模型回复打分：格式（是否正确使用了标签？）与准确性（答案是否正确？）。合并后的总奖励信号将用于更新模型权重。

![在数学题上开展 RLVR 训练](../site/assets/agai_0212.png)

***图 2-12.** 在数学题上开展 RLVR 训练*

该示例设置了两项奖励：一是格式奖励，输出符合规范格式记 0.3 分，否则记 0 分；二是准确率奖励，最终结果与标准答案一致记 0.7 分，否则记 0 分。第 3 章将会介绍，作为首批开放权重（Open-Weight）推理模型之一，DeepSeek-R1 正是采用这一方法训练而成的。

除奖励设计外，群组相对策略优化（GRPO）算法还有一项核心机制：它不会只对单条回复打分，而是在每个训练步借助适当的温度参数，针对同一 Prompt 采样出一组多样化的候选回复，再在组内计算相对奖励，重点强化得分高于同组其他候选的回复。算法名称中的“群组”（Group）指的正是这种组内对比机制。

图 2-13 以群组大小为 5 为例展示了这一直觉：让模型针对同一问题生成 5 个回答，分别为每个回答赋予奖励分值，再利用这组分数更新模型。

![GRPO 针对单个 Prompt 生成多条回复并分配奖励，再依据组内相对得分更新模型](../site/assets/agai_0213.png)

***图 2-13.** GRPO 针对单个 Prompt 生成多条回复并分配奖励，再依据组内相对得分更新模型*

对 AI Agent 开发者而言，掌握上述 LLM 训练的核心直觉便已足够。接下来，进一步剖析这套训练流程背后的神经网络架构。

### Transformer 架构

厘清模型的输入输出形态与训练流程后，接下来拆解训练所得模型的内部结构，探究其底层运行机理。自 2020 年前后起，主流 LLM 基本都是基于 Transformer 解码器（Decoder）架构的神经网络。

#### 分词器（Tokenizer）、Transformer 块与语言建模头

Transformer 解码器主要由三大组件构成：分词器、堆叠的 Transformer 块与语言建模头（LM Head），如图 2-14 所示。

分词器负责将输入文本切分为 Token。在 LLM 训练前期，模型研发团队会专门针对目标能力对分词器进行优化；而绝大多数 Agent 开发者只需直接复用模型提供商配套的现成分词器即可。

面向 Agent 场景的 LLM，其分词器调优重点包括：高效编码程序代码、覆盖目标自然语言，以及内置特定交互格式所需的特殊控制 Token（如 `<|start|>`）。

![Transformer LLM 的三大核心组件：分词器、堆叠的 Transformer 块与 LM Head](../site/assets/agai_0214.png)

***图 2-14.** Transformer LLM 的三大核心组件：分词器、堆叠的 Transformer 块与 LM Head*

分词器的*词表*（Vocabulary）包含固定数量的 Token，比如 50,000 个，图 2-15 给出了一个示例。

从图中还能看到，模型内部维护着同等数量的嵌入向量（Vector Embedding），与词表中的每个 Token 一一对应。这些嵌入向量是各个 Token 的数值化表示，也是模型处理输入、对语言进行数学计算的基石。

![分词器先从固定词表（此处为 50,000 个 Token）中查找输入文本对应的 Token ID，随后在嵌入表中查出每个 ID 对应的数值向量，再送入 Transformer 块](../site/assets/agai_0215.png)

***图 2-15.** 分词器先从固定词表（此处为 50,000 个 Token）中查找输入文本对应的 Token ID，随后在嵌入表中查出每个 ID 对应的数值向量，再送入 Transformer 块*

语言模型内部几乎全部核心计算都在堆叠的 Transformer 块中完成（详见下一节）。经过这组网络层层处理后，最终输出一个浓缩了“下一个 Token 应当是什么”的单一特征向量。

该向量随后送入 LM Head 解析。LM Head 执行一次简单计算，为词表中的每个 Token 给出概率分值。这组概率凝聚了模型在各训练阶段习得的全部知识：概率越高的 Token，越有可能作为当前输入序列的后续输出。图 2-16 给出了一个概率分布示例。

![LM Head 将最终特征表示转换为覆盖整个词表的概率分布](../site/assets/agai_0216.png)

***图 2-16.** LM Head 将最终特征表示转换为覆盖整个词表的概率分布*

拿到概率分布后，下一步便是据此选定最终输出的 Token。最直接的做法是选取概率最高的 Token，但在不少场景下，允许选中其他候选 Token 反而效果更好。这种从概率分布中选取输出 Token 的规则称为解码策略（Decoding Strategy）。

如果你调过 LLM 的温度（Temperature）参数，就已经和这套概率分布打过交道了。当温度设为 0 时，模型每次都会固定选择概率最高的那个 Token；调高温度则会开启*采样*（Sampling），即按概率分布随机抽取——概率越高的 Token 被选中的机会越大，但低概率 Token 也有机会入选（图 2-17）。

![解码策略从概率分布中选取输出 Token，温度越高，低概率 Token 被选中的机会越大](../site/assets/agai_0217.png)

***图 2-17.** 解码策略从概率分布中选取输出 Token，温度越高，低概率 Token 被选中的机会越大*

#### 流经 Transformer 块的计算过程

神经网络通过一次*前向传播*（Forward Pass）来处理输入并生成输出，即计算依次流经网络的各个层。堆叠的 Transformer 块正是如此运作的：第 1 个块先处理输入，再把计算结果传给第 2 个块，依此类推；最后一个块将结果交给 LM Head，随后便进入上一节介绍的解码环节。

图 2-18 展示了数据流经整组 Transformer 块的过程。从中还能直观看到，每个 Token 都沿着各自独立的通道（Track）向前流转。

![每个输入 Token 并行流经整组堆叠的 Transformer 块，每个 Token 位置都会产出各自的输出向量并传向 LM Head——不过只有最后一个 Token 的输出会用于预测下一个 Token](../site/assets/agai_0218.png)

***图 2-18.** 每个输入 Token 并行流经整组堆叠的 Transformer 块，每个 Token 位置都会产出各自的输出向量并传向 LM Head——不过只有最后一个 Token 的输出会用于预测下一个 Token*

模型可并行容纳的通道总数，即常说的上下文窗口大小（Context Size）。例如，上下文长度为 100,000 的模型最多支持 100,000 个 Token 同时流经网络，这直接划定了单次调用的输入与输出总长度上限。

如图 2-19 所示，生成文本时，只有末尾 Token 所在通道的计算输出会用来预测下一个 Token。但这一结果并非孤立计算所得，而是汇聚了前序所有 Token 的处理信息；下一节拆解 Transformer 块内部结构时将具体揭晓这一机制。

![每个 Token 在网络堆叠层中沿着各自的通道流转，最终只有最后一个 Token 所在通道的结果会传给 LM Head 来预测下一个 Token](../site/assets/agai_0219.png)

***图 2-19.** 每个 Token 在网络堆叠层中沿着各自的通道流转，最终只有最后一个 Token 所在通道的结果会传给 LM Head 来预测下一个 Token*

对 Agent 开发者而言，上下文长度是模型选型的核心指标，直接决定了单次输入可承载的信息上限。Transformer 的这一架构约束催生了贯穿本书的关键工程分支——*上下文工程*（Context Engineering），即如何在有限的上下文预算内，为模型筛选和组织高价值信息。

Agent 开发者还需掌握另一项核心机制：首次前向传播处理完所有输入 Token 后，推理引擎通常会缓存中间计算状态；后续每次前向传播时，便只需计算新生成 Token 对应的单条通道。这一机制常被称为 Prompt 缓存（Prompt Caching）、前缀缓存（Prefix Caching），更底层的技术名称则是 KV Cache（键值缓存）。

从图 2-20 可以看到，此时只有一条通道处于活跃计算状态，而前面所有通道的信息都直接从缓存中读取并参与当前计算。这能大幅减少计算量，显著提升生成速度。

![先前 Token 的计算结果被缓存下来，因此后续每一步生成只需计算单个新 Token 所在的通道](../site/assets/agai_0220.png)

***图 2-20.** 先前 Token 的计算结果被缓存下来，因此后续每一步生成只需计算单个新 Token 所在的通道*

针对 KV Cache 做定向优化，是 Agent 开发者提速降本的核心手段。第 10 章将结合软件工程 Agent 的实战案例，深入讲解常用的缓存优化策略，以降低推理延迟并改善 Agent 的成本效益。

#### 深入 Transformer 块内部

如前所述，输入文本会先切分为 Token，每个 Token 在模型内部都对应一个静态嵌入向量。Transformer 直接以这些嵌入向量为运算对象：第 1 个 Transformer 块接收的正是输入序列各 Token 对应的嵌入向量。

如图 2-21 所示，第 1 个块对这些输入向量完成一轮计算后，会将数量和维度均保持不变的结果向量传递给下一个 Transformer 块。这一过程逐块接力推进，直至抵达堆叠层的最后一个块。

![Token 嵌入以固定维度的向量形式流经堆叠层，每个 Transformer 块在保持向量维度不变的同时逐步提炼特征表示](../site/assets/agai_0221.png)

***图 2-21.** Token 嵌入以固定维度的向量形式流经堆叠层，每个 Transformer 块在保持向量维度不变的同时逐步提炼特征表示*

那么，Transformer 块内部究竟执行了哪些计算？

每个 Transformer 块内部包含两大核心组件：自注意力层（Self-Attention Layer）与前馈神经网络层（Feed-Forward Neural Network Layer），如图 2-22 所示。抛开繁琐的数学推导，下面先从前馈神经网络讲起，再回过头剖析自注意力，梳理这两大组件的核心直觉。

![每个 Transformer 块内部都包含一个用于汇聚上下文的自注意力层，以及一个用于加工特征表示的前馈神经网络](../site/assets/agai_0222.png)

***图 2-22.** 每个 Transformer 块内部都包含一个用于汇聚上下文的自注意力层，以及一个用于加工特征表示的前馈神经网络*

#### Transformer 块：前馈神经网络

尽管架构顺序上前馈神经网络位于自注意力层之后，但它的机制更为直观，不妨先从它讲起。在预测下一个 Token 时，这一层承担了核心重活：经过海量数据训练，它已将训练语料中蕴含的各类模式编码进网络权重，从而具备直接预测后续模式的能力。

在海量网页语料上训练出前馈神经网络后，向其输入“The Shawshank”，网络便能预测出下一个词大概率是“Redemption”——因为 1994 年上映的电影《肖申克的救赎》（*The Shawshank Redemption*）是该词序列最高频的共现组合。图 2-23 用这一简化示例直观揭示：前馈层在模型内部承担着存储训练所得事实关联的职责。

![Transformer 块中醒目标出的前馈神经网络层](../site/assets/agai_0223.png)

***图 2-23.** Transformer 块中醒目标出的前馈神经网络层*

从初代 Transformer 到当前主流的大多数 LLM，前馈神经网络层都是一个单体的稠密大网络（图 2-24）。训练过程不断修剪与调整内部连接权重，将*语言*中的规律编码于其中。这里的“语言”早已不局限于某一种人类自然语言：现代模型同时覆盖多种自然语言与编程语言，还内化了工具调用、多轮对话的结构规范，以及第 3 章将要探讨的推理范式。

![稠密模型中的前馈神经网络先将 Token 表示映射到维度更高的隐藏层，随后再压缩回原始维度](../site/assets/agai_0224.png)

***图 2-24.** 稠密模型中的前馈神经网络先将 Token 表示映射到维度更高的隐藏层，随后再压缩回原始维度*

近年来，模型架构演进呈现出明显趋势：用大量规模更小、分工更专精的子网络取代单一的大型前馈网络。这类架构称为混合专家（MoE），本章后半部分将详细展开。此处先行引出，是因为在为 Agent 开展模型选型（尤其是评估开源模型）时，经常需要在稠密模型（Dense Model）与 MoE 模型之间做取舍。

图 2-25 展示了一个基础的 MoE 前馈层，内部包含四个子层，每个子层称为一个*专家*（Expert）。位于专家前端的路由器（Router）会检视当前输入 Token，判断由哪个（或哪组）专家来处理该 Token 最为合适。

![MoE 前馈层用多个小型专家神经网络取代单一大型神经网络，并按 Token 动态路由以节省计算容量](../site/assets/agai_0225.png)

***图 2-25.** MoE 前馈层用多个小型专家神经网络取代单一大型神经网络，并按 Token 动态路由以节省计算容量*

接下来看 Transformer 块的另一大核心组件。

#### Transformer 块：自注意力机制概览

语言中的大量信息都蕴含在词序以及词语所处的语境之中。例如英文单词 *bank* 既可以指金融机构“银行”，也可以指“河岸”，只有结合上下文才能判断它的确切含义。自注意力层正是赋予 Transformer 这种辨析能力的关键。

如图 2-26 所示，输入句子为“The dog chased the llama because it”（狗追羊驼，因为它……）。在 *it*（它）对应的通道上计算时，模型必须判明 *it* 究竟指代 dog（狗）还是 llama（羊驼）。自注意力机制经过训练后，专门用来消解这类上下文指代问题。

![自注意力机制允许每个 Token 从序列的其他位置汲取上下文。此处，模型在处理“it”（红色通道）时回溯关注“lama”（橙色弧线），从而消除了“it”的指代歧义——单靠前馈层无法做出这种区分。](../site/assets/agai_0226.png)

***图 2-26.** 自注意力机制允许每个 Token 从序列的其他位置汲取上下文。此处，模型在处理“it”（红色通道）时回溯关注“lama”（橙色弧线），从而消除了“it”的指代歧义——单靠前馈层无法做出这种区分。*

自注意力的底层计算将在本章第二部分展开；从宏观直觉来看，它的核心机制是*关注*（Attend）序列中最相关的前序 Token，而判定相关性的能力则由训练过程习得。图 2-27 展示了这一机制的最简形态：红色代表当前处理的 Token，左侧为四个前序位置；自注意力从相关性最高的前序位置提取上下文信息，注入并丰富当前输入向量的特征表示。

![自注意力从最相关的前序位置引入信息，从而丰富当前 Token 的特征表示](../site/assets/agai_0227.png)

***图 2-27.** 自注意力从最相关的前序位置引入信息，从而丰富当前 Token 的特征表示*

如图 2-28 所示，自注意力分两步完成这一过程：第一步是对各个前序 Token 进行相关性打分，第二步是将相关信息融合到当前正在处理的 Token 中。

![自注意力分两步运作：相关性打分决定对每个前序位置分配多少注意力权重；信息融合则按相关性得分的比例，将这些位置的特征表示混合到当前 Token 的输出向量中](../site/assets/agai_0228.png)

***图 2-28.** 自注意力分两步运作：相关性打分决定对每个前序位置分配多少注意力权重；信息融合则按相关性得分的比例，将这些位置的特征表示混合到当前 Token 的输出向量中*

自注意力是 Transformer 中开销最大的算子之一，因此一直是架构演进与性能优化的核心攻坚方向。下面进入本章第二部分，深入拆解自注意力的具体计算流程及其高效演进变体。

## 第二部分：深入剖析大语言模型

本节起转入底层原理深潜，在前半章架构与训练概览的基础上，进一步拆解自注意力的矩阵计算、多种高效注意力变体以及 MoE 架构细节。

### 自注意力机制的工作原理

前文已经介绍过，自注意力能够让模型关注前序 Token，从而丰富当前处理 Token 的特征表示，如图 2-29 所示。

![自注意力接收当前 Token 的向量（粉色）以及各前序 Token 的向量，为当前位置生成一个融合了序列上下文的增强输出向量](../site/assets/agai_0229.png)

***图 2-29.** 自注意力接收当前 Token 的向量（粉色）以及各前序 Token 的向量，为当前位置生成一个融合了序列上下文的增强输出向量*

送入注意力计算模块的是一组向量：当前位置的向量，以及此前各个位置的向量。

训练好的模型之所以能准确分配注意力，靠的是训练所得的三个投影矩阵（Projection Matrix）。将输入向量分别与这三个投影矩阵相乘，便得到了查询（Query）、键（Key）和值（Value）矩阵，如图 2-30 所示。

![在注意力头内部，当前位置与前序位置的输入向量分别乘以三个习得的投影矩阵，生成参与注意力计算的查询、键和值](../site/assets/agai_0230.png)

***图 2-30.** 在注意力头内部，当前位置与前序位置的输入向量分别乘以三个习得的投影矩阵，生成参与注意力计算的查询、键和值*

自注意力的第一步是相关性打分：用当前处理 Token 的查询向量，分别乘以所有输入 Token 对应的键向量，从而算出每个位置的相关性得分，如图 2-31 所示。

![相关性打分将当前 Token 的查询向量与所有输入 Token 的键向量相乘，得出各位置的相关性得分](../site/assets/agai_0231.png)

***图 2-31.** 相关性打分将当前 Token 的查询向量与所有输入 Token 的键向量相乘，得出各位置的相关性得分*

算出相关性分值后，自注意力进入第二步：以相关性得分为权重，将各个 Token 的信息加权组合，并汇入当前处理 Token 的向量中。图 2-32 展示了这一加权求和计算过程。

![信息融合步骤将每个 Token 的值向量乘以其相关性得分并求和，生成当前位置的增强输出向量](../site/assets/agai_0232.png)

***图 2-32.** 信息融合步骤将每个 Token 的值向量乘以其相关性得分并求和，生成当前位置的增强输出向量*

该向量即为自注意力层的最终输出。图 2-33 改用更贴近 LLM 论文数学表达式的形式呈现了同一计算流程：当前位置与前序位置的 Token 向量先分别投影为查询、键和值；查询与键的内积除以缩放因子 √dk，再经 Softmax 归一化得到相关性权重；最后与值向量加权相乘，产出当前位置的注意力输出。

![用文献中常见的形式表达同一自注意力计算过程：将 Token 投影为查询、键和值以计算注意力输出](../site/assets/agai_0233.png)

***图 2-33.** 用文献中常见的形式表达同一自注意力计算过程：将 Token 投影为查询、键和值以计算注意力输出*

完成上述注意力计算后还有最后一步收尾操作，下文即将介绍。

### 再探 KV Cache

上文介绍的是原始 [Transformer 论文](https://arxiv.org/abs/1706.03762)定义的自注意力机制，业界通常称之为“标准注意力”（Vanilla Attention）。若将其直接照搬到自回归文本生成中，每次计算注意力得分都会在 K 和 V 上产生大量冗余开销：尽管前序 Token 的 K、V 向量在之前的步骤中已经算过，模型在每个新生成步仍会对整条序列全量重算。以依次处理“My”和“name”等 Token 为例，如图 2-34 所示，标准注意力在后续每一步都会重复计算已算过的前序 K、V 向量。

![标准注意力在每个生成步都会重新计算所有前序 Token 的键（K）和值（V），造成大量重复计算](../site/assets/agai_0234.png)

***图 2-34.** 标准注意力在每个生成步都会重新计算所有前序 Token 的键（K）和值（V），造成大量重复计算*

KV Cache 正是为消除这一冗余而设计的：不再反复重算历史向量，而是将其缓存下来供后续解码步直接复用，从而大幅提升推理吞吐与速度。图 2-35 展示了基础 KV Cache 的工作流程，即直接读取前序步骤已缓存的 K、V 向量。注意，查询（Q）向量无需进入缓存——后续解码步不会再用到历史位置的 Q 向量，每次计算自注意力只需最新 Token 的 Q 向量即可。

![KV Cache 存储前序步骤的键和值以避免重复计算，每次仅处理新 Token 的查询向量](../site/assets/agai_0235.png)

***图 2-35.** KV Cache 存储前序步骤的键和值以避免重复计算，每次仅处理新 Token 的查询向量*

KV Cache 虽能显著加速推理，但全量缓存所有历史 K、V 向量会带来相当可观的显存开销。为此，业界设计了多种改进型注意力机制，通过精简注意力计算来同步压缩所需维护的 KV Cache 规模。

### 更高效的自注意力机制

为缓解 KV Cache 的显存瓶颈并加速注意力计算，业界陆续演化出多种注意力变体，主流方案包括分组查询注意力（GQA）与 FlashAttention。[^1] 近年来，DeepSeek 相继提出多头潜在注意力（MLA）与 DeepSeek 稀疏注意力（DSA）两项机制，将注意力计算与显存效率推上了新高度。

#### 多头潜在注意力

MLA 是压缩 KV Cache 显存占用的关键突破，最早落地于 DeepSeek-V2，并随 DeepSeek-R1 的广泛应用而成为业界焦点。[^2]<sup>,</sup>[^3] MLA 源自标准的多头注意力（MHA）：标准 MHA 为每个注意力头维护独立的 Q、K、V 投影矩阵，各头分别产出一套 Q、K、V；MLA 则对键和值引入低秩联合压缩（Low-Rank Joint Compression），将完整的 K、V 压缩为紧凑得多的潜在表示（Latent Representation）写入缓存，大幅缩减推理期的 KV Cache 体积。工程部署时，该压缩缓存还常与量化技术（降低存储数值位宽）结合，进一步压降显存开销。

具体而言，MLA 先将输入嵌入下投影为低维表示，即潜在 Q（Latent Q）与潜在 KV（Latent KV）。二者维度远小于完整的 Q 与 KV，因此推理时只需缓存紧凑的潜在 KV。位置编码方面，由于潜在 Q 在每一步都会实时计算，模型可从潜在 Q 中解耦出一个独立分量来施加旋转位置编码（RoPE）；但不能直接对潜在 KV 施加 RoPE，否则缓存的 K 每步都得随位置重算，缓存机制便失去了意义。为此，MLA 专门引入一个独立的小维度键向量来承载位置信息。在此阶段，Q、K、V 表示同样会像标准 MHA 一样切分至多个注意力头；最后将内容分量与位置分量拼接起来，送入标准 MHA 完成计算（完整流程见图 2-36）。

![MLA 将输入压缩为低秩表示，仅缓存体积更小的潜在 KV 以节省显存](../site/assets/agai_0236.png)

***图 2-36.** MLA 将输入压缩为低秩表示，仅缓存体积更小的潜在 KV 以节省显存*

由此可见，MLA 本质上依然是 MHA，只不过配备了经过压缩的 KV Cache（仅存储前面提到的潜在 KV 表示）。这种压缩大幅缩减了 KV Cache 的占用，显著加快了推理速度，效率也优于 GQA 等早期方案。图 2-37 对比了 MLA 与其他常见注意力机制的差异。可以看到，GQA 和多查询注意力（MQA）虽然也通过在多个查询头之间共享 K 和 V 来减少 KV Cache 的显存消耗，但往往会牺牲一定的模型精度。

![四种注意力机制对比：MHA 使用完整的 K 和 V；GQA 与 MQA 直接削减 K 和 V 的数量；MLA 则缓存压缩后的潜在 KV](../site/assets/agai_0237.png)

***图 2-37.** 四种注意力机制对比：MHA 使用完整的 K 和 V；GQA 与 MQA 直接削减 K 和 V 的数量；MLA 则缓存压缩后的潜在 KV*

#### DeepSeek 稀疏注意力

为在 MLA 基础上进一步提速，DeepSeek-V3.2 首次引入了 DSA。DSA 架构于 MLA 之上，作为附加筛选模块，负责高效挑出真正需要参与注意力计算的 Token。[^4] 它包含两大核心组件：闪电索引器（Lightning Indexer）与 Top-K 选择器（Top-K Selector）。闪电索引器利用均已施加 RoPE 的 Q、K 向量评估各前序 Token 与当前查询的相关度，并结合标量权重参数 *w* 校准筛选决策；输出的索引分值随后交由 Top-K 选择器，仅检出得分最高的前 K 个 KV 条目。由此，模型只需基于当前查询 Token 与这组稀疏 KV 子集即可算出注意力输出（完整流程见图 2-38）。

![DSA 引入闪电索引器与 Top-K 选择器，仅在稀疏子集上计算注意力](../site/assets/agai_0238.png)

***图 2-38.** DSA 引入闪电索引器与 Top-K 选择器，仅在稀疏子集上计算注意力*

借助闪电索引器与 Top-K 选择器的协同配合，需要参与注意力计算的 Token 数量缩减到了 K 个。在上述论文中，作者将 K 设为 2,048，即每次仅关注 2,048 个 Token，从而大幅降低了注意力计算的开销。

由于底层基于 MLA，KV Cache 压缩本身已带来显著的显存收益。在此基础上，该方案在实现 MLA 时以 MQA 替代 MHA 作为核心注意力机制。正如论文所指出的，这一取舍旨在追求极致计算效率：MQA 所需的键、值头数少于 MHA，能够进一步压缩计算开销。

### 混合专家

MoE 已成为构建高效 LLM 的主流架构范式，它通过组合多个子模型（即“专家”）来同时提升模型质量与计算效率。MoE 架构主要包含两大核心组件：

- **专家（Expert）**：将 LLM 中的每个前馈神经网络替换为一组“专家”子网络。
- **路由器或门控网络（Router / Gate Network）**：决定将各个 Token 分发给哪些专家处理。

先看*专家*。典型的 Transformer LLM 在自注意力层之后紧接一个前馈神经网络；如图 2-39 所示，由于每次前向计算都会激活全部参数，这类模型称为稠密模型。

![在稠密 Transformer 块中，每流经一个 Token，整个前馈神经网络（FFNN）都会被完整激活](../site/assets/agai_0239.png)

***图 2-39.** 在稠密 Transformer 块中，每流经一个 Token，整个前馈神经网络（FFNN）都会被完整激活*

相比之下，稀疏模型（Sparse Model）在单层内并行部署多个前馈神经网络：单个子网络规模通常小于常规稠密网络，但所有子网络的总参数量往往更大。其中的每个前馈子网络称为一个“专家”——训练过程中，不同“专家”会习得差异化特征，逐渐专精于处理特定类型的 Token（图 2-40），例如某个专家侧重处理数字，另一个专家侧重处理动词。尽管学界尚未彻底厘清各专家学到的具体表征，但已有研究表明，它们的分工更多体现在动词、数字这类细粒度模式上，而非各自负责截然不同的宏观学科领域。[^5]

注意，若像上图这样同时激活全部专家，并不会带来任何计算效率收益。要在推理时按需调用专家子集，必须引入*路由器*（也称门控网络）：这是一个经过训练的小型前馈神经网络，专门负责为每个输入 Token 选配目标专家。路由器与专家组共同构成了图 2-41 所示的 MoE 层。

既然专家本身只是常规的小型前馈神经网络，路由器无疑就成了整个架构最核心的组件。那么，路由器究竟如何为每个 Token 选定目标专家？下面通过一个极简示例逐步拆解。

![稠密块（左）用同一个网络处理所有 Token，而稀疏块（右）将不同的 Token 路由给不同的专家](../site/assets/agai_0240.png)

***图 2-40.** 稠密块（左）用同一个网络处理所有 Token，而稀疏块（右）将不同的 Token 路由给不同的专家*

![MoE 层借助路由器为各个专家打分，并将每个 Token 导向一小部分激活的专家子集，其余专家保持未激活状态](../site/assets/agai_0241.png)

***图 2-41.** MoE 层借助路由器为各个专家打分，并将每个 Token 导向一小部分激活的专家子集，其余专家保持未激活状态*

路由器本身也是神经网络，拥有独立的权重矩阵。输入 Token 的嵌入向量先与该权重矩阵相乘，所得输出再经 Softmax 归一化，即可生成覆盖所有专家的概率分布，表征当前 Token 选中各个专家的概率。图 2-42 将各环节串联起来，完整展示了输入流经路由器与专家层的计算过程。

![在路由器内部，一个小型网络配合 Softmax 将 Token 表示映射为各个专家的概率分布](../site/assets/agai_0242.png)

***图 2-42.** 在路由器内部，一个小型网络配合 Softmax 将 Token 表示映射为各个专家的概率分布*

理论上每次可激活任意数量的专家，但实际训练与推理通常会设定固定的激活专家数。多专家路由必须保证各专家的训练机会均衡：倘若训练与推理阶段始终集中命中同一批专家，其余专家便会陷入欠训练状态。

要让训练样本在各专家间均匀分布，路由器需动态协调专家的调用分配，这一机制称为*负载均衡*（Load Balancing）。为防止少数专家垄断训练流量，工程实践中普遍采用两类核心手段：专家容量（Expert Capacity）与辅助损失（Auxiliary Loss）。

*专家容量*为 MoE 层中的每个专家设定了单次可处理 Token 数量的上限。[^6] 这样一来，任务不会全压在单个专家身上，Token 得以更均匀地分配给不同专家。例如图 2-43 所示，一旦某个专家达到容量上限，后续本该路由给它的 Token 就会转交给得分次高的专家。

![专家容量限制了每个专家在单批次中最多处理的 Token 数量，超出的 Token 将被路由至得分次高的专家](../site/assets/agai_0243.png)

***图 2-43.** 专家容量限制了每个专家在单批次中最多处理的 Token 数量，超出的 Token 将被路由至得分次高的专家*

另一种思路是不对专家端设限，而是直接从路由器侧修正概率失衡。最简捷的做法是在路由器输出概率前注入高斯噪声：轻微的随机扰动会改变原始分布，使部分流量有机会分流至其他专家。更成熟的路由均衡方案是引入*辅助损失*。[^7] 这类附加在路由器上的损失项会在训练期鼓励均匀分发流量，并对反复集中命中单一专家的行为施加惩罚。

MoE 最核心的优势在于降低计算开销。虽然引入 MoE 并不会缩小模型的总体积，但由于每次只激活少数几个专家，模型运行速度会快得多。如图 2-44 所示，MoE 模型的全部参数都必须加载进显存，这部分总参数称为*稀疏参数*（Sparse Parameter）；而在单次推理过程中实际被唤醒参与计算的参数，则称为*激活参数*（Active Parameter）。

![在 MoE 模型中，所有专家都必须加载到显存中，但每次前向传播仅使用其中的激活子集](../site/assets/agai_0244.png)

***图 2-44.** 在 MoE 模型中，所有专家都必须加载到显存中，但每次前向传播仅使用其中的激活子集*

新一代主流模型普遍采用 MoE 架构，例如 [OpenAI 的 GPT-OSS](https://oreil.ly/IVWoy) 与 [NVIDIA 的 Nemotron 3](https://oreil.ly/tRnEn)。业界常采用类似 Qwen3-30B-A3B 的命名惯例，直接在模型名称中标明总稀疏参数量（300 亿，30B）与单步激活参数量（30 亿，A3B）。[^8] 这意味着运行时虽需将 300 亿参数全量加载至显存，但每次前向推理仅激活 30 亿参数，推理吞吐得以大幅跃升。

前面讨论过的 DeepSeek-R1 同样是典型的 MoE 模型。如图 2-45 所示，DeepSeek-R1 每层拥有 256 个路由专家，每次固定从中选取 8 个。注意图中还有一个绕过路由器的共享专家（Shared Expert）：该专家始终处于激活状态，有助于模型将通用知识沉淀到共享专家中，而让其余专家专注于更细分的专业知识。

![DeepSeek-R1 的 MoE 层每层包含 256 个专家，路由器为每个 Token 从中选取 8 个；此外还有一个共享专家绕过路由器，始终保持激活](../site/assets/agai_0245.png)

***图 2-45.** DeepSeek-R1 的 MoE 层每层包含 256 个专家，路由器为每个 Token 从中选取 8 个；此外还有一个共享专家绕过路由器，始终保持激活*

在实际工程中，一款 LLM 具体设置多少个专家，以及单个专家相对于模型总规模的大小，有着丰富多样的设计取舍。表 2-1 列出了多款主流开放权重 LLM 的 MoE 配置参数。

**表 2-1. 开放权重 LLM 及其 MoE 配置**

| 模型 | 稀疏参数（十亿） | 激活参数（十亿） | 专家总数 | 激活专家数 | 共享专家数 |
| --- | --- | --- | --- | --- | --- |
| Mistral 7x8B | 46.7 | 12.8 | 8 | 4 | 0 |
| DeepSeek-R1 | 671 | 37 | 256 | 8 | 1 |
| Llama 4 Maverick | 400 | 17 | 128 | 1 | 1 |
| Qwen3 235B-A22B | 235 | 22 | 128 | 8 | 0 |
| Kimi-K2 | 1,000 | 32 | 384 | 8 | 1 |
| GPT-OSS 120B | 120 | 5.1 | 128 | 4 | 0 |
| GPT-OSS 20B | 20 | 3.6 | 32 | 4 | 0 |
| GLM 4.5 | 335 | 12 | 160 | 8 | 1 |
| Qwen3 Next | 80 | 3 | 512 | 10 | 1 |
| Mistral Large 3 | 671 | 41 | 128 | 4 | 1 |
| Nemotron-3-Nano-30B-A3B | 31.6 | 3.6 | 128 | 6 | 2 |

## 本章小结

本章剖析了驱动全书各类 Agent 的核心引擎——LLM，并依据工程实践所需的不同理解深度划分为上下两部分。

第一部分站在 Agent 开发者的视角审视 LLM：语言模型以 Token 为输入和输出，而建立在 Token 之上的结构化格式（System Prompt、多轮对话与工具调用）正是让语言模型胜任 Agent 推理核心的关键。

随后梳理了 LLM 的两阶段训练流程：预训练依托“预测下一个 Token”任务构建基座模型；后训练则借助 SFT 与 RL，将基座模型打磨为遵循指令、契合人类偏好的实用模型。此外还剖析了 RLVR 与 GRPO 算法如何利用格式合规性、答案准确度等可验证奖励信号，驱动模型习得可靠行为。

接着拆解了 Transformer 内部结构，追踪 Token 如何依次流经堆叠的 Transformer 块（每块包含自注意力层与前馈神经网络），最终由 LM Head 将输出特征映射为下一个 Token 的概率分布。对 Agent 开发者而言，有两项底层架构特性将贯穿后续章节：一是决定单次输入信息容量上限的上下文长度，二是直接左右 Agent 调用成本与响应延迟的 KV Cache。

第二部分进一步深入底层机制。我们剖析了自注意力如何利用三个投影矩阵生成查询、键和值，并拆解了相关性打分与信息融合这两步核心注意力运算。

在此基础上，我们考察了自注意力机制为应对显存与算力瓶颈而经历的演进：KV Cache 本身消除了重复计算；GQA 和 MQA 通过跨头共享 K 和 V 缩减了缓存体积；DeepSeek 的 MLA 另辟蹊径，仅缓存低秩压缩表示并在需要时重新投影还原；DSA 则引入闪电索引器和 Top-K 选择器，只关注最相关的 Token 子集而非整个序列。

最后介绍了 MoE 架构：它以路由器加一组小型专家网络取代单一的稠密前馈层，使模型的总参数量与单步激活参数量得以相差一个数量级——这正是生产部署选型时必须考量的关键差异。

下一章将转向推理型 LLM：这类模型在输出最终答案前会先展开长思维链推理，由此重塑了 Agent 的能力上限。

[^1]: Dao, Tri et al. 2022. “FlashAttention: Fast and Memory-efficient Exact Attention with IO-Awareness,” *NIPS’22: Proceedings of the 36th International Conference on Neural Information Processing Systems,*1189: 16344-16359.
[^2]: Shao, Zhihong et al. 2024. “DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.” *arXiv*, 2405.04434.
[^3]: Guo, Daya et al. 2025. “DeepSeek-R1 Incentivizes Reasoning in LLMs Through Reinforcement Learning.” *Nature* 645: 633–638. *https://doi.org/10.1038/s41586-025-09422-z*.
[^4]: Liu, Aixin et al. 2025. “DeepSeek-V3. 2: Pushing the Frontier of Open Large Language Models,” *arXiv*, 2512.02556.
[^5]: Zoph, Barret et al. 2022. “ST-MoE: Designing Stable and Transferable Sparse Expert Models.” *arXiv*, 2202.08906.
[^6]: Lepikhin, Dmitry et al. 2020. “Gshard: Scaling Giant Models with Conditional Computation and Automatic Sharding,” *International Conference on Learning Representations*, poster.
[^7]: Shazeer, Noam et al. 2017. “Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer,” *International Conference on Learning Representations*, poster.
[^8]: Yang, An et al. 2025. “Qwen3 Technical Report,” *arXiv,*2505.09388.

---

## 配套代码与实战 Notebook

### `TinyAgent` 模块化源码（`illustrated_agents`）

#### `ch2.py`（[查看中文注释源码](../code/src/illustrated_agents/chapters/ch2.py) | [GitHub 源码](https://github.com/xiongxuechun/ai-agent-book/blob/main/code/src/illustrated_agents/chapters/ch2.py)）

```python
import json
import urllib.request

from dataclasses import dataclass

from illustrated_agents.utils import CodeAnnotator, DiffViewer, ChapterOverview
from illustrated_agents.chapters import ch1


@dataclass
class Response:
    """LLM 调用返回的结构化响应。"""

    content: str = ""
    reasoning: str | None = None
    tool_call: dict | None = None
    metadata: dict | None = None


class LLM:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "no_key",
        think: bool = False,
        temperature: float | None = None,
    ):
        """使用指定模型初始化 LLM。"""
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.think = think
        self.temperature = temperature

    def generate(
        self, messages: list[dict], tools: list | None = None
    ) -> Response:
        """根据传入的消息列表生成 LLM 响应。"""
        # 构建请求体
        body = {
            "model": self.model,
            "messages": messages,
        }

        # 工具与推理配置
        if tools:
            body["tools"] = tools
        if not self.think:
            body["reasoning_effort"] = "none"
        else:
            body["reasoning_effort"] = "medium"
        if self.temperature is not None:
            body["temperature"] = self.temperature

        # 向兼容 OpenAI 的 /chat/completions 接口发送 POST 请求
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(request) as response:
            data = json.loads(response.read())

        # 提取消息内容、tool_call 与元数据
        message = data["choices"][0]["message"]
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        tool_calls = message.get("tool_calls")
        tool_call = tool_calls[0] if tool_calls else None
        metadata = {
            "model": data["model"],
            "prompt_tokens": data["usage"]["prompt_tokens"],
            "completion_tokens": data["usage"]["completion_tokens"],
        }

        # 封装为 Response 数据类返回
        return Response(
            content=message.get("content"),
            reasoning=reasoning,
            tool_call=tool_call,
            metadata=metadata,
        )


@dataclass
class Step:
    """Agent 轨迹中的单个步骤。"""

    thought: str = ""
    action: dict | None = None
    observation: str | None = None
    answer: str | None = None
    metadata: dict | None = None


class Trajectory:
    """将 Agent 的执行过程记录为一系列运行记录。"""

    def __init__(self) -> None:
        self.runs: list[dict] = []

    def initialize(self, query: str) -> None:
        """使用给定查询注册一次新的运行。"""
        self.runs.append({"query": query, "steps": []})

    def add(self, response: Response, observation: str | None = None) -> None:
        """根据 Response 记录一个步骤，可选附带观察结果。"""
        # 记录思考过程（THOUGHT）
        step = Step(
            thought=response.reasoning or "",
            metadata=response.metadata,
        )

        # 记录行动与观察结果（ACTION/OBSERVATION）或最终回答（ANSWER）
        if observation is not None:
            step.action = response.tool_call
            step.observation = observation
        else:
            step.answer = response.content

        self.runs[-1]["steps"].append(step)


class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""

    def __init__(self, llm: LLM):
        self.llm = llm
        self.memory = None  # 第 4 章：添加记忆模块
        self.tools = None  # 第 5 章：添加工具模块
        self.planner = None  # 第 6 章：添加规划模块

        self.trajectory = Trajectory()

    def run(self, task: str) -> str:
        """让 Agent 执行指定任务。"""
        self.trajectory.initialize(task)
        return self._step(task)

    def _step(self, task: str) -> str:
        """执行单个步骤。"""
        messages = [{"role": "user", "content": task}]
        response = self.llm.generate(messages)
        self.trajectory.add(response)
        return response.content

    def _execute_action(self, action: str) -> str:
        """执行工具行动。"""
        # 占位实现——将在后续章节中完善
        return f"Executed action: {action}"

what_we_built = ChapterOverview(
    [
        ("agent.py", "updated", "Integrated the `LLM` into your `TinyAgent`"),
        ("llm.py", "new", "An LLM wrapper for local or cloud models."),
        ("trajectory.py", "new", "A structured way to record agent execution."),
    ]
)

trajectory_add_annotated = CodeAnnotator(
    Trajectory.add,
    annotations={
        (
            4,
            7,
        ): "Add the potential reasoning (THOUGHT) and metadata from the LLM response to the step.",
        (
            11,
            12,
        ): "Add the tool call (ACTION) and observation (OBSERVATION)",
        14: "If there's no observation, this is a final answer (ANSWER)",
        17: "Finally, we add the step to the list.",
    },
)

llm_annotated = CodeAnnotator(
    LLM.generate,
    annotations={
        (
            12,
            19,
        ): "We add the tools and reasoning parameters to the body. We also expose the temperature parameter that we use in various chapters.",
        (
            22,
            31,
        ): "We call the 'completion' function with any additional keyword arguments which gives back the `response` object from the OpenAI API.",
        (
            34,
            42,
        ): "We then extract the content, reasoning, tool calls, and metadata from the response",
        (
            45,
            50,
        ): "Finally, we format this into our `Response` dataclass and return it.",
    },
)

tinyagents_diff = DiffViewer(
    ch1.TinyAgent, TinyAgent, "ch1.TinyAgent", "ch2.TinyAgent"
)
```

### 配套 Jupyter Notebooks

#### `chapter02.ipynb`（[查看中文注释 Notebook](../code/chapter02/chapter02.ipynb) | [在 Colab 中运行](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter02/chapter02.ipynb)）

#### 第 2 章 · 大语言模型

> 探索大语言模型架构

###### **[可选]** - 在 Google Colab 上安装依赖包 <img src="https://upload.wikimedia.org/wikipedia/commons/d/d0/Google_Colaboratory_SVG_Logo.svg" width=100>

若在 Google Colab（或其他云平台）中运行本 Notebook，请**取消注释并执行**下方相应代码块以安装本章依赖。若直接调用云端模型 API，只需运行下方第一个代码块：

```python
# %%capture
# !pip install "git+https://github.com/xiongxuechun/ai-agent-book.git#subdirectory=code"
```

---

💡 **注**：如果你想在运行 `ollama` 时启用 GPU，需要先配置 GPU 运行时。在 Google Colab 中，依次点击 **Runtime > Change runtime type > Hardware accelerator > GPU > GPU type > T4**（代码执行程序 > 更改运行时类型 > 硬件加速器 > GPU > T4）。

随后**取消注释**并运行以下代码块：

---

```python
# !apt-get install -y zstd > /dev/null 2>&1 && curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > /dev/null 2>&1 & sleep 3 && ollama pull gemma4:e4b &
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

##### 1- 接入 `"大脑"`

本章正文系统剖析了主流 LLM 的底层架构 Transformer。本配套 Notebook 将实现通用 LLM 接入层，支持把*任意*兼容模型装配进 `TinyAgent`，迈出构建自主性的第一步。

![../images/ch2.png](../site/assets/companion/ch2.png)

为此，首先需要选定具体使用的 LLM。模型选型与业务场景、硬件配置等因素紧密相关；与其列出一份很快就会过时的模型清单，不如采用通用的 `OpenAI` 接口规范，使代码能够无缝对接几乎*任意* LLM。目前无论是本地部署还是云端托管的模型服务，访问方式虽各有不同，但绝大多数都暴露了兼容 `OpenAI` 的 API，支持用同一套调用逻辑请求推理。这意味着无论底层模型由本地 [`Ollama`](https://ollama.com/)、[`vLLM`](https://github.com/vllm-project/vllm) 承载，还是托管于云端（如 Gemini、Claude 与 ChatGPT），均可直接接入。

下面梳理几款主流 LLM 推理引擎，它们均对外提供标准的 `OpenAI` 兼容接口：

##### 2- **推理引擎**

按典型部署形态，推理引擎可分为两类：在终端设备上运行的本地推理引擎，以及通过 API 调用的云端托管服务（通常对应闭源商业模型）。

###### **本地部署**

开放权重 LLM 非常适合在本地设备上构建并运行 Agent。从零配置 Python 环境、CUDA 驱动与 Transformers 依赖往往较为繁琐，而以下几款现成工具大幅简化了本地推理服务的部署流程。

#### 🔹 **Ollama**

[`Ollama`](https://ollama.com/) 是本地运行 LLM 最简捷的工具之一，无需手动配置底层环境或调优 GPU 层卸载，即可开箱即用。从官网[下载](https://ollama.com/)并安装 Ollama 后，执行以下命令即可[拉取任意模型](https://ollama.com/search)：

```bash
#### 不支持原生推理与工具调用
ollama pull gemma4:12b

#### 支持原生推理与工具调用
ollama pull gemma4:e4b
```

模型下载完成后，可直接在客户端界面中与 LLM 交互：

![../images/ollama.png](../site/assets/companion/ollama.png)

与主流本地推理引擎一致，Ollama 会在后台拉起一个提供 REST API 的推理服务（`LiteLLM` 等工具亦可直接对接）。因此，只需安装 `ollama` 并拉取目标模型即可（推荐优先下载 `gemma4:e4b`，原因见下文）。

#### 🔹 **LM Studio**

另一款常用的本地工具是 [`LM Studio`](https://lmstudio.ai/)。与 Ollama 类似，`LM Studio` 开箱即用，无需深究硬件加速细节即可在本地运行模型。安装完成后，先点击左侧“搜索”（Search）图标查找并下载模型：

![../images/lmstudio1.png](../site/assets/companion/lmstudio1.png)

搜索目标模型（此处选用 40 亿有效参数的 Gemma 4）并点击下载：

![../images/lmstudio2.png](../site/assets/companion/lmstudio2.png)

与 Ollama 一样，可通过内置的本地服务接口调用模型。在服务端面板即可查看当前监听的接口地址：

![../images/lmstudio3.png](../site/assets/companion/lmstudio3.png)

**注**：请一并下载 Gemma 4 E4B 模型，后续演示原生推理与工具调用能力时将直接用到。

#### 🔹 **Llama.cpp**

若你熟悉终端操作、Linux 环境与服务配置，希望获得更精细的底层控制权，推荐使用主流的 [`llama.cpp`](https://github.com/ggml-org/llama.cpp)。该推理引擎完全在本地运行，需手动安装，但[安装过程](https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md)只需一行命令：

```sh
#### Winget（Windows）
winget install llama.cpp

#### Homebrew（Mac 与 Linux）
brew install llama.cpp
```

上述命令会在本地安装 `llama.cpp` 及其服务端组件 `llama-server`（客户端或 `LiteLLM` 等工具正是通过后者请求模型）。拉起推理服务前，需先下载量化模型权重。量化通过降低参数数值位宽来压缩模型，在精度损耗极小的前提下大幅缩减显存与磁盘占用。

本书推荐下载 4-bit 量化的 [Gemma 3](https://huggingface.co/unsloth/gemma-3-12b-it-GGUF/blob/main/gemma-3-12b-it-Q4_K_M.gguf) 与 [Gemma 4](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/blob/main/gemma-4-E4B-it-Q4_K_M.gguf) 模型文件。

下载完成后，执行以下命令拉起 Gemma 3 推理服务：

```bash
llama-server -m .\gemma-3-12b-it-Q4_K_M.gguf --port 8080
```

若运行 Gemma 4，则执行：

```bash
llama-server -m .\gemma-4-E4B-it-Q4_K_M.gguf --port 8080
```

服务启动后，即可通过浏览器访问推理接口与内置 Web UI：http://localhost:8080

![../images/llamacpp.png](../site/assets/companion/llamacpp.png)

###### **云端服务**

本地运行固然便捷，但并非所有设备都具备足以承载大模型的硬件资源。此时可直接选用各大云端模型平台提供的**免费额度**来运行全书的 Agent 示例。本书虽旨在演示从“无原生推理与工具调用”向“原生支持推理与工具调用”的技术演进，但云端旗舰模型能力充沛，且支持按需关闭原生推理与工具调用功能。因此，直接选用参数规模更大的云端模型同样能顺畅跑通全书所有示例。

#### 🔹 **Google**

Google 既提供旗舰闭源模型（如 Gemini 系列），也托管了自家的开放权重模型（如 Gemma 4）。借助其**免费层级（Free Tier）**，可在一定速率限制下免费调用多款模型；为避免触发限流，建议优先选用“flash”轻量变体或开放权重模型。

首先访问 [Gemini 官方文档](https://ai.google.dev/gemini-api/docs/api-key)，点击“Create or view a Gemini API Key”（创建或查看 Gemini API 密钥）：

![../images/google1.png](../site/assets/companion/google1.png)

随后点击“Create API Key”（创建 API 密钥）：

![../images/google2.png](../site/assets/companion/google2.png)

生成密钥前，若账号下尚无云项目，需先新建项目，再选中该项目创建密钥：

![../images/google3.png](../site/assets/companion/google3.png)

最后复制生成的 API 密钥，供全书示例调用。

#### 🔹 **OpenRouter**

[OpenRouter](https://openrouter.ai/) 是统一的模型聚合网关，支持通过单一的 OpenAI 兼容 API 调用多家厂商的模型（涵盖开放权重与闭源模型），省去了维护多套密钥的麻烦。可在[此处](https://openrouter.ai/keys)申请 API 密钥；平台提供若干带速率限制的免费模型，其余模型按 Token 用量计费。

#### 🔹 **OpenAI**

也可直接调用 OpenAI 旗下的模型（目前暂不提供免费层级）。若已有可用账号，可在[此处](https://platform.openai.com/api-keys)获取 API 密钥并直接接入。

#### 🔹 **Claude**

Claude 通常会为新注册账号赠送一定的 API 试用额度（具体赠金是否足以覆盖全书所有示例请以实际余量为准），详细计费标准参见[此处](https://platform.claude.com/docs/en/about-claude/pricing)。

#### 🔹 **Cohere**

[Cohere](https://cohere.com/) 旗下的 Command 系列模型擅长多语言处理与通用工具调用，同样提供兼容 OpenAI 的接口以及足以跑通本书实验的免费试用层级，可在[此处](https://dashboard.cohere.com/api-keys)获取 API 密钥。

##### 3 - **该如何选择模型？**

全书示例主要围绕 Gemma 3 与 Gemma 4 两个系列展开。如前所述，对比这两代模型的演进，有助于看清 Gemma 4 等新一代模型为何能“开箱即用”——它们在后训练阶段已内化了推理与工具调用能力，若直接当成黑盒调用，反而容易掩盖这些机制背后的设计原理。

![../images/evolution.png](../site/assets/companion/evolution.png)

Gemma 3 与 Gemma 4 均提供多种参数规格：

Gemma 3 包含四种规格（1B、4B、12B 与 27B），本书实测采用的是 4-bit 量化版 120 亿参数模型（12B），设备具备 12GB 可用显存（或统一内存）即可在本地流畅运行。若希望获得更强的模型表现，建议升级为 [27B](https://ollama.com/library/gemma3:27b) 规格。

Gemma 4 同样包含四种规格（E2B、E4B、26B A4B 与 31B），本书实测采用的是 4-bit 量化版 40 亿有效参数模型（E4B），12GB 可用显存（或统一内存）即可在本地运行。若追求比 E4B 更高的生成质量，建议选用混合专家架构的 [26B A4B](https://ollama.com/library/gemma4:26b) 规格。

当然，只要基础能力达标，任何模型都能跑通全书示例。本书代码完全基于标准 `openai` 兼容接口实现，不绑定特定模型，可自由组合任意模型与推理服务端。

尽管未做全量实测，但截至本文撰写时（2026 年 4 月），以下模型在同参数量级中综合表现处于第一梯队：

* Gemma 4
* Qwen 3.5
* GPT-OSS
* GLM-4.7 Flash
* Phi-4

更大规模的开放权重旗舰模型包括：

* Kimi-K2
* DeepSeek V3.2

##### 4 - **LLM 封装类**

代码统一采用 OpenAI 兼容接口规范。该规范对请求字段、参数与响应结构做了标准化定义，确保每次调用都能返回结构一致的响应体。OpenAI 作为本轮生成式 AI 浪潮的先行者，其 API 规范已成为访问服务端托管 LLM 的行业事实标准。

得益于此，`LLM` 封装类的实现相当简洁。下面先以 `Gemma 4` 为例，以便观察其返回的扩展字段（如 `reasoning` 与 `tool_calls`）。调用时通过 `messages` 结构与模型交互——`messages` 是通用的多轮对话组织格式，用于记录用户（`user`）与 LLM（`assistant`）之间的历史问答。发起提问时，使用 `user` 角色：

```python
import json
import os
import urllib.request

from rich import print

# 构造请求数据
data = json.dumps(
    {
        "model": "gemma4:e4b",
        "messages": [{"role": "user", "content": "Hi! How's life?"}]
    }
).encode("utf-8")

# 发送 POST 请求（本地 Ollama）
req = urllib.request.Request(
    url="http://localhost:11434/v1/chat/completions",
    data=data,
    headers={"Content-Type": "application/json"}
)

## 或通过 OpenRouter（云端）调用。请求结构相同，区别仅在于 URL、
## OpenRouter 托管的模型名称，以及 Authorization 请求头中的 Bearer 密钥：
# data = json.dumps(
#     {
#         "model": "google/gemma-4-31b-it",
#         "messages": [{"role": "user", "content": "Hi! How's life?"}]
#     }
# ).encode("utf-8")
# req = urllib.request.Request(
#     url="https://openrouter.ai/api/v1/chat/completions",
#     data=data,
#     headers={
#         "Content-Type": "application/json",
#         "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
#     },
# )

# 解析响应
with urllib.request.urlopen(req) as response:
    result = json.loads(response.read())

print(result["choices"][0])
```

在返回结果中，你可以看到以下几个关键字段：

* `content` —— LLM 的正文回答。
* `reasoning` —— LLM 的思考推理过程，我们将在第 3 章详细探讨。
* `tool_calls` —— 模型请求调用的工具（此处为空，因为本次未触发工具调用），我们将在第 5 章详细探讨。

检查 `result["choices"][0]` 的结构可以看到，它返回了一个包含 `message` 的字典，其中除正文回复（`content`）外，还会记录模型是否产出了推理过程（`reasoning`）或工具调用（`tool_calls`）。服务于本书循序渐进的设计目标，现阶段暂不直接启用原生的工具调用与推理字段。这出于两方面考量，也契合吃透底层实现的工程理念：

1) 直接调用现成的 `reasoning` 与 `tool_calls` 字段如同黑盒调用，难以看清其底层的生成与解析机制；本书将先带你显式构建这两套流程。

2) 部分模型本身并不原生支持 `reasoning` 与 `tool_calls` 字段，但配合得当的 Prompt 设计，同样可以胜任 Agent 角色。与其单纯依赖内置字段，不如先掌握如何通过 Prompt 引导模型完成显式推理与工具调用。

当然，后续章节也会完整演示原生字段的用法。先借助 Prompt 摸透底层运作逻辑，再看清这套模式如何逐步内化为模型的原生能力（原生 `reasoning` 与 `tool_calls`），对于理解 Agent 演进脉络至关重要。

另外，对接不同推理后端时需要注意一个工程细节：各后端返回的响应字段格式存在细微差异。为屏蔽底层差异，我们将模型输出统一封装为 `Response` 数据类（dataclass），集中管理 `content`、`reasoning`、`tool_call` 以及其他 `metadata`（元数据）：

```python
from dataclasses import dataclass

@dataclass
class Response:
    """LLM 调用返回的结构化响应。"""

    content: str = ""
    reasoning: str | None = None
    tool_call: dict | None = None
    metadata: dict | None = None
```

现阶段仅使用模型返回的 `content` 字段，以便后续演示如何让非推理模型同样产出清晰的推理轨迹。为此，我们在 `LLM` 类中增加了一个用于关闭原生思考模式的开关参数。

```python
import json
import urllib.request


class LLM:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "no_key",
        think: bool = False,
        temperature: float | None = None,
    ):
        """使用指定模型初始化 LLM。"""
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.think = think
        self.temperature = temperature

    def generate(
        self, messages: list[dict], tools: list | None = None
    ) -> Response:
        """根据传入的消息列表生成 LLM 响应。"""
        # 构建请求体
        body = {
            "model": self.model,
            "messages": messages,
        }

        # 工具与推理配置
        if tools:
            body["tools"] = tools
        if not self.think:
            body["reasoning_effort"] = "none"
        else:
            body["reasoning_effort"] = "medium"
        if self.temperature is not None:
            body["temperature"] = self.temperature

        # 向兼容 OpenAI 的 /chat/completions 接口发送 POST 请求
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(request) as response:
            data = json.loads(response.read())

        # 提取消息内容、tool_call 与元数据
        message = data["choices"][0]["message"]
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        tool_calls = message.get("tool_calls")
        tool_call = tool_calls[0] if tool_calls else None
        metadata = {
            "model": data["model"],
            "prompt_tokens": data["usage"]["prompt_tokens"],
            "completion_tokens": data["usage"]["completion_tokens"],
        }

        # 封装为 Response 数据类返回
        return Response(
            content=message.get("content"),
            reasoning=reasoning,
            tool_call=tool_call,
            metadata=metadata,
        )
```

注意，此处暂不展开工具调用的具体接入逻辑，相关内容留待第 5 章深入剖析。

下面逐步拆解上述实现，重点查看请求 `openai` 兼容接口时的核心处理逻辑：

```python
from illustrated_agents.chapters.ch2 import llm_annotated; llm_annotated
```

最后，用更新后的 `LLM` 类调用模型，并仅提取正文回复：

```python
# 使用更新后的类重新初始化 LLM
llm = LLM(model="gemma4:e4b", think=False)

## 或通过 OpenRouter（云端）调用：
# import os
# llm = LLM(
#     model="google/gemma-4-31b-it",
#     base_url="https://openrouter.ai/api/v1",
#     api_key=os.environ["OPENROUTER_API_KEY"],
#     think=False,
# )

# 生成 `Response` 数据类实例
response = llm.generate([{"role": "user", "content": "Hi! How's life?"}])
print(response)
```

上面手动关闭了 Gemma 4 E4B 的原生推理功能，但这类模型的真正实力恰恰在开启推理时才能发挥出来。与其人为限制原生推理模型，后续所有基于 Prompt 的示例将统一改用本身不具备原生推理的 Gemma 3 12B——从工程教学角度看，为基座能力做增量扩展远比人为限制现有能力更有价值。当然，若你希望全程使用更强的模型也完全可行，只需先关闭其原生思考模式，以便观察如何纯粹依靠 Prompt 激发推理行为。

需要明确的是，全书最终仍将落脚于原生工具调用与原生推理（不再依赖繁琐的 Prompt 拼接），以此完整呈现从“Prompt 驱动方案”到“模型原生 Agentic 能力”的技术演进脉络。

##### 5 - `Trajectory`（轨迹）

动手更新 `agent.py` 之前，还需要先搭建状态追踪机制。构建 Agentic Harness（即本书编写的这套运行外框）的一项核心要求，是保障推理执行过程的可观测与易调试。Agent 单次运行往往横跨多轮交互，中途难免出现工具调用异常；要高效定位问题，就必须完整记录模型此前执行过的每一步操作。为此，我们定义 `Step` 类来记录 Agent 的每个执行步（包括工具调用返回的观察结果 `observation`）：

```python
from dataclasses import dataclass

@dataclass
class Step:
    """Agent 轨迹中的单个步骤。"""

    thought: str = ""
    action: dict | None = None
    observation: str | None = None
    answer: str | None = None
    metadata: dict | None = None
```

`Step` 的结构与前文定义的 `Response` 十分接近，主要区别在于新增了 `answer` 与 `observation` 两个字段：`answer` 存放模型的最终回答，标志着 Agent 当前轮次执行结束；`observation` 记录工具调用返回的结果（例如调用网页搜索查询火烈鸟资料时，返回的检索文本即为 `observation`）。此外，这里将原本的 `tool_call` 字段统一命名为 `action`（行动），以对齐第 6 章即将深入展开的“思考 / 行动 / 观察”（THOUGHT/ACTION/OBSERVATION）执行循环。

Agent 往往需要经历多个步骤、执行多种不同的行动，才能最终得出答案。所有这些步骤串联起来，就构成了 Agent 的 `Trajectory`（轨迹）。为了轻松追踪这些运行信息，我们按如下方式实现 `Trajectory` 类：通过 `initialize` 注册每次查询任务，再通过 `add` 记录完整的单步信息（涵盖推理思考、行动、观察结果、最终回答以及元数据）：

```python
class Trajectory:
    """将 Agent 的执行过程记录为一系列运行记录。"""
    def __init__(self) -> None:
        self.runs: list[dict] = []

    def initialize(self, query: str) -> None:
        """使用给定查询注册一次新的运行。"""
        self.runs.append({"query": query, "steps": []})

    def add(self, response: Response, observation: str | None = None) -> None:
        """根据 Response 记录一个步骤，可选附带观察结果。"""
        # 记录思考过程（THOUGHT）
        step = Step(
            thought=response.reasoning or "",
            metadata=response.metadata,
        )

        # 记录行动与观察结果（ACTION/OBSERVATION）或最终回答（ANSWER）
        if observation is not None:
            step.action = response.tool_call
            step.observation = observation
        else:
            step.answer = response.content
            
        self.runs[-1]["steps"].append(step)
```

轨迹类的设计初衷很纯粹，就是为了方便记录每一个 `Step`：

```python
from illustrated_agents.chapters.ch2 import trajectory_add_annotated; trajectory_add_annotated
```

##### 6 - 更新 `agent.py`

下面我们更新 `TinyAgent`，为它装上大脑，让它真正具备回答问题的能力：

```python
class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""

    def __init__(self, llm: LLM):
        self.llm = llm
        self.memory = None  # 第 4 章：添加记忆模块
        self.tools = None  # 第 5 章：添加工具模块
        self.planner = None  # 第 6 章：添加规划模块

        self.trajectory = Trajectory()

    def run(self, task: str) -> str:
        """让 Agent 执行指定任务。"""
        self.trajectory.initialize(task)
        return self._step(task)

    def _step(self, task: str) -> str:
        """执行单个步骤。"""
        messages = [{"role": "user", "content": task}]
        response = self.llm.generate(messages)
        self.trajectory.add(response)
        return response.content

    def _execute_action(self, action: str) -> str | None:
        """执行工具行动。"""
        # 占位实现——将在后续章节中完善
        return f"Executed action: {action}"
```

下面通过更直观的对比视图查看我们对 `agent.py` 所做的改动（红色表示删除的代码，绿色表示新增的代码）：

```python
from illustrated_agents.chapters.ch2 import tinyagents_diff; tinyagents_diff
```

随后按如下方式运行 Agent：

```python
agent = TinyAgent(llm=llm)
response = agent.run("What is 2 + 2?")
print(response)
```

模型已正常返回回答。后续章节中，我们会频繁检视 `Trajectory`（轨迹），用于排查问题并验证 `TinyAgent` 的执行行为是否符合预期。查看完整轨迹的方式如下：

```python
from rich import print

print(agent.trajectory.runs)
```

注意，一旦任务涉及数十次工具调用与长推理过程，原始轨迹输出很快就会变得冗长庞杂。为此，我们封装了一个轻量级可视化辅助类 `TrajectoryViewer`，借助基础 HTML 实现轨迹内容的折叠与按需展开。执行下方单元格后，点击各次运行记录（run）与步骤块（step），即可以交互方式查看上述完整轨迹信息：

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(agent.trajectory)
```

目前的这个“Agent”本质上仍只是对 LLM 的裸调用，尚无任何扩展能力可言。要让它真正具备 Agent 的形态，还需在后续章节中逐步补齐核心模块：**推理**（第 3 章）、**记忆**（第 4 章）、**工具**（第 5 章）与**规划**（第 6 章）。

---

⚠️ **重要提示**：LLM 生成具有随机性，每次推理的输出未必完全一致。因此运行全书示例时（尤其是采用小参数模型时），偶发情况下输出可能与预期不符。由于示例本身轻量高效，遇到此类情况直接重跑一两次通常即可恢复正常；若采用 Gemini 3 等能力更强的大规模模型，则极少出现这类波动。

---

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

#### 本章构建成果

在本章中，我们掌握了调用 LLM 的基本步骤、解析了它的输出结构，并将它成功接入了 `TinyAgent`。

```python
from illustrated_agents.chapters.ch2 import what_we_built; what_we_built
```

#### 下一章预告

在下一章中，我们将同时从 Prompt 驱动和原生推理两个视角，深入探索推理机制的工作原理。

---

> [← 第 1 章 引言](./01-introduction.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#02-large-language-models) · [术语表](../glossary.md) · [第 3 章 推理型大语言模型 →](./03-reasoning-llms.md)
