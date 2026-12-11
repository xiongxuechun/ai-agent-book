> [← 第 4 章 记忆与上下文工程](./04-memory.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#05-tool-use) · [术语表](../glossary.md) · [第 6 章 规划与反思 →](./06-planning-and-reflection.md)

# 第 5 章 工具使用、工具学习与协议

工具模块是扩展 LLM 能力边界、赋予 Agent 自主行为的关键组件。脱离外接组件，基础 LLM 本质上只是个“文本进、文本出”的函数；单靠这一点虽能构建对话流畅的聊天机器人，却无法与外部环境产生实质交互。工具以函数和 API 的形式存在，让 LLM 得以接入现实世界，与各类开放系统交互——小到代码库与内部研发工具，大到在线数据库乃至智能家居助手。

Agent 的一项核心标志，是能够自主检索、选择并调用工具，进而与外部环境交互并施加影响；能力足够强时，Agent 甚至能自行编写工具供后续调用。总体而言，工具既支持 LLM 执行动作、干预外部环境，也支持拉取数据、驱动外部应用（见图 5-1）。不过，工具的价值不止于环境交互：如第 4 章所述，访问外部知识库或记忆系统同样依赖工具；Agent 甚至可以通过工具调用具备特定专长的模型（如多模态模型或代码专用模型），补齐自身的能力短板。

![工具可分为执行行动与检索信息两大类](../site/assets/agai_0501.png)

***图 5-1.** 工具可分为执行行动与检索信息两大类*

然而，基础 LLM 本身无法检索网页、执行计算或安排日程；它最多只能输出执行这些操作的意图，却无法真正落地。缺少工具，Agent 就只能自主*思考与规划*，无法自主*行动*。

自主性的高低同样决定了工具的使用方式。如图 5-2 所示，如果系统没有自主性，而是采用固定流程，那么工具就会按预设顺序依次调用。例如，一个科研 Agent 可能会固定调用 arXiv 和 Google 等工具抓取检索结果，随后再对结果做汇总摘要。

![固定流程下的工具使用示例](../site/assets/agai_0502.png)

***图 5-2.** 固定流程下的工具使用示例*

相比之下，自主性更高的系统允许 Agent 自行决定何时使用哪个工具。如图 5-3 所示，底层虽然仍是一连串 LLM 调用，但具体选用哪些工具完全由 Agent 自主决策。

![Agent 动态调用工具：先通过 Google 搜索，再检索 arXiv，最后综合两路检索结果生成回答](../site/assets/agai_0503.png)

***图 5-3.** Agent 动态调用工具：先通过 Google 搜索，再检索 arXiv，最后综合两路检索结果生成回答*

工具机制涉及的工程问题远不止“发起调用”本身：工具如何创建？LLM 或 Agent 如何消费工具的返回结果？候选工具如何筛选？单个 LLM 究竟能有效驾驭多少个工具？

本章将梳理常见工具类型，剖析 LLM 与 Agent 习得工具调用能力的机制，并探讨跨 Agentic 系统的工具标准化方案。如图 5-4 所示，工具打通了系统与外部环境的交互闭环，也让下一章关于“行动规划”的讨论具备落地支点——毕竟，脱离了工具，LLM 根本无从自主行动。

![工具集是实现与环境交互的核心组件](../site/assets/agai_0504.png)

***图 5-4.** 工具集是实现与环境交互的核心组件*

## 工具使用

完整的工具调用链路远比表面看起来复杂：起点并非 LLM 直接发起调用，而是先创建并定义工具，再规划工具选型，最后才执行调用。学术界对这一链路有多种拆解视角，例如借鉴脑科学将其类比为人类的动作执行系统，或将其抽象为围绕 Agent 决策运转的行动模块[^1]<sup>,</sup>[^2]<sup>,</sup>[^3]。本章聚焦工程实现与执行落地，按以下五个阶段逐一拆解：

- 工具创建
- 工具定义
- 工具选择
- 工具调用
- 输出处理

尽管 Agent 看似能包揽一切（在一定范围内也确实会尝试自主闭环），但工具调用仍离不开用户或宿主程序的配合。具体而言，LLM 本身并不执行函数代码，只是输出调用意图；真正的执行通常由外部自动化进程接管。图 5-5 展示了这一整体流程（改编自 [OpenAI 的工具调用流程](https://oreil.ly/aakSB)），其中额外补齐了工具创建阶段，并标出了单次工具调用的完整生命周期。

![用户与 LLM 交互过程中的工具创建、工具定义、工具选择、工具调用与输出处理示例](../site/assets/agai_0505.png)

***图 5-5.** 用户与 LLM 交互过程中的工具创建、工具定义、工具选择、工具调用与输出处理示例*

上述每个阶段都有多种实现方案，后文会陆续展开；下面先从最典型的实现路径入手，逐一拆解各阶段的运作机制。

### 工具创建

工具形态各异，但底层大多是通过 API 或本地代码暴露的函数，复杂程度完全取决于业务需求。例如，LLM 向来不擅长精确数值计算，不妨先编写一个简单的两数相乘函数供其调用：

```python
def multiply(a: str, b: str) -> float:
    return float(a) * float(b)
```

该函数接收两个字符串参数，转为浮点数后相乘——之所以在函数内部做类型转换，是因为 LLM 的原始输出只有纯文本。这也要求工具必须具备清晰详尽的文档说明：许多框架会直接提取函数的文档字符串（docstring）注入模型上下文，文档质量直接决定了调用准确率。这一机制顺带倒逼开发者认真撰写代码文档，扭转日常研发中“重实现、轻文档”的习惯。当前示例虽极简，但面对动辄数百行的大型业务函数库时，完善的文档尤为关键——Agent 只有借助文档，才能准确把握边界条件以及单靠读源码难以识别的实现细节。

该函数可通过 `multiply(a, b)` 直接调用。由于 LLM 仅输出字符串，无法自行执行代码，实际调用需交由外部宿主程序完成（远程 API 型工具同理）。无论本地函数还是远程接口，工具在抽象层面上都是可按名寻址的可调用对象。本例中最直观的做法是将函数存入字典，按字符串名称索引调用——这里的 `registry` 变量即充当了工具注册表（*数据库*）：

```python
registry = {
  "multiply": multiply
}
```

编写工具本身并不复杂，但接口设计必须充分适配 LLM 的认知特点。这与面向人类开发者设计 API 异曲同工，核心在于审视几个问题：工具职责是否明确？返回值语义是否清晰？参数命名是否表意？文档是否完备？这些要求对 LLM 尤为关键——模型无法凭空猜测隐含契约，必须显式告知哪些能力存在、哪些不存在，以及每个工具的职责边界。

下面先实现第一版 `Tools` 类，为 `TinyAgent` 接入工具管理能力：

```python
from typing import Callable
 
class Tools:
    """供 Agent 使用的工具注册表。"""
 
    def __init__(self, requires_approval: list[str] = []):
        """初始化注册表，并指定在执行前需要人工审批的工具。
        """
        self.registry = {}
        self.requires_approval = requires_approval
 
   def add_tool(self, name: str, func: Callable, description: str = "") -> None:
        """注册一个供 Agent 使用的工具。
 
        参数:
            name: 工具名称。
            func: 实现该工具的函数。
            description: 工具的功能描述。
        """
        self.registry[name] = {"function": func, "description": description}
 
    @property
    def schemas(self) -> None:
        """仅用于原生工具调用。"""
        return None
```

这个类包含两个核心成员：

- **`add_tool`**：将工具作为字典条目添加到 `registry` 变量中
- **`schemas`**：供原生工具调用使用的结构定义（Schema，本章稍后会详细介绍）

注意，你还可以指定哪些工具在运行前必须先征得用户批准。第 10 章构建代码 Agent 时，我们会更深入地探讨这一机制。

接下来，我们可以像下面这样注册该工具：

```python
# 注册工具
tools = Tools()
tools.add_tool(
    name="multiply", 
    func=multiply, 
    description="Multiplies two numbers: multiply(a: str, b: str)"
)
```

### 工具定义

工具编写完成后，下一步是向 LLM 声明工具信息，即*工具定义*。只有明确告知当前有哪些可用工具、各自的功能职责、调用签名及适用场景，LLM 才能准确发起调用。

向 LLM 传达工具定义主要有以下几种方式：

- **训练学习（Learning）**：在模型训练阶段直接习得（特定）工具的定义与用法。
- **提示词引导（Prompting）**：通过结构化 Prompt将工具定义传达给 LLM。

LLM 通常在微调阶段习得指令遵循与工具调用能力，具体掌握何时调用以及如何调用工具。这一训练思路可分为两类：一是针对*特定*工具做专项微调，二是培养*通用*的工具调用能力。专项微调不仅训练成本高昂，还会将可用工具集固化在模型权重中，难以横向扩展。因此，近期主流模型（如 Qwen3 与 DeepSeek-V3.2）[^4]<sup>,</sup>[^5] 普遍聚焦于强化指令遵循与通用工具调用：不再将特定工具硬编码进参数，而是训练模型直接解析 Prompt 中的工具定义并按需动态调用。

#### 使用自然语言定义

随着（推理型）LLM 的可控性与上下文工具学习能力不断增强，工具定义可以直接通过 Prompt 注入。当候选工具数量较少时，直接写入 System Prompt 即可：

```python
system_prompt = """
...
 
# Tool Definition
You can use the following tools:
 
- multiply(a, b): multiplies two numbers
- divide(a, b): divides a by b
 
# Tool Usage
When you need to use them, write: [function_name(value1, value2)]
...
"""
```

上述定义并未遵循任何现成行业标准，而是临时拟定的自定义格式，旨在说明：只要预先约定规则且模型指令遵循能力达标，LLM 可以按任意指定格式输出工具调用——无论是 `TOOL(value1, value2)` 还是 `TOOL, value1, value2` 均可。宿主侧只需配套编写一小段校验器（validator）或解析器（parser）来识别并提取调用意图。不过，纯文本约定高度依赖模型严格遵守格式指令，容错率较低，一旦输出格式稍有偏差就会导致解析失败。关于工具调用的具体执行机制，后文会进一步展开。

我们先来扩展一下 `Tools` 类，让它能够自动生成这段 System Prompt：

```python
class Tools(Tools):
    """供 Agent 使用的工具注册表。"""
 
   @property
    def descriptions(self) -> str:
        """获取所有已注册工具的描述信息。"""
        return "\n".join(
            f"`{tool}`: {self.registry[tool]['description']}"
            for tool in self.registry
        )
 
    @property
    def prompt(self) -> str:
        return f"""
# Tools
 
If needed, you can only use the following tools to assist you 
in completing tasks:
 
{self.descriptions}
 
To use a tool, respond with JSON: 
{{"tool": "name", "kwargs": {{"param": "value"}}}}
"""
```

更新后的 `Tools` 类新增了两个属性方法：

- **`description`**：汇总所有已注册工具的功能描述
- **`prompt`**：即将发给 LLM 的工具调用说明指令

我们用更新后的类重新注册工具，并打印生成的 Prompt 看看效果：

```python
# 注册工具
tools = Tools()
tools.add_tool(
    name="multiply", 
    func=multiply, 
    description="Multiplies two numbers: multiply(a: str, b: str)"
)
 
# 查看生成的 Prompt
print(tools.prompt)
```

输出结果如下：

```python
"""
# Tools
 
If needed, you can only use the following tools to assist you 
in completing tasks:
 
`multiply`: Multiplies two numbers: multiply(a: str, b: str)
`get_weather`: Gets weather: get_weather(location: str)
 
To use a tool, respond with JSON: {"tool": "name", "kwargs": {"param": "value"}}
"""
```

这就是模型在对话过程中始终可见的 System Prompt。

#### 使用结构化函数调用

向 LLM 传递工具定义的另一种方式，是使用结构化的*函数调用（function calling）*。我们不必再手动拼接 Prompt、反复琢磨每个工具该怎么描述和排版，而是改用结构化的 Schema 来定义每个工具。这类定义通常采用 JSON Schema 对象，里面包含函数名称、功能描述以及各项参数的约束（数据类型、必填字段、取值范围等）。以刚才的乘法工具为例，其 Schema 如下所示：

```python
tool_schema = {
  "type": "function",
  "function": {
    "name": "multiply",
    "description": "Multiply two numbers",
    "parameters": {
      "type": "object",
      "properties": {
        "a": {
          "type": "number",
          "description": "First number"
        },
        "b": {
          "type": "number",
          "description": "Second number"
        }
      },
      "required": [
        "a",
        "b"
      ]
    }
  }
}
```

调用外部模型 API 时，这些 Schema 通常作为独立参数传入。例如，OpenAI 就提供了 `tools` 参数，专门用来传递[工具的 JSON Schema](https://oreil.ly/aakSB)。这样一来，LLM 乃至外层 Agent 就能把它们当作特殊元数据来对待，必要时还能提前做预处理。不过在底层实现中，这些 Schema 往往还是会被转换成“常规” Prompt 文本，注入到 System Prompt 等位置。

虽说改用了结构化的 JSON Schema 进行交互，但何时调用工具、具体怎么传参依然得靠 LLM 自己理解和判断，这也正是工具使用的难点所在。因此，Schema 写得越详尽、表意越清晰，LLM 做出正确调用决策的概率就越高。

完成工具定义后，便可接收用户提问。当前已挂载乘法函数，不妨测试一个简单请求：“What is 5.1 times 7.3?”（5.1 乘以 7.3 等于多少？）。沿用第 4 章的 `messages` 消息结构来表示后续交互流程：如图 5-6 所示，此时 System Prompt 中已注入完整的工具定义。

![System Prompt 中可以包含供 LLM 参考的完整 JSON Schema](../site/assets/agai_0506.png)

***图 5-6.** System Prompt 中可以包含供 LLM 参考的完整 JSON Schema*

无论采用 JSON Schema 还是自然语言描述工具，定义函数时都应遵循以下几条工程实践：

- **为工具编写详尽文档**：提供充分的功能说明，帮助 Agent 准确把握工具的能力与适用场景。
- **尽量精简工具数量**：工具越多，固然能拓展 Agent 的能力边界，但也会大幅增加挑选和正确使用合适工具的难度。虽然业界没有绝对的黄金标准，但设计原则应当是“宁精勿滥”，先控制在 10 个以内是个不错的起点。随着工具数量不断膨胀，下一节要讲的“工具选择”就会变得愈发关键。
- **收敛单个工具的职责范围**：参数繁多的复杂工具就连人类开发者用起来都觉得头疼，更别提 Agent 了。面对动辄十几个参数的函数，模型（尤其是参数量较小的模型）很容易在调用时出错。

### 工具选择

工具创建与定义就绪后，便进入调用决策阶段。面对用户请求，LLM 首先需要完成工具选型，这在候选工具多达数十个且参数结构复杂时颇具挑战：模型不仅要判断是否需要调用工具、筛选出最匹配的候选项，还要保证传参严格合规。即便提供了详尽的 JSON Schema，仍高度依赖模型自身的推理与指令遵循能力。这正是推理型 LLM 的优势所在：只要不超过上下文窗口上限且为最终回复预留足够空间，模型便可在推理阶段消耗充裕的 Token，充分权衡工具选型与调用参数。图 5-7 展示了 LLM 决策工具选型及调用方式的推理过程。

![LLM 决定选用哪个工具的推理过程](../site/assets/agai_0507.png)

***图 5-7.** LLM 决定选用哪个工具的推理过程*

随着工具库规模扩大，如何高效检索并筛选相关工具变得至关重要。如第 4 章所述，即便模型支持超大上下文窗口，将海量工具的 JSON Schema 全量塞入上下文仍会显著劣化推理表现。延续上下文工程的思路，可以引入检索增强生成（RAG）机制辅助工具发现：将全量工具 Schema 存入外部数据库，按需检索召回。图 5-8 展示了利用向量数据库检索与用户请求最相关工具的架构思路。

值得注意的是，LLM 的规划能力对选准工具至关重要。面对“1 + 1 等于几？”这类简单问题，挑出合适的工具毫无难度；但如果要规划一次有预算上限的度假行程，就需要拆解成多步流程，由 Agent 先规划好整体行动方案。关于规划（与反思）机制，我们将在第 6 章详细展开。

![利用 RAG 检索并召回工具定义的示例](../site/assets/agai_0508.png)

***图 5-8.** 利用 RAG 检索并召回工具定义的示例*

### 工具调用

推理过程结束后，LLM 开始生成工具调用，以字符串形式输出；只要模型能力达标，便能按约定格式准确填入工具名称与各项参数。图 5-9 结合前文“工具定义”一节的 System Prompt 展示了这一生成结果。

![完成推理后，模型输出的回答中会包含工具调用](../site/assets/agai_0509.png)

***图 5-9.** 完成推理后，模型输出的回答中会包含工具调用*

不过，这段输出终究只是纯文本字符串，本身不会触发任何执行动作——它仅代表 LLM 发出的“工具调用意图”，若无用户或外部宿主程序接管处理，实际调用便不会发生。为此，需要进一步扩展 `Tools` 类，补充提取、解析并执行 JSON 工具调用的方法：

```python
import json
from typing import Any
from illustrated_agents.chapters.ch2 import Response
 
 
class Tools(Tools):
    """供 Agent 使用的工具注册表。"""
 
    def parse(self, response: Response) -> Response:
        """从文本中解析 JSON 格式的工具调用。"""
        text = response.content
 
        if '"tool":' in text or '"tool:"' in text:
            start, end = text.find("{"), text.rfind("}") + 1
            tool_call = json.loads(text[start:end])
 
            # 将解析出的工具调用填入响应对象
            return Response(
                content=response.content,
                reasoning=response.reasoning,
                tool_call=tool_call,
            )
 
        return response
 
    def execute(self, response: Response) -> Any:
        """执行已注册的工具。
 
        参数:
            tool_call: 解析后的工具调用字典，包含 "tool" 和 "kwargs" 两个键。
        """
        tool_call = response.tool_call
        name, kwargs = tool_call["tool"], tool_call.get("kwargs", {})
 
        # 人在回路：执行高风险工具前先征求用户确认
        if name in self.registry and name in self.requires_approval:
            response = input(f"Allow {name}? [y/N] ").strip().lower()
            if response not in ("y", "yes"):
                return f"Tool '{name}' was denied by the user."
 
        # 调用已注册的工具
        if name in self.registry:
            tool_func = self.registry[name]["function"]
            return tool_func(**kwargs)
 
        return f"Tool '{name}' not found."
```

更新后的 `Tools` 类又新增了两个方法：

- **`parse`**：将模型输出的字符串解析为 JSON 结构。
- **`execute`**：真正执行工具调用。注意我们还在这里加入了人在回路机制，允许你在特定工具执行前进行人工审批。第 10 章构建代码 Agent 时，我们会更全面地探讨人在回路机制。

下面我们重新初始化 `Tools` 类并再次注册该工具，然后通过一个示例演示完整的工具执行过程：

```python

tools = Tools()
tools.add_tool(
    "multiply", multiply, "Multiplies two numbers: multiply(a: str, b: str)"
)

# 模拟 LLM 返回的响应
response = Response(
    content='{"tool": "multiply", "kwargs": {"a": "3.1", "b": "6.5"} }'
)

# 解析为工具调用
response = tools.parse(response)

# 执行工具
tools.execute(response)
```

运行结果为：

```python
20.150000000000002
```

至此，链路已跑通：`Response` 对象封装了模型的原始输出并解析出工具调用信息，宿主程序随后即可依据解析所得的 JSON 调用目标工具函数。

> **[!NOTE] 注**
>
> 虽然也可以用正则表达式来提取工具调用，但只要模型输出的格式稍有偏差，或者嵌套的 JSON 结构稍微复杂一些，正则匹配就会失效。因此，实际工程中往往需要更稳健的参数提取与校验手段，比如专门用于校验 JSON Schema 的 Python 库 [jsonschema](https://oreil.ly/l_tSO)。
>
> 另一种常见做法是使用 Python 数据校验库 [Pydantic](https://oreil.ly/3IwZW)。借助 Pydantic 定义数据类后，每个字段都能自动校验：一方面可以由数据类直接导出工具的 JSON Schema 传给 LLM；另一方面也能把 LLM 返回的结果转换成 JSON 并交由 Pydantic 完成结构与类型校验。

### 工具输出处理

拿到工具执行的返回值后，还需要将其回传给模型以形成闭环。在上例中，LLM 输出工具调用后便暂停生成，由外部程序接管解析与函数执行；要将执行结果喂回 LLM，同样可以沿用第 4 章介绍的 `messages` 消息结构。

具体而言，我们可以向对话历史中追加两条不同角色的消息：

- **`assistant`**：记录模型发起的 `multiply` 工具调用。
- **`tool`**：记录工具执行后返回的输出结果。

将这两条记录追加至 `messages` 列表，实质上是向 LLM 同步外部执行状态。由于工具调用在模型外部运行，LLM 本身无从感知执行过程与返回结果；补齐上下文后，即使底层由用户或自动化宿主程序代为执行，在对话轨迹层面也等效于 LLM 亲自调用工具并获取了输出。更新后的消息结构如图 5-10 所示。

专门的 `tool` 角色仅适用于经过原生工具调用训练的 LLM（详见后文“工具学习”一节）；若模型在训练阶段未引入工具调用专用 Token，则需换用其他消息封装方式。

![用于工具调用的 JSON 消息结构示例](../site/assets/agai_0510.png)

***图 5-10.** 用于工具调用的 JSON 消息结构示例*

此时可绕开 `tool` 角色，改用 `user` 角色以用户消息的形式显式将工具返回结果告知 LLM。下面更新 `Tools` 类以支持这一逻辑：

```python
class Tools(Tools):
    """供 Agent 使用的工具注册表。"""
 
   def observation(self, result: str) -> tuple[str, str]:
        """以 user 角色返回观察结果。"""
        return "user", f"OBSERVATION: {result}"
 
    def is_done(self, response: Response) -> bool:
        """`TinyAgent` 的停止判定机制。"""
        if not response.tool_call:
            return True
        if response.tool_call["tool"] == "final_answer":
            response.content = response.tool_call.get("kwargs", "")
            return True
        return False
```

更新后的 `Tools` 类又多了两个方法：

- **`observation`**：封装并返回工具调用的输出结果
- **`is_done`**：当模型未发起工具调用，或调用了 `final_answer` 工具时，让 `TinyAgent` 停止循环。第 6 章讨论 Agent 如何决定给出最终答案时，我们会深入剖析 `final_answer` 工具。

其中的 `observation` 方法负责组装返回消息，将角色设为 `user`，并为工具输出冠以 `OBSERVATION` 标签前缀。该 `OBSERVATION` 标签用于提示模型：外部已完成工具调用并返回观测结果。采用这种封装后，完整的对话历史如图 5-11 所示。

![借助 `user` 角色将工具调用输出回传给 LLM 的示例](../site/assets/agai_0511.png)

***图 5-11.** 借助 `user` 角色将工具调用输出回传给 LLM 的示例*

最后，我们把更新后的消息列表重新喂给 LLM，由它生成最终回答。尽管工具已经算出了准确结果，但 LLM 往往还需要对多个结果做整合摘要，或者按照预设指令把答案润色成更易读的形式。图 5-12 展示了这一处理流程与最终生成的回复。

![LLM 基于对话历史消化工具输出并生成最终回复的示例](../site/assets/agai_0512.png)

***图 5-12.** LLM 基于对话历史消化工具输出并生成最终回复的示例*

### 接入工具的 TinyAgent

工具调用所需的各核心组件均已就绪，下面将其集成至 `TinyAgent`（下方代码高亮标出了 `TinyAgent` 的新增逻辑）：

```python
from illustrated_agents.chapters.ch2 import LLM, Trajectory
from illustrated_agents.chapters.ch4 import Memory
 
 
class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""
 
    def __init__(self, llm: LLM, memory: Memory, tools: Tools):
        self.llm = llm
        self.memory = memory
        self.tools = tools
        self.planner = None  # 第 6 章：添加规划能力
 
        self.trajectory = Trajectory()
 
        # 整合所有组件构建 System Prompt
        system_prompt = "You are a helpful assistant.\n\n"
        system_prompt += self.tools.prompt
        self.memory.add("system", system_prompt)
 
    def run(self, task: str) -> str:
        """让 Agent 执行指定任务。"""
        self.memory.add("user", task)
        self.trajectory.initialize(task)
 
        return self._step()
 
    def _step(self) -> str:
        """执行单步循环。"""
        # THOUGHT：生成响应并存入记忆
        response = self.llm.generate(
            self.memory.get_messages(), tools=self.tools.schemas
        )
        self.memory.add(
            "assistant", response.content, tool_call=response.tool_call
        )
 
        # 解析工具调用
        response = self.tools.parse(response)
 
        # ANSWER：停止判定机制
        if self.tools.is_done(response):
            self.trajectory.add(response)
            return response.content
 
        return self._execute_action(response)
 
    def _execute_action(self, response: Response) -> str:
        """执行工具行动。"""
 
        # ACTION：执行工具
        result = self.tools.execute(response)
 
        # OBSERVATION：将工具结果存入记忆并记录轨迹
        role, observation = self.tools.observation(result)
        self.memory.add(role, observation)
        self.trajectory.add(response, observation)
 
        return observation
```

纵观全书对 `TinyAgent` 的历次演进，本章与下一章的代码改动幅度最大，下面逐一拆解各项核心变更。

#### System Prompt

`TinyAgent` 的 `__init__` 方法新增了 System Prompt，用于向 Agent 声明当前挂载的可用工具集（详见前文“工具定义”一节）。与前文一致，这里通过拼接 `self.tools.prompt` 将工具定义注入 System Prompt。后续章节（如第 6 章）还会进一步扩展 System Prompt，用于维护工具定义之外的更多运行态信息。

> **[!NOTE] 注**
>
> 注意，第 4 章实现的 `SummarizationMemory` 无法直接与 `Tools` 混用：前者在更新对话摘要时会整段覆写 System Prompt，而 `Tools` 依赖 System Prompt 持久化保存工具定义，整段覆写会导致工具信息彻底丢失。
>
> 解决办法也很直接：每次只更新 System Prompt 中的历史摘要分区，而不是整段替换。不妨自己动手试一试，看看能否改造一下 `SummarizationMemory`，让它与 `Tools` 无缝协作。

#### 单步执行

单步执行方法（`_step`）由以下四个环节组成：

- **生成响应**：LLM 通过 `self.llm.generate` 生成回复。你可以把这一步看作 LLM 的 THOUGHT（思考），其中包含了它对当前局面的判断以及接下来打算采取的行动。
- **解析工具调用**：若回复中包含工具调用，则交由 `self.tools.parse` 解析。如“工具调用”一节所述，这一步会把字符串转换为结构化的 JSON 输出。
- **执行工具**：若解析出了有效的工具调用，则调用 `_execute_action` 予以执行（马上就会讲到）。
- **停止判定机制**：若未检测到工具调用，则直接结束执行并返回内容。由于目前的 `TinyAgent` 还不会多步自主循环，这一逻辑眼下看似多余；但到了下一章让 Agent 持续自主运行时，它就会变得不可或缺。

#### 执行行动

执行行动方法（`_execute_action`）包含两个步骤：

- **执行工具调用**：通过 `self.tools.execute(response)` 执行解析好的 JSON 工具调用，具体机制见前文“工具调用”一节。
- **记录执行结果**：保存工具调用的输出结果。LLM 必须获知工具返回了什么，才能决定下一步该怎么做。按照“工具输出处理”一节的做法，我们以 `user` 角色追加这条输出，并附上 `OBSERVATION` 前缀。

最后，我们分别用 `Trajectory` 模块记录 Agent 的运行轨迹状态，用 `Memory` 模块维护完整的对话历史。

> **[!NOTE] 注**
>
> 本章代码注释中多处出现了全大写标识符：`THOUGHT`、`OBSERVATION`、`ACTION` 与 `ANSWER`。它们对应 ReAct（推理与行动协同）框架的核心阶段——第 6 章将基于该框架实现 Agent 的自主执行循环[^6]。各标识符的具体语义如下：

#### 运行具备工具调用能力的 TinyAgent

`TinyAgent` 已接入工具模块，下面对其进行初始化。记忆组件选用最基础的全量存储模式，完整保留对话历史：

```python
from illustrated_agents.chapters.ch2 import LLM
 
# Gemma 3 12B（不支持原生思考或原生工具调用）
llm = LLM(model="gemma3:12b")
 
# 注册工具
tools = Tools()
tools.add_tool(
    name="multiply", 
    func=multiply, 
    description="Multiplies two numbers: multiply(a: str, b: str)"
)
 
# 初始化记忆模块
memory = Memory()
 
# 初始化 Agent
agent = TinyAgent(llm=llm, memory=memory, tools=tools)
```

至此，`TinyAgent` 已集齐 LLM、记忆与工具三大核心组件。

我们来跑一条简单的查询，检验它能否正确挑选、解析并执行工具：

```python
# 需要调用工具才能回答的查询
agent.run("What is 5.1 times 7.3?")
```

运行结果如下：

```python
'OBSERVATION: 37.23'
```

计算结果准确无误，但这一结果究竟源于模型直接推理，还是通过调用工具得出？下面打印完整的对话历史加以验证：

```python
print(agent.memory.get_messages())
```

输出如下：

```python
[
  {
    'role': 'system',
    'content': 'You are a helpful assistant.\n\n\n# Tools\n\n
    If needed, you can only use the following },
  {
    'role': 'user', 
    'content': 'What is 5.1 times 7.3?'},
  {
    'role': 'assistant', 
    'content': '{"tool": "multiply", "kwargs": {"a": "5.1", "b": "7.3"}}\n'},
  {
    'role': 'user', 
    'content': 'OBSERVATION: 37.23'}
]
```

可见模型确实触发了工具调用：`assistant` 角色先输出一段类 JSON 格式的结构化调用字符串，随后 `user` 角色将工具执行的观测结果追加回对话历史。

一次成功的工具调用需要严丝合缝地串联多个环节，这对 LLM 的流程编排能力提出了较高要求；而编排质量直接取决于模型自身的推理水平与整体可靠性（详见第 3 章）。

更稳健的做法是在工具调用任务上对模型进行专项训练，以提升调用泛化能力。前文曾提及专用的 `tool` 消息角色，下一节将深入剖析模型习得原生工具调用能力的训练机制。

## 工具学习

想要让 LLM 掌握工具调用能力并非易事，面对未经相关训练的模型更是如此。实现工具学习有多种技术路径。本节将重点探讨最常见的三大类工具学习方法：上下文学习、监督微调与强化学习。

### 上下文学习

*上下文学习（ICL）*是指 LLM 直接从上下文的少量示例中归纳并习得新任务模式的能力[^7]，无需更新模型权重即可解锁新行为。如第 3 章所述，这一机制也称为*少样本提示（few-shot prompting）*或*少样本学习（few-shot learning）*，本质上属于 Prompt 工程方法：在输入中提供若干目标行为的示范样本，引导模型按相同模式输出。在工具调用场景下（如图 5-13 所示），只需预先注入人工构造的调用示例，即可引导 LLM 按指定格式生成工具调用。

![通过少样本提示引导模型发起工具调用的示例](../site/assets/agai_0513.png)

***图 5-13.** 通过少样本提示引导模型发起工具调用的示例*

结合前文介绍的 `messages` 多轮消息结构，ICL 的优势尤为明显。前文曾通过在消息列表中注入历史记录，模拟 `assistant` 已执行过工具调用的上下文；这一思路同样可用于少样本示范：预先构造几轮包含工具调用与返回结果的历史消息（如图 5-14 所示），当真实用户请求到达时，模型便可直接参考上下文中的交互范例，准确把握调用格式与预期输出结构。

![除了直接写进一段 Prompt，工具使用示例也可以拆成独立的角色消息传入](../site/assets/agai_0514.png)

***图 5-14.** 除了直接写进一段 Prompt，工具使用示例也可以拆成独立的角色消息传入*

LLM 擅长模式识别，注入工具调用示范能有效约束其输出符合预期的调用结构；基座模型能力越强，ICL 的遵循效果也越显著。

### 监督微调

通过 Prompt 引导工具调用固然简便，但大段格式说明与少样本示例会显著挤占上下文窗口。如第 4 章所述，上下文过度膨胀不仅会劣化模型推理表现，指令条目过多还会推高模型遗漏约束或偏离格式的风险。

另一种主流思路是通过监督微调（SFT）将工具调用规范与能力直接内化到模型权重中。这一路线在 2023 年至 2024 年初尤为盛行，兼具效果显著与训练成本可控的优势；但 SFT 也存在固有局限，业界随后引入强化学习（RL）加以突破（后文详述）。

Toolformer 是基于 SFT（结合自监督数据筛选技巧）实现工具调用的代表性工作，模型经训练后可自主决策调用何种 API 及具体传参方式[^8]。在拆解训练流程之前，先看其推理期的调用机制：前文方案均采用 JSON Schema 定义工具，并通过多轮消息列表回传结果；Toolformer 则直接将工具调用与返回结果内嵌至生成文本流中，以 `[` 和 `]` 两个特殊 Token 界定调用起止边界。例如输入 Prompt “*What is 5.1 times 7.3?*”后，模型会正常自回归生成 Token，直至输出 `[` Token（见图 5-15）。

![Toolformer 生成 `[` Token，标志着一次工具调用的开始](../site/assets/agai_0515.png)

***图 5-15.** Toolformer 生成 `[` Token，标志着一次工具调用的开始*

`[` Token 触发工具调用生成阶段：模型随即按固定格式输出目标工具名称及对应参数（具体构造方式见后文），直至生成 `→` Token（见图 5-16）。

![输出 `[` Token 后，Toolformer 依次生成工具名称与参数 Token，随后暂停并等待执行工具](../site/assets/agai_0516.png)

***图 5-16.** 输出 `[` Token 后，Toolformer 依次生成工具名称与参数 Token，随后暂停并等待执行工具*

一旦输出 `→` Token，LLM 就会完全暂停生成，交由用户或外部自动化系统去执行刚才选定的工具。与前文通过 `messages` 结构追加结果不同，这里系统会把工具的返回值连同闭合符号 `]` Token 一并直接拼接到此前已生成的 Token 序列末尾（如图 5-17 所示）。

![外部执行工具后将输出直接拼回序列，看起来就像是由 LLM 自己生成的 Token 一样](../site/assets/agai_0517.png)

***图 5-17.** 外部执行工具后将输出直接拼回序列，看起来就像是由 LLM 自己生成的 Token 一样*

闭合的 `]` Token 告诉 LLM 工具已经执行完毕，且整段调用语句连同返回结果都已融入前文序列。随后，LLM 便可根据需要决定是否继续往后生成 Token。图 5-18 完整展示了发起工具调用、在生成中途拼接输出结果并最终给出回答的端到端流程。

![Toolformer 的端到端运行流程示例](../site/assets/agai_0518.png)

***图 5-18.** Toolformer 的端到端运行流程示例*

由此，整个过程的输入与输出如下所示：

- *输入：*“What is 5.1 times 7.3?”
- *输出：*“5.1 * 7.3 is [Calculator(5.1*7.3)→37.23] The answer is 37.23.”

在解码生成中途动态注入外部工具输出，是现代工具调用模型的一项关键设计。将工具返回值直接嵌入生成流，不仅能让工具调用与自然语言上下文无缝衔接，也天然契合推理型 LLM 的运行范式——模型可在单次推理链中随时穿插调用外部工具，无需在多轮对话消息间反复切换（如第 4 章介绍的 Search-o1）。

要让 Toolformer 习得这种行内（in-line）工具调用能力，必须先构建微调数据集。作者为每类工具人工编写少样本 Prompt，在原始语料上批量采样生成候选工具调用；随后执行多维过滤（思路类似第 3 章介绍的“采样结合验证器搜索”），综合评估调用语法合法性、执行结果有效性以及插入调用后是否降低了后续文本的语言建模损失（loss decrease），仅保留带来正向收益的高质量样本。该数据合成流水线的完整流程如图 5-19 所示。

![Toolformer 数据集构建流程概览](../site/assets/agai_0519.png)

***图 5-19.** Toolformer 数据集构建流程概览*

> **[!NOTE] 注**
>
> 在 SFT 范式下，获取高质量的工具调用训练数据往往是一大难题。面对许多 Prompt，并不存在唯一正确的标准调用：选用不同的工具、不同的参数格式乃至不同的调用顺序，都有可能达成同样正确的结果。举个例子，如果想从某个 GitHub 仓库提取 README.md 文件，模型既可以调用 `get_readme(repo="owner/repo"`，也可以调用 `get_contents(path="README.md", repo="owner/repo")`，两者拿到的完全是同一个文件。此外，精心清洗的高质量数据集往往默认工具永远不会出错；但在真实生产环境中，工具随时可能调用失败、返回部分报错、变更 Schema 或表现不稳定。相比之下，改用下一节介绍的 RL 训练时，这些问题就要缓和得多。

换言之，这套方法对原始文本数据做了改造，把原本由 LLM 硬算或凭空生成答案的地方替换成了穿插其中的工具调用，相当于为所有适用的输入都补上了恰当的工具调用示范。

最后，作者基于这份合成数据集对 GPT-J（GPT-3 的开源变体）执行了 SFT 微调。当时该方案较零样本（zero-shot）基线取得了显著提升，效果甚至媲美更大参数规模的模型。不过，静态数据集上的 SFT 泛化能力有限：由于 SFT 本质上是拟合与复现训练样本分布，模型对具体措辞和 Prompt 格式高度敏感。相比之下，下文介绍的 RL 在工具调用泛化性上要稳健得多。

### 强化学习

如第 2 章与第 3 章所述，只要目标任务能定义明确的奖励信号，RL 就是极具优势的模型对齐与强化手段。与 SFT 在固定标注样本上做监督拟合不同，RL 依赖试错探索：SFT 容易导致模型流于表面分布模仿、缺乏泛化能力；而 RL 并不规定每一步的标准动作，而是驱动模型在与环境反馈信号的反复交互中自主演化出更优的推理与工具决策策略。

将 RL 应用于工具使用场景时，业界通常会把工具学习直接融入高阶推理模型的思考过程中。这一范式称为工具集成推理（TIR），核心思想是将工具调用直接编织进 LLM 的推理轨迹里。图 5-20 直观展示了模型*在推理中途*发起工具调用，并在拿到返回结果后无缝接续推理的全过程。

![TIR 概览](../site/assets/agai_0520.png)

***图 5-20.** TIR 概览*

一条完整的 TIR 轨迹往往包含多轮工具调用，最终回答由所有中间调用步骤及其返回结果共同支撑生成。

其他章节还会对 RL 展开更深入的剖析，这里我们先聚焦于如何利用 RL 赋能工具学习与 TIR。

#### ToolRL

ToolRL 是近期利用 RL 实现 TIR 的代表性工作[^9]。该框架采用群组相对策略优化（GRPO）算法（第 2 章与第 3 章介绍 DeepSeek-R1 训练流程时已有涉及），并分别通过 `<thinking></thinking>`、`<tool_call></tool_call>` 与 `<answer></answer>` 三组特殊标签 Token 界定思考推理、工具调用与最终作答阶段。

与 DeepSeek-R1 相比，ToolRL 在 GRPO 中设计的奖励机制同样简洁直观，共定义了两项奖励来引导工具使用：

- **正确性（Correctness）**：工具调对了吗？根据模型选用的工具名称与传入参数是否准确来打分。
- **格式（Format）**：输出格式合规吗？只要所有必填字段均按正确顺序完整出现，即给予正向奖励。

在具体训练时，研究者从多个数据集中采样了 4,000 条 TIR 轨迹样本，并用它们对不同参数规模的 Qwen2.5 模型进行了微调。[^10] 图 5-21 展示了使用 GRPO 算法微调这些模型的完整流程。

![ToolRL 的训练流程](../site/assets/agai_0521.png)

***图 5-21.** ToolRL 的训练流程*

作者在实验中还尝试引入长度奖励（length reward）以鼓励更长的推理轨迹，结果发现盲目拉长推理链并不能稳定提升任务表现，在小参数模型上甚至会产生负面影响——可见在工具调用任务中，推理轨迹并非越长越好。

GRPO 框架具备很高的灵活性，支持按具体业务场景定制奖励函数；因此，这套基于工具调用质量设计奖励的方案同样适用于非推理型模型，只需移除或相应调整格式奖励即可。

#### Search-R1

另一项体现 RL 工具学习潜力的代表性工作是 Search-R1——一套将搜索引擎深度融入 LLM 推理过程的高效 RL 训练框架[^11]。在该框架下，LLM 能够在分步推理过程中按需自主发起单轮或多轮搜索查询。

该框架首先约定了模型如何将思考推理与搜索引擎调用交替穿插起来。如图 5-22 所示，其 Prompt 模板分为三个核心部分：首先用 `<think></think>` 标签包裹推理轨迹，接着用 `<search></search>` 发起搜索引擎调用，并把检索返回的内容通过 `<information></information>` 重新拼回上下文，最后用 `<answer></answer>` 输出最终回答。其中，推理过程与搜索调用可以根据需要交替往复多轮。

![Search-R1 的 System Prompt 模板](../site/assets/agai_0522.png)

***图 5-22.** Search-R1 的 System Prompt 模板*

该模板的独特之处在于仅聚焦“搜索”这一项工具。这一设计源于 DeepResearch 范式的兴起——将推理型 LLM 与搜索引擎深度结合，构建可针对复杂课题开展深度调研的 Agentic 系统。Search-R1 旨在为这类闭源商业系统提供高水准的开源替代方案。

与 ToolRL 类似，这套模板训练出的效果同样是在推理过程中交替穿插多轮搜索引擎调用。图 5-23 展示了这一过程的具体示例。需要注意的是，`<search></search>` 背后对接的不必局限于通用网页搜索，可以是任何检索应用，比如开放获取学术论文库 arXiv，或是多个数据源的组合。

![穿插多轮搜索引擎调用的工具交替推理示例](../site/assets/agai_0523.png)

***图 5-23.** 穿插多轮搜索引擎调用的工具交替推理示例*

该模型的 RL 训练方案十分简洁，仅采用结果导向的奖励函数：不同于 DeepSeek-R1 组合使用格式奖励与准确率奖励，Search-R1 仅依据最终答案计算任务准确率奖励。由于基座模型（Qwen2.5）本身已具备扎实的格式遵循能力，无需额外引入格式约束奖励。

在候选 RL 算法中，作者同样测试了第 2 章介绍的 GRPO（训练流程见图 5-24）。这里有一处关键实现细节：标准 GRPO 会在整条 Token 序列上计算损失，外部搜索引擎返回的文本也会被纳入其中；而 Search-R1 对检索返回的 Token 做了掩码屏蔽（不参与梯度回传）。由于这部分文本并非由 LLM 生成，若不屏蔽，模型会试图拟合乃至“控制”外部检索输出，进而引发异常的训练动态。这一机制称为*检索 Token 损失掩码（loss masking for retrieved tokens）*。

![训练生成 Search-Qwen2.5 的完整流程](../site/assets/agai_0524.png)

***图 5-24.** 训练生成 Search-Qwen2.5 的完整流程*

基于 RL 的工具学习框架之所以迅速普及，核心原因在于工具调用的奖励信号天然清晰：校验工具选型是否准确、参数格式是否合规十分直接（如 ToolRL 的做法），而 RL 恰恰擅长优化代码生成、工具调用这类具备可验证奖励（verifiable reward）的任务。因此，在 RL 阶段引入工具调用奖励已成为主流训练范式，代表性的高性能开源模型包括 Qwen3 与 GPT-OSS[^12]<sup>,</sup>[^13]。

### 具备原生工具调用能力的 TinyAgent

借助 SFT 与 RL，工具调用能力可直接内化至模型权重，无需再在 Prompt 中手写显式的思维链（CoT）引导指令。不过，在 Ollama 或 llama.cpp 等推理引擎上运行原生工具调用时，引擎底层封装了一层“黑盒转换”：将统一的标准工具调用请求映射为目标 LLM 专属的对话模板（chat template）。如前文所述，不同模型的训练格式与特殊 Token 各异（例如思考标签有的用 `<think>`，有的用 `<|think|>`），推理引擎对上层调用者屏蔽了这些底层差异。这种抽象虽简化了开发体验，却掩盖了真实运行机制；下面拆解这层转换的底层细节。

主流推理引擎普遍采用 JSON 作为描述工具的标准格式。如“工具定义”一节所述，工具可通过 JSON Schema 定义并传给模型；因此只需直接复用前文定义的 `tool_schema` 变量，随请求传入兼容 OpenAI 规范的接口即可。此处选用经过原生工具调用专项训练的 Gemma 4 E4B 模型（前文使用的 Gemma 3 12B 未做此类训练）：

```python
import json
import urllib.request
 
# 构造用户消息
messages = [{"role": "user", "content": "What is 5.1 times 7.3?"}]
 
# 组装请求体
body = {
    "model": "gemma4:e4b",
    "messages": messages,
    "stream": False,
    "tools": [tool_schema],
}
 
# 构造 HTTP 请求
request = urllib.request.Request(
    "http://localhost:11434/api/chat",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
 
# 发送请求并解析响应
with urllib.request.urlopen(request) as response:
    print(json.loads(response.read())["message"])
 
```

运行输出如下：

```python
{
  'role': 'assistant',
  'content': '',
  'thinking': "1. **Identify the user's request:**
  The user wants to calculate the product of 5.1 and 7.3.",
  'tool_calls': [
    {
      'id': 'call_0mufz9dn', 
      'function': {
        'index': 0, 'name': 'multiply', 'arguments': {'a': 5.1, 'b': 7.3}
      }
    }
  ]
}
```

可以看到，无需编写任何格式约束 Prompt，接口便直接返回了结构化的工具调用对象。这是因为 Ollama 在底层完成了多项适配工作，其中最核心的是两步：一是按目标模型的专属格式注入可用工具声明；二是将模型生成的原始调用文本解析为上述标准结构。

要理清底层转换逻辑，可以直接审视 Gemma 4 E4B 的对话模板。如图 5-25 所示，该模型依赖一系列特殊 Token（如 `<|turn>`）来界定并解析输入与输出边界。

![Gemma 4 E4B 的对话模板](../site/assets/agai_0525.png)

***图 5-25.** Gemma 4 E4B 的对话模板*

而在声明具体工具（比如前文的 `multiply` 函数）时，模型实际期望接收的是图 5-26 所示的格式。

![包裹在 `<|tool>` 与 `<tool|>` 特殊 Token 之间的 `multiply` 函数声明（图中缩进仅为便于阅读）](../site/assets/agai_0526.png)

***图 5-26.** 包裹在 `<|tool>` 与 `<tool|>` 特殊 Token 之间的 `multiply` 函数声明（图中缩进仅为便于阅读）*

在底层实现中，推理引擎会将传入的 `tool_schema` JSON 结构转换为目标 LLM 预期的专属模板格式。具体转换逻辑由各推理引擎自行实现，但最终拼接出的文本必须与模型训练阶段采用的模板格式严格对齐。

理清底层机制后，下面为 `TinyAgent` 接入 LLM 原生工具调用能力，主要需补齐以下两部分实现：

- **编写 `tool_to_schema` 函数**：将普通 Python 函数自动转换为兼容 OpenAI 规范的 JSON Schema
- **编写 `NativeTools` 类**：`Tools` 的原生调用变体，专门负责生成工具 Schema 并处理原生工具调用结构

先来编写辅助函数 `tool_to_schema`。它利用 Python 反射机制读取任意函数的名称、文档字符串与参数签名，一键生成对应的 JSON Schema：

```python
import inspect
from typing import Callable
 
# 将 Python 类型映射为 JSON Schema 字符串类型名
TYPE_MAP = {
    str: "string", int: "integer", float: "number", 
    bool: "boolean", list: "array", dict: "object"
}
 
def tool_to_schema(function: Callable) -> dict:
    """将 Python 函数转换为 OpenAI 风格的工具 Schema。"""
    signature = inspect.signature(function)
 
    # 提取参数元数据
    properties, required = {}, []
    for name, parameter in signature.parameters.items():
        properties[name] = {"type": TYPE_MAP.get(parameter.annotation, "string")}
        if parameter.default is inspect.Parameter.empty:
            required.append(name)
 
    # 组装 Schema
    schema = {
        "type": "function",
        "function": {
            "name": function.__name__,
            "description": inspect.getdoc(function),
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }
 
    return schema
```

你可以像下面这样运行它：

```python
print(tool_to_schema(multiply))
```

输出结果为：

```python
{
    'type': 'function',
    'function': {
        'name': 'multiply',
        'description': 'Multiply two values.',
        'parameters': {
            'type': 'object',
            'properties': {'a': {'type': 'string'}, 'b': {'type': 'string'}},
            'required': ['a', 'b']
        }
    }
}
```

这套标准化格式兼容 OpenAI 规范，推理引擎会自动把它转换成目标模型的专属对话模板。接下来，我们编写 `NativeTools` 类，由它负责生成上述 Schema 并解析模型输出，以便后续执行工具调用：

```python
import json
from illustrated_agents.chapters.ch2 import Response
from illustrated_agents.chapters.ch5 import Tools
 
 
class NativeTools(Tools):
    """基于原生函数调用的工具注册表。"""
 
    @property
    def schemas(self) -> list[dict]:
        """返回供原生函数调用使用的工具 Schema 列表。"""
        return [
            tool_to_schema(tool["function"]) for tool in self.registry.values()
        ]
 
    @property
    def prompt(self) -> str:
        """原生工具调用无需拼接工具 Prompt，故返回空字符串。"""
        return ""
 
    def parse(self, response: Response) -> Response:
        """解析工具调用。"""
        # 若未发起工具调用，原样返回响应
        if not response.tool_call:
            return response
 
        # 从工具调用结构中提取工具名称与参数
        args = response.tool_call["function"]["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        tool_call = {
            "tool": response.tool_call["function"]["name"],
            "kwargs": args,
        }
 
        # 将解析后的工具调用填入响应对象
        return Response(
            content=response.content,
            reasoning=response.reasoning,
            tool_call=tool_call,
        )
 
    def observation(self, result: str) -> tuple[str, str]:
        """原生工具调用的结果使用 'tool' 角色回传。"""
        return "tool", str(result)
 
    def is_done(self, response: Response) -> bool:
        """没有工具调用即代表 `TinyAgent` 执行完毕。"""
        return not response.tool_call
```

`NativeTools` 沿用了 `Tools` 的整体结构，主要做了以下几处调整：

- **`schemas`**：生成兼容 OpenAI 规范的 JSON Schema 列表。
- **`prompt`**：无需额外拼接工具说明 Prompt，这部分工作已交由推理引擎代劳。
- **`parse`**：将 LLM 的原生工具调用统一转换为内部 JSON 字典，并存入 `Response` 实例。
- **`observation`**：观察结果改用专属的 `tool` 角色记录。

它的外部调用方式与 `Tools` 类完全一致：只需注册工具并传给 `TinyAgent`，然后问它刚才一模一样的问题，看看能否顺利触发工具调用：

```python
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import TinyAgent
 
# 初始化工具
tools = NativeTools()
tools.add_tool("multiply", multiply)
 
# 初始化记忆模块
memory = Memory()
 
# 初始化并运行 Agent
agent = TinyAgent(llm=llm, memory=memory, tools=tools)
agent.run("What is 5.1 times 7.3?")
```

运行完毕后，查看记忆模块中的消息记录，确认它是否调用了工具以及具体的调用格式：

```python
print(agent.memory.get_messages())
```

输出如下：

```python
[
  {'role': 'system', 'content': 'You are a helpful assistant.\n\n'},
  {'role': 'user', 'content': 'What is 5.1 times 7.3?'},
  {
    'role': 'assistant',
    'content': '',
    'tool_calls': [
      {
        'id': 'call_vdc4hgze',
        'function': {
          'arguments': '{"a":"5.1","b":"7.3"}',
          'name': 'multiply'
        },
        'type': 'function',
        'index': 0
      }
    ]
  },
  {'role': 'tool', 'content': '37.23'}
]
```

工具调用已成功执行：模型通过 `tool_calls` 字段标识目标工具及参数，执行结果则通过专用的 `tool` 角色消息回传。

> **专栏：本章构建成果**
>
> ```text
> TinyAgent/
> ├── agent.py ← 已更新（为 `TinyAgent` 接入 `(Native)Tools`）
> ├── llm.py
> ├── memory.py
> ├── toolbox.py  ← 新增（集中存放自定义函数/工具）
> ├── tools.py  ← 新增（添加 `Tools` 与 `Native`）
> └── trajectory.py
> ```

## 模型上下文协议

前几节介绍了如何为 LLM 接入外部工具，使其突破纯文本生成的局限。不过，工具集成伴随着显著的工程维护成本。假设团队已针对当前模型编写了多套工具调用 Prompt 与解析逻辑；随着大模型快速迭代，一旦切换至工具调用协议不同的新一代 LLM，所有存量工具的对接代码都必须逐一重写。这就是典型的 N × M 集成难题：面对 *N* 款 LLM 与 *M* 个工具，开发者需要为每一种“模型 × 工具”组合维护定制化的适配层。

模型上下文协议（MCP）通过统一异构工具与 API 接入 LLM 的交互规范，从架构层面化解了上述难题。MCP 是 Anthropic 于 2024 年 11 月发布的开放标准与框架[^14]，定义了工具与 LLM 之间的双向通信协议。凭借高度通用性，MCP 常被称为“AI 领域的 USB-C 接口”——任何兼容该协议的 LLM 应用均可即插即用地接入任意遵循该协议的工具。如图 5-27 所示，开发者无需再在模型与工具之间逐对编写胶水代码，只需对接统一的 MCP 标准接口，底层集成由工具提供方持续维护即可。

![相比传统工具集成方式，MCP 大幅减少了定制化适配连接的数量](../site/assets/agai_0527.png)

***图 5-27.** 相比传统工具集成方式，MCP 大幅减少了定制化适配连接的数量*

由 MCP Server 统一封装底层接口并向各类 LLM 暴露标准能力后，全链路需要维护的适配连接数便从 N × M 降至 N + M。只要工具提供方发布了现成的 MCP Server，接入 LLM 应用便十分直接（后文具体演示）。

接口适配的维护职责也随之从下游应用开发者收敛至工具提供方。在引入 MCP 之前，若 arXiv 的底层 API 发生重大变更，每个接入方都必须同步修改各自的适配代码；而在 MCP 架构下，API 变更只需由服务维护者在 MCP Server 侧统一适配一次，所有下游调用方便可无感完成升级。

具体而言，若完全以手工方式为 LLM 接入工具，每个工具都需要：

- 靠人工逐一*登记维护*并传给 LLM
- 靠人工逐一*编写功能描述*（包括配套的 JSON Schema）
- 一旦上游 API 发生变更，就要靠人工逐一*同步修改*

如图 5-28 所示，纯手工维护整套工具定义的工程负担极为沉重。

![仅靠 System Prompt 手工维护工具定义的局限性概览](../site/assets/agai_0528.png)

***图 5-28.** 仅靠 System Prompt 手工维护工具定义的局限性概览*

可见，MCP 既化解了 N × M 适配复杂度，也确立了工具接入的行业标准。通信标准化领域同样存在其他协议，例如面向多 Agent 间通信的 Agent2Agent（A2A）协议[^15]；但截至 2026 年，MCP 已成为应用最广泛的主流协议之一[^16]，覆盖了 [Figma](https://oreil.ly/w8SDo)、[GitHub](https://oreil.ly/C_-38)、[Home Assistant](https://oreil.ly/0UTDD) 等众多平台的 MCP Server（完整列表可参阅 [GitHub 汇总仓库](https://oreil.ly/Cz_QM)）。

### 核心组件

为支撑上述能力，MCP 架构划分为三个核心组件：

- **MCP Host**：承载 LLM 的宿主应用程序（如 Cursor），负责统筹连接管理、解析工具 Schema 以及调度路由
- **MCP Client**：与各个 MCP Server 保持一对一专属通信连接的客户端模块
- **MCP Server**：向 LLM 暴露上下文数据、工具与各类外部能力的轻量级服务端

*MCP Host* 是任何借助 LLM 调用外部工具的终端应用，典型代表包括 ChatGPT、Claude 等对话助手，以及 Cursor、GitHub Copilot 等 IDE 编程插件。它是整套 MCP 调用链路的“大脑”，通过内部的 MCP Client 向外部的各个 MCP Server 发起请求。

*MCP Client* 负责与对应的 MCP Server 维持长连接。它运行在宿主应用内部，承担连接生命周期管理、工具能力发现、请求转发等具体工作。与宿主相比，MCP Host 只管下达通信指令，而真正处理底层协议收发细节的那段代码就是 MCP Client。

*MCP Server* 则是按照 MCP 规范向外暴露 API 与工具的轻量级程序，通常对接某个特定的数据源或外部服务。举个例子，一个 arXiv MCP Server 可以把 arXiv 的所有 API 端点封装起来，对外统一提供论文检索、加载与阅读等能力。

服务端会向客户端暴露三类原语：*工具（tools）*（可供 LLM 调用的动作，如 `/list_commits`）、*资源（resources）*（宿主可加载为上下文的数据，如文件、文档与数据集），以及*提示词模板（prompts）*（可复用的交互模板）。一个 MCP Host（如 GitHub Copilot）每对接一个服务端，就会在内部维护一个对应的 MCP Client；而各个 MCP Server 暴露的工具也可以用来访问底层资源。图 5-29 展示了这三大组件之间的协作关系。

![MCP 的三大核心组件：MCP Client、MCP Server 与 MCP Host](../site/assets/agai_0529.png)

***图 5-29.** MCP 的三大核心组件：MCP Client、MCP Server 与 MCP Host*

### MCP 工作流程

仅看组件定义仍略显抽象，下面结合具体工程场景演示基于 MCP 发现并调用工具的完整链路：假设需要让 AI 编程助手（如 GitHub Copilot 或 Claude Code）汇总代码仓库最近 5 次提交（commit）的内容。后续配图已对各交互步骤编号，便于逐一对照追踪。

一切始于用户的提问：“总结最近 5 次提交。”如图 5-30 所示，这条 Prompt 首先发往 MCP Host（1），MCP Host 随即通过内置的 MCP Client 向 MCP Server 查询当前有哪些可用工具（2）。对接了底层工具集（GitHub）的 MCP Server 将所有可用 API 调用清单返回给 MCP Host（3）——其中可能包含列出提交记录（`/list_commits`）、创建拉取请求（`/create_pr`）等常用操作。随后，MCP Host 把用户的初始 Prompt 连同可用工具清单一并发送给 LLM（4）。

接下来，LLM 可以从这份清单中按需挑选工具。由于用户的请求涉及提交历史，LLM 决定调用 MCP Server 上的 `/list_commits` 工具（5）。MCP Client 将这一调用指令转发给 MCP Server（6），由后者真正向 GitHub 执行该命令（7）。工具执行完毕后，结果先返回到 MCP Server（8），再经由 MCP 协议回传给 MCP Client 与 MCP Host（9）（见图 5-31）。

![使用 MCP 的起始阶段：主要向 MCP Server 查询有哪些可用工具](../site/assets/agai_0530.png)

***图 5-30.** 使用 MCP 的起始阶段：主要向 MCP Server 查询有哪些可用工具*

![拿到工具列表后，LLM 决定选用哪个工具，并交由 MCP Server 执行](../site/assets/agai_0531.png)

***图 5-31.** 拿到工具列表后，LLM 决定选用哪个工具，并交由 MCP Server 执行*

LLM 收到执行结果后（10），既可以选择继续调用其他工具，也可以直接生成回复交给 MCP Host 并呈现给用户。在我们的示例中，LLM 对刚拿到的最近五次提交记录做了汇总提炼（11），并将最终摘要返回给用户（12）（见图 5-32）。

![LLM 消化处理工具返回的结果后交给 MCP Host，最终呈现给用户](../site/assets/agai_0532.png)

***图 5-32.** LLM 消化处理工具返回的结果后交给 MCP Host，最终呈现给用户*

这套机制的核心价值在于：LLM 能够动态发现可用工具并自主完成选型调用，上层应用无需顾虑旧版 API 废弃或签名变更等底层维护细节。

当然，前提是底层 LLM 本身具备工具调用能力。发起工具执行请求时，通信报文需遵循 MCP 基于 [JSON-RPC 2.0 规范](https://jsonrpc.org/specification)定义的类 JSON 消息结构；MCP Client 则充当模型与协议层之间的中间层，负责报文的封装、收发与转换。

本书配套的 [GitHub 代码仓库](https://github.com/xiongxuechun/ai-agent-book/tree/main/code)还提供了一份扩展 Notebook，逐步演示如何为 `TinyAgent` 接入 MCP 支持。

## Skills

借助工具模块与 MCP，Agent 已具备执行各类外部操作的能力；但何时触发这些操作、如何将其编排进完整工作流，并非工具与 MCP 本身的职责范畴。Agent 默认并不了解特定团队的研发流程、工具链偏好或编码规范——若每次初始化都得重复交代“包管理统一使用 [uv](https://oreil.ly/jrzMf) 而非 [pip](https://oreil.ly/yUCnB)”，交互开销未免过高。这正是 Skills 的用武之地。由 Anthropic 提出的 [Skills](https://oreil.ly/RZP3m) 将操作指令、辅助脚本与参考资源打包封装，供 Agent 在执行特定任务时按需加载至上下文；其核心是承载程序性知识（即分步执行规范），指导 Agent 在特定工程语境下按标准路径推进任务。

以制作演示文稿为例，标准流程通常是：先检索网页资料（调用搜索工具），再提炼归纳核心要点（由模型自身完成），最后逐页生成幻灯片（调用幻灯片工具）。这套工作流（或“执行配方”）不仅关联了一组底层工具，还明确了工具的调用顺序与组合规范。简言之，Skills 为 Agent 明确了做什么、何时做以及如何做。

单个 Skill 的核心设计围绕“渐进式披露”展开：Agent 一开始只掌握关于该 Skill 用途的极简摘要；只有当确定需要用到它时，才会进一步加载详细执行指南。这种由浅入深的加载机制通常分为三个层级：

- **第 1 层（常驻加载）**：该 Skill 的基础元数据（如名称与简短描述）
- **第 2 层（激活时加载）**：该 Skill 的主体操作指令
- **第 3 层（按需加载）**：配套使用的附加资源（如辅助脚本与参考模板）

下面结合具体案例剖析这三个层级与单个 Skill 的内部构造。假设每周有多场会议需要跟进，希望将录音逐字稿与零散记录自动整理为结构统一、附带待办事项的会议纪要。Agent 默认并不知晓预期的排版结构与参会人背景；通过配置专属 Skill，便可按会议类型精准注入任务上下文。创建 Skill 的第一步是编写 *SKILL.md* 文件。

### SKILL.md 文件

每个 Skill 都必须包含一个 *SKILL.md* 文件，顶部声明元数据（名称与简短描述）。例如，可将名称设为 `meeting_notes`，描述写为：“当需要将会议逐字稿与零散记录整理为结构化决议及待办事项时，调用此 Skill。”会话初始化时，系统仅向 Agent 暴露名称与描述，供其评估当前任务是否需要进一步加载该 Skill。无论挂载了多少个 Skill，所有名称与简短描述都会常驻上下文（通常注入 System Prompt）。元数据区采用 YAML 前置头（frontmatter）格式，与正文指令清晰隔离。

*SKILL.md* 的正文部分则写明了与元数据相对应的详细执行指南。比如在 `meeting_notes` 这个 Skill 中，正文就会详细规定该如何提炼逐字稿摘要，以及整理过程中需要重点留意的事项。

正文指令仅在 Agent 主动请求时才按需加载，机制上类似于调用一个专用于拉取任务详细上下文的工具。不在初始化阶段全量注入正文，核心考量在于*上下文工程*：部分 Skill 的指令篇幅极长，且未必与当前请求相关；按需加载能够最大限度压缩无关上下文干扰。*SKILL.md* 的完整结构如图 5-33 所示。

![SKILL.md 文件的内部结构拆解](../site/assets/agai_0533.png)

***图 5-33.** SKILL.md 文件的内部结构拆解*

### 绑定资源

随着需求细化，单个 Skill 的体量很容易迅速膨胀得臃肿难管。还拿 `meeting_notes` 来说，不同类型的会议往往需要截然不同的纪要规范：和直属上级的一对一沟通、同级同事间的一对一交流，以及和下属的一对一谈话，纪要侧重点各有不同；对外合作洽谈、部门周会等场景也同样各有讲究。

与其把所有细则一股脑塞进单个 *SKILL.md* 文件，不如把附加文件一并打包放进该 Skill 的目录下，并在 *SKILL.md* 中引用它们。这些附加文件不限格式，只要 Agent 有权限读取或调用即可——最常见的是用于执行特定处理逻辑的 Python 脚本，以及存放细分规范说明的 Markdown 文档。这样一来，Agent 在使用该 Skill 时，便可根据实际需求自主决定何时加载这些附加信息。图 5-34 展示了这第三层按需激活机制。

![Agent 可在需要时选择读取或运行附加文件，以补充上下文或执行辅助函数](../site/assets/agai_0534.png)

***图 5-34.** Agent 可在需要时选择读取或运行附加文件，以补充上下文或执行辅助函数*

在单个 Skill 的目录里，最精简情况下只需要一个 *SKILL.md* 文件；但随着业务上下文日益丰富、特定子任务需要更多专项资料时，就可以像下面这样添置附加文件，供 Agent 按需加载：

```bash
meeting_notes/
├── SKILL.md
├── scripts/
│   └── extract_action_items.py
└── formats/
    ├── one_on_one_manager.md
    ├── one_on_one_colleague.md
    ├── one_on_one_report.md
    ├── team_meeting.md
    └── external_call.md
 
```

如表 5-1 所示，这套三层渐进式披露机制能够将上下文开销始终控制在最低水平。

**表 5-1. 渐进式披露的三个层级及其对 Token 消耗量的影响**

| 层级 | 文件 | 激活时机 | Token 数量 |
| --- | --- | --- | --- |
| 1 | *SKILL.md* 元数据（YAML） | 常驻加载 | ~100 |
| 2 | *SKILL.md* 主体指令（Markdown） | 激活时加载 | 少于 5,000 |
| 3 | 绑定资源文件（Markdown、脚本、数据等） | 按需加载 | 按需而定 |

本书配套的 [GitHub 代码仓库](https://github.com/xiongxuechun/ai-agent-book/tree/main/code)还提供了一份扩展 Notebook，演示如何为 `TinyAgent` 接入 Skills 机制。

## 本章小结

本章探讨了工具调用如何赋予 LLM 与真实世界交互的能力。我们首先梳理了工具调用的基本原理以及 LLM 在实践中使用工具的具体机制：作为“文本进、文本出”的模型，LLM 本身只会表达调用工具的意图，真正执行调用的则是终端用户或外部自动化程序。一次完整的工具使用流程涵盖工具创建、工具定义、工具选择、工具调用与输出处理五个环节。

随后梳理了赋予 LLM 工具调用能力的三类训练与引导路径：一是 ICL，直接在 Prompt 中注入工具定义、Schema 与调用示例；二是 SFT，在工具调用数据集上微调模型（以早期代表作 Toolformer 为例）；三是当前主流的 RL 路线，重点拆解了同样采用 DeepSeek-R1 同款 GRPO 算法的 ToolRL 与 Search-R1。

接着介绍了工具生态的关键标准化协议——MCP。MCP 统一了外部工具与模型的接入规范，消除了碎片化的定制适配工作，推动了工具生态的跨模型、跨平台复用。

最后探讨了 Anthropic 提出的 Skills 机制，用于为 Agent 注入特定业务语境下的程序性知识。如果说工具定义声明了“单个工具能做什么”，Skills 则规定了“如何完成一项完整工作”——即处理高频重复任务时应遵循的操作步骤、工程规范与参考资源。依托元数据、主体指令与配套资源三层渐进式披露机制，Skills 仅在 Agent 判定相关时按需加载对应指南，确保上下文窗口保持精简。

在一路演进的过程中，`TinyAgent` 也先后具备了基于 Prompt 的工具调用与原生工具调用两种能力。这为第 6 章铺平了道路——届时，Agent 将开始真正自主挑选工具并编排多步调用序列。

[^1]: Liu, Bang et al. 2025. “Advances and Challenges in Foundation Agents: From Brain-Inspired Intelligence to Evolutionary, Collaborative, and Safe Systems,” *arXiv,* 2504.01990.
[^2]: Wang, Lei et al. 2024. “A Survey on Large Language Model Based Autonomous Agents,” *Frontiers of Computer Science,* 18: 186345.
[^3]: Wang, Zhiruo et al. 2024. “What Are Tools Anyway? A Survey from the Language Model Perspective,” *arXiv,* 2403.15452.
[^4]: Yang, An et al. 2025. “Qwen3 Technical Report,” *arXiv,* 2505.09388.
[^5]: Liu, Aixin et al. 2025. “DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models,” *arXiv,* 2512.02556.
[^6]: Yao, Shunyu et al. 2022. “ReAct: Synergizing Reasoning and Acting in Language Models,” *arXiv,* 2210.03629.
[^7]: Dong, Qingxiu et al. 2022. “A Survey on In-context Learning,” *arXiv,* 2301.00234.
[^8]: Schick, Timo et al. 2023. “Toolformer: Language Models Can Teach Themselves to Use Tools,” *Advances in Neural Information Processing Systems,* 36: 68539-68551.
[^9]: Qian, Cheng et al. 2025. “ToolRL: Reward Is All Tool Learning Needs,” *arXiv,* 2504.13958.
[^10]: Yang, An et al. 2024. “Qwen2.5 Technical Report,” *arXiv,* 2412.15115.
[^11]: Jin, Bowen et al. 2025. “Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning,” *arXiv,* 2503.09516.
[^12]: Yang, An et al. 2025. “Qwen3 Technical Report,” *arXiv,* 2505.09388.
[^13]: Agarwal, Sandhini et al. 2025. “GPT-OSS-120b & GPT-OSS-20b Model Card,” *arXiv,* 2508.10925.
[^14]: Anthropic, November 25, 2024. [“Introducing the Model Context Protocol,”](http://www.anthropic.com/news/model-context-protocol).
[^15]: Google. “a2aproject/A2A,” *https://github.com/google/A2A*. 访问于 2025 年 10 月 2 日。
[^16]: Yang, Yingxuan et al. 2025. “A Survey of AI Agent Protocols,” *arXiv,* 2504.16736.

---

## 配套代码与实战 Notebook

### `TinyAgent` 模块化源码（`illustrated_agents`）

#### `ch5.py`（[查看中文注释源码](../code/src/illustrated_agents/chapters/ch5.py) | [GitHub 源码](https://github.com/xiongxuechun/ai-agent-book/blob/main/code/src/illustrated_agents/chapters/ch5.py)）

```python
import inspect
import json
from pathlib import Path
from typing import Any, Callable

from illustrated_agents.utils import DiffViewer, CodeAnnotator, ChapterOverview
from illustrated_agents.chapters import ch4
from illustrated_agents.chapters.ch2 import LLM, Response, Trajectory
from illustrated_agents.chapters.ch4 import Memory


# 将 Python 类型映射为 JSON Schema 字符串类型名
TYPE_MAP = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def tool_to_schema(function: Callable) -> dict:
    """将 Python 函数转换为 OpenAI 风格的工具 Schema。"""
    signature = inspect.signature(function)

    # 提取参数元数据
    properties, required = {}, []
    for name, parameter in signature.parameters.items():
        properties[name] = {"type": TYPE_MAP.get(parameter.annotation, "string")}
        if parameter.default is inspect.Parameter.empty:
            required.append(name)

    # 组装 Schema
    schema = {
        "type": "function",
        "function": {
            "name": function.__name__,
            "description": inspect.getdoc(function),
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }

    return schema


class Tools:
    """供 Agent 使用的工具注册表。"""

    def __init__(self, requires_approval: list[str] = []):
        """初始化注册表，并指定在执行前需要人工审批的工具。"""
        self.registry = {}
        self.requires_approval = requires_approval

    def add_tool(self, name: str, func: Callable, description: str = "") -> None:
        """注册一个供 Agent 使用的工具。

        参数:
            name: 工具名称。
            func: 实现该工具的函数。
            description: 工具的功能描述。
        """
        self.registry[name] = {"function": func, "description": description}

    @property
    def descriptions(self) -> str:
        """获取所有已注册工具的描述信息。"""
        return "\n".join(
            f"`{tool}`: {self.registry[tool]['description']}"
            for tool in self.registry
        )

    @property
    def prompt(self) -> str:
        return f"""
# Tools

If needed, you can only use the following tools to assist you in completing tasks:

{self.descriptions}

To use a tool, respond with JSON: {{"tool": "name", "kwargs": {{"param": "value"}}}}
"""

    def parse(self, response: Response) -> Response:
        """从文本中解析 JSON 格式的工具调用。"""
        text = response.content

        if '"tool":' in text or '"tool:"' in text:
            start, end = text.find("{"), text.rfind("}") + 1
            tool_call = json.loads(text[start:end])

            # 将解析出的工具调用填入响应对象
            return Response(
                content=response.content,
                reasoning=response.reasoning,
                tool_call=tool_call,
            )

        return response

    def execute(self, response: Response) -> Any:
        """执行已注册的工具。

        参数:
            tool_call: 解析后的工具调用字典，包含 "tool" 和 "kwargs" 两个键。
        """
        tool_call = response.tool_call
        name, kwargs = tool_call["tool"], tool_call.get("kwargs", {})

        # 人在回路：执行高风险工具前先征求用户确认
        if name in self.registry and name in self.requires_approval:
            response = input(f"Allow {name}? [y/N] ").strip().lower()
            if response not in ("y", "yes"):
                return f"Tool '{name}' was denied by the user."

        # 调用已注册的工具
        if name in self.registry:
            tool_func = self.registry[name]["function"]
            return tool_func(**kwargs)

        return f"Tool '{name}' not found."

    def observation(self, result: str) -> tuple[str, str]:
        """以 user 角色返回观察结果。"""
        return "user", f"OBSERVATION: {result}"

    def is_done(self, response: Response) -> bool:
        """`TinyAgent` 的停止判定机制。"""
        if not response.tool_call:
            return True
        if response.tool_call["tool"] == "final_answer":
            response.content = response.tool_call.get("kwargs", "")
            return True
        return False

    @property
    def schemas(self) -> None:
        """仅用于原生工具调用。"""
        return None


class NativeTools(Tools):
    """基于原生函数调用的工具注册表。"""

    @property
    def schemas(self) -> list[dict]:
        """返回供原生函数调用使用的工具 Schema 列表。"""
        return [
            tool_to_schema(tool["function"]) for tool in self.registry.values()
        ]

    @property
    def prompt(self) -> str:
        """原生工具调用无需拼接工具 Prompt，故返回空字符串。"""
        return ""

    def parse(self, response: Response) -> Response:
        """解析工具调用。"""
        # 若未发起工具调用，原样返回响应
        if not response.tool_call:
            return response

        # 从工具调用结构中提取工具名称与参数
        args = response.tool_call["function"]["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        tool_call = {
            "tool": response.tool_call["function"]["name"],
            "kwargs": args,
        }

        # 将解析后的工具调用填入响应对象
        return Response(
            content=response.content,
            reasoning=response.reasoning,
            tool_call=tool_call,
        )

    def observation(self, result: str) -> tuple[str, str]:
        """原生工具调用的结果使用 'tool' 角色回传。"""
        return "tool", str(result)

    def is_done(self, response: Response) -> bool:
        """没有工具调用即代表 `TinyAgent` 执行完毕。"""
        return not response.tool_call


class Skills(NativeTools):
    """统一管理 `Tools` 与 `Skills` 的注册表。

    Skills 相当于操作配方：激活某个 Skill 后，会返回针对特定任务的
    详细执行指南。虽然它不像计算器那样属于传统意义上的函数工具，但由于
    同样需要由 Agent 自主判断何时激活，我们依然可以按工具的范式来统一管理。

    Skills 采用渐进式披露方式加载：其名称与简短描述常驻在 System Prompt 中，
    而完整的操作指南只有在 Agent **激活**该 Skill（像调用工具一样调用它）时
    才会动态注入上下文。
    """

    def add_skill(self, path: str) -> None:
        """加载 SKILL.md 文件并将其注册为可调用工具。"""
        import yaml

        content = Path(path).read_text(encoding="utf-8")

        # 按 YAML 分隔符切分，提取前置元数据与主体指令
        parts = content.split("---", 2)
        frontmatter = yaml.safe_load(parts[1])
        name = frontmatter["name"]
        description = frontmatter["description"]
        instructions = parts[2].strip()

        # 注册该 Skill
        def skill(**kwargs) -> str:
            return instructions

        skill.__name__ = name
        skill.__doc__ = f"A skill that when activated provides the following context: '{description}'"
        skill.__signature__ = (
            inspect.Signature()
        )  # Schema 中不暴露参数，但函数本身仍可容忍任意关键字参数
        self.add_tool(name, skill, skill.__doc__)

    @property
    def prompt(self) -> str:
        return """You have specialized skills available. To use a skill,
call it like a tool by referencing their name.

The skill will provide detailed instructions for completing the task."""


class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""

    def __init__(self, llm: LLM, memory: Memory, tools: Tools):
        self.llm = llm
        self.memory = memory
        self.tools = tools
        self.planner = None  # 第 6 章：添加规划能力

        self.trajectory = Trajectory()

        # 整合所有组件构建 System Prompt
        system_prompt = "You are a helpful assistant.\n\n"
        system_prompt += self.tools.prompt
        self.memory.add("system", system_prompt)

    def run(self, task: str) -> str:
        """让 Agent 执行指定任务。"""
        self.memory.add("user", task)
        self.trajectory.initialize(task)

        return self._step()

    def _step(self) -> str:
        """执行单步循环。"""
        # THOUGHT：生成响应并存入记忆
        response = self.llm.generate(
            self.memory.get_messages(), tools=self.tools.schemas
        )
        self.memory.add(
            "assistant", response.content, tool_call=response.tool_call
        )

        # 解析工具调用
        response = self.tools.parse(response)

        # ANSWER：停止判定机制
        if self.tools.is_done(response):
            self.trajectory.add(response)
            return response.content

        return self._execute_action(response)

    def _execute_action(self, response: Response) -> str:
        """执行工具行动。"""

        # ACTION：执行工具
        result = self.tools.execute(response)

        # OBSERVATION：将工具结果存入记忆并记录轨迹
        role, observation = self.tools.observation(result)
        self.memory.add(role, observation)
        self.trajectory.add(response, observation)

        return observation


what_we_built = ChapterOverview(
    [
        ("agent.py", "updated", "Added `Tools`!"),
        ("llm.py", None, ""),
        ("memory.py", None, ""),
        (
            "toolbox.py",
            "new",
            "This file tracks all tools that were created for easy reference.",
        ),
        (
            "tools.py",
            "new",
            "Created a tool registry, parsing, and execution class.",
        ),
        ("trajectory.py", None, ""),
    ]
)

what_we_built_native = ChapterOverview(
    [
        ("agent.py", None, ""),
        ("llm.py", None, ""),
        ("memory.py", None, ""),
        ("toolbox.py", None, ""),
        ("tools.py", "updated", "Create `NativeTools` for native tool calling."),
        ("trajectory.py", None, ""),
    ]
)

what_we_built_skills = ChapterOverview(
    [
        ("agent.py", None, ""),
        ("llm.py", None, ""),
        ("memory.py", None, ""),
        ("toolbox.py", None, ""),
        ("tools.py", "updated", "Added `Skills` using both Tools and Skills."),
        ("trajectory.py", None, ""),
    ]
)


tinyagents_diff = DiffViewer(
    ch4.TinyAgent, TinyAgent, "ch4.TinyAgent", "ch5.TinyAgent"
)


agent_init_annotated = CodeAnnotator(
    TinyAgent.__init__,
    annotations={
        (10, 12): """
A system prompt is constructed that includes the base instruction and the tool descriptions. 
This system prompt is added to memory at initialization so that the LLM is aware of the tools from the very beginning.
""",
    },
)

agent_step_annotated = CodeAnnotator(
    TinyAgent._step,
    annotations={
        12: "The tool call is parsed to extract the tool name and arguments.",
        (15, 17): """
After generating a response, we check if the response contains a tool call. If it does, we execute the tool action instead of returning the LLM's response directly.
""",
    },
)

agent_execute_action_annotated = CodeAnnotator(
    TinyAgent._execute_action,
    annotations={
        5: "(1) the tool is executed using the `Tools` class which looks up the tool in the registry and calls it.",
        9: "(2) The result of the tool execution is stored as an observation in memory.",
        10: "(3) The trajectory is updated with the tool call and observation.",
    },
)


parse_tool_annotated = CodeAnnotator(
    Tools.parse,
    annotations={
        6: "We expect a simple JSON string and only need to extract within {} brackets.",
        (
            10,
            14,
        ): "The parsed tool call is added to the `Response` object for later use in execution.",
        16: "If no tool call is found, the original response is returned.",
    },
)

execute_tool_annotated = CodeAnnotator(
    Tools.execute,
    annotations={
        (
            7,
            8,
        ): "The tool name and possible arguments are extracted from the parsed tool call.",
        (
            11,
            14,
        ): "If the tool requires approval, we ask the user for confirmation before executing it. More on this in Chapter 10.",
        (
            17,
            19,
        ): "Tools are looked up in the registry and executed with the provided arguments.",
        21: "Returns an error message to the LLM if the tool is not found..",
    },
)

observation_tool_annotated = CodeAnnotator(
    Tools.observation,
    annotations={
        3: "The observation is returned as a user message. This way, the result of the tool execution can be processed by the LLM in the next step.",
    },
)

done_tool_annotated = CodeAnnotator(
    Tools.is_done,
    annotations={
        (3, 4): "Stops when there is no tool call.",
        (
            6,
            7,
        ): "Stops when the `final_answer` tool is called, which allows the agent to signal that it has completed the task and provide a final answer. Only used in Chapter 6!)",
    },
)
```

#### `ch5_mcp.py`（[查看中文注释源码](../code/src/illustrated_agents/chapters/ch5_mcp.py) | [GitHub 源码](https://github.com/xiongxuechun/ai-agent-book/blob/main/code/src/illustrated_agents/chapters/ch5_mcp.py)）

```python
from illustrated_agents.mcp import MCPTools
from illustrated_agents.utils import CodeAnnotator, ChapterOverview


what_we_built = ChapterOverview(
    [
        ("agent.py", None, ""),
        ("llm.py", None, ""),
        ("memory.py", None, ""),
        ("toolbox.py", None, ""),
        (
            "tools.py",
            "updated",
            "Added `MCPTools` to use Model Context Protocol (MCP).",
        ),
        ("trajectory.py", None, ""),
    ]
)


run_mcp_tool_annotated = CodeAnnotator(
    MCPTools,
    annotations={
        6: "This is the main function for loading the tools.",
        9: "This the the path to your MCP server.",
        (
            15,
            20,
        ): """The tools are retrieved from the MCP Server using `list_tools()`. The `list_tools()` function is a
standardized way to query an MCP server for its available tools. This will always return a list of tool metadata, including
tool names, descriptions, and parameter specifications.""",
        (
            25,
            30,
        ): """The listed tools are added to the registry that we defined previously in Chapter 5 using the `Tools` class.
Here, the `_make_tool_caller` creates a callable function for each tool that knows how to call the MCP server with the correct parameters.""",
        (
            42,
            46,
        ): """As before, the MCP Server is called and the corresponding tool, together with their arguments, are called using
the MCP Server. The execution is done with `session.call_tool` which again is a standardized function according to the MCP Protocol.""",
    },
)
```

#### `ch5_mcp_server.py`（[查看中文注释源码](../code/src/illustrated_agents/chapters/ch5_mcp_server.py) | [GitHub 源码](https://github.com/xiongxuechun/ai-agent-book/blob/main/code/src/illustrated_agents/chapters/ch5_mcp_server.py)）

```python
import urllib.request

from mcp.server.mcpserver import MCPServer


# 初始化一个 MCP Server
server = MCPServer("file_reader")


# 定义工具
@server.tool()
def read_markdown(path: str) -> str:
    """读取 Markdown 文件的内容。

    参数:
        path (str): Markdown 文件的路径。
    """
    with urllib.request.urlopen(path) as response:
        return response.read().decode()


# 启动服务端
def main():
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
```

### 配套 Jupyter Notebooks

#### `chapter05.ipynb`（[查看中文注释 Notebook](../code/chapter05/chapter05.ipynb) | [在 Colab 中运行](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter05/chapter05.ipynb)）

#### 第 5 章 · 工具

> 通过工具使用赋予 Agent 访问环境的能力

###### **[可选]** - 在 Google Colab 上安装依赖包 <img src="https://upload.wikimedia.org/wikipedia/commons/d/d0/Google_Colaboratory_SVG_Logo.svg" width=100>

如果你正在 Google Colab（或其他云端环境）中运行本 Notebook，请**取消注释并运行**以下任一代码块来安装本章所需的依赖。若打算调用云端模型 API，只需运行下面这个代码块即可：

```python
# %%capture
# !pip install "git+https://github.com/xiongxuechun/ai-agent-book.git#subdirectory=code"
```

---

💡 **注**：如果你想使用 GPU 运行 `ollama`，需要先分配 GPU 实例。在 Google Colab 中，请依次点击
**Runtime > Change runtime type > Hardware accelerator > GPU > GPU type > T4**（代码执行程序 > 更改运行时类型 > 硬件加速器 > GPU > GPU 类型 > T4）。

随后，**取消注释**并运行下方代码块：

---

```python
# !apt-get install -y zstd > /dev/null 2>&1 && curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > /dev/null 2>&1 & sleep 3 && ollama pull gemma3:12b &
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

##### 1 - 选择 LLM - `Gemma 3`

与前几章一致，首先选定待使用的基座 LLM。本 Notebook 重点演示如何为不支持原生工具调用的模型实现工具调用能力，包括基于 JSON 约定调用格式以及处理文本解析中的常见边界问题。为此，本 Notebook 全程选用不支持原生工具调用的 Gemma 3 模型。

```python
from illustrated_agents.chapters.ch2 import LLM

# Gemma 3 12B（不支持原生思考或原生工具调用）
llm = LLM(model="gemma3:12b")
```

如果你想换用其他部署方式或模型服务（涵盖本地与云端方案），可以参考以下几种配置：

```python
# # llama.cpp
# llm = LLM(model="gemma-3-12B-it-Q4_K_M", base_url="http://127.0.0.1:8080")

# # LM Studio
# llm = LLM(model="gemma-3-12b-it", base_url="http://127.0.0.1:1234/v1")

# # OpenRouter
# import os
# llm = LLM(model="google/gemma-3-12b-it", base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
```

##### 2 - 添加 **`Tools`** 模块

上一章我们为 `TinyAgent` 添加了 `Memory` 记忆模块。本章我们将在此基础上继续扩展，让它能够调用外部工具：

![../images/ch5.png](../site/assets/companion/ch5.png)

如本章正文所述，工具调用有多种技术实现路径（如函数调用、JSON 格式约定、MCP、Skills 等）。若所用的基座 LLM 未针对特定调用协议做过专项训练，工程落地时需额外处理格式约束与解析容错；好在当前主流 LLM（包括小参数模型）均具备较强的指令遵循能力，直接通过 Prompt 工程即可构建可用的调用链路。

本 Notebook 按以下五个阶段逐步实现完整的工具调用工作流：

* 工具创建
* 工具定义
* 工具选择
* 工具调用
* 工具输出处理

![../images/ch5_tools.png](../site/assets/companion/ch5_tools.png)

##### 3 - 工具创建

在为 `TinyAgent` 搭建工具注册表之前，先编写两个基础工具函数。最简形态下，工具本质上就是一个接收输入参数并返回字符串结果的函数。下方代码块定义了两个示例工具：仅执行两数相乘的计算函数 `multiply`，以及随机返回天气与气温信息的 `get_weather` 函数。

```python
import random

def multiply(a: str, b: str) -> float:
    return float(a) * float(b)

def get_weather(location: str) -> str:
    temperature = random.randint(10, 30)
    status = random.choice(["Sunny", "Cloudy", "Rainy"])
    return f"Weather in {location}: {status}, {temperature}℃"
```

上述每个函数各对应一项独立工具（`Tool`），逻辑可简可繁；但函数越复杂，`TinyAgent` 理解其用法的难度也越高。因此必须提供清晰的工具说明，明确告知 `TinyAgent` 调用方式与各参数的预期格式。

执行乘法工具只需直接调用 `multiply(a, b)`。由于 LLM 仅输出纯文本字符串，无法自行执行 Python 代码，实际调用需交由外部宿主程序完成（远程 API 型工具同理）。无论底层形态如何，工具均可抽象为按名寻址的可调用函数。本例采用最直观的管理方式：在 `Tools` 类内部通过字典 `registry` 充当工具注册表，按字符串名称索引并调用目标函数：

```python
from typing import Callable

class Tools:
    """供 Agent 使用的工具注册表。"""

    def __init__(self, requires_approval: list[str] = []):
        """初始化注册表，并指定在执行前需要人工审批的工具。
        """
        self.registry = {}
        self.requires_approval = requires_approval

    def add_tool(self, name: str, func: Callable, description: str):
        """注册一个供 Agent 使用的工具。

        参数:
            name: 工具名称。
            func: 实现该工具的函数。
            description: 工具的功能描述。
        """
        self.registry[name] = {"function": func, "description": description}

    @property
    def schemas(self):
        """仅用于原生工具调用。"""
        return None
```

`add_tool` 方法会将工具作为字典条目登记到 `registry` 变量中，用法如下所示：

```python
# 注册工具
tools = Tools()
tools.add_tool("multiply", multiply, "Multiplies two numbers: multiply(a: str, b: str)")
tools.add_tool("get_weather", get_weather, "Gets weather: get_weather(location: str)")
```

##### 4 - 工具定义

工具定义有多种实现方式，直接提取函数的文档字符串（docstring）是常见做法。为便于演示，此处先采用最简方案——为每个工具人工指定一句简短描述，并逐步完善负责管理工具定义与调用的 `Tools` 类。

首先为 `Tools` 类实现以下核心成员：

* `add_tool` —— 注册供 Agent 调用的工具
* `descriptions` —— 汇总已注册工具的功能描述
* `schemas` —— 供原生工具调用使用，此处暂留空；本章第二份 Notebook `chapter05_native.ipynb` 将演示如何直接启用 LLM 原生工具调用而无需手工维护 Prompt 格式
* `prompt` —— 注入 LLM 的工具调用规则与格式指令

```python
from typing import Callable

class Tools:
    """供 Agent 使用的工具注册表。"""

    def __init__(self, requires_approval: list[str] = []):
        """初始化注册表，并指定在执行前需要人工审批的工具。
        """
        self.registry = {}
        self.requires_approval = requires_approval

    def add_tool(self, name: str, func: Callable, description: str):
        """注册一个供 Agent 使用的工具。

        参数:
            name: 工具名称。
            func: 实现该工具的函数。
            description: 工具的功能描述。
        """
        self.registry[name] = {"function": func, "description": description}

    @property
    def schemas(self):
        """仅用于原生工具调用。"""
        return None

    @property
    def descriptions(self):
        """获取所有已注册工具的描述信息。"""
        return "\n".join(
            f"`{tool}`: {self.registry[tool]['description']}" for tool in self.registry
        )

    @property
    def prompt(self):
        return f"""
# Tools

If needed, you can only use the following tools to assist you in completing tasks:

{self.descriptions}

To use a tool, respond with JSON: {{"tool": "name", "kwargs": {{"param": "value"}}}}
"""
```

接下来，我们可以像下面这样注册工具及其功能描述：

```python
# 注册工具
tools = Tools()
tools.add_tool("multiply", multiply, "Multiplies two numbers: multiply(a: str, b: str)")
tools.add_tool("get_weather", get_weather, "Gets weather: get_weather(location: str)")
print(tools.prompt)
```

需要注意的是，这两个示例函数本身非常简单，寥寥数语就足以让 LLM 明白用法；但当工具逻辑变复杂、参数增多时，就必须编写更详尽的文档，逐一交代每个参数的类型、作用以及预期的返回格式。

如本章正文所述，约定模型以 JSON 格式输出是一项实用技巧，便于 `TinyAgent` 从生成文本中稳定提取结构化调用信息。

##### 5 - 工具调用

指示模型按 JSON 格式输出后，预期会得到类似如下的响应文本：

```python
response = '{"tool": "calculator", "kwargs": {"a": "value_1", "b": "value_2"} }'
```

宿主侧需要先将该字符串解析为合法的 JSON 对象，再调用对应的工具函数——换言之，`TinyAgent` 的模型生成步本身并不直接执行工具，必须先完成文本解析与函数分发。

为此，在 `Tools` 类中补充以下四个方法：

* `parse` —— 将响应字符串解析为 JSON 字典，提取结构化的工具调用
* `execute` —— 执行解析所得的工具调用
* `observation` —— 封装工具调用的返回结果（观测结果）
* `is_done` —— 检查当前响应中是否仍包含待执行的工具调用

执行链路十分清晰：先检测输出字符串中是否包含工具调用，若包含则解析参数，最后调用目标函数。

```python
import json
from typing import Any, Callable

from illustrated_agents.chapters.ch2 import Response


class Tools:
    """供 Agent 使用的工具注册表。"""

    def __init__(self, requires_approval: list[str] = []):
        """初始化注册表，并指定在执行前需要人工审批的工具。
        """
        self.registry = {}
        self.requires_approval = requires_approval

    def add_tool(self, name: str, func: Callable, description: str = ""):
        """注册一个供 Agent 使用的工具。

        参数:
            name: 工具名称。
            func: 实现该工具的函数。
            description: 工具的功能描述。
        """
        self.registry[name] = {"function": func, "description": description}

    @property
    def descriptions(self) -> str:
        """获取所有已注册工具的描述信息。"""
        return "\n".join(
            f"`{tool}`: {self.registry[tool]['description']}" for tool in self.registry
        )

    @property
    def prompt(self) -> str:
        return f"""
# Tools

If needed, you can only use the following tools to assist you in completing tasks:

{self.descriptions}

To use a tool, respond with JSON: {{"tool": "name", "kwargs": {{"param": "value"}}}}
"""

    def parse(self, response: Response) -> Response:
        """从文本中解析 JSON 格式的工具调用。"""
        text = response.content

        if '"tool":' in text or '"tool:"' in text:
            start, end = text.find("{"), text.rfind("}") + 1
            tool_call = json.loads(text[start:end])

            # 将解析出的工具调用填入响应对象
            return Response(
                content=response.content,
                reasoning=response.reasoning,
                tool_call=tool_call,
            )

        return response

    def execute(self, response: Response) -> Any:
        """执行已注册的工具。

        参数:
            tool_call: 解析后的工具调用字典，包含 "tool" 和 "kwargs" 两个键。
        """
        tool_call = response.tool_call
        name, kwargs = tool_call["tool"], tool_call.get("kwargs", {})

        # 人在回路：执行高风险工具前先征求用户确认
        if name in self.registry and name in self.requires_approval:
            response = input(f"Allow {name}? [y/N] ").strip().lower()
            if response not in ("y", "yes"):
                return f"Tool '{name}' was denied by the user."

        # 调用已注册的工具
        if name in self.registry:
            tool_func = self.registry[name]["function"]
            return tool_func(**kwargs)

        return f"Tool '{name}' not found."

    def observation(self, result):
        """以 user 角色返回观察结果。"""
        return "user", f"OBSERVATION: {result}"

    def is_done(self, response: Response) -> bool:
        """当未发起工具调用，或调用了 `final_answer` 工具时，
        判定 `TinyAgent` 执行完毕。"""
        if not response.tool_call:
            return True
        if response.tool_call["tool"] == "final_answer":
            response.content = response.tool_call.get("kwargs", "")
            return True
        return False

    @property
    def schemas(self):
        """仅用于原生工具调用。"""
        return None
```

下面逐一拆解各方法的实现逻辑。先看解析响应的 `parse` 方法：生产环境中通常应采用严格的结构化 JSON 输出约束与 Schema 校验；但考虑到部分 LLM 原生不支持结构化解码约束，此处采用简化的字符串截取方案来直观演示核心流程。

```python
from illustrated_agents.chapters.ch5 import parse_tool_annotated; parse_tool_annotated
```

若模型输出包含多层嵌套字典的复杂 JSON，或在正文中夹杂了额外花括号，上述简单截取逻辑便会失效，需引入更完备的文本清洗与结构校验（采用原生结构化输出则无需额外处理，详见本章正文）。下面继续看 `execute` 的执行逻辑：

```python
from illustrated_agents.chapters.ch5 import execute_tool_annotated; execute_tool_annotated
```

`observation` 方法负责封装工具执行后的输出结果，并指明该结果在对话历史中应当归属的消息角色。由于当前演示的模型不支持原生工具调用（原生调用可使用专属的 `tool` 角色），这里我们借用 `user` 角色来回传结果：

```python
from illustrated_agents.chapters.ch5 import observation_tool_annotated; observation_tool_annotated
```

当 `is_done` 方法未检测到工具调用时，就会通知上层停止执行并返回 `Response.content`：

```python
from illustrated_agents.chapters.ch5 import done_tool_annotated; done_tool_annotated
```

```python
# 初始化工具
tools = Tools()
tools.add_tool("multiply", multiply, "Multiplies two numbers: multiply(a: str, b: str)")

# 模拟 LLM 返回的响应
response = Response(content='{"tool": "multiply", "kwargs": {"a": "3.1", "b": "6.5"} }')

# 解析为工具调用
response = tools.parse(response)

# 执行工具
tools.execute(response)
```

##### 6 - 工具输出处理（更新 `agent.py`）

既然工具的调用与输出管理已准备就绪，我们便可以把这套步骤整合进 `TinyAgent`。核心改动集中在以下两处：

* `system_prompt` -> 新增了包含工具说明的 System Prompt。
* `._execute_action` -> 新增了几行检查与执行逻辑：一旦检测到模型发起了工具调用，便解析并执行该工具。由于目前仍是单轮演示，工具执行后的观察结果会直接作为返回值输出给用户。

```python
from illustrated_agents.chapters.ch2 import Trajectory
from illustrated_agents.chapters.ch4 import Memory


class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""

    def __init__(self, llm: LLM, memory: Memory, tools: Tools):
        self.llm = llm
        self.memory = memory
        self.tools = tools
        self.planner = None  # 第 6 章：添加规划能力

        self.trajectory = Trajectory()

        # 整合所有组件构建 System Prompt
        system_prompt = "You are a helpful assistant.\n\n"
        system_prompt += self.tools.prompt
        self.memory.add("system", system_prompt)

    def run(self, task: str) -> str:
        """让 Agent 执行指定任务。"""
        self.memory.add("user", task)
        self.trajectory.initialize(task)

        return self._step()

    def _step(self) -> str:
        """执行单步循环。"""
        # THOUGHT：生成响应并存入记忆
        response = self.llm.generate(self.memory.get_messages(), tools=self.tools.schemas)
        self.memory.add("assistant", response.content, tool_call=response.tool_call)

        # 解析工具调用
        response = self.tools.parse(response)

        # ANSWER：停止判定机制
        if self.tools.is_done(response):
            self.trajectory.add(response)
            return response.content

        return self._execute_action(response)

    def _execute_action(self, response: Response) -> None:
        """执行工具行动。"""

        # ACTION：执行工具
        result = self.tools.execute(response)

        # OBSERVATION：将工具结果存入记忆并记录轨迹
        role, observation = self.tools.observation(result)
        self.memory.add(role, observation)
        self.trajectory.add(response, observation)

        return observation
```

下面逐项拆解这些改动。先看新增的 `system_prompt` 构造逻辑，以及与上一版 `TinyAgent` 的代码差异：

```python
from illustrated_agents.chapters.ch5 import agent_init_annotated; agent_init_annotated
```

```python
from illustrated_agents.utils import DiffViewer
from illustrated_agents.chapters import ch4, ch5
DiffViewer(ch4.TinyAgent.__init__, ch5.TinyAgent.__init__, "ch4.TinyAgent", "ch5.TinyAgent")
```

接着在单步执行逻辑中检查 LLM 响应是否包含工具调用。下面对比 `_step` 方法较上一版 `TinyAgent` 的具体改动：

```python
from illustrated_agents.chapters.ch5 import agent_step_annotated; agent_step_annotated
```

```python
DiffViewer(ch4.TinyAgent._step, ch5.TinyAgent._step, "ch4.TinyAgent", "ch5.TinyAgent")
```

最后，工具的实际执行封装在独立的 `_execute_action` 方法中。之所以将它拆成独立方法，是为了方便在后续章节中扩展更多行动类型（如激活 `SKILL.md` 与返回中间结果）。整个链路会先解析出纯 JSON 工具调用（1），随后运行对应的工具函数（2），最后将输出结果写入记忆与轨迹（3）。

```python
from illustrated_agents.chapters.ch5 import agent_execute_action_annotated; agent_execute_action_annotated
```

```python
DiffViewer(ch4.TinyAgent._execute_action, ch5.TinyAgent._execute_action, "ch4.TinyAgent", "ch5.TinyAgent")
```

下面汇总展示了我们对 `agent.py` 所做的全部改动：

```python
from illustrated_agents.chapters.ch5 import tinyagents_diff; tinyagents_diff
```

现在，我们可以同时传入 `Memory` 和 `Tools` 两大模块来初始化 `TinyAgent` 了：

```python
# 初始化工具
tools = Tools()
tools.add_tool("multiply", multiply, "Multiplies two numbers: multiply(a: str, b: str)")
tools.add_tool("get_weather", get_weather, "Gets weather: get_weather(location: str)")

# 初始化记忆模块
memory = Memory()

# 初始化 Agent
agent = TinyAgent(llm=llm, memory=memory, tools=tools)
```

下面输入一个需要数值计算的问题，测试 `TinyAgent` 能否准确触发工具调用：

```python
agent.run("What is 5.1 times 7.3?")
```

工具已成功触发。需要注意的是，并非所有模型每次都能严格遵循格式指令，偶发格式偏差仍可能导致解析失败；不过从上方的预渲染输出可以看出，本次调用已准确执行。

下面检查完整的交互轨迹（同样可用于排查调用异常）：

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(agent.trajectory)
```

再来查看一下 Agent 记忆模块中保存的消息列表：

```python
from rich import print
print(agent.memory.get_messages())
```

我们再测试一下，面对无需调用任何工具的普通闲聊问题，`TinyAgent` 能否正常直接作答：

```python
agent.run("Hi! Tell me something about flamingos in two sentences.")
```

模型如期直接作答。当前主流 LLM 已能较准确地判断何时需要调用工具、何时直接回复；但这并不意味着万无一失——若一次性注入数百个工具描述，上下文窗口过度膨胀仍会显著干扰模型的调用判断与工具选型。更新后的运行轨迹清晰记录了本次直接回复的过程：

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(agent.trajectory)
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

#### 本章构建成果

本 Notebook 完整实现了 `Tools` 模块的各个核心环节（工具定义、调用解析与执行回传），共新增两个源码文件：承载工具注册与调度主类的 `tools.py`，以及集中存放具体工具函数的 `toolbox.py`。

```python
from illustrated_agents.chapters.ch5 import what_we_built; what_we_built
```

#### 后续内容

在进入下一章之前，可按需选读本章配套的三份扩展 Notebook：

* `chapter05_mcp.ipynb` —— 介绍 MCP 架构，并演示如何将其接入本 Notebook 构建的工具调用链路。
* `chapter05_native_tool_calling.ipynb` —— 演示如何接入 Gemma 4 E4B 的原生工具调用能力。
* `chapter05_skills.ipynb` —— 演示如何为 Agent 接入并按需激活 Skills。

下一章将引入把单步工具调用升级为自主 Agent 的核心控制结构——**`for` 循环**（具体而言，即 ReAct 推理与行动协同循环）。

#### `chapter05_mcp.ipynb`（[查看中文注释 Notebook](../code/chapter05/chapter05_mcp.ipynb) | [在 Colab 中运行](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter05/chapter05_mcp.ipynb)）

#### 第 5 章 · MCP

> 通过工具使用赋予 Agent 访问环境的能力

###### **[可选]** - 在 Google Colab 上安装依赖包 <img src="https://upload.wikimedia.org/wikipedia/commons/d/d0/Google_Colaboratory_SVG_Logo.svg" width=100>

如果你正在 Google Colab（或其他云端环境）中运行本 Notebook，请**取消注释并运行**以下任一代码块来安装本章所需的依赖。若打算调用云端模型 API，只需运行下面这个代码块即可：

```python
# %%capture
# !pip install "git+https://github.com/xiongxuechun/ai-agent-book.git#subdirectory=code"[mcp]
```

---

💡 **注**：如果你想使用 GPU 运行 `ollama`，需要先分配 GPU 实例。在 Google Colab 中，请依次点击
**Runtime > Change runtime type > Hardware accelerator > GPU > GPU type > T4**（代码执行程序 > 更改运行时类型 > 硬件加速器 > GPU > GPU 类型 > T4）。

随后，**取消注释**并运行下方代码块：

---

```python
# !apt-get install -y zstd > /dev/null 2>&1 && curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > /dev/null 2>&1 & sleep 3 && ollama pull gemma4:e4b &
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

##### 1 - 选择 LLM - `Gemma 3`

与前几章一致，首先选定基座 LLM。本 Notebook 继续演示如何为不支持原生工具调用的模型接入标准化的工具协议；由于内容承接自 `chapter05.ipynb`，此处沿用 `Gemma 3`。

```python
from illustrated_agents.chapters.ch2 import LLM

# Gemma 3 12B（不支持原生思考或原生工具调用）
llm = LLM(model="gemma3:12b")
```

如果你想换用其他部署方式或模型服务（涵盖本地与云端方案），可以参考以下几种配置：

```python
# # llama.cpp
# llm = LLM(model="gemma-3-12B-it-Q4_K_M", base_url="http://127.0.0.1:8080")

# # LM Studio
# llm = LLM(model="gemma-3-12b-it", base_url="http://127.0.0.1:1234/v1")

# # OpenRouter
# import os
# llm = LLM(model="google/gemma-3-12b-it", base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
```

##### 2 - 通过 **`MCP`** 接入工具

如本章正文所述，MCP 为外部工具接入提供了统一的标准化协议。本扩展 Notebook 将从零实现一套 MCP Server 与 MCP Client，使 Agent 能够直接调用任意现成 MCP Server 暴露的工具。

###### 🔹 MCP **`Server`**

MCP Server 是按照 MCP 标准对外暴露 API 与工具的轻量级程序，通常对接某个特定数据源或外部服务。例如，一个 arXiv MCP Server 可以统一对接 arXiv 的各个 API 端点，对外提供学术论文检索、加载与阅读能力。


![../images/ch5_mcp_server.png](../site/assets/companion/ch5_mcp_server.png)

构建一个 MCP Server 非常简单：只需定义好工具函数，再用 `mcp` 库把它们注册进 MCP Server 即可。我们已将该服务端代码保存在 `src/illustrated_agents/chapters/ch5_mcp_server.py` 中，每当 MCP Client 需要访问工具时就会按需拉起它。因此你无需在当前 Notebook 里手动启动服务端，不过它的源码非常简洁直观，下面展示了 `.../ch5_mcp_server.py` 的核心逻辑。可以看到，给服务端注册工具（函数）只需加上一行 `@mcp.tool()` 装饰器：

```python
import requests
from mcp.server.mcpServer import MCPServer


#### 初始化一个 MCP Server
mcp = FastMCP("file_reader")


#### 定义工具并注册到 MCP Server
@mcp.tool()
def read_markdown(path: str) -> str:
    """读取 Markdown 文件的内容。"""
    return requests.get(path).text


#### 启动服务端
def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
```

###### 🔹 MCP **`Client`**

接下来实现结构相对复杂的组件——MCP **Client**。MCP **Client** 充当 **LLM**（及宿主应用）与 **MCP Server** 之间的通信中间层；在本示例中，**TinyAgent** 即对应架构中的 **MCP Host**。

![../images/ch5_mcp_client.png](../site/assets/companion/ch5_mcp_client.png)

在演示如何查询可用工具列表之前，我们先定位好服务端脚本的路径。如前所述，它位于配套源码包（`illustrated-agents`）内部，可通过以下方式读取：

```python
from pathlib import Path
import illustrated_agents

# 启用 nest_asyncio，解决 Notebook 异步环境与 MCP 的兼容问题
import nest_asyncio
nest_asyncio.apply()

# 指向工具模块启动 MCP Server 所用的脚本路径
SERVER_PATH = str(Path(illustrated_agents.__file__).parent / "chapters" / "ch5_mcp_server.py")
```

为了查看服务端暴露了哪些工具，我们可以写一个简短的异步函数 `list_tools` 来连接服务端并发起查询：

```python
import sys
from mcp.client.stdio import stdio_client, StdioServerParameters
from mcp import ClientSession


async def list_tools():
    # 启动 MCP Server 所需的参数
    server_params = StdioServerParameters(command=sys.executable, args=[SERVER_PATH])
    
    # 通过标准输入输出（stdio）连接 MCP Server
    async with stdio_client(server_params, errlog=None) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            
            tools = await session.list_tools()
            for tool in tools.tools:
                print(f"Name: {tool.name}")
                print(f"Description: {tool.description}")
                print(f"Parameters: {tool.input_schema}")
                print()

await list_tools()
```

可以看到，客户端自动提取出了工具的函数名、文档字符串及完整的输入参数 Schema。这也再次印证了前文的工程准则：规范编写文档字符串至关重要，它是 LLM 与 Agent 理解工具契约的核心依据。

接下来通过客户端实际调用该工具，在线拉取开源主题建模框架 BERTopic 的 Markdown 说明文档：

```python
async def call_tool():
    # 启动 MCP Server 所需的参数
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_PATH],
    )
    
    # 通过标准输入输出（stdio）连接 MCP Server
    async with stdio_client(server_params, errlog=None) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            
            result = await session.call_tool("read_markdown", {"path": "https://raw.githubusercontent.com/MaartenGr/BERTopic/refs/heads/master/README.md"})
            print(result.content[0].text)

await call_tool()
```

文档读取成功，验证了基于 MCP 的工具调用链路已跑通。上述两个异步函数构成了 **MCP Client** 的核心骨架：分别负责向 **MCP Server** 查询可用工具列表与触发工具执行。

下一步是将这套客户端逻辑集成至本章实现的 `Tools` 体系中——只需继承 `Tools` 基类，派生出 `MCPTools(Tools)` 子类即可：

```python
import asyncio

from illustrated_agents.tools import Tools

class MCPTools(Tools):
    """扩展自 Tools、基于 MCP 的工具注册表。"""

    def __init__(self):
        super().__init__()
        self._load_mcp_tools()

    def _get_server_params(self):
        return StdioServerParameters(command=sys.executable, args=[SERVER_PATH])

    def _load_mcp_tools(self):
        """从 MCP Server 拉取可用工具并逐一注册。"""

        # 从 MCP Server 获取工具列表
        async def fetch():
            async with stdio_client(self._get_server_params(), errlog=None) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    return tools.tools

        mcp_tools = asyncio.run(fetch())

        # 调用父类的 add_tool 方法逐一注册 MCP 工具
        for tool in mcp_tools:
            self.add_tool(
                name=tool.name,
                func=self._make_tool_caller(tool.name),
                description=tool.description,
            )

    def _make_tool_caller(self, name: str):
        """创建用于调用指定 MCP 工具的可调用函数。"""

        def caller(**kwargs):
            return asyncio.run(self._call_tool(name, kwargs))

        return caller

    async def _call_tool(self, name: str, args: dict) -> str:
        """调用 MCP Server 上的指定工具。"""
        async with stdio_client(self._get_server_params(), errlog=None) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(name, args)
                return result.content[0].text
```

下面逐步拆解其中的关键方法实现：

```python
from illustrated_agents.chapters.ch5_mcp import run_mcp_tool_annotated; run_mcp_tool_annotated
```

最后，将新实现的 `MCPTools` 挂载至本章的 `TinyAgent` 进行集成测试：

```python
from illustrated_agents.memory import Memory
from illustrated_agents.chapters.ch5 import TinyAgent

# 创建基于 MCP 的工具注册表（自动从服务端加载工具）
tools = MCPTools()

# 初始化记忆与 Agent
memory = Memory()
agent = TinyAgent(llm=llm, tools=tools, memory=memory)
```

下面测试接入 MCP 后的 `TinyAgent`，验证其能否正常拉取示例开源仓库 [`Hands-On-Large-Language-Models`](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models) 的 Markdown 文档：

```python
agent.memory.get_messages()
```

```python
query = "Read the file at 'https://raw.githubusercontent.com/HandsOnLLM/Hands-On-Large-Language-Models/refs/heads/main/README.md'"
print(agent.run(query))
```

单步运行的 `TinyAgent` 已准确匹配并调用了目标 MCP 工具。下面检查完整的对话历史消息：

```python
agent.memory.get_messages()
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

#### 本章构建成果

在本 Notebook 中，我们演示了如何为 `TinyAgent` 接入 `MCP` 支持：核心就是编写一个继承自 `Tools` 的 `MCPTools` 子类。得益于模块化架构，这个新类只需直接补充进 `tools.py` 即可：

```python
from illustrated_agents.chapters.ch5_mcp import what_we_built; what_we_built
```

#### 后续内容

在进入下一章之前，可按需选读以下扩展 Notebook：

* `chapter05_native_tool_calling.ipynb` —— 演示如何接入 Gemma 4 E4B 的原生工具调用能力。
* `chapter05_skills.ipynb` —— 演示如何为 Agent 接入并按需激活 Skills。

下一章将引入把单步工具调用升级为自主 Agent 的核心控制结构——**`for` 循环**（具体而言，即 ReAct 推理与行动协同循环）。

#### `chapter05_native_tool_calling.ipynb`（[查看中文注释 Notebook](../code/chapter05/chapter05_native_tool_calling.ipynb) | [在 Colab 中运行](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter05/chapter05_native_tool_calling.ipynb)）

#### 第 5 章 · 工具

> 通过工具使用赋予 Agent 访问环境的能力

###### **[可选]** - 在 Google Colab 上安装依赖包 <img src="https://upload.wikimedia.org/wikipedia/commons/d/d0/Google_Colaboratory_SVG_Logo.svg" width=100>

如果你正在 Google Colab（或其他云端环境）中运行本 Notebook，请**取消注释并运行**以下任一代码块来安装本章所需的依赖。若打算调用云端模型 API，只需运行下面这个代码块即可：

```python
# %%capture
# !pip install "git+https://github.com/xiongxuechun/ai-agent-book.git#subdirectory=code"
```

---

💡 **注**：如果你想使用 GPU 运行 `ollama`，需要先分配 GPU 实例。在 Google Colab 中，请依次点击
**Runtime > Change runtime type > Hardware accelerator > GPU > GPU type > T4**（代码执行程序 > 更改运行时类型 > 硬件加速器 > GPU > GPU 类型 > T4）。

随后，**取消注释**并运行下方代码块：

---

```python
# !apt-get install -y zstd > /dev/null 2>&1 && curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > /dev/null 2>&1 & sleep 3 && ollama pull gemma4:e4b &
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

##### 1 - 选择 LLM - Gemma 4

与前几章一致，首先选定基座 LLM。本 Notebook 重点剖析原生支持工具调用的模型如何运作——无需再在 Prompt 中手写格式约定指令。为此，本 Notebook 全程选用原生支持工具调用的 Gemma 4 模型。

```python
from illustrated_agents.chapters.ch2 import LLM

# Gemma 4 E4B（支持原生思考与原生工具调用）
llm = LLM(model="gemma4:e4b")
```

如果你想换用其他部署方式或模型服务（涵盖本地与云端方案），可以参考以下几种配置：

```python
# # llama.cpp
# llm = LLM(model="gemma-4-e4B-it-Q4_K_M", base_url="http://127.0.0.1:8080")

# # LM Studio
# llm = LLM(model="gemma-4-e4b-it", base_url="http://127.0.0.1:1234/v1")

# # OpenRouter
# import os
# llm = LLM(model="google/gemma-4-31b-it", base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
```

##### 2 - *“魔法般”*生成工具调用

在 `chapter05.ipynb` 中，我们完整实现了工具创建、定义、选择、调用与输出处理的基础链路。而在原生工具调用模式下，LLM 已在训练阶段将调用规范内化至模型权重：核心阶段保持不变，但上层接入流程大幅简化。

![../images/ch5_tools.png](../site/assets/companion/ch5_tools.png)

为理清底层实现细节，下面先回到基础 API 层，直接调用兼容 `openai` 规范的接口，观察原生工具调用的报文格式。首先重新声明工具函数，对比面向原生工具调用模型时的工具定义方式。

此处沿用前文定义的两个示例工具函数：

```python
def multiply(a: str, b: str) -> float:
    """将两个数值相乘。"""
    return float(a) * float(b)

def get_weather(location: str) -> str:
    """根据 `location` 参数查询当地天气。"""
    return f"Weather in {location}: Sunny, 72°F"
```

不过，向模型传递工具定义的方式与手写自然语言 Prompt 截然不同：兼容 `openai` 规范的接口要求采用标准 JSON Schema 结构声明工具。例如，声明工具（如 `get_weather` 或下方的 `multiply`）需遵循以下格式：

```python
tool_schema = {
  "type": "function",
  "function": {
    "name": "multiply",
    "description": "Multiply two numbers",
    "parameters": {
      "type": "object",
      "properties": {
        "a": {
          "type": "number",
          "description": "First number"
        },
        "b": {
          "type": "number",
          "description": "Second number"
        }
      },
      "required": [
        "a",
        "b"
      ]
    }
  }
}
```

这正是兼容 `openai` 规范的接口所期望的标准 JSON 格式，推理引擎会在底层将它自动转换为当前模型专属的对话模板。我们把这份定义随请求发给接口，推理引擎便会自动完成模板转换与输出解析：

```python
import json
import urllib.request
from rich import print

# 构造用户消息
messages = [{"role": "user", "content": "What is 5.1 times 7.3?"}]

# 组装请求体
body = {
    "model": "gemma4:e4b",
    "messages": messages,
    "stream": False,
    "tools": [tool_schema],
}

# 构造 HTTP 请求
request = urllib.request.Request(
    "http://localhost:11434/api/chat",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)

# 发送请求并解析响应
with urllib.request.urlopen(request) as response:
    print(json.loads(response.read())["message"])
```

不过，仅看上述高层接口调用，底层运行机制依然像个“黑盒”：

> 推理引擎**如何**改写 Prompt？**如何**将其映射至模型的对话模板？模型随后又**如何**生成结构化的工具调用？

在 `chapter05.ipynb` 中，开发者需要在 Prompt 内显式约定输出格式（JSON），并在宿主侧自行解析返回字符串；而在原生工具调用模式下，模型已在训练阶段固化了专属调用格式，由推理引擎在标准接口与底层模板之间完成双向转换。

下面直接拆解这层底层转换过程。

##### 3. 揭开底层*“魔法”*

在底层实现中，每款 LLM 都依赖特定格式的 Prompt 模板。以 Gemma 4 为例，模型预期的输入模板结构如下：

<pre style="background:#1e1e1e; color:#d4d4d4; padding:16px; border-radius:8px; overflow-x:auto; font-size:13px; line-height:1.8;">
<span style="color:#f97583;">&lt;|turn&gt;system</span>
<span style="color:#79b8ff;">&lt;|tool&gt;</span><span style="color:#85e89d;">declaration:</span><span style="background:#85e89d22; color:#85e89d; padding:1px 6px; border-radius:3px;">FUNCTION_NAME</span>{description:<span style="color:#ffab70;">&lt;|"|&gt;</span><span style="background:#ffab7022; color:#ffab70; padding:1px 6px; border-radius:3px;">DESCRIPTION</span><span style="color:#ffab70;">&lt;|"|&gt;</span>,parameters:{properties:{<span style="background:#85e89d22; color:#85e89d; padding:1px 6px; border-radius:3px;">PARAM_NAME</span>:{description:<span style="color:#ffab70;">&lt;|"|&gt;</span><span style="background:#ffab7022; color:#ffab70; padding:1px 6px; border-radius:3px;">PARAM_DESC</span><span style="color:#ffab70;">&lt;|"|&gt;</span>,type:<span style="color:#ffab70;">&lt;|"|&gt;</span><span style="background:#ffab7022; color:#ffab70; padding:1px 6px; border-radius:3px;">TYPE</span><span style="color:#ffab70;">&lt;|"|&gt;</span>}},required:[<span style="color:#ffab70;">&lt;|"|&gt;</span><span style="background:#ffab7022; color:#ffab70; padding:1px 6px; border-radius:3px;">PARAM_NAME</span><span style="color:#ffab70;">&lt;|"|&gt;</span>],type:<span style="color:#ffab70;">&lt;|"|&gt;</span>OBJECT<span style="color:#ffab70;">&lt;|"|&gt;</span>}}<span style="color:#79b8ff;">&lt;tool|&gt;</span><span style="color:#f97583;">&lt;turn|&gt;</span>
<span style="color:#f97583;">&lt;|turn&gt;user</span>
<span style="background:#D7D7D7; color:#000000; padding:1px 6px; border-radius:3px;">USER_PROMPT</span><span style="color:#f97583;">&lt;turn|&gt;</span>
<span style="color:#f97583;">&lt;|turn&gt;model</span>
</pre>

可以看到，工具声明信息被直接填充进了 System Prompt 区域——无需开发者手工拼接，而是由模型的对话模板自动渲染注入。严格对齐这套模板至关重要：模型在训练原生工具调用时正是基于这套特殊标记格式微调的，一旦格式偏离，调用准确率便会显著下降。

那么，下方这段标准 JSON Schema 是如何转换为模型预期的模板格式的？


```json
{
  "type": "function",
  "function": {
    "name": "get_weather",
    "description": "Get the weather using a location parameter.",
    "parameters": {
      "type": "object",
      "properties": {
        "location": {
          "type": "string",
          "description": "The city name"
        }
      },
      "required": ["location"]
    }
  }
}
```

实际运行中，底层推理引擎（如 `ollama`）会解析传入的 JSON Schema，并将其逐项映射为目标 LLM 的专属模板语法：

| JSON 输入 | | Gemma 4 转换输出 |
|---|---|---|
| `"name": "get_weather"` | → | `declaration:get_weather{...}` |
| `"description": "Get the..."` | → | `description:<\|"\|>Get the...<\|"\|>` |
| `"type": "string"` | → | `type:<\|"\|>STRING<\|"\|>` |
| `"required": ["location"]` | → | `required:[<\|"\|>location<\|"\|>]` |
| JSON 引号 `"..."` | → | Gemma 引号 `<\|"\|>...<\|"\|>` |

最终渲染生成的完整底层 Prompt 如下：

<pre style="background:#1e1e1e; color:#d4d4d4; padding:16px; border-radius:8px; overflow-x:auto; font-size:13px; line-height:1.6;">
<span style="color:#f97583;">&lt;|turn&gt;system</span>
<span style="color:#79b8ff;">&lt;|tool&gt;</span><span style="color:#85e89d;">declaration:get_weather</span>{description:<span style="color:#ffab70;">&lt;|"|&gt;</span>Get the weather using a location parameter.<span style="color:#ffab70;">&lt;|"|&gt;</span>,parameters:{properties:{location:{description:<span style="color:#ffab70;">&lt;|"|&gt;</span>The city name<span style="color:#ffab70;">&lt;|"|&gt;</span>,type:<span style="color:#ffab70;">&lt;|"|&gt;</span>STRING<span style="color:#ffab70;">&lt;|"|&gt;</span>}},required:[<span style="color:#ffab70;">&lt;|"|&gt;</span>location<span style="color:#ffab70;">&lt;|"|&gt;</span>],type:<span style="color:#ffab70;">&lt;|"|&gt;</span>OBJECT<span style="color:#ffab70;">&lt;|"|&gt;</span>}}<span style="color:#79b8ff;">&lt;tool|&gt;</span><span style="color:#f97583;">&lt;turn|&gt;</span>
<span style="color:#f97583;">&lt;|turn&gt;user</span>
What is the weather in Paris?<span style="color:#f97583;">&lt;turn|&gt;</span>
<span style="color:#f97583;">&lt;|turn&gt;model</span>
</pre>

为验证这一机制，下面绕开 `ollama` 的自动模板解析，直接按上述底层格式构造原始 Prompt 请求模型：

```python
# 手动按模型期望的对话模板拼出原始 Prompt
raw_prompt = """<|turn>system
<|tool>declaration:multiply{description:<|"|>Multiply two values `a` and `b`.<|"|>,parameters:{properties:{a:{type:<|"|>STRING<|"|>},b:{type:<|"|>STRING<|"|>}},required:[<|"|>a<|"|>,<|"|>b<|"|>],type:<|"|>OBJECT<|"|>}}<tool|><turn|>
<|turn>user
What is 5.1 multiplied by 7.3?<turn|>
<|turn>model
"""
```

接着，我们将这段原始文本直接发往 `ollama` 的 `api/generate` 接口，并开启 `raw=True` 彻底跳过引擎侧的任何模板渲染：

```python
import urllib.request
import json

# 组装请求数据
data = json.dumps(
    {
        "model": llm.model,
        "prompt": raw_prompt,
        "raw": True,
        "stream": False
    }
).encode()

# 绕过模板渲染直接发送请求
req = urllib.request.Request(
    "http://localhost:11434/api/generate",
    data=data,
    headers={"Content-Type": "application/json"}
)

# 获取模型原始输出
with urllib.request.urlopen(req) as response:
    print(json.loads(response.read()))
```

[Gemma 4 的官方对话模板](https://huggingface.co/google/gemma-4-E4B-it/blob/main/chat_template.jinja)详细规定了如何编排特殊标记与工具声明；各大推理引擎（如 `ollama` 或 `llama.cpp`）正是遵循这份模板规范，各自实现了底层的双向转换逻辑。

##### 4. 自动生成函数定义

理清底层转换原理后，开始实现原生工具调用的第一步：自动生成工具 Schema。如前文所示，兼容 `openai` 规范的接口仍需接收标准 JSON Schema，以便推理引擎将其转换为目标模型的对话模板。此处可利用 Python 内置的 `inspect` 模块反射读取函数签名与类型注解，编写一个轻量转换函数。先看 `inspect` 可提取的元数据：

```python
import inspect

# 提取函数元数据
name = get_weather.__name__  # 函数名称
parameters = inspect.signature(get_weather).parameters  # 函数参数签名
docstring = inspect.getdoc(get_weather)  # 函数文档字符串

# 打印元数据
print(f"NAME:\n{name}")
print(f"PARAMETERS:\n{parameters}")
print(f"DOCSTRING:\n{docstring}")
```

基于这三项元数据，我们就可以写出自动转换辅助函数 `tool_to_schema`：

```python
import inspect
from typing import Callable

# 将 Python 类型映射为 JSON Schema 字符串类型名
TYPE_MAP = {
    str: "string", int: "integer", float: "number", 
    bool: "boolean", list: "array", dict: "object"
}

def tool_to_schema(function: Callable) -> dict:
    """将 Python 函数转换为 OpenAI 风格的工具 Schema。"""
    signature = inspect.signature(function)

    # 提取参数元数据
    properties, required = {}, []
    for name, parameter in signature.parameters.items():
        properties[name] = {"type": TYPE_MAP.get(parameter.annotation, "string")}
        if parameter.default is inspect.Parameter.empty:
            required.append(name)

    # 组装 Schema
    schema = {
        "type": "function",
        "function": {
            "name": function.__name__,
            "description": inspect.getdoc(function),
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }

    return schema
```

该函数调用十分直接，传入目标函数即可生成与前文手写结构完全一致的标准 Schema：

```python
print(tool_to_schema(multiply))
```

##### 5. 构建 `NativeTools` 类

有了自动生成工具 Schema 的辅助函数后，我们就可以启用第 2 章在 `LLM` 类中预留好的 `tools` 参数了。下面我们来编写专门管理原生工具调用的 `NativeTools` 类：

```python
import json
from illustrated_agents.chapters.ch2 import Response
from illustrated_agents.chapters.ch5 import Tools


class NativeTools(Tools):
    """基于原生函数调用的工具注册表。"""

    @property
    def schemas(self) -> list[dict]:
        """返回供原生函数调用使用的工具 Schema 列表。"""
        return [
            tool_to_schema(tool["function"]) for tool in self.registry.values()
        ]

    @property
    def prompt(self) -> str:
        """原生工具调用无需拼接工具 Prompt，故返回空字符串。"""
        return ""

    def parse(self, response: Response) -> Response:
        """解析工具调用。"""
        # 若未发起工具调用，原样返回响应
        if not response.tool_call:
            return response

        # 从工具调用结构中提取工具名称与参数
        args = response.tool_call["function"]["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        tool_call = {
            "tool": response.tool_call["function"]["name"],
            "kwargs": args,
        }

        # 将解析后的工具调用填入响应对象
        return Response(
            content=response.content,
            reasoning=response.reasoning,
            tool_call=tool_call,
        )

    def observation(self, result: str) -> tuple[str, str]:
        """原生工具调用的结果使用 'tool' 角色回传。"""
        return "tool", str(result)

    def is_done(self, response: Response) -> bool:
        """没有工具调用即代表 `TinyAgent` 执行完毕。"""
        return not response.tool_call
```

接下来，我们可以像下面这样直接注册工具函数（描述信息会自动从函数 docstring 中读取）：

```python
# 注册工具
tools = NativeTools()
tools.add_tool("multiply", multiply)
tools.add_tool("get_weather", get_weather)
```

随后访问 `schemas` 属性，即可将已注册的所有工具自动转换为标准 JSON Schema 列表：

```python
tools.schemas
```

至此，`NativeTools` 的核心定义已完成。由于工具元数据均通过标准 JSON 交由底层对话模板渲染，此处无需再手工拼接 `tools.prompt`。

##### 6 - 运行 `TinyAgent`

现在，我们可以直接用刚写好的 `NativeTools` 来初始化 `TinyAgent`：

```python
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import TinyAgent

# 初始化工具
tools = NativeTools()
tools.add_tool("multiply", multiply)
tools.add_tool("get_weather", get_weather)

# 初始化记忆模块
memory = Memory()

# 初始化 Agent
agent = TinyAgent(llm=llm, memory=memory, tools=tools)
```

下面输入一个需要数值计算的问题，测试 `TinyAgent` 能否准确触发原生工具调用：

```python
agent.run("What is 5.1 times 7.3?")
```

原生工具调用已成功执行。尽管不同模型对工具调用规范的遵循稳定性存在差异，但从预渲染输出可以看到，本次调用已准确完成。

下面同样通过轨迹视图检查完整的交互过程：

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(agent.trajectory)
```

再来验证一下，面对无需调用任何工具的普通问题，`TinyAgent` 能否直接给出回答：

```python
agent.run("Hi! Tell me something about flamingos in two sentences.")
```

模型如期直接作答。当前（2026 年 1 月）主流 LLM 已能较稳健地自主判断是否需要调用工具及具体工具选型；但这一机制并非无懈可击——若一次性注入成百上千个工具定义，上下文窗口过度膨胀仍会显著劣化模型的调用决策质量。

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(agent.trajectory)
```

最后检查 Agent 记忆模块中保存的完整对话历史：

```python
from rich import print
print(agent.memory.get_messages())
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

#### 本章构建成果

在本 Notebook 中，我们探索了如何在不依赖手工编写 JSON/XML 解析 Prompt 的前提下，直接使用模型的原生工具调用能力。为了让 `TinyAgent` 同时兼容原生与非原生两种工具调用范式，我们在前几章为 `LLM`、`Memory` 与 `TinyAgent` 预留了统一的扩展接口，并在本节新增了专门处理原生工具调用输入与输出的 `NativeTools` 类。

```python
from illustrated_agents.chapters.ch5 import what_we_built_native; what_we_built_native
```

#### 后续内容

在进入下一章之前，可继续选读本章最后一份扩展 Notebook：

* `chapter05_skills.ipynb` —— 演示如何为 Agent 接入并按需激活 Skills。

下一章将引入把单步工具调用升级为自主 Agent 的核心控制结构——**`for` 循环**（具体而言，即 ReAct 推理与行动协同循环）。

#### `chapter05_skills.ipynb`（[查看中文注释 Notebook](../code/chapter05/chapter05_skills.ipynb) | [在 Colab 中运行](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter05/chapter05_skills.ipynb)）

#### 第 5 章 · Skills

> 为 Agent 配备专属 Skills

###### **[可选]** - 在 Google Colab 上安装依赖包 <img src="https://upload.wikimedia.org/wikipedia/commons/d/d0/Google_Colaboratory_SVG_Logo.svg" width=100>

如果你正在 Google Colab（或其他云端环境）中运行本 Notebook，请**取消注释并运行**以下任一代码块来安装本章所需的依赖。若打算调用云端模型 API，只需运行下面这个代码块即可：

```python
# %%capture
# !pip install "git+https://github.com/xiongxuechun/ai-agent-book.git#subdirectory=code"
```

---

💡 **注**：如果你想使用 GPU 运行 `ollama`，需要先分配 GPU 实例。在 Google Colab 中，请依次点击
**Runtime > Change runtime type > Hardware accelerator > GPU > GPU type > T4**（代码执行程序 > 更改运行时类型 > 硬件加速器 > GPU > GPU 类型 > T4）。

随后，**取消注释**并运行下方代码块：

---

```python
# !apt-get install -y zstd > /dev/null 2>&1 && curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > /dev/null 2>&1 & sleep 3 && ollama pull gemma4:e4b &
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

##### 1 - 选择 LLM

与前几章一致，首先选定基座 LLM。由于本节实现的 Skills 在触发机制上与常规工具一致，无论是非原生工具调用模型（Gemma 3）还是原生工具调用模型（Gemma 4）均可顺畅适配。为简洁起见，且考虑到本书后续章节主要采用原生工具调用范式，此处直接选用 Gemma 4：

```python
from illustrated_agents.chapters.ch2 import LLM

# Gemma 4 E4B（支持原生思考与原生工具调用）
llm = LLM(model="gemma4:e4b")
```

如果你想换用其他部署方式或模型服务（涵盖本地与云端方案），可以参考以下几种配置：

```python
# # llama.cpp
# llm = LLM(model="gemma-4-e4B-it-Q4_K_M", base_url="http://127.0.0.1:8080")

# # LM Studio
# llm = LLM(model="gemma-4-e4b-it", base_url="http://127.0.0.1:1234/v1")

# # OpenRouter
# import os
# llm = LLM(model="google/gemma-4-31b-it", base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
```

##### 2 - 借助 **`SKILL.md`** 注入任务配方

借助工具模块与 MCP，Agent 已具备调用各类外部工具与动作的能力；但何时触发这些动作、如何将其编排为完整工作流，并非工具模块本身的职责范畴。这正是 `SKILL.md` 的设计初衷——封装特定任务的分步执行规范。以制作演示文稿为例，标准流程通常是：先检索相关网页资料（调用工具），再提炼核心要点（模型自行完成），最后逐页生成幻灯片（调用工具）。这套工作流（或“执行配方”）不仅关联了一组工具，还明确了工具的调用顺序与组合方式。简言之：

> Skills 为 Agent 明确了做什么、何时做以及如何做

`SKILL.md` 的文件结构天然契合上下文工程原则。文件顶部的 YAML 前置元数据（frontmatter）声明该 Skill 的基础简介，常驻加载于上下文窗口中：

```yaml
name: ...
description: ...
```

元数据下方则是该 Skill 的详细执行指南，完整文件结构如下：


```markdown
---
name: ...
description ...
---

#### ...

##### ...
```

这种分层结构在工程实践中尤其实用：正文可详尽记录领域背景知识与操作细则。当日常交互中需要频繁重复同类长篇提示（例如反复约定行文风格，或反复说明内部数据库的表结构规范）时，将其沉淀为独立 Skill 可显著降低交互开销。

Skills 的另一项核心优势是**渐进式披露**：顶部的 YAML 元数据如同工具简介一般常驻注入 Agent 的 System Prompt；而长篇 Markdown 正文指令仅在该 Skill 被主动**激活**时才动态加载。由此确保常规状态下仅占用极小的上下文窗口，仅在命中任务需求时按需展开。

接下来实现 `Skills` 模块，为 `TinyAgent` 接入 Skills 支持。该模块直接继承自工具管理基类——从 Agent 的调用视角来看，激活 Skill 本质上与调用常规工具别无二致。

```python
import inspect
import yaml
from pathlib import Path
from illustrated_agents.chapters.ch5 import NativeTools

class Skills(NativeTools):
    """统一管理 `Tools` 与 `Skills` 的注册表。

    Skills 相当于操作配方：激活某个 Skill 后，会返回针对特定任务的
    详细执行指南。虽然它不像计算器那样属于传统意义上的函数工具，但由于
    同样需要由 Agent 自主判断何时激活，我们依然可以按工具的范式来统一管理。

    Skills 采用渐进式披露方式加载：其名称与简短描述常驻在 System Prompt 中，
    而完整的操作指南只有在 Agent **激活**该 Skill（像调用工具一样调用它）时
    才会动态注入上下文。
    """

    def add_skill(self, path: str):
        """从指定技能目录加载 SKILL.md 并将其注册为工具。"""
        skill_dir = Path(path)
        content = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
        
        # 第 2 层：主体指令 —— SKILL.md 中的完整操作指南
        _, frontmatter, instructions = content.split("---", 2)
        meta = yaml.safe_load(frontmatter)

        # 第 1 层：目录元数据 —— 该 Skill 的名称与简短描述
        name, description = meta["name"], meta["description"]
        
        # 第 3 层：绑定资源 —— 列出同目录下可供 Agent 按需访问的附加文件
        extra_files = [p.name for p in skill_dir.iterdir() if p.name != "SKILL.md"]
        
        # 激活时返回完整主体指令与技能目录文件清单
        def skill(**kwargs):
            return f"""{instructions}

Skill folder: {skill_dir}

Available files: {extra_files}"""
        
        skill.__name__ = name
        skill.__doc__ = "A skill. " + description
        skill.__signature__ = inspect.Signature()
        self.add_tool(name, skill, "A skill. " + description)

    @property
    def prompt(self):
        return """You have specialized skills available.
To activate a skill, call it with an empty argument object.
Skills return instructions; they do not process the task directly."""
```

与前面的 `Tools` 模块类似，实现 `Skills` 只需新增寥寥两个核心成员：负责加载注册技能的 `add_skill` 与补充说明的 `prompt` 属性。

理清加载与激活机制后，下面检视一个具体的 Skill 实例。配套源码包的 `src/illustrated_agents/skills/file_analyzer` 目录下预置了一份示例 Skill，其中定义了如何调用前文的 `read_markdown` 工具以及如何按规范提炼文档摘要。下面将其加载并查看内容：

```python
import illustrated_agents

# 选用内置的 file_analyzer 技能作为演示示例
file_analyzer_path = Path(illustrated_agents.__file__).parent / "skills" / "file_analyzer"

# 加载该 Skill
tools_and_skills = Skills()
tools_and_skills.add_skill(file_analyzer_path)
```

先查看一下常驻暴露给模型的简短描述信息：

```python
tools_and_skills.registry["file_analyzer"]["description"]
```

上方仅是声明该 Skill 适用场景的简短摘要；具体的执行步骤与格式规范则存放在完整正文指令中，仅在该 Skill 作为工具被“执行”激活时才会按需返回：

```python
tools_and_skills.prompt
```

```python
from illustrated_agents.chapters.ch2 import Response

response = Response(
  content="",
  tool_call={"function": {"name": "file_analyzer", "arguments": {}}},
)

response = tools_and_skills.parse(response)
print(tools_and_skills.execute(response))
```

可以看到，完整正文指令篇幅较长；若 Agent 同时挂载了十余个 Skill，初始化时便将所有正文全量注入 System Prompt，会迅速耗尽上下文窗口预算。

##### 3 - 运行 **`TinyAgent`**

由于 Skills 已统一抽象为可调用工具，无需修改 `TinyAgent` 的任何源码即可直接挂载运行：

```python
import requests
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import TinyAgent

def read_markdown(path: str) -> str:
    """读取 Markdown 文件的内容。

    参数:
        path (str): Markdown 文件的路径。
    """
    return requests.get(path).text

# 注册工具与 Skill
tools_and_skills = Skills()
tools_and_skills.add_skill(file_analyzer_path)
tools_and_skills.add_tool("read_markdown", read_markdown)

# 初始化 Agent
agent = TinyAgent(
    llm=llm,
    tools=tools_and_skills,
    memory=Memory(),
)
```

```python
query = "Use the `file_analyzer` skill to summarize https://raw.githubusercontent.com/HandsOnLLM/Hands-On-Large-Language-Models/refs/heads/main/README.md."

print(agent.run(query))
```

可以看到，`TinyAgent` 已准确触发调用并获取了 `SKILL.md` 的完整正文——上方输出即为调用 `file_analyzer` Skill 后返回的观测结果。

按完整工作流，下一步 `TinyAgent` 应基于该观测结果（即刚加载的 Skill 执行指南）继续调用 `read_markdown` 工具并生成最终摘要；但当前版本的 `TinyAgent` 仅支持单步工具调用，尚不具备多步自主执行循环能力——这一机制将在下一章补齐。

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

#### 本章构建成果

在本 Notebook 中，我们为 `TinyAgent` 接入了 `Skills` 模块，使它能够在执行复杂流程时按需获取领域上下文与规范的操作指南。

```python
from illustrated_agents.chapters.ch5 import what_we_built_skills; what_we_built_skills
```

#### 后续内容

下一章将引入把单步工具调用升级为自主 Agent 的核心控制结构——**`for` 循环**（具体而言，即 ReAct 推理与行动协同循环）。

---

> [← 第 4 章 记忆与上下文工程](./04-memory.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#05-tool-use) · [术语表](../glossary.md) · [第 6 章 规划与反思 →](./06-planning-and-reflection.md)
