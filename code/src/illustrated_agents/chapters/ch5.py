"""
第 5 章快照：工具使用、原生函数调用与 Skills —— 对比基于 Prompt 的 JSON 工具解析（Tools）、自动提取函数签名的原生工具调用（NativeTools）以及按需渐进式披露的技能包（Skills）。
"""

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
