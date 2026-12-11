"""
工具注册表、原生函数调用与 Skills 渐进式披露机制（对应第 5 章与第 10 章）。

设计演进脉络：
1. `Tools`（Prompt 驱动工具调用）：适用于无原生函数调用能力的模型（如 Gemma 3），在 System Prompt 中声明工具用法并解析模型输出的 JSON 字符串。
2. `NativeTools`（原生函数调用）：利用 Python `inspect` 自省函数签名与 docstring，自动生成 OpenAI JSON Schema，通过 API `tools` 字段直接传递，并使用 `tool` 角色回传观察结果。
3. `Skills`（技能扩展包与渐进式披露）：读取 `SKILL.md` 顶部的 YAML 元数据（`name` + `description`），初始仅向模型暴露一行轻量简介；只有当 Agent 主动调用该 Skill 时才按需返回完整操作规程正文，大幅节省首轮上下文预算。
4. `requires_approval`（人在回路 HITL 护栏）：对写入文件、执行代码等高风险工具在宿主执行侧强制征求用户确认。
"""

import json
import inspect

from pathlib import Path
from typing import Any, Callable

from illustrated_agents.llm import Response


# Python 类型注解到 JSON Schema 基础类型的映射表
TYPE_MAP = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def tool_to_schema(function: Callable) -> dict:
    """通过函数签名与 docstring 自动反射生成 OpenAI 规范的 JSON Schema 工具定义。"""
    signature = inspect.signature(function)

    properties, required = {}, []
    for name, parameter in signature.parameters.items():
        properties[name] = {"type": TYPE_MAP.get(parameter.annotation, "string")}
        if parameter.default is inspect.Parameter.empty:
            required.append(name)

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
    """基于 Prompt 引导与 JSON 文本解析的基础工具注册表。"""

    def __init__(self, requires_approval: list[str] = []):
        """初始化工具表，并可指定执行前需要人工审批（人在回路）的高风险工具名列表。"""
        self.registry = {}
        self.requires_approval = requires_approval

    def add_tool(self, name: str, func: Callable, description: str = "") -> None:
        """注册单个可供 Agent 调用的工具函数及其职责说明。"""
        self.registry[name] = {"function": func, "description": description}

    @property
    def descriptions(self) -> str:
        """汇总所有已注册工具的文本描述清单。"""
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
        """从模型返回的文本中定位并解析 JSON 格式的工具调用指令。"""
        text = response.content

        if '"tool":' in text or '"tool:"' in text:
            start, end = text.find("{"), text.rfind("}") + 1
            tool_call = json.loads(text[start:end])

            return Response(
                content=response.content,
                reasoning=response.reasoning,
                tool_call=tool_call,
            )

        return response

    def execute(self, response: Response) -> Any:
        """在宿主环境中执行目标工具函数（若命中 `requires_approval` 则先暂停等待用户授权）。"""
        tool_call = response.tool_call
        name, kwargs = tool_call["tool"], tool_call.get("kwargs", {})

        # 人在回路（Human-in-the-loop）：在真正产生副作用前由运行系统把关
        if name in self.registry and name in self.requires_approval:
            approval = input(f"Allow {name}? [y/N] ").strip().lower()
            if approval not in ("y", "yes"):
                return f"Tool '{name}' was denied by the user."

        if name in self.registry:
            tool_func = self.registry[name]["function"]
            return tool_func(**kwargs)

        return f"Tool '{name}' not found."

    def observation(self, result: str) -> tuple[str, str]:
        """将工具执行结果包装为带 `OBSERVATION:` 前缀的用户消息回填上下文。"""
        return "user", f"OBSERVATION: {result}"

    def is_done(self, response: Response) -> bool:
        """终止判定机制：无工具调用或显式调用 `final_answer` 工具时结束循环。"""
        if not response.tool_call:
            return True
        if response.tool_call["tool"] == "final_answer":
            response.content = response.tool_call.get("kwargs", "")
            return True
        return False

    @property
    def schemas(self) -> None:
        """Prompt 工具模式无需传递 API 级 `tools` Schema。"""
        return None


class NativeTools(Tools):
    """原生函数调用注册表：适用于经过工具学习后训练（SFT / RL）的模型（如 Gemma 4）。"""

    @property
    def schemas(self) -> list[dict]:
        """自动为注册表中的所有函数生成 JSON Schema 列表，供 LLM API 原生挂载。"""
        return [
            tool_to_schema(tool["function"]) for tool in self.registry.values()
        ]

    @property
    def prompt(self) -> str:
        """原生函数调用由底层聊天模板处理，无需在 System Prompt 中拼接手写格式说明。"""
        return ""

    def parse(self, response: Response) -> Response:
        """将 API 返回的结构化 `tool_calls[0]` 统一规整为内部 `{"tool": ..., "kwargs": ...}` 格式。"""
        if not response.tool_call:
            return response

        args = response.tool_call["function"]["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        tool_call = {
            "tool": response.tool_call["function"]["name"],
            "kwargs": args,
        }

        return Response(
            content=response.content,
            reasoning=response.reasoning,
            tool_call=tool_call,
        )

    def observation(self, result: str) -> tuple[str, str]:
        """原生工具调用使用专用的 `tool` 消息角色回传执行结果。"""
        return "tool", str(result)

    def is_done(self, response: Response) -> bool:
        """原生模式下只要模型不再发出 `tool_call`，即代表已产出最终回复。"""
        return not response.tool_call


def _parse_frontmatter(text: str) -> dict:
    """零外部依赖解析 `SKILL.md` 顶部的极简 `key: value` YAML 元数据头。"""
    result = {}
    for line in text.strip().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            result[key.strip()] = value.strip()
    return result


class Skills(NativeTools):
    """支持渐进式披露（Progressive Disclosure）的 `Tools` + `Skills` 统一注册表。

    工作原理：
    - 会话初始化时，仅将 `SKILL.md` 头部的 `name` 与一句话 `description` 作为无参工具 Schema 暴露给模型；
    - 只有当 Agent 判断当前任务命中该专业场景并主动调用该 Skill 时，才将完整的 Markdown 作业规程返回注入上下文。
    """

    def add_skill(self, path: str):
        """解析本地 `SKILL.md` 文件并注册为可按需激活的技能工具。"""
        content = Path(path).read_text(encoding="utf-8")

        parts = content.split("---", 2)
        frontmatter = _parse_frontmatter(parts[1])
        name = frontmatter["name"]
        description = frontmatter["description"]
        instructions = parts[2].strip()

        def skill(**kwargs):
            return instructions

        skill.__name__ = name
        skill.__doc__ = f"A skill that when activated provides the following context: '{description}'"
        skill.__signature__ = inspect.Signature()
        self.add_tool(name, skill, skill.__doc__)

    @property
    def prompt(self):
        return """You have specialized skills available. To use a skill,
call it like a tool by referencing their name.

The skill will provide detailed instructions for completing the task."""
