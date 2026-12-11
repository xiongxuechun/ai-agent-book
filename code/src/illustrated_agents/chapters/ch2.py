"""
第 2 章快照：接入大语言模型（LLM）与轨迹记录器（Trajectory）—— 用标准库调用 OpenAI 兼容接口并记录每一步推理与 Token 开销。
"""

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
