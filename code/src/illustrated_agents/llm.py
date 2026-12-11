"""
大语言模型与向量嵌入接口封装（对应第 2–4 章）。

设计要点：
1. 仅使用 Python 标准库 `urllib.request` 直接请求 OpenAI 兼容 `/chat/completions` 与 `/embeddings` 端点，
   零第三方黑盒依赖即可看清底层 HTTP JSON 报文结构；可无缝切换 Ollama、llama.cpp、LM Studio 与 OpenRouter。
2. 统一将模型输出规整为 `Response(content, reasoning, tool_call, metadata)` 数据类，
   将推理思考轨迹（`<think>` / `reasoning_content`）、结构化工具调用与正文回答清晰分离。
"""

import json
import urllib.request
from dataclasses import dataclass


@dataclass
class Response:
    """大模型单次调用的结构化响应载体。"""

    content: str = ""
    reasoning: str | None = None      # 推理型大模型的内部思考链（CoT / reasoning_content）
    tool_call: dict | None = None     # 解析出的单步工具调用请求
    metadata: dict | None = None      # 模型名与输入/输出 Token 计量元数据


@dataclass
class Step:
    """Agent 执行轨迹中的单个步骤快照。"""

    thought: str = ""
    action: dict | None = None
    observation: str | None = None
    answer: str | None = None
    metadata: dict | None = None


class Trajectory:
    """轨迹记录器：按任务运行批次（runs）完整留存中间步骤序列。"""

    def __init__(self) -> None:
        self.runs: list[dict] = []

    def initialize(self, query: str) -> None:
        """开启一轮新的任务轨迹记录。"""
        self.runs.append({"query": query, "steps": []})

    def add(self, response: Response, observation: str | None = None) -> None:
        """追加单步记录：包含工具观察时记为中间动作步，否则记为最终回答步。"""
        step = Step(
            thought=response.reasoning or "",
            metadata=response.metadata,
        )

        if observation is not None:
            step.action = response.tool_call
            step.observation = observation
        else:
            step.answer = response.content

        self.runs[-1]["steps"].append(step)


class LLM:
    """基于标准库 HTTP 请求的轻量级 OpenAI 兼容大模型客户端。"""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "no_key",
        think: bool = False,
        temperature: float | None = None,
    ):
        """初始化模型名称、服务端地址、API 密钥及是否启用扩展推理（测试时计算）。"""
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.think = think
        self.temperature = temperature

    def generate(
        self, messages: list[dict], tools: list | None = None
    ) -> Response:
        """发送对话消息列表（及可选的原生工具 JSON Schema），返回结构化 `Response`。"""
        body = {
            "model": self.model,
            "messages": messages,
        }

        # 挂载原生工具定义与测试时思考预算（reasoning_effort）
        if tools:
            body["tools"] = tools
        if not self.think:
            body["reasoning_effort"] = "none"
        else:
            body["reasoning_effort"] = "medium"
        if self.temperature is not None:
            body["temperature"] = self.temperature

        # 直接向 OpenAI 兼容 /chat/completions 端点发起 POST 请求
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

        # 提取正文、原生思考轨迹、工具调用与 Token 用量统计
        message = data["choices"][0]["message"]
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        tool_calls = message.get("tool_calls")
        tool_call = tool_calls[0] if tool_calls else None
        metadata = {
            "model": data["model"],
            "prompt_tokens": data["usage"]["prompt_tokens"],
            "completion_tokens": data["usage"]["completion_tokens"],
        }

        return Response(
            content=message.get("content"),
            reasoning=reasoning,
            tool_call=tool_call,
            metadata=metadata,
        )


class OpenAIClientLLM:
    """基于官方 `openai` Python SDK 的替代封装（适用于需要 SDK 连接池或自定义客户端的场景）。"""

    def __init__(self, model: str, client, think: bool = False, **kwargs):
        self.model = model
        self.client = client
        self.think = think
        self.kwargs = kwargs

    def generate(self, messages: list[dict], tools: list = None) -> Response:
        if self.think:
            extra_body = None
        else:
            extra_body = {
                "chat_template_kwargs": {"enable_thinking": False},
                "reasoning_effort": "none",
            }

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools if tools else None,
            extra_body=extra_body,
            **self.kwargs,
        )

        message = response.choices[0].message
        has_tool_call = hasattr(message, "tool_calls") and message.tool_calls
        tool_call = message.tool_calls[0].model_dump() if has_tool_call else None
        metadata = {
            "model": response.model,
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
        }

        return Response(
            content=message.content,
            reasoning=getattr(message, "reasoning_content", None)
            or getattr(message, "reasoning", None),
            tool_call=tool_call,
            metadata=metadata,
        )


class EmbeddingModel:
    """文本向量嵌入模型封装（第 4 章构建 RAG 长期记忆时用于语义相似度检索）。"""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
    ):
        self.model = model
        self.base_url = base_url

    def embed(self, text: str) -> list[float]:
        """将输入文本编码为稠密浮点数向量。"""
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps({"model": self.model, "input": text}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as resp:
            response = json.loads(resp.read())

        return response["data"][0]["embedding"]
