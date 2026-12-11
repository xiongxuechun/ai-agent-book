"""
第 4 章快照：记忆与上下文工程 —— 依次实现基础对话记忆（Memory）、滑动窗口截断（TrimmingMemory）、LLM 摘要压缩（SummarizationMemory）与向量检索长期记忆（RAGMemory）。
"""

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
