"""
记忆系统与上下文工程组件（对应第 4 章与第 9 章）。

设计要点：
1. `Memory`：最基础的短期工作记忆，按角色（`system` / `user` / `assistant` / `tool`）维护当前会话消息列表。
2. `TrimmingMemory`（截断）：保留 `system` 指令与最近两轮（4 条）交互，以固定窗口上限防止上下文无限膨胀。
3. `SummarizationMemory`（摘要压缩）：每轮回复后调用 LLM 将早期对话滚动压缩为高密度摘要，兼顾上下文预算与全局脉络。
4. `LongTermMemory`（基于 RAG 的长期记忆）：对外部文档预计算嵌入向量，按余弦相似度检索 Top-K 相关片段动态注入上下文。
5. `MultimodalMemory` / `MultiModalMemory`（多模态记忆，第 9 章）：支持将图像 URL 或 Base64 数据与文本拼装为多模态消息块。
"""

from illustrated_agents.llm import EmbeddingModel, LLM


class Memory:
    """基础对话记忆模块：完整保存当前会话的消息序列。"""

    def __init__(self):
        self.messages = []

    def add(
        self, role: str, content: str, tool_call: dict | None = None, **kwargs
    ) -> None:
        """向记忆列表追加一条消息（若含原生工具调用，按 OpenAI 规范挂载 `tool_calls` 字段）。"""
        message = {"role": role, "content": content}

        if tool_call:
            message["tool_calls"] = [tool_call]

        self.messages.append(message)

    def get_messages(self) -> list[dict]:
        """返回当前组装好的上下文消息列表。"""
        return self.messages


class TrimmingMemory(Memory):
    """滑动窗口截断记忆：始终保留 System Prompt 及最近 2 轮对话（4 条非系统消息）。"""

    def add(self, role: str, content: str, **kwargs) -> None:
        super().add(role, content)

        system = [
            message for message in self.messages if message["role"] == "system"
        ]
        turns = [
            message for message in self.messages if message["role"] != "system"
        ]
        self.messages = system + turns[-4:]


class SummarizationMemory(Memory):
    """摘要压缩记忆：每轮模型回复后，调用 LLM 将历史摘要与最新对话合并为紧凑的新摘要。"""

    def __init__(self, llm: LLM):
        super().__init__()
        self.llm = llm

    def add(self, role: str, content: str, **kwargs) -> None:
        super().add(role, content, **kwargs)

        if role == "assistant":
            summary = ""
            conversation = ""
            for message in self.messages:
                if message["role"] == "system":
                    summary = message["content"]
                else:
                    conversation += f"{message['role']}: {message['content']}\n"

            prompt = f"""Update the summary with the new conversation.

Summary: {summary}

Conversation:
{conversation}
Output the updated summary only."""
            response = self.llm.generate([{"role": "user", "content": prompt}])
            self.messages = [{"role": "system", "content": response.content}]


class LongTermMemory(Memory):
    """基于向量检索（RAG）的长期记忆：在用户提问入库前自动召回 Top-K 相关文档注入上下文。"""

    def __init__(self, embedding_model: EmbeddingModel, documents: list[str]):
        super().__init__()
        self.embedding_model = embedding_model
        self.documents = documents
        self.embeddings = [embedding_model.embed(doc) for doc in documents]

    def add(self, role: str, content: str, **kwargs) -> None:
        if role == "user":
            context = "\n".join(self.search(content))
            content = f"""Context:
{context}

Question: {content}"""
        super().add(role, content, **kwargs)

    def search(self, query: str, k: int = 3) -> list[str]:
        """计算查询向量与文档库向量的余弦相似度，返回最相关的 k 个片段。"""
        query_embedding = self.embedding_model.embed(query)
        scores = [self._cosine(query_embedding, emb) for emb in self.embeddings]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.documents[i] for i in ranked[:k]]

    def _cosine(self, a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm = (sum(x * x for x in a) ** 0.5) * (sum(x * x for x in b) ** 0.5)
        return dot / norm


class MultimodalMemory(Memory):
    """多模态对话记忆（第 9–10 章）：支持同时写入图像（URL 或 Base64）与文本消息。"""

    def add(
        self,
        role: str,
        content: str,
        tool_call: dict = None,
        image_data: str = None,
    ):
        if image_data:
            is_url = image_data.startswith(("http://", "https://"))
            url = image_data if is_url else f"data:image/jpeg;base64,{image_data}"
            content = [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": content},
            ]

        message = {"role": role, "content": content}
        if tool_call:
            message["tool_calls"] = [tool_call]

        self.messages.append(message)


class MultiModalMemory(Memory):
    """`MultimodalMemory` 的同义兼容封装（供部分章节脚本按驼峰命名导入）。"""

    def add(
        self,
        role: str,
        content: str,
        tool_call: dict = None,
        image_data: str = None,
    ):
        if image_data:
            is_url = image_data.startswith(("http://", "https://"))
            url = image_data if is_url else f"data:image/jpeg;base64,{image_data}"
            content = [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": content},
            ]
        super().add(role, content, tool_call=tool_call)
