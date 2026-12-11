"""
第 9 章快照：多模态理解（MultimodalMemory）—— 将本地 Base64 图像或远程图像 URL 编码进多模态上下文，驱动视觉感知 Agent。
"""

from illustrated_agents.chapters import ch4, ch6
from illustrated_agents.chapters.ch2 import LLM, Response, Trajectory
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import Tools
from illustrated_agents.chapters.ch6 import ReAct
from illustrated_agents.utils import DiffViewer, ChapterOverview


class TinyAgent:
    """一个极简、模块化且面向教学的 Agent 框架。"""

    def __init__(self, llm: LLM, memory: Memory, tools: Tools, planner: ReAct):
        self.llm = llm
        self.memory = memory
        self.tools = tools
        self.planner = planner

        self.trajectory = Trajectory()

        # 整合各组件构建 System Prompt
        system_prompt = "You are a helpful assistant.\n\n"
        system_prompt += self.planner.prompt
        system_prompt += self.tools.prompt
        self.memory.add("system", system_prompt)

    def run(self, task: str, image_data: str = None) -> str:
        """在给定任务上运行 Agent。"""
        self.memory.add("user", task, image_data=image_data)
        self.trajectory.initialize(task)

        # *自主性*循环
        for step in range(self.planner.max_steps):
            result = self._step()
            if result is not None:
                return result

        return "Max steps reached without completion."

    def _step(self) -> str | None:
        """执行单步操作。"""
        # 思考（THOUGHT）：生成响应并写入记忆
        response = self.llm.generate(
            self.memory.get_messages(), tools=self.tools.schemas
        )
        self.memory.add(
            "assistant", response.content, tool_call=response.tool_call
        )

        # 工具解析
        response = self.planner.parse(response)
        response = self.tools.parse(response)

        # 回答（ANSWER）：终止机制
        if self.tools.is_done(response):
            self.trajectory.add(response)
            return response.content

        return self._execute_action(response)

    def _execute_action(self, response: Response) -> None:
        """执行工具行动。"""

        # 行动（ACTION）：执行工具
        result = self.tools.execute(response)

        # 观察结果（OBSERVATION）：将工具执行结果写入记忆并展示
        role, observation = self.tools.observation(result)
        self.memory.add(role, observation)
        self.trajectory.add(response, observation)

        return None


class MultimodalMemory(Memory):
    """用于存储对话历史的简易记忆模块。"""

    def add(
        self,
        role: str,
        content: str,
        tool_call: dict = None,
        image_data: str = None,
    ):
        """向记忆中添加一条消息。"""
        # 图像
        if image_data:
            is_url = image_data.startswith(("http://", "https://"))
            url = image_data if is_url else f"data:image/jpeg;base64,{image_data}"
            content = [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": content},
            ]

        # 主体消息
        message = {"role": role, "content": content}

        # 工具调用
        if tool_call:
            message["tool_calls"] = [tool_call]

        # 将消息追加到记忆中
        self.messages.append(message)


tinyagents_diff = DiffViewer(
    ch6.TinyAgent, TinyAgent, "ch6.TinyAgent", "ch9.TinyAgent"
)
memory_diff = DiffViewer(
    ch4.Memory, MultimodalMemory, "ch4.Memory", "ch9.MultimodalMemory"
)


what_we_built = ChapterOverview(
    [
        (
            "agent.py",
            "updated",
            "Allow the agent to process images in addition to text.",
        ),
        ("evaluator.py", None, ""),
        ("llm.py", None, ""),
        (
            "memory.py",
            "updated",
            "Track images in the conversation history for the Agent to access.",
        ),
        ("planning.py", None, ""),
        ("toolbox.py", None, ""),
        ("tools.py", None, ""),
        ("trajectory.py", None, ""),
    ]
)
