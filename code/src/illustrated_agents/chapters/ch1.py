"""
第 1 章快照：最小 Agent 骨架 —— 揭示在尚未接入真实 LLM 时，Agent 如何围绕输入与状态组织单步循环。
"""

from illustrated_agents.utils import CodeAnnotator, ChapterOverview


class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""

    def __init__(self):
        self.llm = None  # 第 2 章与第 3 章：添加 LLM
        self.memory = None  # 第 4 章：添加记忆
        self.tools = None  # 第 5 章：添加工具
        self.planner = None  # 第 6 章：添加规划

    def run(self, task: str) -> str:
        """在指定任务上运行 Agent。"""
        return self._step(task)

    def _step(self, task: str) -> str:
        """执行单个步骤。"""
        # 占位符——将在后续章节中实现
        return f"Received: {task}"

    def _execute_action(self, action: str) -> str:
        """执行工具动作。"""
        # 占位符——将在后续章节中实现
        return f"Executed action: {action}"


what_we_built = ChapterOverview(
    [
        (
            "agent.py",
            "new",
            "`TinyAgent` 骨架——精彩之旅的起点 ;)",
        ),
    ]
)


agent_annotated = CodeAnnotator(
    TinyAgent,
    annotations={
        (
            12,
            14,
        ): "在 `run` 方法中，我们通过执行单次或多次 `_step` 来驱动 `TinyAgent` 完成给定任务。",
        (
            16,
            19,
        ): "单个步骤（`_step`）通常包含处理输入并生成响应的过程。",
        (21, 24): """
`_execute_action` 方法是用于执行工具动作（例如调用外部 API 或执行计算）的占位符，
具体逻辑将在后续章节中实现。
""",
    },
)
