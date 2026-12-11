"""
独立轨迹数据模块（对应第 2 章与第 7 章轨迹级评估）。

将每次用户查询下的多步 `THOUGHT -> ACTION -> OBSERVATION -> ANSWER` 序列与 Token 元数据持久化为结构化对象，
既可用于可视化回放排障，也可直接喂给第 7 章的轨迹评估器审查工具选择与参数合法性。
"""

from dataclasses import dataclass

from illustrated_agents.llm import Response


@dataclass
class Step:
    """Agent 执行轨迹中的单步结构化记录。"""

    thought: str = ""
    action: dict | None = None
    observation: str | None = None
    answer: str | None = None
    metadata: dict | None = None


class Trajectory:
    """按运行批次（runs）记录 Agent 全链路执行轨迹。"""

    def __init__(self) -> None:
        self.runs: list[dict] = []

    def new_run(self, query: str) -> None:
        """登记一次新的用户任务运行。"""
        self.runs.append({"query": query, "steps": []})

    def add_step(self, response: Response, observation: str | None = None) -> None:
        """从单步模型响应（及可选的工具观察返回值）追加一条步骤记录。"""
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

    @property
    def steps(self) -> list[Step]:
        """展平返回所有运行批次中的全部步骤列表。"""
        return [step for run in self.runs for step in run["steps"]]

    @property
    def last_run(self) -> dict | None:
        """获取最近一次任务运行的完整轨迹字典。"""
        return self.runs[-1] if self.runs else None
