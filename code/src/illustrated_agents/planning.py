"""
规划与反思模块（对应第 6 章）。

包含四类核心策略：
1. `ReAct`：经典的 Prompt 驱动“思考（THOUGHT）→ 行动（ACTION）→ 观察（OBSERVATION）”单步交替循环协议。
2. `NativeReAct`：面向具备原生推理与原生工具调用能力的模型（如 Gemma 4），省去手写格式提示词与正则解析。
3. `PlanAndSolve`（显式规划）：向工具表注入 `update_plan` 与 `mark_done` 两个元工具，让 Agent 自主维护与修订结构化子任务清单。
4. `Reflexion`（反思纠错）：每隔固定步数审查近期执行轨迹，自动生成批判性修正建议注入上下文，防止陷入局部死循环。
"""

import re
from illustrated_agents.llm import Response, LLM
from illustrated_agents.memory import Memory
from illustrated_agents.tools import Tools


class ReAct:
    """基于 Prompt 规范与正则提取的经典 ReAct 规划器。"""

    def __init__(self, max_steps: int = 10):
        """设置单次任务允许的最大自主循环步数上限 `max_steps`。"""
        self.max_steps = max_steps

    @property
    def prompt(self) -> str:
        return """
# ReAct (Reason and Act)

You are a ReAct agent that performs exactly ONE step per turn.

## ReAct Format

You use the following format for each step:

THOUGHT: [Your reasoning about what to do next]
ACTION:
{
    "tool": "a_tool_name",
    "kwargs": {"param": "value"},
}

An observation will be provided after each action. You do not generate the observation yourself.

## ReAct Completion

To provide the final answer to the task, use an action blob with "tool": "final_answer" tool. 
It is the only way to complete the task, else you will be stuck on a loop. 
So your final output should look like this:

ACTION:
{
    "tool": "final_answer",
    "kwargs": "insert your final answer here"
}

Use the `final_answer` tool when you are completely done with all subtasks and have the final answer ready.
You can also use `final_answer` to directly reply to a user's question without using any other tools.

"""

    def parse(self, response: Response) -> Response:
        """从模型生成的文本中切分出 `THOUGHT`（推理思考）与 `ACTION`（动作指令）两段内容。"""
        text = response.content

        patterns = {
            "THOUGHT": r"THOUGHT:\s*(.+?)(?=ACTION:|OBSERVATION:|$)",
            "ACTION": r"ACTION:\s*(.+?)(?=THOUGHT:|OBSERVATION:|$)",
        }

        result = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, text, re.DOTALL)
            result[key] = match.group(1).strip() if match else ""

        response.content = result["ACTION"]
        response.reasoning = result["THOUGHT"]
        return response


class NativeReAct(ReAct):
    """原生 ReAct 规划器：直接复用模型内置的思考通道与原生工具调用，零文本解析开销。"""

    @property
    def prompt(self) -> str:
        return ""

    def parse(self, response: Response) -> Response:
        return response


class PlanAndSolve(ReAct):
    """显式任务拆解规划器：赋予 Agent 创建、追踪与动态修订子任务核对清单的工具。"""

    def __init__(self, tools: Tools, max_steps: int = 10):
        super().__init__(max_steps)
        self.plan: list[dict] = []

        tools.add_tool(
            "update_plan",
            self.update_plan,
            "Create or overwrite the plan with a list of sub-tasks: update_plan(items: list[str])",
        )
        tools.add_tool(
            "mark_done",
            self.mark_done,
            "Mark a sub-task complete by 1-based index: mark_done(index: int)",
        )

    @property
    def prompt(self) -> str:
        return super().prompt + (
            "\n## Planning\n\n"
            "For non-trivial tasks, call `update_plan` first to outline your approach, "
            "then `mark_done` as you complete each sub-task. Revise the plan with "
            "`update_plan` whenever new information changes what is needed.\n"
        )

    def update_plan(self, items: list[str]) -> str:
        """创建或覆写当前子任务计划列表。"""
        self.plan = [{"task": item, "done": False} for item in items]
        return f"Plan updated:\n{self._render()}"

    def mark_done(self, index: int) -> str:
        """按 1 起始的序号将指定子任务标记为已完成。"""
        self.plan[index - 1]["done"] = True
        return f"Plan:\n{self._render()}"

    def _render(self) -> str:
        return "\n".join(
            f"{'[x]' if item['done'] else '[ ]'} {i + 1}. {item['task']}"
            for i, item in enumerate(self.plan)
        )


class Reflexion:
    """周期性反思器：每隔 `interval` 步审视最近交互历史并向记忆注入纠偏建议。"""

    def __init__(self, llm: LLM, interval: int = 3):
        self.llm = llm
        self.interval = interval

    def reflect(self, memory: Memory, step: int) -> None:
        """对近期执行轨迹进行批判性复盘，把修正提示写回上下文。"""
        if step == 0 or step % self.interval:
            return
        critique = self.llm.generate(
            [
                {
                    "role": "system",
                    "content": "Critique the agent's recent steps and suggest a course correction.",
                },
                *memory.get_messages()[-6:],
            ]
        )
        memory.add("user", f"[Reflection] {critique.content}")
