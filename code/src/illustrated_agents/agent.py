"""
核心运行外壳（Agent Harness）：`TinyAgent` 主循环实现。

设计要点：
1. 模型本身是无状态的“文本/工具意图生成器”，真正的循环推进、工具执行、结果回填与最大步数兜底全部由 `TinyAgent` 承担。
2. 通过依赖注入接收 `llm`、`memory`、`tools`、`planner` 与 `display` 五大组件：
   更换组件实现（例如从 Prompt 版 `ReAct` + `Tools` 切换到原生版 `NativeReAct` + `Skills`），主循环代码一行都不用改。
"""

from illustrated_agents.llm import LLM, Response, Trajectory
from illustrated_agents.memory import Memory
from illustrated_agents.planning import ReAct
from illustrated_agents.tools import Tools
from illustrated_agents.display import Display


class TinyAgent:
    """极简、模块化、面向原理拆解的 AI Agent 核心控制外壳（Harness）。"""

    def __init__(
        self,
        llm: LLM,
        memory: Memory,
        tools: Tools,
        planner: ReAct,
        display: Display,
    ):
        self.llm = llm
        self.memory = memory
        self.tools = tools
        self.planner = planner
        self.display = display

        # 轨迹记录器：保存每次运行的完整推理链、工具调用与环境观察，供调试与第 7 章轨迹评估使用
        self.trajectory = Trajectory()

        # 组装初始 System Prompt：合并基础身份、规划格式约束（Prompt ReAct 时非空）与工具描述
        system_prompt = "You are a helpful assistant.\n\n"
        system_prompt += self.planner.prompt
        system_prompt += self.tools.prompt
        self.memory.add("system", system_prompt)

    def run(self, task: str, image_data: str = None) -> str:
        """围绕用户任务启动多步自主执行循环（Autonomy Loop）。"""
        self.memory.add("user", task, image_data=image_data)
        self.trajectory.initialize(task)

        # 受控自主循环：最多执行 planner.max_steps 步，防止异常任务无限消耗 Token
        for step in range(self.planner.max_steps):
            result = self._step()
            if result is not None:
                return result

        return "Max steps reached without completion."

    def _step(self) -> str | None:
        """执行单步 ReAct 闭环：推理（THOUGHT）→ 终止判定（ANSWER）或执行动作（ACTION/OBSERVATION）。"""
        # 1. THOUGHT：把当前记忆窗口内的消息序列与原生工具 Schema 一并送入大模型推理
        self.display("thinking")
        response = self.llm.generate(
            self.memory.get_messages(), tools=self.tools.schemas
        )
        self.memory.add(
            "assistant", response.content, tool_call=response.tool_call
        )
        self.display("response", response)

        # 2. 解析模型输出中的思考过程与工具调用负载（原生模式下为透传或结构化提取）
        response = self.planner.parse(response)
        response = self.tools.parse(response)

        # 3. ANSWER（终止判定）：若模型未请求工具调用（或显式调用 final_answer），记录轨迹并返回最终答案
        if self.tools.is_done(response):
            self.trajectory.add(response)
            return response.content

        # 4. 否则进入动作执行阶段，返回 None 表示下一轮循环继续
        return self._execute_action(response)

    def _execute_action(self, response: Response) -> None:
        """由宿主程序真实执行工具，并将环境观察结果（OBSERVATION）写回记忆窗口。"""
        # ACTION：由 Harness 侧解析并执行工具函数（必要时触发人在回路审批）
        self.display("tool_call", response)
        result = self.tools.execute(response)

        # OBSERVATION：将工具返回值按对应角色（user 或 tool）回填至记忆，供下一轮模型推理观察
        role, observation = self.tools.observation(result)
        self.memory.add(role, observation)
        self.trajectory.add(response, observation)
        self.display("observation", observation)

        return None
