"""
第 10 章快照：编程 Agent 完整形态，集成工作区路径安全沙箱、高风险写文件与执行操作的人在回路（HITL）审批，以及终端可视化交互界面。
"""

import subprocess
import sys
from pathlib import Path


from illustrated_agents.chapters import ch9
from illustrated_agents.chapters.ch2 import LLM, Response, Trajectory
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import Tools, NativeTools
from illustrated_agents.chapters.ch6 import ReAct, NativeReAct

from illustrated_agents.utils import CodeAnnotator, DiffViewer, ChapterOverview


BOLD = "\033[1m"
RESET = "\033[0m"
GREEN = "\033[32m"  # THOUGHT（思考）
RED = "\033[31m"  # ACTION（行动）
YELLOW = "\033[33m"  # OBSERVATION（观察结果）
PURPLE = "\033[35m"  # ANSWER（回答）


def read_file(path: str) -> str:
    """读取文件内容。"""
    target = Path(path)
    if not target.exists():
        return f"Error: '{path}' not found."
    return target.read_text(encoding="utf-8")


def list_files(directory: str = ".") -> str:
    """列出目录中的文件。"""
    target = Path(directory)
    if not target.is_dir():
        return f"Error: '{directory}' is not a directory."
    entries = sorted(target.iterdir())
    return (
        "\n".join(p.name + ("/" if p.is_dir() else "") for p in entries)
        or "(empty)"
    )


def write_file(path: str, content: str) -> str:
    """将内容写入文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Written to '{path}'."


def execute_python(code: str) -> str:
    """执行 Python 代码并返回输出。"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return "Error: Code execution timed out (30s limit)."

    if result.returncode != 0:
        return (
            f"Exit code {result.returncode}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        ).strip()
    return result.stdout.strip() or "(no output)"


class Display:
    """带样式的终端聊天界面。"""

    def __call__(self, event: str, data: str | Response = None) -> None:

        # 打印“正在思考”提示行
        if event == "thinking":
            print(f"  Thinking...\n{RESET}")

        # THOUGHT（思考）
        elif event == "response":
            print(f"{BOLD}{GREEN}{'▒▒ THOUGHT ▒▒':<13}{RESET}")
            print(f"{data.reasoning}{RESET}\n")

            # ANSWER（回答）
            if data.content:
                print(f"{BOLD}{PURPLE}{'▒▒ ANSWER ▒▒':<13}{RESET}")
                print(f"{data.content}{RESET}\n")

        # ACTION（行动）
        elif event == "tool_call" and data:
            tool = data.tool_call["tool"]
            kwargs = data.tool_call["kwargs"]
            print(f"{BOLD}{RED}{'▒▒ ACTION ▒▒':<13}{RESET}")
            print(f"{tool}({kwargs}){RESET}\n")

        # OBSERVATION（观察结果）
        elif event == "observation":
            print(f"{BOLD}{YELLOW}{'▒▒ OBSERVATION ▒▒':<13}{RESET}")
            print(f"{data}{RESET}\n")
            print(f"{'─' * 40}STEP{'─' * 40}{RESET}\n")


class TinyAgent:
    """一个极简、模块化、面向教学的 Agent 框架。"""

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

        self.trajectory = Trajectory()

        # 组装包含所有组件的 System Prompt
        system_prompt = "You are a helpful assistant.\n\n"
        system_prompt += self.planner.prompt
        system_prompt += self.tools.prompt
        self.memory.add("system", system_prompt)

    def run(self, task: str, image_data: str = None) -> str:
        """在指定任务上运行 Agent。"""
        self.memory.add("user", task, image_data=image_data)
        self.trajectory.initialize(task)

        # *自主性（Autonomy）*循环
        for step in range(self.planner.max_steps):
            result = self._step()
            if result is not None:
                return result

        return "Max steps reached without completion."

    def _step(self) -> str | None:
        """执行单步循环。"""
        # THOUGHT（思考）：生成响应并写入记忆
        self.display("thinking")
        response = self.llm.generate(
            self.memory.get_messages(), tools=self.tools.schemas
        )
        self.memory.add(
            "assistant", response.content, tool_call=response.tool_call
        )
        self.display("response", response)

        # 解析工具调用
        response = self.planner.parse(response)
        response = self.tools.parse(response)

        # ANSWER（回答）：终止机制
        if self.tools.is_done(response):
            self.trajectory.add(response)
            return response.content

        return self._execute_action(response)

    def _execute_action(self, response: Response) -> None:
        """执行工具行动。"""

        # ACTION（行动）：执行工具
        self.display("tool_call", response)
        result = self.tools.execute(response)

        # OBSERVATION（观察结果）：将工具返回结果写入记忆并展示
        role, observation = self.tools.observation(result)
        self.memory.add(role, observation)
        self.trajectory.add(response, observation)
        self.display("observation", observation)

        return None


NAME = """
██████ ██ ███  ██ ██  ██   ▄████▄  ▄████  ██████ ███  ██ ██████
  ██   ██ ██ ▀▄██  ▀██▀    ██▄▄██ ██  ▄▄▄ ██▄▄   ██ ▀▄██   ██
  ██   ██ ██   ██   ██     ██  ██  ▀███▀  ██▄▄▄▄ ██   ██   ██
"""  # ANSI 紧凑字符画标题


def main():
    import shutil

    # 初始化 TinyAgent
    tools = NativeTools(requires_approval=["write_file", "execute_python"])
    tools.add_tool("read_file", read_file)
    tools.add_tool("list_files", list_files)
    tools.add_tool("write_file", write_file)
    tools.add_tool("execute_python", execute_python)
    agent = TinyAgent(
        llm=LLM(model="gemma4:e4b", think=True),
        memory=Memory(),
        tools=tools,
        planner=NativeReAct(),
        display=Display(),
    )

    print(f"\n{NAME}\n")

    while True:
        try:
            w = shutil.get_terminal_size().columns
            print(
                f"\033[48;5;237m \033[36m▎\033[97;1m >  {' ' * (w - 6)}\033[{w - 6}D",
                end="",
                flush=True,
            )
            query = input().strip()
            print("\033[0m")
        except (KeyboardInterrupt, EOFError):
            print("\033[0m", end="")
            break
        if not query or query.lower() in ("exit", "quit"):
            break
        try:
            agent.run(query)
        except Exception as e:
            print(f"ERROR: {e}\n")


what_we_built = ChapterOverview(
    [
        (
            "agent.py",
            "updated",
            "为 TinyAgent 集成 Display。",
        ),
        ("cli.py", "new", "在 CLI 中使用配备 Display 的新版 TinyAgent。"),
        (
            "display.py",
            "new",
            "新增 `Display` 类，用于格式化展示 Agent 的 THOUGHT、ACTION 与 OBSERVATION。",
        ),
        ("llm.py", None, ""),
        ("memory.py", None, ""),
        ("planning.py", None, ""),
        ("skills.py", None, ""),
        ("toolbox.py", "updated", "新增面向编程 Agent 的工具。"),
        ("tools.py", None, ""),
        ("trajectory.py", None, ""),
    ]
)


tinyagents_diff = DiffViewer(
    ch9.TinyAgent, TinyAgent, "ch9.TinyAgent", "ch10.TinyAgent"
)


display_annotated = CodeAnnotator(
    Display.__call__,
    annotations={
        5: "当 LLM 开始生成时，显示 `Thinking...`，提示用户 Agent 正在处理中。",
        9: "收到模型响应后，结束等待提示并展示提取出的 <b>THOUGHT</b>（思考）。",
        21: "将中间工具调用作为 <b>ACTION</b>（行动）打印出来，并继续推进循环。",
        26: "展示工具执行后返回的 <b>OBSERVATION</b>（观察结果）。",
    },
)

if __name__ == "__main__":
    main()
