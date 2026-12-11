"""
第 7 章快照：Agent 自动化评估器（Evaluator & Benchmark）—— 支持精确匹配、程序化校验与 LLM-as-a-Judge 评分。
"""

from dataclasses import dataclass
from typing import Callable

from illustrated_agents.utils import ChapterOverview

# 评分器（Scorer）的类型注解
##  (prediction: str, example: dict) -> bool
Scorer = Callable[[str, dict], bool]


@dataclass
class Benchmark:
    name: str
    examples: list[dict]
    scorer: Callable


class Evaluator:
    """在 Benchmark 上运行 TinyAgent 并汇总评估结果。"""

    def __init__(self, create_agent: Callable):
        """传入用于创建新 Agent 实例的工厂函数进行初始化。"""
        self.create_agent = create_agent

    def run(self, benchmark: Benchmark) -> dict:
        """在基准测试的各个样本上运行 Agent 并对结果打分。"""

        # 逐一运行每个样本并收集结果
        results = []
        for example in benchmark.examples:
            agent = self.create_agent()
            prediction = agent.run(example["task"]) or ""
            passed = benchmark.scorer(prediction, example)
            results.append(
                {
                    "prediction": prediction,
                    "passed": passed,
                }
            )

        # 计算总体通过率
        if results:
            pass_rate = sum(result["passed"] for result in results) / len(results)
        else:
            pass_rate = 0.0

        # 返回详细结果与总体通过率
        return {
            "name": benchmark.name,
            "pass_rate": pass_rate,
            "results": results,
        }


what_we_built = ChapterOverview(
    [
        ("agent.py", None, ""),
        (
            "evaluator.py",
            "new",
            "Run a `TinyAgent` over a `Benchmark` suite and score outcomes.",
        ),
        ("llm.py", None, ""),
        ("memory.py", None, ""),
        ("planning.py", None, ""),
        ("toolbox.py", None, ""),
        ("tools.py", None, ""),
        ("trajectory.py", None, ""),
    ]
)
