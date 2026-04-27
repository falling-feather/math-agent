"""共享状态：题目、方案、经验池。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ProblemSpec:
    """题目规格说明，由用户在 run.py 中填写。"""
    title: str
    description: str               # 完整题面
    data_description: str = ""     # 数据字段说明（如有）
    data_path: str | None = None   # 数据文件路径（沙箱可读）
    task_type_hint: str = "auto"   # regression / optimization / evaluation / mechanistic / combinatorial / auto
    extra_constraints: str = ""    # 额外约束，例如"必须用某算法"
    plan: dict | None = None       # Planner 输出的方向路线（iter1 之前填充）

@dataclass
class Solution:
    agent_id: str
    approach: str                  # optimization / statistical_ml / mechanistic
    iteration: int
    raw_response: dict             # 模型 JSON 原始输出
    code: str
    exec_result: dict | None = None
    score: float | None = None
    verdict: str | None = None     # PASS / REVISE / REJECT
    critic_feedback: dict | None = None


@dataclass
class Experience:
    iteration: int
    agent_id: str
    approach: str
    score: float
    verdict: str
    summary: str                   # 一句话摘要：做了什么


@dataclass
class ExperiencePool:
    successes: list[Experience] = field(default_factory=list)
    failures: list[Experience] = field(default_factory=list)
    distilled_summary: str = ""    # Distiller 输出的 markdown，会注入下一轮

    def add(self, exp: Experience, *, success_threshold: float = 70.0) -> None:
        if exp.score >= success_threshold:
            self.successes.append(exp)
        else:
            self.failures.append(exp)


@dataclass
class RunReport:
    iterations: int
    best_solution: Solution | None
    history: list[Solution]
    stop_reason: str
    total_tokens_estimate: int = 0  # 占位，后续可接 usage 统计

    def summary(self) -> dict[str, Any]:
        return {
            "iterations": self.iterations,
            "stop_reason": self.stop_reason,
            "best_score": self.best_solution.score if self.best_solution else None,
            "best_agent": self.best_solution.agent_id if self.best_solution else None,
            "best_approach": self.best_solution.approach if self.best_solution else None,
        }
