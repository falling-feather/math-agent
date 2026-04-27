"""5 类 agent 的具体实现，全部走 LLMClient。"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .llm_client import LLMClient
from .state import ProblemSpec, Solution


PROMPTS_DIR = Path(__file__).parent / "prompts"
KB_DIR = Path(__file__).parent / "kb"


def _load_prompt(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.md"
    return path.read_text(encoding="utf-8")


def _load_kb(name: str = "cumcm") -> str:
    """加载知识库 markdown。丢失时返回空串，不障碍运行。"""
    path = KB_DIR / f"{name}.md"
    return path.read_text(encoding="utf-8") if path.exists() else ""


_KB_CUMCM = _load_kb("cumcm")


def _format_problem(problem: ProblemSpec) -> str:
    parts = [
        f"# 题目：{problem.title}",
        "",
        "## 题面",
        problem.description,
    ]
    if problem.data_description:
        parts += ["", "## 数据说明", problem.data_description]
    if problem.data_path:
        parts += ["", f"## 数据路径\n请在代码中读取：`{problem.data_path}`"]
    if problem.extra_constraints:
        parts += ["", "## 额外约束", problem.extra_constraints]
    if problem.task_type_hint and problem.task_type_hint != "auto":
        parts += ["", f"## 题型提示\n{problem.task_type_hint}"]
    if problem.plan:
        parts += [
            "",
            "## <PLAN> 顶层架构师制定的本轮主攻方向",
            "```json",
            json.dumps(problem.plan, ensure_ascii=False, indent=2),
            "```",
            "请在你的专长范围内，优先服务于 plan.focus_route_id；如你被点名为 focus主力，务必交出最高质量方案。",
        ]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Planner — 方向官（在 iter1 之前跑一次，输出题目分解 + 推荐路线）
# ---------------------------------------------------------------------------

class PlannerAgent:
    """\u9876\u5c42\u67b6\u6784\u5e08\uff1a\u4e3a\u5efa\u6a21\u624b\u51fa\u5de5\u524d\u7ed8\u5236\u8def\u7ebf\u56fe\u3002"""

    def __init__(self, client: LLMClient):
        self.client = client
        self.system = _load_prompt("planner")

    def plan(self, problem: ProblemSpec) -> dict:
        user_msg = (
            _format_problem(problem)
            + "\n\n请按系统提示输出严格 JSON 的方向规划。"
        )
        return self.client.chat_json(self.system, user_msg, temperature=0.4)


# ---------------------------------------------------------------------------
# Modeler
# ---------------------------------------------------------------------------

class ModelerAgent:
    APPROACH_PROMPTS = {
        "optimization":     "modeler_optim",
        "statistical_ml":   "modeler_stat",
        "mechanistic":      "modeler_mech",
        "graph_simulation": "modeler_graph",
        "metaheuristic":    "modeler_meta",
    }

    def __init__(self, agent_id: str, approach: str, client: LLMClient):
        if approach not in self.APPROACH_PROMPTS:
            raise ValueError(f"未知 approach: {approach}")
        self.agent_id = agent_id
        self.approach = approach
        self.client = client
        base = _load_prompt(self.APPROACH_PROMPTS[approach])
        # 知识库注入到 system 末尾
        if _KB_CUMCM:
            self.system = base + "\n\n---\n\n# 附录：数学建模速查知识库\n" + _KB_CUMCM
        else:
            self.system = base

    def propose(
        self,
        problem: ProblemSpec,
        *,
        iteration: int,
        distilled_experience: str = "",
    ) -> Solution:
        user_msg = _format_problem(problem)
        if distilled_experience:
            user_msg += "\n\n## <DISTILLED_EXPERIENCE>\n" + distilled_experience
        user_msg += "\n\n请严格按系统提示中规定的 JSON 格式输出。"

        raw = self.client.chat_json(self.system, user_msg)
        code = raw.get("code", "")
        return Solution(
            agent_id=self.agent_id,
            approach=self.approach,
            iteration=iteration,
            raw_response=raw,
            code=code,
        )


# ---------------------------------------------------------------------------
# Critic
# ---------------------------------------------------------------------------

class CriticAgent:
    def __init__(self, client: LLMClient):
        self.client = client
        self.system = _load_prompt("critic")

    def review(self, problem: ProblemSpec, solution: Solution) -> dict:
        exec_block = json.dumps(solution.exec_result or {}, ensure_ascii=False, indent=2)
        sol_block = json.dumps(solution.raw_response, ensure_ascii=False, indent=2)
        user_msg = (
            _format_problem(problem)
            + f"\n\n## 待评审方案 (agent={solution.agent_id}, approach={solution.approach})\n"
            + f"```json\n{sol_block}\n```\n"
            + f"\n## <EXEC_RESULT> 沙箱真实执行结果\n```json\n{exec_block}\n```\n"
            + "\n请严格按系统提示中的 JSON 格式输出评分。"
        )
        return self.client.chat_json(self.system, user_msg, temperature=0.2)


# ---------------------------------------------------------------------------
# Distiller
# ---------------------------------------------------------------------------

class DistillerAgent:
    def __init__(self, client: LLMClient):
        self.client = client
        self.system = _load_prompt("distiller")

    def distill(self, history: list[Solution], *, global_best: Solution | None = None) -> str:
        if not history:
            return ""
        digest = []
        for s in history:
            digest.append({
                "iteration": s.iteration,
                "agent_id": s.agent_id,
                "approach": s.approach,
                "score": s.score,
                "verdict": s.verdict,
                "critic_feedback": s.critic_feedback,
                "exec_summary": (s.exec_result or {}).get("captured")
                                if s.exec_result else None,
            })
        best_block = ""
        if global_best is not None:
            best_block = (
                f"\n## 当前全局最佳（iter={global_best.iteration}, "
                f"agent={global_best.agent_id}, score={global_best.score}）\n"
                "**下一轮必须保留或超过此分数**，请在经验摘要中明确指出本方案的关键优点，"
                "并把它作为后续建模手的强基线。\n"
                f"```json\n{json.dumps(global_best.raw_response, ensure_ascii=False, indent=2)[:3000]}\n```\n"
            )
        user_msg = (
            "以下是历史方案与评审记录（JSON）：\n"
            f"```json\n{json.dumps(digest, ensure_ascii=False, indent=2)}\n```\n"
            + best_block
            + "\n请按系统提示输出 Markdown 经验摘要。"
        )
        # Distiller 只输出 Markdown 文本，不强制 JSON
        return self.client.chat(self.system, user_msg, temperature=0.3)


# ---------------------------------------------------------------------------
# Paper Writer
# ---------------------------------------------------------------------------

class PaperWriterAgent:
    """根据最佳方案撰写竞赛风格论文（Markdown + LaTeX）。"""

    def __init__(self, client: LLMClient):
        self.client = client
        self.system = _load_prompt("paper_writer")

    def write(
        self,
        problem: ProblemSpec,
        best: Solution,
        history: list[Solution] | None = None,
    ) -> str:
        # 历史方案做精简，避免 prompt 爆炸
        history_digest = []
        for s in (history or []):
            history_digest.append({
                "iteration": s.iteration,
                "agent_id": s.agent_id,
                "approach": s.approach,
                "score": s.score,
                "verdict": s.verdict,
            })
        best_block = json.dumps(best.raw_response, ensure_ascii=False, indent=2)
        exec_block = json.dumps(best.exec_result or {}, ensure_ascii=False, indent=2)
        critic_block = json.dumps(best.critic_feedback or {}, ensure_ascii=False, indent=2)
        user_msg = (
            _format_problem(problem)
            + "\n\n## <BEST_SOLUTION> 全局最佳方案 (JSON)\n```json\n" + best_block[:6000] + "\n```\n"
            + "\n## <EXEC_RESULT> 沙箱执行结果 (JSON)\n```json\n" + exec_block[:3000] + "\n```\n"
            + "\n## <CRITIC_FEEDBACK> 评审意见 (JSON)\n```json\n" + critic_block[:2000] + "\n```\n"
            + "\n## <HISTORY_DIGEST> 历史方案摘要\n```json\n"
            + json.dumps(history_digest, ensure_ascii=False, indent=2) + "\n```\n"
            + "\n现在请按系统提示输出完整 Markdown 论文初稿。"
        )
        return self.client.chat(self.system, user_msg, temperature=0.4)
