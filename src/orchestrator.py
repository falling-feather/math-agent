"""龟兔赛跑式调度器：并行建模 → 评审 → 蒸馏 → 注入下一轮。"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .agents import CriticAgent, DistillerAgent, ModelerAgent
from .config import OrchestratorConfig
from .sandbox import run_code
from .state import Experience, ExperiencePool, ProblemSpec, RunReport, Solution


class Orchestrator:
    def __init__(
        self,
        problem: ProblemSpec,
        modelers: list[ModelerAgent],
        critic: CriticAgent,
        distiller: DistillerAgent,
        config: OrchestratorConfig | None = None,
    ):
        self.problem = problem
        self.modelers = modelers
        self.critic = critic
        self.distiller = distiller
        self.cfg = config or OrchestratorConfig()
        self.pool = ExperiencePool()
        self.history: list[Solution] = []
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(self.cfg.workdir) / ts
        self.run_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------

    def run(self) -> RunReport:
        best_per_iter: list[float] = []
        stop_reason = "reached_max_iterations"
        global_best: Solution | None = None  # 跨轮最佳

        for it in range(1, self.cfg.max_iterations + 1):
            print(f"\n{'=' * 60}\n[Iter {it}/{self.cfg.max_iterations}] 开始\n{'=' * 60}")
            iter_solutions = self._one_iteration(it)
            self.history.extend(iter_solutions)

            best = max((s.score or 0.0) for s in iter_solutions) if iter_solutions else 0.0
            best_per_iter.append(best)
            self._dump_iter(it, iter_solutions)

            iter_best_sol = max(iter_solutions, key=lambda s: s.score or -1, default=None)
            if iter_best_sol and (global_best is None or (iter_best_sol.score or 0) > (global_best.score or 0)):
                global_best = iter_best_sol
                print(f"[Iter {it}] 本轮最高分 = {best:.1f}  ☆ 创新全局最佳")
            else:
                print(f"[Iter {it}] 本轮最高分 = {best:.1f}  (未超过全局最佳 {(global_best.score if global_best else 0):.1f})")

            # 终止判据 1：达到目标
            if (global_best.score if global_best else 0) >= self.cfg.target_score:
                stop_reason = f"hit_target_score({global_best.score:.1f}>={self.cfg.target_score})"
                break

            # 终止判据 2：耐心耗尽
            if self._patience_exhausted(best_per_iter):
                stop_reason = f"no_improvement_for_{self.cfg.patience}_iters"
                break

            # 蒸馏：为下一轮准备经验（明确告知全局最佳应被保留）
            self.pool.distilled_summary = self.distiller.distill(
                self.history, global_best=global_best,
            )
            (self.run_dir / f"iter{it}_distilled.md").write_text(
                self.pool.distilled_summary, encoding="utf-8"
            )

        report = RunReport(
            iterations=len(best_per_iter),
            best_solution=global_best,
            history=self.history,
            stop_reason=stop_reason,
        )
        self._dump_report(report)
        return report

    # ------------------------------------------------------------------
    # 单轮：并行建模 → 顺序评审（带沙箱执行）
    # ------------------------------------------------------------------

    def _one_iteration(self, it: int) -> list[Solution]:
        # 并行让 N 个建模手出方案
        solutions: list[Solution] = []
        with ThreadPoolExecutor(max_workers=len(self.modelers)) as pool:
            futures = {
                pool.submit(
                    self._propose_safe,
                    m,
                    it,
                ): m
                for m in self.modelers
            }
            for fut in as_completed(futures):
                m = futures[fut]
                try:
                    solutions.append(fut.result())
                except Exception as e:
                    print(f"[Modeler {m.agent_id}] 失败：{e}")

        # 串行评审（避免 critic 模型并发限流）
        for sol in solutions:
            self._execute_and_review(sol)
            # 入经验池
            if sol.score is not None:
                self.pool.add(Experience(
                    iteration=it,
                    agent_id=sol.agent_id,
                    approach=sol.approach,
                    score=sol.score,
                    verdict=sol.verdict or "UNKNOWN",
                    summary=(sol.raw_response.get("one_line_conclusion") or "")[:200],
                ))
        return solutions

    def _propose_safe(self, modeler: ModelerAgent, it: int) -> Solution:
        return modeler.propose(
            self.problem,
            iteration=it,
            distilled_experience=self.pool.distilled_summary,
        )

    def _execute_and_review(self, sol: Solution) -> None:
        # 1) 沙箱执行
        if sol.code:
            exec_dir = self.run_dir / f"iter{sol.iteration}_{sol.agent_id}"
            exec_res = run_code(
                sol.code,
                timeout=self.cfg.sandbox_timeout_sec,
                workdir=str(exec_dir),
            )
            sol.exec_result = {
                "success": exec_res.success,
                "returncode": exec_res.returncode,
                "stdout_tail": exec_res.stdout[-2000:],
                "stderr_tail": exec_res.stderr[-2000:],
                "captured": exec_res.captured,
            }
        else:
            sol.exec_result = {"success": False, "stderr_tail": "no code provided"}

        # 2) Critic 评审
        try:
            review = self.critic.review(self.problem, sol)
            sol.critic_feedback = review
            sol.score = float(review.get("total", 0))
            sol.verdict = review.get("verdict", "REVISE")
        except Exception as e:
            print(f"[Critic] 评审失败 {sol.agent_id}: {e}")
            sol.score = 0.0
            sol.verdict = "REJECT"
            sol.critic_feedback = {"error": str(e)}

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------

    def _patience_exhausted(self, best_per_iter: list[float]) -> bool:
        if len(best_per_iter) <= self.cfg.patience:
            return False
        recent = best_per_iter[-(self.cfg.patience + 1):]
        return (max(recent) - recent[0]) < self.cfg.min_delta

    def _dump_iter(self, it: int, sols: list[Solution]) -> None:
        path = self.run_dir / f"iter{it}_solutions.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "agent_id": s.agent_id,
                        "approach": s.approach,
                        "iteration": s.iteration,
                        "score": s.score,
                        "verdict": s.verdict,
                        "raw_response": s.raw_response,
                        "exec_result": s.exec_result,
                        "critic_feedback": s.critic_feedback,
                    }
                    for s in sols
                ],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def _dump_report(self, report: RunReport) -> None:
        path = self.run_dir / "final_report.json"
        path.write_text(
            json.dumps(report.summary(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if report.best_solution:
            (self.run_dir / "best_solution.py").write_text(
                report.best_solution.code, encoding="utf-8"
            )
            (self.run_dir / "best_solution.json").write_text(
                json.dumps(report.best_solution.raw_response, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        print(f"\n[完成] 结果已保存至 {self.run_dir}")
