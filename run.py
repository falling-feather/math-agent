"""演示入口：解决一个示例回归问题。

用法：
    1. 复制 .env.example 为 .env 并填入 DEEPSEEK_API_KEY 等
    2. 在 PowerShell 中加载（或用 python-dotenv）：
       Get-Content .env | ForEach-Object { if ($_ -match '^([^#=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2]) } }
    3. & ".\.venv\Scripts\python.exe" run.py
"""
from __future__ import annotations

import os
import time
from pathlib import Path

# 简易 .env 加载（避免强依赖 python-dotenv）
def _load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

_load_dotenv()

from src.agents import CriticAgent, DistillerAgent, ModelerAgent, PaperWriterAgent, PlannerAgent
from src.config import OrchestratorConfig, list_available_models, resolve_role_binding
from src.llm_client import LLMClient
from src.orchestrator import Orchestrator, HOOK_CONTINUE, HOOK_STOP
from src.state import ProblemSpec


Team = tuple[
    PlannerAgent,
    list[ModelerAgent],
    CriticAgent,
    DistillerAgent,
    PaperWriterAgent,
]


def build_default_team() -> Team:
    """根据当前可用 API key 自动绑定角色并组装队伍（planner + 5 modelers + critic + distiller + paper）。"""
    avail = list_available_models()
    if not avail:
        raise RuntimeError(
            "未检测到任何可用的 API key。\n"
            "请在 .env 中至少配置 DEEPSEEK_API_KEY 或 ANTHROPIC_API_KEY。"
        )
    print("[启动] 可用模型: " + ", ".join(m.name for m in avail))

    bind = resolve_role_binding()
    print("[启动] 角色绑定:")
    for role, spec in bind.items():
        print(f"  - {role:15s} -> {spec.name} ({spec.model})")

    planner = PlannerAgent(LLMClient(bind["planner"]))
    modelers = [
        ModelerAgent("M1_optim", "optimization",     LLMClient(bind["modeler_optim"])),
        ModelerAgent("M2_stat",  "statistical_ml",   LLMClient(bind["modeler_stat"])),
        ModelerAgent("M3_mech",  "mechanistic",      LLMClient(bind["modeler_mech"])),
        ModelerAgent("M4_graph", "graph_simulation", LLMClient(bind["modeler_graph"])),
        ModelerAgent("M5_meta",  "metaheuristic",    LLMClient(bind["modeler_meta"])),
    ]
    critic = CriticAgent(LLMClient(bind["critic"]))
    distiller = DistillerAgent(LLMClient(bind["distiller"]))
    paper_writer = PaperWriterAgent(LLMClient(bind["paper_writer"]))
    return planner, modelers, critic, distiller, paper_writer


def demo_problem() -> ProblemSpec:
    return ProblemSpec(
        title="示例：人口增长建模",
        description=(
            "已知某国 2000-2023 年的人口数据（合成数据，由 logistic 增长加噪声生成）。\n"
            "请建立人口增长的数学模型，预测 2024-2030 年的人口走势，"
            "并讨论环境承载量 K 与增长率 r 的取值。\n"
            "要求：给出可解释的模型、参数估计与预测区间。"
        ),
        data_description=(
            "脚本中可直接用以下方式生成合成数据：\n"
            "```python\n"
            "import numpy as np\n"
            "np.random.seed(42)\n"
            "years = np.arange(2000, 2024)\n"
            "K_true, r_true, P0 = 1.5e9, 0.04, 1.27e9\n"
            "t = years - 2000\n"
            "P = K_true / (1 + (K_true/P0 - 1) * np.exp(-r_true * t))\n"
            "P = P + np.random.normal(0, 5e6, size=P.shape)\n"
            "```"
        ),
        task_type_hint="regression / mechanistic",
    )


def make_cli_review_hook(timeout_sec: int = 30):
    """CLI 人工干预：轮间提示是否中止，超时自动继续。Windows 上用 msvcrt。"""
    import sys
    try:
        import msvcrt  # type: ignore
    except ImportError:
        msvcrt = None  # 非 Windows

    def hook(it: int, status: dict) -> str:
        print(
            f"\n[人工复审] iter={it} 本轮最高={status['iter_best']:.1f} "
            f"全局最高={status['global_best']}\n"
            f"  按 [s] 提前终止；按任意键 或 {timeout_sec}s 超时 → 继续下一轮 ..."
        )
        if msvcrt is None:
            print("  [非 Windows 环境跳过交互]")
            return HOOK_CONTINUE
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch.lower() == "s":
                    print("  -> 接收到中止信号")
                    return HOOK_STOP
                else:
                    return HOOK_CONTINUE
            time.sleep(0.1)
        return HOOK_CONTINUE

    return hook


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-hil", action="store_true", help="禁用人工中期审查")
    parser.add_argument("--no-planner", action="store_true", help="禁用 Planner")
    parser.add_argument("--max-iter", type=int, default=3)
    parser.add_argument("--hil-timeout", type=int, default=20)
    args = parser.parse_args()

    problem = demo_problem()
    planner, modelers, critic, distiller, paper_writer = build_default_team()
    cfg = OrchestratorConfig(
        max_iterations=args.max_iter,
        target_score=85.0,
        patience=2,
        min_delta=2.0,
        sandbox_timeout_sec=45,
    )
    review_hook = None if args.no_hil else make_cli_review_hook(args.hil_timeout)
    orch = Orchestrator(
        problem, modelers, critic, distiller, cfg,
        planner=(None if args.no_planner else planner),
        review_hook=review_hook,
    )
    report = orch.run()
    print("\n=== 最终报告 ===")
    print(report.summary())

    # 论文生成
    if report.best_solution is not None:
        print("\n[论文] 正在生成 paper.md ...")
        try:
            paper_md = paper_writer.write(problem, report.best_solution, report.history)
            paper_path = orch.run_dir / "paper.md"
            paper_path.write_text(paper_md, encoding="utf-8")
            print(f"[论文] 已写入 {paper_path}")
        except Exception as e:
            print(f"[论文] 生成失败：{e}")


if __name__ == "__main__":
    main()
