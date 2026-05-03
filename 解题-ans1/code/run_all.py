"""
跑通三个场景，输出 results/ 下的图、表和 JSON。
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from model import scenario_basic, scenario_school, scenario_complex
from solver import solve, best_starts, all_pairs_time
from simulator import simulate
from extensions import (smoke_factor_factory, solve_with_priority,
                        evaluate_with_extensions)
from visualize import plot_building_with_routes, plot_timeline, plot_k_curve

OUT = ROOT.parent / "results"
OUT.mkdir(exist_ok=True)


def dump(d: dict, name: str) -> None:
    with open(OUT / name, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)


def cross_validate(b, plan, label: str) -> dict:
    """对 solver 解析出的 makespan 用离散仿真复核。"""
    sim = simulate(b, plan.routes, dt=0.1)
    diff = abs(sim.makespan - plan.makespan)
    print(f"  [{label}] solver={plan.makespan:.2f}s  sim={sim.makespan:.2f}s  Δ={diff:.2f}s")
    return {"solver_makespan": round(plan.makespan, 2),
            "sim_makespan": round(sim.makespan, 2),
            "abs_diff": round(diff, 2),
            "agree": diff < 2.0}


def run_scenario_a():
    print("\n=== 场景 A：基础办公楼 ===")
    b = scenario_basic()
    # ---- 主结果：K=2 ----
    plan, _ = solve(b, k_rescuers=2, starts=["E1", "E2"], method="exact")
    print("K=2 (E1+E2) 最短清扫时间:", plan.makespan, "s")
    cv = cross_validate(b, plan, "A K=2")
    plot_building_with_routes(
        b, plan.routes, "场景 A：2 名救援者最优清扫路径", str(OUT / "A_routes_K2.png"))
    plot_timeline(plan.times, [f"救援者{i+1}" for i in range(2)],
                  "场景 A：救援者完工时间", str(OUT / "A_timeline_K2.png"))

    # ---- K 灵敏度分析 ----
    ks, mks, plans = [], [], {}
    for K in (1, 2, 3, 4):
        plan_k, starts_k = best_starts(b, K, method="exact")
        ks.append(K); mks.append(plan_k.makespan)
        plans[K] = {"starts": starts_k, "plan": plan_k.to_dict()}
        print(f"  K={K}  最优起始 {starts_k}  makespan={plan_k.makespan:.2f}s")
    plot_k_curve(ks, mks, "场景 A：救援者数量 vs 最短清扫时间",
                 str(OUT / "A_k_curve.png"))
    dump({"K_sensitivity": plans, "cross_validation": cv}, "scenario_A.json")
    return b, plan


def run_scenario_b():
    print("\n=== 场景 B：3 层教学楼 ===")
    b = scenario_school(floors=3, rooms_per_floor=8)
    print(f"  房间数={len(b.rooms)}, 出口数={len(b.exits)}")

    results = {}
    for K in (3, 4, 6):
        plan, _ = solve(b, k_rescuers=K, method="sa")
        results[K] = {"makespan": round(plan.makespan, 2),
                      "times": [round(t, 2) for t in plan.times]}
        print(f"  K={K}  makespan={plan.makespan:.2f}s  各人={results[K]['times']}")
        if K == 4:
            plot_building_with_routes(
                b, plan.routes, "场景 B：4 名救援者清扫路径",
                str(OUT / "B_routes_K4.png"))
            plot_timeline(plan.times, [f"救援者{i+1}" for i in range(K)],
                          "场景 B：救援者完工时间 (K=4)",
                          str(OUT / "B_timeline_K4.png"))
            best_plan = plan
    cv = cross_validate(b, best_plan, "B K=4")
    dump({"K_sensitivity": results, "cross_validation": cv}, "scenario_B.json")
    return b, best_plan


def run_scenario_c():
    print("\n=== 场景 C：多功能综合体 ===")
    b = scenario_complex()
    print(f"  房间数={len(b.rooms)}, 出口数={len(b.exits)}")

    plan, _ = solve(b, k_rescuers=3, method="auto")
    print(f"  K=3  makespan={plan.makespan:.2f}s")
    plot_building_with_routes(
        b, plan.routes, "场景 C：3 名救援者基线路径 (无烟雾, 无优先约束)",
        str(OUT / "C_routes_baseline.png"))
    plot_timeline(plan.times, [f"救援者{i+1}" for i in range(3)],
                  "场景 C：基线 (K=3) 完工时间", str(OUT / "C_timeline_baseline.png"))
    cv0 = cross_validate(b, plan, "C baseline")

    # ---- 扩展 1：烟雾蔓延 (60s 后能见度衰减) ----
    sim_smoke = evaluate_with_extensions(
        b, plan.routes, alpha=0.0025, t_onset=60.0)
    print(f"  烟雾蔓延后实际 makespan={sim_smoke.makespan:.2f}s "
          f"(基线 {plan.makespan:.2f}s)")

    # ---- 扩展 2：高优先房间 (托育室 R8 + 礼堂 R5) ----
    plan_pri, _ = solve_with_priority(b, k_rescuers=3, priority_penalty=2.0)
    print(f"  含优先级时 makespan={plan_pri.makespan:.2f}s")
    plot_building_with_routes(
        b, plan_pri.routes,
        "场景 C：考虑高优先房间 (托育室/礼堂) 的清扫路径",
        str(OUT / "C_routes_priority.png"))

    # ---- 扩展 3：通信延迟 (救援者 2 收到指令晚 30s) ----
    sim_delay = evaluate_with_extensions(
        b, plan.routes, alpha=0.0, t_onset=1e9, comm_delay=[0, 30, 0])
    print(f"  通信延迟 30s -> makespan={sim_delay.makespan:.2f}s")

    dump({"baseline": plan.to_dict(),
          "cross_validation": cv0,
          "with_smoke": {"makespan": round(sim_smoke.makespan, 2)},
          "with_priority": plan_pri.to_dict(),
          "comm_delay_30s": {"makespan": round(sim_delay.makespan, 2)}},
         "scenario_C.json")
    return b, plan


if __name__ == "__main__":
    t0 = time.time()
    run_scenario_a()
    run_scenario_b()
    run_scenario_c()
    print(f"\n总耗时 {time.time()-t0:.1f}s. 结果已写入 {OUT}")
