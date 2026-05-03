"""
扩展模型 (烟雾蔓延 / 优先房间 / 通信延迟 / 救援者不足)
========================================================

提供 (a) 时变速度衰减 (烟雾) 函数，(b) 带"优先级软约束"的求解封装，
(c) 联合优化 + 仿真验证。
"""
from __future__ import annotations
from typing import Dict, List, Tuple, Optional
import math, copy

from model import Building
from solver import solve, evaluate_assignment, all_pairs_time
from simulator import simulate


# ----------------------------------------------------------------
# (a) 烟雾扩散：t 秒后能见度对走廊速度的衰减系数
#     v_eff = v_base * exp(-alpha · max(0, t - t_onset))
# ----------------------------------------------------------------
def smoke_factor_factory(alpha: float = 0.0015,
                         t_onset: float = 60.0,
                         floor_factor: float = 1.0):
    def f(t: float, edge_kind: str) -> float:
        if t < t_onset:
            return 1.0
        decay = math.exp(-alpha * (t - t_onset)) * floor_factor
        # 走廊烟雾比楼梯严重
        if edge_kind == "stair":
            decay = 0.5 + 0.5 * decay
        return max(decay, 0.25)   # 救援者佩戴 SCBA 不会完全停下
    return f


# ----------------------------------------------------------------
# (b) 高优先房间软约束：把高优先房间的有效 sweep_time 略微加大，
#     等价于"必须更早完成"的代价；同时加入一个"未完成时间罚"的目标。
# ----------------------------------------------------------------
def solve_with_priority(b: Building,
                        k_rescuers: int,
                        starts: Optional[List[str]] = None,
                        priority_penalty: float = 1.5):
    """
    将房间清扫节点的 sweep_time 按 priority 放大，再调用基础 solver；
    这样高优先房间会被排到前面 (因为推迟它代价更大)。
    """
    b2 = copy.deepcopy(b)
    for n in b2.nodes.values():
        if n.kind == "room" and n.priority > 1.0:
            n.sweep_time *= 1.0 + priority_penalty * (n.priority - 1.0)
    plan, D = solve(b2, k_rescuers, starts=starts, method="auto")
    return plan, D


# ----------------------------------------------------------------
# (c) 通信延迟联合验证
# ----------------------------------------------------------------
def evaluate_with_extensions(b: Building,
                             routes: List[List[str]],
                             alpha: float = 0.0015,
                             t_onset: float = 60.0,
                             comm_delay: Optional[List[float]] = None):
    sim = simulate(b, routes,
                   smoke_speed_factor=smoke_factor_factory(alpha, t_onset),
                   comm_delay=comm_delay)
    return sim
