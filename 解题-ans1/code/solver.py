"""
求解器：最短全清扫时间 (Min-Max k-Postman / Multi-Depot Open VRP)
=================================================================

将"清扫"形式化为一个 **最小化最大完工时间 (makespan)** 的多旅行者问题：

  - K 个救援者，第 k 个救援者从指定起始出口 s_k 出发；
  - 每个房间 r∈R 至少由其中一个救援者**访问 + 停留 sweep_time(r)**；
  - 路径在带权图 G=(V,E) 上行走，行走速度为 v_walk；
  - 救援者在完成最后一个房间后必须撤回到任意出口 (开放路径变体；
    若题目要求闭路，可把终止出口固定);
  - 目标 min  max_k  T_k，其中
        T_k = (k 号沿路径的总行走时间) + Σ_{room∈route_k} sweep_time(room)

由于本题房间数 ≤ ~25，采用两段式求解：
  1) **精确法 / 暴力 + 局部最优**：枚举 (或随机搜索) 房间到救援者的分配，
     对每一份分配解小规模 TSP-Path (Held-Karp 位掩码 DP, |R_k|≤12 时秒级);
  2) **启发式**：模拟退火 (SA) 在分配 + 顺序联合解空间上搜索，与暴力法
     交叉验证。

最终输出每个救援者的访问序列、行走/清扫时间以及全局 makespan。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Iterable, Optional
import heapq
import itertools
import math
import random

from model import Building


# ============================================================
# 1. 最短路：Dijkstra (多源调用) -> 完整距离矩阵
# ============================================================
def dijkstra(adj: Dict[str, List[Tuple[str, float]]],
             src: str) -> Dict[str, float]:
    dist = {n: math.inf for n in adj}
    dist[src] = 0.0
    pq: List[Tuple[float, str]] = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def all_pairs_time(b: Building, speed_map: Dict[str, float]) -> Dict[Tuple[str, str], float]:
    """
    返回 (u, v) -> 行走时间。speed_map 给出按 edge.kind 不同的速度。
    """
    adj_time: Dict[str, List[Tuple[str, float]]] = {n: [] for n in b.nodes}
    for e in b.edges:
        t = e.length / speed_map.get(e.kind, speed_map.get("corridor", 1.0))
        adj_time[e.u].append((e.v, t))
        adj_time[e.v].append((e.u, t))
    out: Dict[Tuple[str, str], float] = {}
    for s in b.nodes:
        for t, d in dijkstra(adj_time, s).items():
            out[(s, t)] = d
    return out


# ============================================================
# 2. 单救援者最优访问序列：Held-Karp 位掩码 DP
# ============================================================
def hk_open_path(start: str, room_ids: List[str], end_set: List[str],
                 D: Dict[Tuple[str, str], float],
                 sweep: Dict[str, float]) -> Tuple[float, List[str]]:
    """
    给定起点 start, 必须访问的 room_ids 集合, 终点必须落在 end_set 中,
    返回最短 (走时 + 清扫时间) 与对应的访问序列 (含起点终点)。

    时间复杂度 O(n^2 · 2^n), n=|room_ids|；n ≤ ~16 可用。
    """
    n = len(room_ids)
    if n == 0:
        # 直接走到最近出口 (或停在原地若 start 已是出口)
        best_e = min(end_set, key=lambda e: D[(start, e)])
        return D[(start, best_e)], [start, best_e]

    # dp[(mask, i)] = (cost, prev_state); 表示已访问 mask 且最后停在 room_ids[i]
    INF = math.inf
    dp: Dict[Tuple[int, int], Tuple[float, Optional[Tuple[int, int]]]] = {}
    for i, r in enumerate(room_ids):
        dp[(1 << i, i)] = (D[(start, r)] + sweep[r], None)

    full = (1 << n) - 1
    for mask in range(1, full + 1):
        for i in range(n):
            if not (mask & (1 << i)):
                continue
            if (mask, i) not in dp:
                continue
            cur_cost, _ = dp[(mask, i)]
            for j in range(n):
                if mask & (1 << j):
                    continue
                new_mask = mask | (1 << j)
                new_cost = cur_cost + D[(room_ids[i], room_ids[j])] + sweep[room_ids[j]]
                if new_cost < dp.get((new_mask, j), (INF, None))[0]:
                    dp[(new_mask, j)] = (new_cost, (mask, i))

    best = (INF, -1, "")
    for i, r in enumerate(room_ids):
        if (full, i) not in dp:
            continue
        cur_cost, _ = dp[(full, i)]
        for e in end_set:
            tot = cur_cost + D[(r, e)]
            if tot < best[0]:
                best = (tot, i, e)
    cost, last_i, end_node = best
    # 回溯
    seq_rooms: List[str] = []
    mask, i = full, last_i
    while True:
        seq_rooms.append(room_ids[i])
        prev = dp[(mask, i)][1]
        if prev is None:
            break
        mask, i = prev
    seq_rooms.reverse()
    return cost, [start] + seq_rooms + [end_node]


# ============================================================
# 3. 评估一份"分配"
# ============================================================
@dataclass
class Plan:
    starts: List[str]              # 每位救援者起点 (出口/楼梯)
    routes: List[List[str]]        # 每位救援者完整路径节点序列
    times:  List[float]            # 每位完成时间
    makespan: float

    def to_dict(self) -> dict:
        return {
            "starts": self.starts,
            "routes": self.routes,
            "times": [round(t, 2) for t in self.times],
            "makespan": round(self.makespan, 2),
        }


def evaluate_assignment(starts: List[str],
                        groups: List[List[str]],
                        end_set: List[str],
                        D: Dict[Tuple[str, str], float],
                        sweep: Dict[str, float]) -> Plan:
    routes, times = [], []
    for s, g in zip(starts, groups):
        t, route = hk_open_path(s, g, end_set, D, sweep)
        routes.append(route); times.append(t)
    return Plan(starts=list(starts), routes=routes, times=times,
                makespan=max(times) if times else 0.0)


# ============================================================
# 4. 暴力枚举 (房间数较少时给出全局最优分配)
# ============================================================
def exact_min_max(starts: List[str],
                  rooms: List[str],
                  end_set: List[str],
                  D: Dict[Tuple[str, str], float],
                  sweep: Dict[str, float]) -> Plan:
    """枚举所有把 rooms 划分到 K 个救援者的方案 (允许空集)。"""
    K = len(starts)
    best: Optional[Plan] = None
    for assign in itertools.product(range(K), repeat=len(rooms)):
        groups: List[List[str]] = [[] for _ in range(K)]
        for r, k in zip(rooms, assign):
            groups[k].append(r)
        plan = evaluate_assignment(starts, groups, end_set, D, sweep)
        if best is None or plan.makespan < best.makespan:
            best = plan
    assert best is not None
    return best


# ============================================================
# 5. 模拟退火 (大规模情况下的启发式)
# ============================================================
def sa_min_max(starts: List[str],
               rooms: List[str],
               end_set: List[str],
               D: Dict[Tuple[str, str], float],
               sweep: Dict[str, float],
               iters: int = 8000,
               seed: int = 7) -> Plan:
    rng = random.Random(seed)
    K = len(starts)
    # 初始解：贪心按"距起点距离"分配
    init_groups: List[List[str]] = [[] for _ in range(K)]
    for r in rooms:
        k = min(range(K), key=lambda kk: D[(starts[kk], r)] + sum(
            sweep[x] for x in init_groups[kk]))
        init_groups[k].append(r)
    cur_plan = evaluate_assignment(starts, init_groups, end_set, D, sweep)
    best_plan = cur_plan

    def neighbour(groups: List[List[str]]) -> List[List[str]]:
        new = [list(g) for g in groups]
        move = rng.random()
        # 选一间房
        non_empty = [i for i, g in enumerate(new) if g]
        i = rng.choice(non_empty)
        r = rng.choice(new[i])
        new[i].remove(r)
        if move < 0.5:        # 迁移到另一组
            j = rng.choice([k for k in range(K) if k != i])
            new[j].append(r)
        else:                 # 与另一组某房交换
            j = rng.choice(range(K))
            if new[j]:
                r2 = rng.choice(new[j])
                new[j].remove(r2)
                new[i].append(r2)
            new[j].append(r)
        return new

    T0, Tend = 30.0, 0.5
    cur_groups = init_groups
    for step in range(iters):
        T = T0 * (Tend / T0) ** (step / max(iters - 1, 1))
        cand_groups = neighbour(cur_groups)
        cand_plan = evaluate_assignment(starts, cand_groups, end_set, D, sweep)
        d = cand_plan.makespan - cur_plan.makespan
        if d < 0 or rng.random() < math.exp(-d / max(T, 1e-6)):
            cur_groups, cur_plan = cand_groups, cand_plan
            if cand_plan.makespan < best_plan.makespan:
                best_plan = cand_plan
    return best_plan


# ============================================================
# 6. 顶层 API：根据建筑 + 救援者数量 + 起始出口 求解
# ============================================================
def solve(building: Building,
          k_rescuers: int,
          starts: Optional[List[str]] = None,
          method: str = "auto",
          speed_map: Optional[Dict[str, float]] = None,
          end_set: Optional[List[str]] = None) -> Tuple[Plan, Dict[Tuple[str, str], float]]:
    """
    method:
      - "exact"  暴力 (rooms ≤ ~12 时可行)
      - "sa"     模拟退火
      - "auto"   |R| ≤ 10 用 exact，否则 SA
    """
    if speed_map is None:
        speed_map = {"corridor": 1.4, "door": 1.2, "stair": 0.8}
    D = all_pairs_time(building, speed_map)
    sweep = {n.name: n.sweep_time for n in building.nodes.values()}
    rooms = list(building.rooms)
    if starts is None:
        # 缺省：救援者均匀分配在出口上 (循环)
        exits = list(building.exits)
        starts = [exits[i % len(exits)] for i in range(k_rescuers)]
    if end_set is None:
        end_set = list(building.exits)

    if method == "auto":
        method = "exact" if (len(rooms) ** k_rescuers <= 5_000_000) else "sa"

    if method == "exact":
        plan = exact_min_max(starts, rooms, end_set, D, sweep)
    else:
        plan = sa_min_max(starts, rooms, end_set, D, sweep)
    return plan, D


# ============================================================
# 7. 起始出口的最优选择 (brute force on small K)
# ============================================================
def best_starts(building: Building, k_rescuers: int,
                method: str = "auto", **kwargs) -> Tuple[Plan, List[str]]:
    """枚举所有"哪些出口配几位救援者"组合 (允许重复)，返回最佳。"""
    exits = list(building.exits)
    best: Optional[Plan] = None
    best_starts: List[str] = []
    # combinations_with_replacement 保留顺序冗余但用于救援者集合 ok
    for combo in itertools.combinations_with_replacement(exits, k_rescuers):
        plan, _ = solve(building, k_rescuers, starts=list(combo), method=method, **kwargs)
        if best is None or plan.makespan < best.makespan:
            best, best_starts = plan, list(combo)
    assert best is not None
    return best, best_starts
