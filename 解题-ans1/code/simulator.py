"""
离散事件仿真 (Discrete-Event Simulation, DES) —— 用于交叉验证
============================================================

给定 solver 求出的 Plan (每位救援者的访问序列)，本仿真按"沿边线性移动 +
房间停留 sweep_time"的物理过程逐秒推进，最终输出每位救援者的完工时间。

如果与 solver 的解析时间一致 (差 < 1 秒)，说明数学模型与求解过程实现一致；
该一致性即为 **交叉验证 #1**。

后续扩展：
  - 烟雾扩散 -> 行走速度衰减 (smoke_density(t) -> v_eff)
  - 通信延迟 -> 救援者收到任务的延后启动
  - 高优先房间 -> 最早期被分派
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Callable
import heapq
import math

from model import Building


def _dijkstra_with_pred(adj, src):
    dist = {n: math.inf for n in adj}; pred = {n: None for n in adj}
    dist[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd; pred[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, pred


def expand_route(b: Building, hi_route: List[str]) -> List[str]:
    """把"高层"路线 (start, room1, room2, ..., end) 展开成图上的物理节点序列。"""
    adj = {n: [] for n in b.nodes}
    for e in b.edges:
        adj[e.u].append((e.v, e.length)); adj[e.v].append((e.u, e.length))
    full = [hi_route[0]]
    for a, c in zip(hi_route[:-1], hi_route[1:]):
        _, pred = _dijkstra_with_pred(adj, a)
        # 反向回溯
        path = [c]
        while path[-1] != a:
            p = pred[path[-1]]
            if p is None:
                raise ValueError(f"no path {a}->{c}")
            path.append(p)
        path.reverse()
        full.extend(path[1:])
    return full


@dataclass
class SimResult:
    finish_times: List[float]
    makespan: float
    log: List[str]


def _edge_lengths(b: Building) -> Dict[Tuple[str, str], float]:
    out: Dict[Tuple[str, str], float] = {}
    for e in b.edges:
        out[(e.u, e.v)] = e.length
        out[(e.v, e.u)] = e.length
    return out


def _edge_kind(b: Building) -> Dict[Tuple[str, str], str]:
    out: Dict[Tuple[str, str], str] = {}
    for e in b.edges:
        out[(e.u, e.v)] = e.kind
        out[(e.v, e.u)] = e.kind
    return out


def simulate(b: Building,
             routes: List[List[str]],
             speed_map: Optional[Dict[str, float]] = None,
             smoke_speed_factor: Optional[Callable[[float, str], float]] = None,
             comm_delay: Optional[List[float]] = None,
             dt: float = 0.5) -> SimResult:
    """
    按等步长 dt 推进。

    smoke_speed_factor(t, edge_kind) -> 衰减系数 (0,1]，用于扩展模型；
    comm_delay[i] 给第 i 位救援者起步前的等待时间 (秒)。
    """
    if speed_map is None:
        speed_map = {"corridor": 1.4, "door": 1.2, "stair": 0.8}
    L = _edge_lengths(b)
    K = _edge_kind(b)
    sweep = {n.name: n.sweep_time for n in b.nodes.values()}
    n = len(routes)
    if comm_delay is None:
        comm_delay = [0.0] * n

    # 把高层路线展开为物理节点序列
    routes = [expand_route(b, r) for r in routes]

    # 每位救援者状态：(route_idx, dist_into_edge, sweep_left, finished?)
    state = []
    for r in routes:
        state.append({"i": 0, "edge_pos": 0.0, "sweep_left": 0.0, "done": False,
                      "elapsed": 0.0, "started": False})
    finish: List[float] = [math.inf] * n
    log: List[str] = []
    t = 0.0
    safety = 0
    while not all(s["done"] for s in state):
        safety += 1
        if safety > 10_000_000:
            raise RuntimeError("simulation safety break")
        for k, s in enumerate(state):
            if s["done"]:
                continue
            if not s["started"]:
                if t >= comm_delay[k]:
                    s["started"] = True
                else:
                    continue
            route = routes[k]
            # 房间停留
            if s["sweep_left"] > 0:
                s["sweep_left"] = max(0.0, s["sweep_left"] - dt)
                if s["sweep_left"] == 0:
                    log.append(f"t={t:.1f}s 救援者{k+1} 完成 {route[s['i']]} 清扫")
                continue
            # 已经在最后节点 ?
            if s["i"] >= len(route) - 1:
                s["done"] = True
                finish[k] = t
                log.append(f"t={t:.1f}s 救援者{k+1} 抵达终点 {route[-1]}")
                continue
            u, v = route[s["i"]], route[s["i"] + 1]
            kind = K.get((u, v), "corridor")
            base = speed_map.get(kind, 1.0)
            factor = smoke_speed_factor(t, kind) if smoke_speed_factor else 1.0
            v_eff = max(base * factor, 0.05)
            s["edge_pos"] += v_eff * dt
            length = L[(u, v)]
            if s["edge_pos"] >= length - 1e-9:
                s["edge_pos"] = 0.0
                s["i"] += 1
                arrived = route[s["i"]]
                if b.nodes[arrived].kind == "room" and sweep.get(arrived, 0) > 0:
                    s["sweep_left"] = sweep[arrived]
                    log.append(f"t={t:.1f}s 救援者{k+1} 进入 {arrived} 开始清扫")
        t += dt
    return SimResult(finish_times=finish, makespan=max(finish), log=log)
