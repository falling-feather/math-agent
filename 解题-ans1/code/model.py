"""
建筑清扫模型 —— 图与场景定义
=================================
将多层建筑抽象为一张带权无向图：
- 节点：出口 (E*)、楼梯 (S*)、走廊节点/门口 (J*)、房间 (R*)
- 边权：直线行走时间 (距离 / 速度)
- 房间节点带 sweep_time（清扫验证耗时，含进出门 + 目视检查）
- 房间节点带 priority（高风险优先权重，1.0 普通 / 1.5 优先 / 2.0 极优先）

求解器把"清扫一个房间"建模为：必须有某个救援者**到达**该房间节点
并产生 sweep_time 的停留时间。救援者可在任意时刻穿越任意走廊节点。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import math


@dataclass
class Node:
    name: str
    kind: str          # 'exit' | 'stair' | 'junction' | 'room'
    pos: Tuple[float, float, int]   # (x, y, floor) —— 仅供绘图/直觉
    sweep_time: float = 0.0         # 清扫该节点所需停留时间 (秒)，仅 room 非零
    priority: float = 1.0           # 风险优先权重 (用于扩展模型)
    occupants: int = 0              # 名义占用人数 (用于扩展场景叙述)
    label: str = ""                 # 房间用途说明


@dataclass
class Edge:
    u: str
    v: str
    length: float        # 米
    kind: str = "corridor"   # 'corridor' | 'stair' | 'door'

    def time(self, speed: float) -> float:
        return self.length / max(speed, 1e-6)


@dataclass
class Building:
    name: str
    nodes: Dict[str, Node] = field(default_factory=dict)
    edges: List[Edge] = field(default_factory=list)
    exits: List[str] = field(default_factory=list)
    rooms: List[str] = field(default_factory=list)

    # ----- 构造工具 -----
    def add(self, n: Node) -> None:
        self.nodes[n.name] = n
        if n.kind == "exit":
            self.exits.append(n.name)
        elif n.kind == "room":
            self.rooms.append(n.name)

    def connect(self, u: str, v: str, length: float, kind: str = "corridor") -> None:
        self.edges.append(Edge(u, v, length, kind))

    # ----- 派生信息 -----
    def adjacency(self) -> Dict[str, List[Tuple[str, float]]]:
        adj: Dict[str, List[Tuple[str, float]]] = {n: [] for n in self.nodes}
        for e in self.edges:
            adj[e.u].append((e.v, e.length))
            adj[e.v].append((e.u, e.length))
        return adj


# ============================================================
# 场景 A —— 基础场景 (题目图 1)
# ============================================================
def scenario_basic(corridor_len: float = 30.0,
                   door_offset: float = 1.0,
                   sweep_time: float = 20.0) -> Building:
    """
    单层办公楼：走廊贯通，南北各 3 间办公室，两端各 1 个出口。

    走廊总长 corridor_len 米，3 个门口节点等距分布。
    每间办公室与门口距离 door_offset 米 (近似从门到房间中心 + 房间内绕行)。
    每间房间清扫验证用时 sweep_time 秒。
    """
    b = Building(name="Scenario-A 单层办公楼")
    # 走廊关键节点 (左 -> 右)
    xs = [corridor_len * (i + 1) / 4 for i in range(3)]   # J1 J2 J3 等距
    b.add(Node("E1", "exit", (0.0, 0.0, 1), label="左出口"))
    for i, x in enumerate(xs, 1):
        b.add(Node(f"J{i}", "junction", (x, 0.0, 1)))
    b.add(Node("E2", "exit", (corridor_len, 0.0, 1), label="右出口"))
    # 房间：北侧 R1 R2 R3，南侧 R4 R5 R6
    for i, x in enumerate(xs, 1):
        b.add(Node(f"R{i}", "room", (x, 5.0, 1),
                   sweep_time=sweep_time, occupants=4, label=f"办公室 N{i}"))
        b.add(Node(f"R{i+3}", "room", (x, -5.0, 1),
                   sweep_time=sweep_time, occupants=4, label=f"办公室 S{i}"))
    # 走廊连边
    b.connect("E1", "J1", xs[0])
    b.connect("J1", "J2", xs[1] - xs[0])
    b.connect("J2", "J3", xs[2] - xs[1])
    b.connect("J3", "E2", corridor_len - xs[2])
    # 房间-门连边
    for i in range(1, 4):
        b.connect(f"J{i}", f"R{i}",   door_offset, kind="door")
        b.connect(f"J{i}", f"R{i+3}", door_offset, kind="door")
    return b


# ============================================================
# 场景 B —— 三层教学楼 (中等规模)
# ============================================================
def scenario_school(floors: int = 3,
                    rooms_per_floor: int = 8,
                    sweep_time: float = 25.0) -> Building:
    """
    每层一条直走廊，两端各 1 个出口/楼梯。
    每层 rooms_per_floor 间房 (南北各半)，1 楼有出口，2/3 楼通过楼梯连接。
    """
    b = Building(name=f"Scenario-B {floors} 层教学楼")
    corridor_len = 40.0
    door_offset = 1.0
    n_doors = rooms_per_floor // 2
    door_xs = [corridor_len * (i + 1) / (n_doors + 1) for i in range(n_doors)]

    for f in range(1, floors + 1):
        # 楼层走廊端点
        left = f"S{f}L"   # 楼梯/出口节点
        right = f"S{f}R"
        if f == 1:
            b.add(Node(left, "exit", (0.0, 0.0, f), label=f"F{f} 左出口"))
            b.add(Node(right, "exit", (corridor_len, 0.0, f), label=f"F{f} 右出口"))
        else:
            b.add(Node(left, "stair", (0.0, 0.0, f)))
            b.add(Node(right, "stair", (corridor_len, 0.0, f)))
        # 走廊门节点
        for k, x in enumerate(door_xs, 1):
            b.add(Node(f"J{f}_{k}", "junction", (x, 0.0, f)))
        # 房间
        for k, x in enumerate(door_xs, 1):
            occ_n = 30 if f <= 2 else 25       # 教室人数
            occ_s = 30 if f <= 2 else 25
            b.add(Node(f"R{f}_{k}N", "room", (x, 5.0, f),
                       sweep_time=sweep_time, occupants=occ_n,
                       label=f"F{f} 北教室 {k}"))
            b.add(Node(f"R{f}_{k}S", "room", (x, -5.0, f),
                       sweep_time=sweep_time, occupants=occ_s,
                       label=f"F{f} 南教室 {k}"))
        # 走廊连边
        prev = left
        for k, x in enumerate(door_xs, 1):
            cur = f"J{f}_{k}"
            prev_x = 0.0 if k == 1 else door_xs[k - 2]
            b.connect(prev, cur, x - prev_x)
            b.connect(cur, f"R{f}_{k}N", door_offset, kind="door")
            b.connect(cur, f"R{f}_{k}S", door_offset, kind="door")
            prev = cur
        b.connect(prev, right, corridor_len - door_xs[-1])

    # 楼梯：每段楼梯长度按 5 m 等效水平距离 (爬楼速度更慢通过 traversal_speed 模型)
    for f in range(1, floors):
        b.connect(f"S{f}L", f"S{f+1}L", 5.0, kind="stair")
        b.connect(f"S{f}R", f"S{f+1}R", 5.0, kind="stair")

    # 标记 1 楼托管室与图书馆 (高优先)
    if floors >= 1 and rooms_per_floor >= 4:
        b.nodes["R1_1N"].priority = 2.0
        b.nodes["R1_1N"].label = "F1 托育室 (高优先)"
        b.nodes["R1_1N"].occupants = 18
    return b


# ============================================================
# 场景 C —— 多功能综合体 (含托育室、礼堂、库房、非标准布局)
# ============================================================
def scenario_complex(sweep_room: float = 25.0,
                     sweep_hall: float = 60.0,
                     sweep_storage: float = 40.0) -> Building:
    """
    1 层平面，呈"日"字形：东西两条走廊由南北两条走廊连接，构成回路。
    含 1 个礼堂 (大空间)、1 个托育室 (高优先)、1 个仓库 (无人但需排查)、
    若干办公室 / 教室。
    """
    b = Building(name="Scenario-C 多功能综合体")
    door_offset = 1.5
    # 走廊网格：(x, y) 见下；构造 4 个角节点 + 4 个 T 字节点
    grid = {
        "C1": (0, 0), "C2": (15, 0), "C3": (30, 0), "C4": (45, 0),
        "C5": (0, 12), "C6": (15, 12), "C7": (30, 12), "C8": (45, 12),
    }
    for n, (x, y) in grid.items():
        b.add(Node(n, "junction", (float(x), float(y), 1)))
    # 出口：3 个 (北 + 西 + 东)
    b.add(Node("E_W", "exit", (-2.0, 6.0, 1), label="西出口"))
    b.add(Node("E_E", "exit", (47.0, 6.0, 1), label="东出口"))
    b.add(Node("E_N", "exit", (22.5, 14.0, 1), label="北主出口"))
    # 走廊连边 (回路)
    b.connect("C1", "C2", 15); b.connect("C2", "C3", 15); b.connect("C3", "C4", 15)
    b.connect("C5", "C6", 15); b.connect("C6", "C7", 15); b.connect("C7", "C8", 15)
    b.connect("C1", "C5", 12); b.connect("C2", "C6", 12)
    b.connect("C3", "C7", 12); b.connect("C4", "C8", 12)
    # 出口接入
    b.connect("E_W", "C1", 4); b.connect("E_W", "C5", 4)
    b.connect("E_E", "C4", 4); b.connect("E_E", "C8", 4)
    b.connect("E_N", "C6", 4); b.connect("E_N", "C7", 4)

    # 房间布局：南排 4 间办公室 (R1..R4)，北排 4 间 (R5..R8)
    rooms_spec = [
        ("R1", "C1", "C2", -5, 25.0, 6, 1.0, "办公室 1"),
        ("R2", "C2", "C3", -5, 25.0, 6, 1.0, "办公室 2"),
        ("R3", "C3", "C4", -5, 25.0, 6, 1.0, "办公室 3"),
        ("R4", "C2", "C3", -5, 25.0, 6, 1.0, "办公室 4"),  # 与 R2 同段，不同位置 (重复段)
        ("R5", "C5", "C6", 17, sweep_hall, 80, 1.5, "礼堂 (大空间, 优先)"),
        ("R6", "C6", "C7", 17, sweep_storage, 0, 1.0, "中央仓库 (排查)"),
        ("R7", "C7", "C8", 17, 25.0, 12, 1.0, "实验室"),
        ("R8", "C5", "C6", 17, 25.0, 18, 2.0, "托育室 (极高优先)"),
    ]
    # 注意：每段两间房使用门偏移 ±3 米避免节点重合
    seg_used: Dict[Tuple[str, str], int] = {}
    for spec in rooms_spec:
        rid, ja, jb, y, sw, occ, pri, lab = spec
        key = (ja, jb)
        idx = seg_used.get(key, 0)
        seg_used[key] = idx + 1
        # 门口节点：在 ja-jb 走廊上，偏移
        x_a = b.nodes[ja].pos[0]; x_b = b.nodes[jb].pos[0]
        x_door = x_a + (x_b - x_a) * (0.33 if idx == 0 else 0.66)
        door_node = f"D_{rid}"
        b.add(Node(door_node, "junction", (x_door, b.nodes[ja].pos[1], 1)))
        # 拆分原 ja-jb 边？为避免复杂度，用近似：door 节点接到两侧 junction
        b.connect(ja, door_node, abs(x_door - x_a))
        b.connect(door_node, jb, abs(x_b - x_door))
        # 房间节点
        b.add(Node(rid, "room", (x_door, float(y), 1),
                   sweep_time=sw, priority=pri, occupants=occ, label=lab))
        b.connect(door_node, rid, door_offset + (abs(y) - 12 if y > 0 else 5),
                  kind="door")
    return b


if __name__ == "__main__":   # 简易自测
    for sc in (scenario_basic(), scenario_school(), scenario_complex()):
        print(f"{sc.name}: |V|={len(sc.nodes)} |E|={len(sc.edges)} "
              f"rooms={len(sc.rooms)} exits={len(sc.exits)}")
