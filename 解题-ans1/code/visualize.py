"""
绘图工具：建筑平面 / 救援者路线 / 时间轴
"""
from __future__ import annotations
from typing import Dict, List
import os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from model import Building

# 中文字体回退；若系统无 SimHei 则使用 sans-serif，标签写英文/拼音
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_building_with_routes(b: Building, routes: List[List[str]],
                              title: str, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.5))

    # 边
    for e in b.edges:
        x1, y1, _ = b.nodes[e.u].pos
        x2, y2, _ = b.nodes[e.v].pos
        color = {"corridor": "#bdbdbd", "door": "#90caf9", "stair": "#a1887f"}.get(e.kind, "#bdbdbd")
        lw = 4 if e.kind == "corridor" else 2
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, zorder=1)

    # 节点
    for n in b.nodes.values():
        x, y, _ = n.pos
        if n.kind == "room":
            sz = max(220, 220 + n.occupants * 8)
            color = "#ffcdd2" if n.priority >= 2.0 else ("#fff59d" if n.priority > 1.0 else "#c8e6c9")
            ax.scatter([x], [y], s=sz, c=color, edgecolors="#444", lw=1.2, zorder=3)
            ax.text(x, y, n.name, ha="center", va="center", fontsize=8, zorder=4)
        elif n.kind == "exit":
            ax.scatter([x], [y], s=260, c="#ef5350", marker="s", edgecolors="black", zorder=3)
            ax.text(x, y - 1.5, n.name, ha="center", fontsize=8, color="#b71c1c")
        elif n.kind == "stair":
            ax.scatter([x], [y], s=180, c="#8d6e63", marker="^", edgecolors="black", zorder=3)
            ax.text(x, y - 1.5, n.name, ha="center", fontsize=7)
        else:
            ax.scatter([x], [y], s=40, c="#9e9e9e", zorder=2)

    palette = ["#1565c0", "#2e7d32", "#c62828", "#6a1b9a", "#ef6c00", "#00838f"]
    for k, route in enumerate(routes):
        col = palette[k % len(palette)]
        # 略微抖动避免重叠
        offset = (k - (len(routes) - 1) / 2) * 0.4
        xs, ys = [], []
        for nm in route:
            x, y, _ = b.nodes[nm].pos
            xs.append(x); ys.append(y + offset)
        ax.plot(xs, ys, color=col, lw=2.5, alpha=0.8,
                label=f"救援者{k+1}: {route[0]} → {route[-1]} ({len(route)-2}停留)")
        # 起点圆圈
        ax.scatter([xs[0]], [ys[0]], s=140, facecolors="none",
                   edgecolors=col, lw=2.2, zorder=5)

    ax.set_title(title, fontsize=13)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25, ls="--")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=min(3, len(routes)),
              fontsize=9, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_timeline(plan_times: List[float], labels: List[str],
                  title: str, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.6 * len(plan_times))))
    palette = ["#1565c0", "#2e7d32", "#c62828", "#6a1b9a", "#ef6c00", "#00838f"]
    for i, (t, lab) in enumerate(zip(plan_times, labels)):
        ax.barh(i, t, color=palette[i % len(palette)], alpha=0.85)
        ax.text(t + 1, i, f"{t:.1f}s", va="center", fontsize=9)
    ax.set_yticks(range(len(plan_times)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("完成时间 (秒)")
    ax.set_title(title)
    ax.invert_yaxis()
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_k_curve(ks: List[int], makespans: List[float], title: str, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, makespans, marker="o", color="#1565c0", lw=2)
    for k, t in zip(ks, makespans):
        ax.text(k, t + 1, f"{t:.0f}s", ha="center", fontsize=9)
    ax.set_xlabel("救援者数量 K")
    ax.set_ylabel("最短全清扫时间 (秒)")
    ax.set_title(title)
    ax.grid(alpha=0.3, ls="--")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
