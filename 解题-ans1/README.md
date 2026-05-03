# 解题 ans1 ── 多层建筑紧急疏散清扫优化

> **主交付**：[`paper.pdf`](paper.pdf)（XeLaTeX 排版，22 页）
> **LaTeX 源码**：[`paper.tex`](paper.tex)
> **结果图与 JSON**：[`results/`](results/)
> **源代码**：[`code/`](code/)
>
> Markdown 版本（早期草稿，与 LaTeX 内容一致但精简）：[`paper.md`](paper.md)

## 一句话总结

把"消防员清扫建筑"建模为 **图论上的 Min-Max k-Chinese Postman**
问题，通过 *精确分配 + Held-Karp DP* (小规模) 与 *模拟退火 + DP*
(大规模) 求解，并用独立离散事件仿真器交叉验证（误差 < 2 s）。

## 关键结果

| 场景 | 最佳救援者数 | 最短清扫时间 | 仿真复核 |
|------|-------------|--------------|----------|
| A 单层 6 房办公楼 | 2 (题目要求) | **86.4 s** | 87.0 s |
| B 3 层 24 教室教学楼 | 4 | **225.0 s** | 226.6 s |
| C 综合体 (托育/礼堂/仓库) | 3 | **146.9 s** | 147.8 s |

扩展模型 (烟雾蔓延、通信延迟、高优先房间) 量化的代价分别为
+6.6%、+22.9%、+33.4%。详见论文 §7。

## 一键复现

```powershell
& "d:\代码玩具测试\math-ageht\.venv\Scripts\python.exe" `
   "d:\代码玩具测试\math-ageht\解题-ans1\code\run_all.py"
```

控制台会打印每个场景的 makespan、各人完工时间与交叉验证结果；
图表自动写入 `results/`。

## 重新编译 LaTeX 论文

需 TeX Live（含 ctex / xeCJK / algorithm2e / listings）。

```powershell
cd "d:\代码玩具测试\math-ageht\解题-ans1"
xelatex paper.tex; xelatex paper.tex   # 跑两遍解析交叉引用
```

## 文件说明

- [`code/model.py`](code/model.py) — 三个场景的图定义 (`scenario_basic`,
  `scenario_school`, `scenario_complex`)。
- [`code/solver.py`](code/solver.py) — Dijkstra、Held-Karp DP、
  精确枚举分配、模拟退火、最优起点搜索。
- [`code/simulator.py`](code/simulator.py) — 0.1 s 步长的离散事件
  仿真，含路径展开。
- [`code/extensions.py`](code/extensions.py) — 烟雾衰减、优先级软
  约束、通信延迟。
- [`code/visualize.py`](code/visualize.py) — 平面+路径、时间轴、
  K-灵敏度曲线绘图。
- [`code/run_all.py`](code/run_all.py) — 主入口。
