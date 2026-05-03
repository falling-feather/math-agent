# 解题 ans2 ── Math-Agent 多智能体系统自动求解版

> 本目录是 **由本仓库 `run_evac.py` 驱动 5 个 DeepSeek-V4-Pro 建模手并行
> 协作 + Critic 评分 + 经验蒸馏 + Paper Writer** 生成的第二版答案。
> 与 `解题-ans1`(人工/单模型完整版) 形成对照。

## 关键产物

| 文件 | 含义 |
|------|------|
| [`paper.md`](paper.md) | Paper Writer Agent 产出的中文论文初稿(Markdown) |
| [`paper.tex`](paper.tex) | 由 `paper.md` 整理而成的 XeLaTeX 源(可直接 `xelatex` 两遍排版) |
| [`code/best_solution.py`](code/best_solution.py) | 全局最佳方案的可运行 Python 代码(机理派 M3_mech) |
| [`code/best_solution.json`](code/best_solution.json) | 最佳方案的结构化输出(假设、符号、参数、结果) |
| [`runs_artifacts/final_report.json`](runs_artifacts/final_report.json) | 调度器最终报告 |
| [`runs_artifacts/plan.json`](runs_artifacts/plan.json) | Planner 制定的 5 条候选路线与 focus |
| [`runs_artifacts/iter*_solutions.json`](runs_artifacts/) | 每轮 5 个建模手方案 + critic 评分 |
| [`runs_artifacts/iter*_distilled.md`](runs_artifacts/) | Distiller 每轮经验蒸馏 |

## 运行配置

- **模型**：全部走 `deepseek-v4-pro`(V4 Pro)，4 个建模手开启 thinking 模式
- **轮数**：2 轮 × 5 个建模手 = 10 次方案产出，串行评审
- **最佳分**：75/100，由 `M3_mech`(机理派 / mTSP + GA) 取得
- **耗时**：约 18 分钟(全程 DeepSeek API)

## 关键结果

| 场景 | 救援人员 | 最短清扫时间 |
|------|----------|--------------|
| A 单层 6 房办公楼   | 2 | **71.38 s** |
| B 两层 8 教室教学楼 | 3 | **83.67 s** |
| C 三层 18 室综合体  | 4 | **111.55 s** |

灵敏度：步行速度 $1.2 \to 1.8$ m/s 时 makespan 变化 $+15\% \sim -9\%$；
基准清扫耗时 $\pm 5$ s 对应 makespan 近似线性变化 $\pm 14\%$。
场景 C 中救援人员从 2 增至 6，makespan 由 198 s 降至 91 s，呈边际递减。

## 复现

```powershell
& ".\.venv\Scripts\python.exe" run_evac.py --max-iter 2 --target 88
```

随后将最新 `runs/<时间戳>/` 下的 `paper.md / best_solution.* / final_report.json`
复制至本目录即可得到等价产物(API 输出存在随机性)。

## 与 ans1 的差异

- ans1 由人工/单模型一次产出，使用了 Min-Max k-CPP + Held-Karp + SA 的更严谨算法栈，
  并配套独立离散事件仿真器交叉验证(误差 < 2 s)；
- ans2 完全由 Math-Agent 框架自动驱动 5 个 DeepSeek 建模手在 2 轮内并行试错，
  最终选定 mTSP + 遗传算法路线；
- ans2 的优点：完全自动化、可重复、易扩展；
  局限：评分上限 75/100，未达 ans1 的工程级深度(无独立仿真器交叉验证、
  灵敏度与场景 B/C 数据为模型估算而非沙箱实跑)。
