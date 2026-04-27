# Math-Agent — 龟兔赛跑式数学建模 Agent 框架

> 多智能体协作完成数学建模赛题：3 个建模手并行 → 评审打分 → 经验蒸馏 → 注入下一轮迭代。

## 核心特性

- **强制范式分离**：Modeler #1（优化）/ #2（统计-ML）/ #3（机理）prompt 互斥，避免多 agent 退化为单 agent
- **评审跑代码**：Critic 通过 Python 沙箱执行建模手代码，用真实数值（R²、目标函数值、约束满足度）打分
- **结构化 Rubric**：100 分制按题型自适应，详见 [docs/rubric.md](docs/rubric.md)
- **经验池带成功度量**：Distiller 蒸馏时区分成功/失败案例，避免污染下一轮
- **三重自动停机**：达到目标分 / 累计无提升 / 达到最大迭代
- **OpenAI 兼容**：DeepSeek / 通义 / Kimi / 智谱 全部支持

## 目录

```
math-ageht/
├── docs/
│   ├── architecture.md       # 架构与选型决策（必读）
│   └── rubric.md             # Critic 评审细则
├── src/
│   ├── prompts/              # 5 个 agent 的 system prompt
│   │   ├── modeler_optim.md
│   │   ├── modeler_stat.md
│   │   ├── modeler_mech.md
│   │   ├── critic.md
│   │   └── distiller.md
│   ├── config.py             # 模型登记 + 调度参数
│   ├── llm_client.py         # OpenAI 兼容客户端 + 重试
│   ├── sandbox.py            # 子进程代码执行
│   ├── state.py              # ProblemSpec / Solution / ExperiencePool
│   ├── agents.py             # ModelerAgent / CriticAgent / DistillerAgent
│   └── orchestrator.py       # 主调度循环
├── run.py                    # 演示入口
├── requirements.txt
└── .env.example
```

## 快速开始（Windows / PowerShell）

```powershell
# 1. 创建 venv（建议 Python 3.11/3.12，避免 3.14 缺 wheel）
py -3.11 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt

# 2. 配置 API key
Copy-Item .env.example .env
# 编辑 .env，至少填入 DEEPSEEK_API_KEY 或 ANTHROPIC_API_KEY

# 3. 自检（扫描 key + 解析角色绑定 + 连通性测试）
& ".\.venv\Scripts\python.exe" -m src.doctor

# 4. 跑 demo
& ".\.venv\Scripts\python.exe" run.py
```

## 自动适配规则

启动时框架会：
1. 扫描 `DEEPSEEK_API_KEY` / `ANTHROPIC_API_KEY` / `DASHSCOPE_API_KEY` / `MOONSHOT_API_KEY` 等环境变量
2. 按 [src/config.py](src/config.py) 中 `ROLE_PREFERENCE` 为每个角色挑选第一个可用模型
3. 若设置了 `CRITIC_MODEL=claude-opus` 等环境变量，则强制覆盖

**只配置 DeepSeek**：5 个角色全部走 DeepSeek（V3 + R1 推理）。  
**DeepSeek + Claude Opus**：建模手用 DeepSeek，Critic / 机理派会自动切到 Opus。  
**只配置 Claude**：5 个角色全部走 Claude（Opus + Sonnet）。

运行结果会写入 `runs/<时间戳>/`：
- `iter{N}_solutions.json`：每轮 3 个方案 + 评审 + 沙箱执行结果
- `iter{N}_distilled.md`：当轮蒸馏出的经验，会自动注入下一轮
- `best_solution.py`：全局最高分的可执行代码
- `final_report.json`：最终报告

## 用在你自己的题目上

修改 `run.py` 中的 `demo_problem()`，把题面、数据说明、数据路径替换为你的赛题即可。

```python
problem = ProblemSpec(
    title="2024 国赛 X 题",
    description="<完整题面>",
    data_description="<数据字段说明>",
    data_path="data/2024_X.xlsx",          # 沙箱可读
    task_type_hint="optimization",         # 帮助 critic 选 rubric 子表
)
```

## 让建模手代码被正确评分的协议

代码末尾构造一个名为 `RESULT` 的 dict，沙箱会自动捕获并喂给 Critic：

```python
# ... 你的建模代码 ...
RESULT = {
    "R2": float(r2_score(y_test, y_pred)),
    "MAPE": float(mean_absolute_percentage_error(y_test, y_pred)),
    "test_size": len(y_test),
}
```

## 已知限制

- **沙箱不抗恶意代码**，仅靠子进程隔离 + 超时；只用来跑自家 LLM 生成的代码。
- **不联网**：建模代码不能调用网络资源；如需联网，需自行扩展沙箱。
- **「90% 拟合度」目标只对回归类有效**；其他题型按 [docs/rubric.md](docs/rubric.md) 中的对应指标判定。
- **Token 成本可观**：默认配置一次完整运行约 50k–150k tokens；建议 DeepSeek（最便宜）。
- **GitHub Copilot 不能直接当后端**：Copilot 没有可编程 API，本框架仅以 Copilot 作为开发期助手；运行时调用国产 API。

## 下一步可扩展

- [ ] 论文撰写 agent（并行写 LaTeX 章节）
- [ ] Token / 成本统计与预算硬截断
- [ ] 引入 Gurobi / Pyomo 时的许可证检查
- [ ] 评审 agent 的"反例自动构造"工具调用
- [ ] 多轮间的方案 diff / 可视化看板
