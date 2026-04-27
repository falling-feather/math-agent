# 架构与选型决策

> 目标：在 2 天内自动迭代出一个高质量的数学建模解（含可执行代码与数值验证），剩余时间留给论文撰写。

## 1. 设计原则

1. **强制多样性**：三个建模手必须走不同范式（优化 / 统计-机器学习 / 微分方程或图论），避免多 agent 退化为单 agent。
2. **评审必须能跑代码**：Critic agent 通过 Python 沙箱执行建模手提交的代码，用真实数值（RMSE、约束满足度、目标函数值等）打分，而不是凭语义感觉。
3. **经验池带成功度量**：Distiller 蒸馏经验时必须保留每条经验对应的评审分数与失败案例，避免"把幻觉当真理"喂回去。
4. **预算硬约束**：最多 N 轮迭代；连续 K 轮分数提升 < ε 自动停止；每轮超时直接采用当前最优。
5. **题型自适应**：评审 rubric 根据题目类型切换（详见 `rubric.md`）。

## 2. 选型对比

| 选项 | 优点 | 缺点 | 适合本项目? |
|---|---|---|---|
| **AutoGen** | 内置代码执行、对话式调度成熟 | 抽象较重；中文模型适配需手工改 | 中 |
| **LangGraph** | 状态机清晰，循环/分支表达力强 | 依赖 LangChain 生态，学习曲线 | 中 |
| **CrewAI** | 角色化封装好 | 对自定义 LLM 提供商支持有限 | 低 |
| **自研轻量调度器** ✅ | 零额外依赖、状态完全可控、易于在比赛现场调试 | 需自己实现重试/超时 | **高** |

**结论**：采用**自研轻量调度器** + OpenAI 兼容客户端。理由：
- 国产模型（DeepSeek / 通义 / Kimi）**全部支持 OpenAI 兼容协议**，统一一个 client 即可。
- 比赛现场出 bug 时，自研代码比 LangGraph 状态图更容易排查。
- 仅约 ~300 行核心代码，调度逻辑透明。

## 3. 模型分工建议

| 角色 | 推荐模型 | 备注 |
|---|---|---|
| 建模手 #1（优化派） | DeepSeek-V3 / Qwen-Max | 数学/代码强 |
| 建模手 #2（统计-ML 派） | DeepSeek-V3 / Kimi | 长上下文喂数据描述 |
| 建模手 #3（机理派：ODE/PDE/图论） | DeepSeek-R1 / QwQ | 推理强的模型 |
| 评审 Critic | DeepSeek-R1（推理强） | 必须能严格扣分 |
| 蒸馏 Distiller | DeepSeek-V3（便宜） | 主要做总结压缩 |

> Tip：三个建模手**至少要换 prompt 不换模型也行**，但**有条件一定混搭不同厂商**，多样性差异最大。

## 4. 数据流

```
        ┌─────────── ProblemSpec (题目+数据) ───────────┐
        ▼                    ▼                          ▼
   Modeler #1           Modeler #2                 Modeler #3
   (Optimization)       (Stat/ML)                  (Mechanistic)
        │                    │                          │
        └────── Solution {思路, 假设, 代码, 结果} ───────┘
                             │
                             ▼
              ┌─────── Critic (跑代码 + Rubric 打分) ───────┐
              │                                              │
              ▼ 若通过(>=阈值)                               ▼ 若不通过
        最终方案输出                              Distiller 提取经验
              │                                              │
              ▼                                              ▼
         论文撰写                          反馈池注入下一轮 Modeler prompt
                                                             │
                                                             └─→ 回到顶部
```

## 5. 状态定义

```python
@dataclass
class Solution:
    agent_id: str              # 哪个建模手产出
    approach: str              # 范式（optim/stat/mech）
    assumptions: list[str]
    model_description: str     # 数学公式 + 文字
    code: str                  # 可执行 Python
    exec_result: dict | None   # 沙箱执行结果
    score: float | None        # critic 打分 0-100
    critic_feedback: str | None
    iteration: int

@dataclass
class ExperiencePool:
    successes: list[Experience]   # score >= 阈值的经验
    failures: list[Experience]    # 反例
    distilled_summary: str        # 蒸馏后注入下一轮
```

## 6. 终止条件

满足任一即停止：
- 任一方案分数 ≥ `target_score`（默认 85）
- 累计迭代次数 ≥ `max_iterations`（默认 5）
- 连续 `patience`（默认 2）轮最高分提升 < `min_delta`（默认 2 分）
- 累计 token 消耗 ≥ 预算上限

## 7. 风险与对策

| 风险 | 对策 |
|---|---|
| Critic 误杀正解 | Critic 必须给出**可复现的反例**（具体输入→错误输出），否则只能扣 ≤ 20 分 |
| 经验池污染 | 失败经验单独存放且明确标注；Distiller prompt 强制要求"只总结被验证有效的部分" |
| 沙箱安全 | 子进程隔离 + 超时 + 仅允许白名单包；不联网 |
| API 抖动/限流 | 每个 agent 调用带指数退避重试，最多 3 次 |
| Token 失控 | 每个 Solution 的 code 字段限长；历史经验池只注入 distilled_summary 而非全文 |

## 8. 与"90% 拟合度"目标的关系

「拟合度 ≥ 90%」**只对回归/时间序列预测类题目有效**。框架在 `rubric.md` 中按题型分别定义"达标"标准：

| 题型 | 达标信号 |
|---|---|
| 回归/预测 | R² ≥ 0.9 或 MAPE ≤ 10% |
| 优化 | 目标函数值优于基线 X%；所有约束满足 |
| 评价/决策 | 指标体系完备 + 敏感性分析通过 |
| 机理（ODE/PDE） | 与已知极限情况一致 + 残差曲线收敛 |
| 组合优化 | 与基线启发式相比改进 ≥ Y% |
