# 数学建模常用方法清单（CUMCM / 美赛 速查）

> 本文件由 `ModelerAgent` 自动注入到所有建模手 system prompt 末尾。
> 目的：强制模型在选型前**对照清单**评估每类方法的适用性，避免一上来就回归。

## 一、按问题类型选方法

| 题型关键词 | 优先候选方法 | 备选 |
|---|---|---|
| 资源分配 / 排产 / 选址 | 线性规划 LP、整数规划 ILP、混合整数 MILP | 拉格朗日松弛、分支定界、列生成 |
| 多目标 / 帕累托 | NSGA-II、加权和、ε-约束、TOPSIS、AHP | 模糊综合评价、熵权法 |
| 路径 / 网络 | Dijkstra、Floyd、最小生成树、最大流、TSP（LK/分支定界） | 蚁群、遗传 |
| 调度 / 排队 | M/M/c、M/G/1、Jackson 网络、离散事件仿真 | Petri 网、SimPy |
| 时间序列预测 | ARIMA、SARIMA、Prophet、状态空间、Holt-Winters | LSTM、Transformer、灰色 GM(1,1) |
| 短数据 / 小样本预测 | 灰色 GM(1,1)、灰色 GM(1,N)、马尔可夫修正 | Bootstrap |
| 微分方程动力学 | ODE（Logistic、Lotka-Volterra、SIR/SEIR）、PDE（热传导、波动） | 时滞 DDE、随机 SDE |
| 优化 / 黑盒 | 模拟退火 SA、遗传 GA、粒子群 PSO、贝叶斯优化 | CMA-ES |
| 图像 / 信号处理 | FFT、小波、Sobel/Canny、形态学、Hough | CNN |
| 分类 / 判别 | 逻辑回归、SVM、随机森林、XGBoost、LightGBM | LDA、KNN |
| 聚类 / 分群 | K-Means、层次聚类、DBSCAN、GMM | 谱聚类 |
| 综合评价 / 排名 | AHP、熵权法、TOPSIS、灰色关联、CRITIC、模糊综合 | DEA |
| 不确定性 / 风险 | 蒙特卡洛、MCMC、Bootstrap、置信区间、情景分析 | Copula、CVaR |
| 因果 / 相关 | Granger、PCA/FA、典型相关 CCA、双重差分 DID | 工具变量 IV |
| 博弈 / 多方决策 | 纳什均衡、Stackelberg、合作博弈、Shapley 值 | 演化博弈 |
| 微分博弈 / 控制 | LQR、最优控制 Pontryagin、动态规划 Bellman、HJB | MPC |
| 元胞自动机 / 复杂系统 | CA、ABM 主体仿真、SIR 网络传播 | NetLogo 思路 |
| 数据缺失 / 异常 | 插补（线性/样条/MICE）、3σ、IQR、Isolation Forest | EM |

## 二、必备「加分技巧」

1. **灵敏度分析**：对所有关键参数做 ±10%~±20% 扰动，画 tornado 图。
2. **模型对比**：至少给两种模型并对比 RMSE / MAE / R² / AIC，论证择优。
3. **交叉验证**：时间序列用滚动窗口；分类用 K-Fold。
4. **可解释性**：给系数 + 95% 置信区间；机器学习要算 SHAP / 特征重要度。
5. **量纲检查**：所有公式两边量纲必须一致，关键参数标单位。
6. **边界情形**：讨论 $t \to 0$、$t \to \infty$、参数极端取值下的行为。
7. **数据可视化**：拟合曲线、残差图、预测置信带、热力图必备。

## 三、典型踩坑

- ❌ 不分析数据就直接套深度学习 → 评委减分
- ❌ 只给点估计、不给区间 → 视为预测能力差
- ❌ 论文里只有公式没有"为何选此模型" → 选型说明缺失
- ❌ 用 R² 评价非线性模型 → 应改 RMSE / MAPE
- ❌ 时间序列用普通 K-Fold 交叉验证 → 数据泄漏
- ❌ 神经网络不调种子、不报均值±方差 → 不可复现

## 四、CUMCM 历年高频考点（速记）

- A 题（连续/物理）：常微分方程、PDE、最优化、控制、数值仿真
- B 题（离散/工业）：整数规划、调度、网络流、启发式
- C 题（数据/经济）：时序预测、综合评价、聚类、统计推断、机器学习
- 共性：**模型可解释 > 精度**；**对比实验 > 单一模型**；**论文结构清晰 > 公式炫技**

## 五、代码层面建议

- 所有数值计算用 numpy / scipy / scikit-learn / statsmodels 即可
- 优化首选 scipy.optimize（BFGS / SLSQP / differential_evolution）
- 整数规划用 PuLP 或 mip（轻量）
- ODE 用 scipy.integrate.solve_ivp（RK45 / LSODA）
- 画图 matplotlib + seaborn；热力图用 imshow / pcolormesh
- 所有结果必须 `print(json.dumps({...}))` 包在 `___RESULT_JSON_BEGIN___ / ___RESULT_JSON_END___` 之间，便于沙箱解析
