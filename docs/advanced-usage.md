# 高级说明

这份文档给进阶用户和开发者使用。

如果你只是想下载后双击使用，请先看项目根目录下的 [README.md](../README.md)。

## 手动启动

如果你不想用 bat 脚本，可以手动执行：

```powershell
py -3.11 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
Copy-Item .env.example .env
& ".\.venv\Scripts\python.exe" -m streamlit run app.py
```

## 项目结构

```text
math-ageht/
├── app.py                 # Streamlit 工作台入口
├── run.py                 # CLI 入口
├── 一键构建.bat            # 一键建环境
├── 一键启动.bat            # 一键开页面
├── requirements.txt
├── .env.example
├── src/
│   ├── agents.py
│   ├── config.py
│   ├── llm_client.py
│   ├── orchestrator.py
│   ├── sandbox.py
│   ├── state.py
│   ├── doctor.py
│   ├── kb/
│   └── prompts/
├── docs/
├── uploads/
└── runs/
```

## 运行后会生成什么

每次运行都会在 `runs/<时间戳>/` 下生成：

- `status.json`：当前状态
- `events.jsonl`：事件流
- `launch_config.json`：本次启动参数和模型绑定快照
- `plan.json`：Planner 路线图
- `iter*_solutions.json`：各轮方案评分结果
- `iter*_distilled.md`：各轮蒸馏摘要
- `source_document.txt`：整理后的题面 / 文稿文本
- `best_solution.py`：最佳代码
- `best_solution.json`：最佳方案摘要
- `paper.md`：论文初稿
- `final_report.json`：最终报告

## CLI 和自检

网页是默认入口，但也保留了 CLI 和自检脚本。

CLI 运行示例：

```powershell
& ".\.venv\Scripts\python.exe" run.py --no-hil --max-iter 1
```

环境自检示例：

```powershell
& ".\.venv\Scripts\python.exe" -m src.doctor
```

## `.env` 与页面设置的关系

- 页面默认优先读取 `.env`
- 如果没有 `.env`，会回退到 `.env.example`
- 页面里的“同步 `.env` 中的 API 与模型设置”会把值写回 `.env`
- 新的运行任务会直接吃到保存后的配置

## 题解目录说明

`解题-ans1/` 和 `解题-ans2/` 视为本地成果目录：

- 本地保留
- 不再同步到 git
- 适合长期存放自己的论文、PDF 和实验结果

## 进一步阅读

- 架构说明见 [architecture.md](architecture.md)
- Critic 评分规则见 [rubric.md](rubric.md)