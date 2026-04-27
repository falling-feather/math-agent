"""Streamlit 进度面板 + 中期人工复审。

启动：
    & ".\\.venv\\Scripts\\python.exe" -m streamlit run app.py

工作模式：
- 左侧填题目 → 点击「启动新一轮」→ 后台线程启动 Orchestrator
- 中间实时显示 status.json + 每轮 solutions（轮询 1s）
- 右侧「人工复审」面板：当 control.json 出现 waiting 状态时，可点击 继续 / 中止
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import streamlit as st

# 加载 .env
def _load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

_load_dotenv()

from src.agents import (
    CriticAgent, DistillerAgent, ModelerAgent, PaperWriterAgent, PlannerAgent,
)
from src.config import OrchestratorConfig, list_available_models, resolve_role_binding
from src.llm_client import LLMClient
from src.orchestrator import Orchestrator, HOOK_CONTINUE, HOOK_STOP
from src.state import ProblemSpec


# ---------- 页面配置 ----------
st.set_page_config(page_title="数学建模多智能体", page_icon="🧮", layout="wide")
st.title("🧮 多智能体数学建模平台")


# ---------- 后台 worker ----------
def _file_review_hook(run_dir: Path, timeout_sec: int = 300):
    """文件信号 hook：等待 control.json 出现 action 字段；超时自动 continue。"""
    def hook(it: int, status: dict) -> str:
        ctrl = run_dir / "control.json"
        # 把 waiting 状态写入 status.json 由前端拾取
        wait_marker = run_dir / "_waiting_review.json"
        wait_marker.write_text(json.dumps({
            "iteration": it, **status,
            "deadline_ts": time.time() + timeout_sec,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            if ctrl.exists():
                try:
                    data = json.loads(ctrl.read_text(encoding="utf-8"))
                    action = data.get("action")
                    if action in (HOOK_CONTINUE, HOOK_STOP):
                        ctrl.unlink(missing_ok=True)
                        wait_marker.unlink(missing_ok=True)
                        return action
                except Exception:
                    pass
            time.sleep(0.5)
        wait_marker.unlink(missing_ok=True)
        return HOOK_CONTINUE
    return hook


def start_run(problem: ProblemSpec, max_iter: int, hil: bool, hil_timeout: int, use_planner: bool):
    """在后台线程跑 Orchestrator，返回 run_dir。"""
    bind = resolve_role_binding()
    planner = PlannerAgent(LLMClient(bind["planner"]))
    modelers = [
        ModelerAgent("M1_optim", "optimization",     LLMClient(bind["modeler_optim"])),
        ModelerAgent("M2_stat",  "statistical_ml",   LLMClient(bind["modeler_stat"])),
        ModelerAgent("M3_mech",  "mechanistic",      LLMClient(bind["modeler_mech"])),
        ModelerAgent("M4_graph", "graph_simulation", LLMClient(bind["modeler_graph"])),
        ModelerAgent("M5_meta",  "metaheuristic",    LLMClient(bind["modeler_meta"])),
    ]
    critic = CriticAgent(LLMClient(bind["critic"]))
    distiller = DistillerAgent(LLMClient(bind["distiller"]))
    paper_writer = PaperWriterAgent(LLMClient(bind["paper_writer"]))
    cfg = OrchestratorConfig(
        max_iterations=max_iter, target_score=85.0,
        patience=2, min_delta=2.0, sandbox_timeout_sec=45,
    )

    # 先实例化以拿到 run_dir
    review_hook_placeholder = lambda it, st: HOOK_CONTINUE  # 临时
    orch = Orchestrator(
        problem, modelers, critic, distiller, cfg,
        planner=(planner if use_planner else None),
        review_hook=None,
    )
    if hil:
        orch.review_hook = _file_review_hook(orch.run_dir, hil_timeout)

    def _bg():
        try:
            report = orch.run()
            if report.best_solution is not None:
                paper_md = paper_writer.write(problem, report.best_solution, report.history)
                (orch.run_dir / "paper.md").write_text(paper_md, encoding="utf-8")
        except Exception as e:
            (orch.run_dir / "error.log").write_text(repr(e), encoding="utf-8")

    threading.Thread(target=_bg, daemon=True).start()
    return orch.run_dir


# ---------- 侧边栏：题目输入 ----------
with st.sidebar:
    st.header("📝 题目设置")
    title = st.text_input("题目标题", value="人口增长建模")
    desc = st.text_area("题面描述", height=180, value=(
        "已知某国 2000-2023 年的人口数据（合成数据，由 logistic 增长加噪声生成）。\n"
        "请建立人口增长的数学模型，预测 2024-2030 年的人口走势，"
        "并讨论环境承载量 K 与增长率 r 的取值。"
    ))
    data_desc = st.text_area("数据说明（可选）", height=100, value="")
    extra = st.text_area("额外约束（可选）", height=80, value="")
    task_hint = st.selectbox("题型提示", ["auto", "regression", "optimization", "evaluation",
                                        "mechanistic", "combinatorial"], index=0)

    st.divider()
    st.header("⚙️ 运行参数")
    max_iter = st.number_input("最大轮数", 1, 20, 3)
    use_planner = st.checkbox("启用 Planner（方向官）", value=True)
    hil = st.checkbox("人工中期复审", value=True)
    hil_timeout = st.number_input("复审超时（秒，超时自动继续）", 5, 1800, 120)

    if st.button("🚀 启动新一轮", type="primary"):
        problem = ProblemSpec(
            title=title, description=desc,
            data_description=data_desc, extra_constraints=extra,
            task_type_hint=task_hint,
        )
        run_dir = start_run(problem, int(max_iter), hil, int(hil_timeout), use_planner)
        st.session_state["run_dir"] = str(run_dir)
        st.success(f"已启动：{run_dir}")

    st.divider()
    st.header("📂 切换 run")
    runs_root = Path("runs")
    if runs_root.exists():
        all_runs = sorted([p.name for p in runs_root.iterdir() if p.is_dir()], reverse=True)
        if all_runs:
            choice = st.selectbox("选择历史 run", all_runs, index=0)
            if st.button("查看此 run"):
                st.session_state["run_dir"] = str(runs_root / choice)


# ---------- 主区：实时进度 ----------
RUNS_ROOT = Path(__file__).parent / "runs"
run_dir_str = st.session_state.get("run_dir")
# 若用户未选择，默认展示最新 run（便于直接查看历史）
if not run_dir_str and RUNS_ROOT.exists():
    latest = sorted(
        [p for p in RUNS_ROOT.iterdir() if p.is_dir()],
        key=lambda p: p.name, reverse=True,
    )
    if latest:
        run_dir_str = str(latest[0])
        st.session_state["run_dir"] = run_dir_str

if not run_dir_str:
    st.info("👈 在左侧填好题目并点击「启动新一轮」")
    st.stop()

run_dir = Path(run_dir_str)
st.caption(f"当前 run：`{run_dir}`")

# 自动刷新
auto_refresh = st.checkbox("自动刷新 (1.5s)", value=True)

col1, col2 = st.columns([2, 1])

with col1:
    # status.json
    status_path = run_dir / "status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        st.subheader("📊 当前状态")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("阶段", status.get("phase", "?"))
        c2.metric("轮次", status.get("iteration", "-"))
        c3.metric("全局最高", status.get("global_best_score") or "-")
        c4.metric("本轮最高", status.get("iter_best", "-"))

        # modelers 实时状态
        if status.get("modelers"):
            st.markdown("**🧠 建模手状态**")
            ms_cols = st.columns(len(status["modelers"]))
            for i, (mid, st_str) in enumerate(status["modelers"].items()):
                emoji = {"pending": "⏳", "running": "🔄", "done": "✅"}.get(
                    st_str, "❌" if st_str.startswith("failed") else "❓"
                )
                ms_cols[i].markdown(f"{emoji} `{mid}`<br/>{st_str}", unsafe_allow_html=True)

        # 评审进度
        if status.get("phase") == "reviewing":
            total = status.get("total_to_review", 1) or 1
            done = status.get("reviewed", 0)
            st.progress(done / total, text=f"评审中 {done}/{total}")

    # 错误日志
    err = run_dir / "error.log"
    if err.exists():
        st.error("运行出错：" + err.read_text(encoding="utf-8")[:500])

    # plan
    plan_path = run_dir / "plan.json"
    if plan_path.exists():
        with st.expander("🗺️ Planner 路线图", expanded=False):
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            st.json(plan)

    # 各轮 solutions
    iter_files = sorted(run_dir.glob("iter*_solutions.json"))
    for f in iter_files:
        it_num = f.stem.split("_")[0]
        with st.expander(f"📐 {it_num} 方案", expanded=(f == iter_files[-1] if iter_files else False)):
            sols = json.loads(f.read_text(encoding="utf-8"))
            for s in sols:
                v = s.get("verdict") or "?"
                emoji = {"PASS": "✅", "REVISE": "🟡", "REJECT": "❌"}.get(v, "❓")
                st.markdown(
                    f"**{emoji} {s['agent_id']}** · {s['approach']} · "
                    f"score=`{s.get('score')}` · {v}"
                )
                cf = s.get("critic_feedback") or {}
                if cf.get("comments"):
                    st.caption("评审：" + str(cf["comments"])[:300])

    # 蒸馏摘要
    distilled_files = sorted(run_dir.glob("iter*_distilled.md"))
    if distilled_files:
        with st.expander("🧪 蒸馏摘要（最新）", expanded=False):
            st.markdown(distilled_files[-1].read_text(encoding="utf-8"))

    # 论文
    paper = run_dir / "paper.md"
    if paper.exists():
        with st.expander("📄 论文初稿（paper.md）", expanded=True):
            st.markdown(paper.read_text(encoding="utf-8"))


with col2:
    st.subheader("👤 人工复审")
    waiting = run_dir / "_waiting_review.json"
    if waiting.exists():
        info = json.loads(waiting.read_text(encoding="utf-8"))
        remaining = max(0, int(info.get("deadline_ts", 0) - time.time()))
        st.warning(f"等待中（{remaining}s 后自动继续）")
        st.json(info)
        cc1, cc2 = st.columns(2)
        if cc1.button("✅ 继续下一轮", use_container_width=True):
            (run_dir / "control.json").write_text(
                json.dumps({"action": HOOK_CONTINUE}), encoding="utf-8"
            )
            st.success("已发送 continue")
        if cc2.button("🛑 中止运行", use_container_width=True, type="secondary"):
            (run_dir / "control.json").write_text(
                json.dumps({"action": HOOK_STOP}), encoding="utf-8"
            )
            st.warning("已发送 stop")
    else:
        st.info("当前无待审查项")

    st.divider()
    st.subheader("📜 事件流")
    events_path = run_dir / "events.jsonl"
    if events_path.exists():
        lines = events_path.read_text(encoding="utf-8").strip().splitlines()[-20:]
        for line in reversed(lines):
            try:
                ev = json.loads(line)
                ts = ev.get("ts", "")[-8:]
                t = ev.get("type", "?")
                rest = {k: v for k, v in ev.items() if k not in ("ts", "type")}
                emoji = {"modeler_done": "✅", "modeler_failed": "❌", "reviewed": "📝"}.get(t, "•")
                st.caption(f"{emoji} `{ts}` **{t}** {rest}")
            except Exception:
                pass

    st.divider()
    st.subheader("📁 文件")
    for f in sorted(run_dir.iterdir()):
        st.caption(f.name)

# 放在最后实现轮询
if auto_refresh:
    final_status = {}
    if status_path.exists():
        try:
            final_status = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    if final_status.get("phase") != "done":
        time.sleep(1.5)
        st.rerun()
