"""多智能体数学建模前端工作台。"""
from __future__ import annotations

import io
import json
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from xml.etree import ElementTree as ET

import streamlit as st


APP_ROOT = Path(__file__).parent
RUNS_ROOT = APP_ROOT / "runs"
UPLOADS_ROOT = APP_ROOT / "uploads"
DEFAULT_MODEL_NAME = "deepseek-v4-pro"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_TITLE = "人口增长建模"
DEFAULT_DESCRIPTION = (
    "已知某国 2000-2023 年的人口数据（合成数据，由 logistic 增长加噪声生成）。\n"
    "请建立人口增长的数学模型，预测 2024-2030 年的人口走势，并讨论环境承载量 K 与增长率 r 的取值。"
)
TASK_HINT_OPTIONS = {
    "自动判断": "auto",
    "回归预测": "regression",
    "参数优化": "optimization",
    "方案评估": "evaluation",
    "机理建模": "mechanistic",
    "组合决策": "combinatorial",
}
TEXT_PREVIEW_SUFFIXES = {".md", ".txt", ".json", ".py", ".csv", ".log", ".yaml", ".yml"}
ENV_API_FIELDS = (
    ("DEEPSEEK_API_KEY", "DeepSeek API Key"),
    ("ANTHROPIC_API_KEY", "Anthropic API Key"),
    ("DASHSCOPE_API_KEY", "DashScope API Key"),
    ("MOONSHOT_API_KEY", "Moonshot API Key"),
)
ENV_MODEL_FIELDS = (
    ("DEEPSEEK_PRO_MODEL", "DeepSeek Pro 模型 ID", DEFAULT_MODEL_NAME),
    ("DEEPSEEK_CHAT_MODEL", "DeepSeek Chat 模型 ID", "deepseek-chat"),
    ("DEEPSEEK_REASONER_MODEL", "DeepSeek Reasoner 模型 ID", "deepseek-reasoner"),
)
ROLE_LABELS = {
    "planner": "方向官",
    "modeler_optim": "建模手-优化",
    "modeler_stat": "建模手-统计/机器学习",
    "modeler_mech": "建模手-机理",
    "modeler_graph": "建模手-图论/仿真",
    "modeler_meta": "建模手-元启发式",
    "critic": "评审官",
    "distiller": "蒸馏官",
    "paper_writer": "论文写手",
}


def _load_first_existing_env(paths: tuple[str, ...] = (".env", ".env.example")) -> None:
    for candidate in paths:
        env_path = APP_ROOT / candidate
        if not env_path.exists():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ[key.strip()] = value.strip().strip('"').strip("'")
        return


_load_first_existing_env()

from src.agents import (  # noqa: E402
    CriticAgent,
    DistillerAgent,
    ModelerAgent,
    PaperWriterAgent,
    PlannerAgent,
)
from src.config import (  # noqa: E402
    ROLE_ENV_OVERRIDE,
    ModelSpec,
    OrchestratorConfig,
    list_known_model_names,
    resolve_role_binding,
)
from src.llm_client import LLMClient  # noqa: E402
from src.orchestrator import HOOK_CONTINUE, HOOK_STOP, Orchestrator  # noqa: E402
from src.state import ProblemSpec  # noqa: E402


def _env_state_key(name: str) -> str:
    return f"envcfg_{name}"


def _env_override_key(role: str) -> str:
    return f"envcfg_override_{role}"


def _env_read_path() -> Path:
    env_path = APP_ROOT / ".env"
    if env_path.exists():
        return env_path
    example_path = APP_ROOT / ".env.example"
    if example_path.exists():
        return example_path
    return env_path


def _read_env_map(path: Path | None = None) -> dict[str, str]:
    target = path or _env_read_path()
    if not target.exists():
        return {}

    values: dict[str, str] = {}
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _write_env_updates(updates: dict[str, str]) -> Path:
    target = APP_ROOT / ".env"
    source = target if target.exists() else _env_read_path()
    original_text = source.read_text(encoding="utf-8") if source.exists() else ""
    lines = original_text.splitlines()
    updated_keys: set[str] = set()
    rendered_lines: list[str] = []

    for raw_line in lines:
        stripped = raw_line.strip()
        if stripped and not stripped.startswith("#") and "=" in raw_line:
            key, _ = raw_line.split("=", 1)
            env_key = key.strip()
            if env_key in updates:
                rendered_lines.append(f"{env_key}={updates[env_key]}")
                updated_keys.add(env_key)
                continue
        rendered_lines.append(raw_line)

    for env_key, env_value in updates.items():
        if env_key not in updated_keys:
            rendered_lines.append(f"{env_key}={env_value}")

    target.write_text("\n".join(rendered_lines).rstrip() + "\n", encoding="utf-8")
    return target


def _apply_env_updates_to_process(updates: dict[str, str]) -> None:
    for key, value in updates.items():
        os.environ[key] = value


def _initialize_env_editor_state(force: bool = False) -> None:
    env_map = _read_env_map()
    signature = json.dumps(env_map, ensure_ascii=False, sort_keys=True)
    if not force and st.session_state.get("_env_editor_signature") == signature:
        return

    for env_key, _ in ENV_API_FIELDS:
        st.session_state[_env_state_key(env_key)] = env_map.get(env_key, os.getenv(env_key, "").strip())

    for env_key, _, fallback in ENV_MODEL_FIELDS:
        st.session_state[_env_state_key(env_key)] = env_map.get(env_key, os.getenv(env_key, fallback).strip() or fallback)

    model_choices = ["自动"] + list_known_model_names()
    for role, env_key in ROLE_ENV_OVERRIDE.items():
        current_value = env_map.get(env_key, os.getenv(env_key, "").strip()) or "自动"
        st.session_state[_env_override_key(role)] = current_value if current_value in model_choices else "自动"

    st.session_state["_env_editor_signature"] = signature
    st.session_state["_env_source_name"] = _env_read_path().name


def _collect_env_editor_updates() -> dict[str, str]:
    updates: dict[str, str] = {}
    for env_key, _ in ENV_API_FIELDS:
        updates[env_key] = st.session_state.get(_env_state_key(env_key), "").strip()
    for env_key, _, fallback in ENV_MODEL_FIELDS:
        updates[env_key] = st.session_state.get(_env_state_key(env_key), fallback).strip() or fallback
    for role, env_key in ROLE_ENV_OVERRIDE.items():
        selected = st.session_state.get(_env_override_key(role), "自动")
        updates[env_key] = "" if selected == "自动" else selected
    return updates


def _resolved_binding_summary() -> dict[str, str]:
    try:
        binding = resolve_role_binding()
        return {role: f"{spec.name} -> {spec.model}" for role, spec in binding.items()}
    except Exception as exc:
        return {"error": str(exc)}


def _ensure_form_state() -> None:
    _initialize_env_editor_state()
    st.session_state.setdefault("title_input", DEFAULT_TITLE)
    st.session_state.setdefault("desc_input", DEFAULT_DESCRIPTION)
    st.session_state.setdefault("data_desc_input", "")
    st.session_state.setdefault("extra_input", "")
    st.session_state.setdefault("task_hint_label", "自动判断")
    st.session_state.setdefault("custom_api_enabled", False)
    st.session_state.setdefault("custom_api_key", os.getenv("DEEPSEEK_API_KEY", "").strip())
    st.session_state.setdefault("custom_base_url", DEFAULT_BASE_URL)
    st.session_state.setdefault("custom_model_name", os.getenv("DEEPSEEK_PRO_MODEL", DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME)
    st.session_state.setdefault("doc_source_signature", "")
    st.session_state.setdefault("doc_source_name", "")
    st.session_state.setdefault("other_project_path", str(APP_ROOT.parent))


def _decode_bytes(raw: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _normalize_text(text: str) -> str:
    text = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(re.sub(r"[ \t]+$", "", line) for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _normalize_base_url(url: str) -> str:
    return url.strip().rstrip("/")


def _extract_docx_text(raw: bytes) -> str:
    try:
        with ZipFile(io.BytesIO(raw)) as archive:
            xml_bytes = archive.read("word/document.xml")
    except (BadZipFile, KeyError, ValueError):
        return ""

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return ""

    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs: list[str] = []
    for paragraph in root.findall(".//w:p", ns):
        fragments = [node.text for node in paragraph.findall(".//w:t", ns) if node.text]
        line = "".join(fragments).strip()
        if line:
            paragraphs.append(line)
    return _normalize_text("\n".join(paragraphs))


def _extract_uploaded_text(uploaded_file) -> str:
    if uploaded_file is None:
        return ""
    suffix = Path(uploaded_file.name).suffix.lower()
    raw = uploaded_file.getvalue()
    if suffix == ".docx":
        return _extract_docx_text(raw)
    if suffix in TEXT_PREVIEW_SUFFIXES:
        return _normalize_text(_decode_bytes(raw))
    return ""


def _sync_document_upload(uploaded_file) -> None:
    if uploaded_file is None:
        return
    signature = f"{uploaded_file.name}:{len(uploaded_file.getvalue())}"
    if st.session_state.get("doc_source_signature") == signature:
        return

    st.session_state["doc_source_signature"] = signature
    st.session_state["doc_source_name"] = uploaded_file.name
    extracted = _extract_uploaded_text(uploaded_file)
    if extracted:
        st.session_state["title_input"] = Path(uploaded_file.name).stem
        st.session_state["desc_input"] = extracted


def _build_custom_binding(api_key: str, base_url: str, model_name: str) -> dict[str, ModelSpec]:
    api_key = api_key.strip()
    if not api_key:
        raise RuntimeError("已勾选“使用我自己的 API”，但还没有填写 API Key。")

    os.environ["CUSTOM_OPENAI_API_KEY"] = api_key
    normalized_base_url = _normalize_base_url(base_url) or DEFAULT_BASE_URL
    normalized_model_name = model_name.strip() or DEFAULT_MODEL_NAME
    supports_thinking = "deepseek" in normalized_base_url.lower() or "deepseek" in normalized_model_name.lower()
    thinker_extra = {"thinking": {"type": "enabled"}} if supports_thinking else {}

    fast_spec = ModelSpec(
        name="custom-openai-fast",
        provider="custom",
        model=normalized_model_name,
        base_url=normalized_base_url,
        api_key_env="CUSTOM_OPENAI_API_KEY",
        temperature=0.4,
        supports_json_mode=True,
        request_timeout=180.0,
    )
    think_spec = ModelSpec(
        name="custom-openai-think",
        provider="custom",
        model=normalized_model_name,
        base_url=normalized_base_url,
        api_key_env="CUSTOM_OPENAI_API_KEY",
        temperature=0.3,
        supports_json_mode=True,
        request_timeout=600.0,
        extra_body=thinker_extra,
    )
    return {
        "planner": think_spec,
        "modeler_optim": think_spec,
        "modeler_stat": think_spec,
        "modeler_mech": think_spec,
        "modeler_graph": think_spec,
        "modeler_meta": think_spec,
        "critic": think_spec,
        "distiller": fast_spec,
        "paper_writer": fast_spec,
    }


def _binding_snapshot(binding: dict[str, ModelSpec]) -> dict[str, dict[str, object]]:
    return {
        role: {
            "name": spec.name,
            "model": spec.model,
            "base_url": spec.base_url,
            "thinking": bool(spec.extra_body.get("thinking")) if spec.extra_body else False,
        }
        for role, spec in binding.items()
    }


def _extract_markdown_outline(markdown_text: str) -> list[str]:
    outline: list[str] = []
    for line in markdown_text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if match:
            indent = "  " * (len(match.group(1)) - 1)
            outline.append(f"{indent}- {match.group(2)}")
    return outline


def _preview_text_for_path(path: Path, max_chars: int = 12000) -> tuple[str, str]:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        text = _extract_docx_text(path.read_bytes())
        mode = "text"
    elif suffix == ".json":
        payload = _load_json(path, None)
        text = json.dumps(payload, ensure_ascii=False, indent=2) if payload is not None else _read_text(path)
        mode = "json"
    elif suffix == ".md":
        text = _normalize_text(_read_text(path))
        mode = "markdown"
    elif suffix in TEXT_PREVIEW_SUFFIXES:
        text = _normalize_text(_read_text(path))
        mode = "python" if suffix == ".py" else "text"
    else:
        return "binary", ""

    if not text:
        return "text", "未提取到可读文本。"
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n...[预览已截断]"
    return mode, text


def _open_local_path(path_text: str) -> tuple[bool, str]:
    target_text = path_text.strip()
    if not target_text:
        return False, "路径为空。"

    target = Path(target_text).expanduser()
    if not target.exists():
        return False, f"路径不存在：{target}"

    try:
        os.startfile(str(target))  # type: ignore[attr-defined]
    except Exception as exc:
        return False, f"打开失败：{exc}"
    return True, f"已打开：{target}"


def _collect_runs() -> list[Path]:
    if not RUNS_ROOT.exists():
        return []
    return sorted((path for path in RUNS_ROOT.iterdir() if path.is_dir()), key=lambda item: item.name, reverse=True)


def _load_json(path: Path, default: object) -> object:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return _decode_bytes(path.read_bytes())
    except Exception:
        return ""


def _save_uploaded_file(uploaded_file) -> str | None:
    if uploaded_file is None:
        return None
    UPLOADS_ROOT.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = UPLOADS_ROOT / f"{timestamp}_{uploaded_file.name.replace(' ', '_')}"
    target.write_bytes(uploaded_file.getbuffer())
    return str(target)


def _normalized_status(run_dir: Path) -> dict:
    status = _load_json(run_dir / "status.json", {})
    if not isinstance(status, dict):
        status = {}
    report = _load_json(run_dir / "final_report.json", {})
    if isinstance(report, dict):
        status.setdefault("iteration", report.get("iterations"))
        status.setdefault("global_best_score", report.get("best_score"))
        status.setdefault("best_score", report.get("best_score"))
        status.setdefault("best_agent", report.get("best_agent"))
        status.setdefault("global_best_agent", report.get("best_agent"))
        status.setdefault("best_approach", report.get("best_approach"))
        status.setdefault("stop_reason", report.get("stop_reason"))
    return status


def _load_solution_sets(run_dir: Path) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = {}
    for path in sorted(run_dir.glob("iter*_solutions.json")):
        iter_name = path.stem.split("_")[0]
        payload = _load_json(path, [])
        if isinstance(payload, list):
            result[iter_name] = payload
    return result


def _file_review_hook(run_dir: Path, timeout_sec: int = 300):
    """文件信号 hook：等待 control.json 出现 action 字段；超时自动 continue。"""

    def hook(it: int, status: dict) -> str:
        ctrl = run_dir / "control.json"
        wait_marker = run_dir / "_waiting_review.json"
        wait_marker.write_text(
            json.dumps(
                {
                    "iteration": it,
                    **status,
                    "deadline_ts": time.time() + timeout_sec,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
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


def start_run(
    problem: ProblemSpec,
    max_iter: int,
    target_score: float,
    hil: bool,
    hil_timeout: int,
    use_planner: bool,
    role_binding: dict[str, ModelSpec] | None = None,
    source_document_text: str = "",
    launch_meta: dict | None = None,
) -> Path:
    bind = role_binding or resolve_role_binding()
    planner = PlannerAgent(LLMClient(bind["planner"]))
    modelers = [
        ModelerAgent("M1_optim", "optimization", LLMClient(bind["modeler_optim"])),
        ModelerAgent("M2_stat", "statistical_ml", LLMClient(bind["modeler_stat"])),
        ModelerAgent("M3_mech", "mechanistic", LLMClient(bind["modeler_mech"])),
        ModelerAgent("M4_graph", "graph_simulation", LLMClient(bind["modeler_graph"])),
        ModelerAgent("M5_meta", "metaheuristic", LLMClient(bind["modeler_meta"])),
    ]
    critic = CriticAgent(LLMClient(bind["critic"]))
    distiller = DistillerAgent(LLMClient(bind["distiller"]))
    paper_writer = PaperWriterAgent(LLMClient(bind["paper_writer"]))
    cfg = OrchestratorConfig(
        max_iterations=max_iter,
        target_score=target_score,
        patience=2,
        min_delta=2.0,
        sandbox_timeout_sec=45,
    )
    orch = Orchestrator(
        problem,
        modelers,
        critic,
        distiller,
        cfg,
        planner=(planner if use_planner else None),
        review_hook=None,
    )
    if hil:
        orch.review_hook = _file_review_hook(orch.run_dir, hil_timeout)

    if source_document_text.strip():
        (orch.run_dir / "source_document.txt").write_text(_normalize_text(source_document_text), encoding="utf-8")
    if launch_meta:
        (orch.run_dir / "launch_config.json").write_text(
            json.dumps(launch_meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _bg() -> None:
        try:
            report = orch.run()
            if report.best_solution is not None:
                paper_md = paper_writer.write(problem, report.best_solution, report.history)
                (orch.run_dir / "paper.md").write_text(paper_md, encoding="utf-8")
        except Exception as exc:
            (orch.run_dir / "error.log").write_text(repr(exc), encoding="utf-8")

    threading.Thread(target=_bg, daemon=True).start()
    return orch.run_dir


def _render_solution_detail(run_dir: Path, selected_iter: str, selected_solution: dict) -> None:
    detail_left, detail_right = st.columns([1.3, 1])
    with detail_left:
        st.subheader(f"方案详情：{selected_solution.get('agent_id')}")
        info_cols = st.columns(3)
        info_cols[0].metric("得分", selected_solution.get("score") or "-")
        info_cols[1].metric("裁决", selected_solution.get("verdict") or "-")
        info_cols[2].metric("方法", selected_solution.get("approach") or "-")

        critic_feedback = selected_solution.get("critic_feedback") or {}
        if critic_feedback:
            st.markdown("**评审反馈**")
            st.json(critic_feedback)

        exec_result = selected_solution.get("exec_result") or {}
        if exec_result:
            exec_tabs = st.tabs(["执行摘要", "stdout", "stderr"])
            with exec_tabs[0]:
                st.json(
                    {
                        "success": exec_result.get("success"),
                        "returncode": exec_result.get("returncode"),
                        "captured": exec_result.get("captured"),
                    }
                )
            with exec_tabs[1]:
                st.code(exec_result.get("stdout_tail") or "无 stdout 输出", language="text")
            with exec_tabs[2]:
                st.code(exec_result.get("stderr_tail") or "无 stderr 输出", language="text")

    with detail_right:
        iter_index = selected_solution.get("iteration") or int(selected_iter.replace("iter", ""))
        solution_code_path = run_dir / f"iter{iter_index}_{selected_solution.get('agent_id')}" / "solution.py"
        st.subheader("代码预览")
        if solution_code_path.exists():
            code_text = _read_text(solution_code_path)
            st.code(code_text, language="python")
            st.download_button(
                "下载该方案代码",
                data=solution_code_path.read_bytes(),
                file_name=f"{solution_code_path.parent.name}_solution.py",
                mime="text/x-python",
                width="stretch",
            )
        else:
            st.info("该方案代码文件暂不可用。")

        with st.expander("原始模型输出 JSON", expanded=False):
            st.json(selected_solution.get("raw_response") or {})


st.set_page_config(page_title="数学建模项目工具台", page_icon="🧮", layout="wide", initial_sidebar_state="collapsed")
_ensure_form_state()
st.title("🧮 数学建模项目工具台")
st.caption("把题面文稿、数据文件、运行控制、方案细节和论文导出统一放到一个可操作的项目工作台里。")
settings_col, main_col = st.columns([5, 7], gap="large")


with settings_col:
    st.header("项目启动区")
    current_env_model = os.getenv("DEEPSEEK_PRO_MODEL", DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME
    st.success(f"当前环境主模型：{current_env_model}")
    st.caption(
        f"当前配置来源：{st.session_state.get('_env_source_name', _env_read_path().name)}；"
        "未启用自定义 API 时，页面会直接使用这里的 API Key、模型 ID 和角色覆盖设置。"
    )

    env_tools_col1, env_tools_col2 = st.columns(2)
    if env_tools_col1.button("重新读取 .env", width="stretch"):
        _load_first_existing_env()
        _initialize_env_editor_state(force=True)
        st.session_state["custom_api_key"] = os.getenv("DEEPSEEK_API_KEY", "").strip()
        st.session_state["custom_model_name"] = os.getenv("DEEPSEEK_PRO_MODEL", DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME
        st.rerun()
    if env_tools_col2.button("保存并应用 .env", width="stretch"):
        updates = _collect_env_editor_updates()
        saved_path = _write_env_updates(updates)
        _apply_env_updates_to_process(updates)
        _initialize_env_editor_state(force=True)
        st.session_state["custom_api_key"] = os.getenv("DEEPSEEK_API_KEY", "").strip()
        st.session_state["custom_model_name"] = os.getenv("DEEPSEEK_PRO_MODEL", DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME
        st.session_state["notice"] = f"已同步环境配置：{saved_path.name}"
        st.rerun()

    with st.expander("同步 .env 中的 API 与模型设置", expanded=False):
        st.caption("这里修改的是项目环境配置。保存后，新的启动任务会直接吃到这些值。")

        api_cols = st.columns(2)
        for index, (env_key, label) in enumerate(ENV_API_FIELDS):
            with api_cols[index % 2]:
                st.text_input(label, type="password", key=_env_state_key(env_key))

        st.markdown("**模型 ID**")
        for env_key, label, _ in ENV_MODEL_FIELDS:
            st.text_input(label, key=_env_state_key(env_key))

        st.markdown("**角色覆盖（写回 .env）**")
        model_choices = ["自动"] + list_known_model_names()
        override_cols = st.columns(2)
        for index, (role, _) in enumerate(ROLE_ENV_OVERRIDE.items()):
            with override_cols[index % 2]:
                st.selectbox(ROLE_LABELS.get(role, role), model_choices, key=_env_override_key(role))

        st.markdown("**当前解析结果**")
        st.json(_resolved_binding_summary())

    use_custom_api = st.checkbox("使用我自己的 API", key="custom_api_enabled")
    if use_custom_api:
        with st.expander("自定义接口参数", expanded=True):
            st.text_input("API Key", type="password", key="custom_api_key")
            st.text_input("接口地址（base_url）", key="custom_base_url")
            st.text_input("模型 ID", key="custom_model_name")
            st.caption("默认按 OpenAI 兼容接口发起请求；若填写的是 DeepSeek 接口，会自动使用 V4 Pro 的 thinking 参数。")
    elif not os.getenv("DEEPSEEK_API_KEY", "").strip():
        st.warning("当前未检测到 DeepSeek API Key。请先执行“一键构建”，或勾选“使用我自己的 API”。")

    st.divider()
    st.header("题面与文稿")
    document_upload = st.file_uploader(
        "拖入题目文稿（支持 docx / txt / md）",
        type=["docx", "txt", "md"],
        key="document_uploader",
    )
    if document_upload is not None:
        _sync_document_upload(document_upload)
        st.info(f"已载入文稿：{document_upload.name}。内容已经放入下方输入框，可直接阅读和编辑。")
    else:
        st.caption("可以直接粘贴题面，也可以先把 Word 文稿拖进来。")

    title = st.text_input("项目标题", key="title_input")
    desc = st.text_area(
        "题面 / 文稿（可直接编辑）",
        height=260,
        key="desc_input",
        placeholder="这里支持直接编辑从 docx 提取出的文本。",
    )
    uploaded = st.file_uploader(
        "拖入数据文件（可选）",
        type=["csv", "xlsx", "xls", "json", "txt", "md"],
        key="data_uploader",
    )
    data_desc = st.text_area("数据说明（可选）", height=90, key="data_desc_input")
    extra = st.text_area("输出要求 / 限制条件（可选）", height=90, key="extra_input")
    task_hint_label = st.selectbox("任务类型（中文设置，后台自动映射）", list(TASK_HINT_OPTIONS), key="task_hint_label")
    task_hint = TASK_HINT_OPTIONS[task_hint_label]

    st.divider()
    st.header("终止条件与运行参数")
    max_iter = st.number_input("最大轮数", 1, 20, 10)
    target_score = st.number_input("目标分数下限", 0.0, 100.0, 85.0, 1.0)
    st.caption("达到目标分数会提前结束；否则运行到最大轮数后自动输出当前最佳方案。")
    use_planner = st.checkbox("启用方向官审题", value=True)
    hil = st.checkbox("需要人工中期复审", value=True)
    hil_timeout = st.number_input("复审等待秒数", 5, 1800, 120)
    action_col1, action_col2 = st.columns(2)
    if action_col1.button("启动项目", type="primary", width="stretch"):
        if not desc.strip():
            st.error("请先填写题面，或者直接拖入 docx 文稿。")
        else:
            try:
                data_path = _save_uploaded_file(uploaded)
                document_path = _save_uploaded_file(document_upload)
                role_binding = (
                    _build_custom_binding(
                        st.session_state.get("custom_api_key", ""),
                        st.session_state.get("custom_base_url", DEFAULT_BASE_URL),
                        st.session_state.get("custom_model_name", DEFAULT_MODEL_NAME),
                    )
                    if use_custom_api
                    else resolve_role_binding()
                )
                launch_meta = {
                    "title": title,
                    "task_type_label": task_hint_label,
                    "task_type_hint": task_hint,
                    "max_iterations": int(max_iter),
                    "target_score": float(target_score),
                    "use_planner": use_planner,
                    "hil": hil,
                    "hil_timeout": int(hil_timeout),
                    "custom_api_enabled": bool(use_custom_api),
                    "api_base_url": (
                        _normalize_base_url(st.session_state.get("custom_base_url", DEFAULT_BASE_URL))
                        if use_custom_api
                        else role_binding["planner"].base_url
                    ),
                    "model_name": (
                        st.session_state.get("custom_model_name", DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME
                        if use_custom_api
                        else (os.getenv("DEEPSEEK_PRO_MODEL", "").strip() or role_binding["planner"].model)
                    ),
                    "document_file": document_path,
                    "data_file": data_path,
                    "role_binding": _binding_snapshot(role_binding),
                }
                problem = ProblemSpec(
                    title=title,
                    description=desc,
                    data_description=data_desc,
                    data_path=data_path,
                    extra_constraints=extra,
                    task_type_hint=task_hint,
                )
                run_dir = start_run(
                    problem,
                    int(max_iter),
                    float(target_score),
                    hil,
                    int(hil_timeout),
                    use_planner,
                    role_binding=role_binding,
                    source_document_text=desc,
                    launch_meta=launch_meta,
                )
                st.session_state["run_dir"] = str(run_dir)
                st.session_state["notice"] = f"已启动：{run_dir.name}"
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    runs = _collect_runs()
    if action_col2.button("载入最新运行", width="stretch") and runs:
        st.session_state["run_dir"] = str(runs[0])
        st.rerun()

    st.divider()
    st.header("历史运行")
    runs = _collect_runs()
    if runs:
        run_names = [run.name for run in runs]
        current_name = Path(st.session_state.get("run_dir", str(runs[0]))).name
        default_idx = run_names.index(current_name) if current_name in run_names else 0
        selected_name = st.selectbox("选择运行记录", run_names, index=default_idx)
        if st.button("切换到此运行", width="stretch"):
            st.session_state["run_dir"] = str(RUNS_ROOT / selected_name)
            st.rerun()
    else:
        st.caption("还没有历史运行记录。")

    st.divider()
    st.header("快捷工具")
    st.text_input("当前项目路径", value=str(APP_ROOT), disabled=True)
    quick_col1, quick_col2 = st.columns(2)
    if quick_col1.button("打开当前项目", width="stretch"):
        ok, message = _open_local_path(str(APP_ROOT))
        (st.success if ok else st.error)(message)
    if quick_col2.button("打开运行目录", width="stretch"):
        ok, message = _open_local_path(str(RUNS_ROOT))
        (st.success if ok else st.error)(message)

    quick_col3, quick_col4 = st.columns(2)
    if quick_col3.button("打开上传目录", width="stretch"):
        ok, message = _open_local_path(str(UPLOADS_ROOT))
        (st.success if ok else st.error)(message)
    current_run_target = st.session_state.get("run_dir", str(RUNS_ROOT))
    if quick_col4.button("打开当前运行", width="stretch"):
        ok, message = _open_local_path(current_run_target)
        (st.success if ok else st.error)(message)

    st.text_input("打开其他项目 / 目录", key="other_project_path")
    if st.button("打开该路径", width="stretch"):
        ok, message = _open_local_path(st.session_state.get("other_project_path", ""))
        (st.success if ok else st.error)(message)

    st.divider()
    st.header("本地脚本")
    st.code("一键构建.bat\n一键启动.bat", language="text")
    st.caption("一键构建负责建环境，一键启动负责打开工具台。")


with main_col:
    runs = _collect_runs()
    if "run_dir" not in st.session_state and runs:
        st.session_state["run_dir"] = str(runs[0])

    run_dir = Path(st.session_state["run_dir"]) if st.session_state.get("run_dir") else None
    notice = st.session_state.pop("notice", None) if "notice" in st.session_state else None
    if notice:
        st.success(notice)

    if run_dir is None or not run_dir.exists():
        intro_col1, intro_col2 = st.columns([1.6, 1])
        with intro_col1:
            st.subheader("如何使用这套工具")
            st.markdown(
                "1. 直接把 docx 题面拖到左侧，文本会自动提取到可编辑区。\n"
                "2. 设置最大轮数和目标分数下限，明确终止条件。\n"
                "3. 需要自己的接口时，勾选“使用我自己的 API”再填 key 和 base_url。\n"
                "4. 运行后在“方案工作台”看每个 agent 的结果，在“论文预览”和“文件与下载”看整理后的文本。"
            )
        with intro_col2:
            st.info("当前还没有选中的运行记录。先在左侧发起第一次项目，或者载入已有运行。")
        st.stop()

    status = _normalized_status(run_dir)
    solution_sets = _load_solution_sets(run_dir)
    paper_text = _read_text(run_dir / "paper.md")
    paper_clean_text = _normalize_text(paper_text) if paper_text else ""
    paper_outline = _extract_markdown_outline(paper_text) if paper_text else []
    distilled_files = sorted(run_dir.glob("iter*_distilled.md"))
    best_solution_text = _read_text(run_dir / "best_solution.py")
    best_solution_meta = _load_json(run_dir / "best_solution.json", {})
    plan_payload = _load_json(run_dir / "plan.json", {})
    launch_config = _load_json(run_dir / "launch_config.json", {})
    source_document_text = _read_text(run_dir / "source_document.txt")

    st.caption(f"当前运行目录：{run_dir}")

    metric_cols = st.columns(4)
    metric_cols[0].metric("阶段", status.get("phase", "-"))
    metric_cols[1].metric("轮次", status.get("iteration") or "-")
    metric_cols[2].metric("最佳得分", status.get("global_best_score") or status.get("best_score") or "-")
    metric_cols[3].metric("最佳 Agent", status.get("global_best_agent") or status.get("best_agent") or "-")

    if status.get("stop_reason"):
        st.info(f"停止原因：{status.get('stop_reason')}")

    download_cols = st.columns(3)
    paper_path = run_dir / "paper.md"
    if paper_path.exists():
        download_cols[0].download_button(
            "下载论文 Markdown",
            data=paper_path.read_bytes(),
            file_name=f"{run_dir.name}_paper.md",
            mime="text/markdown",
            width="stretch",
        )
    best_solution_path = run_dir / "best_solution.py"
    if best_solution_path.exists():
        download_cols[1].download_button(
            "下载最优代码",
            data=best_solution_path.read_bytes(),
            file_name=f"{run_dir.name}_best_solution.py",
            mime="text/x-python",
            width="stretch",
        )
    report_path = run_dir / "final_report.json"
    if report_path.exists():
        download_cols[2].download_button(
            "下载最终报告",
            data=report_path.read_bytes(),
            file_name=f"{run_dir.name}_final_report.json",
            mime="application/json",
            width="stretch",
        )

    tab_overview, tab_solutions, tab_paper, tab_files = st.tabs(["总览", "方案工作台", "论文预览", "文件与下载"])

    with tab_overview:
        overview_left, overview_right = st.columns([1.7, 1])
        with overview_left:
            st.subheader("状态总览")
            if status.get("modelers"):
                state_cols = st.columns(len(status["modelers"]))
                for index, (agent_id, state_text) in enumerate(status["modelers"].items()):
                    emoji = {"pending": "⏳", "running": "🔄", "done": "✅"}.get(
                        state_text,
                        "❌" if str(state_text).startswith("failed") else "❓",
                    )
                    state_cols[index].markdown(f"**{emoji} {agent_id}**  \n{state_text}")
            else:
                st.caption("当前没有 modeler 实时状态，通常说明本轮已经结束。")

            if status.get("phase") == "reviewing":
                total = status.get("total_to_review", 1) or 1
                done = status.get("reviewed", 0)
                st.progress(done / total, text=f"评审中 {done}/{total}")

            if launch_config:
                with st.expander("本次启动配置", expanded=False):
                    st.json(launch_config)

            if source_document_text:
                with st.expander("题面原文 / 提取文本", expanded=False):
                    st.code(source_document_text, language="text")

            if plan_payload:
                with st.expander("Planner 路线图", expanded=True):
                    st.json(plan_payload)

            if distilled_files:
                with st.expander("最新蒸馏摘要", expanded=False):
                    st.markdown(_normalize_text(_read_text(distilled_files[-1])))

            error_log = _read_text(run_dir / "error.log")
            if error_log:
                st.error(error_log[:1000])

        with overview_right:
            st.subheader("人工复审")
            waiting_path = run_dir / "_waiting_review.json"
            if waiting_path.exists():
                waiting_info = _load_json(waiting_path, {})
                if isinstance(waiting_info, dict):
                    remaining = max(0, int(waiting_info.get("deadline_ts", 0) - time.time()))
                    st.warning(f"等待中，{remaining}s 后自动继续")
                    st.json(waiting_info)
                review_col1, review_col2 = st.columns(2)
                if review_col1.button("继续", width="stretch"):
                    (run_dir / "control.json").write_text(json.dumps({"action": HOOK_CONTINUE}), encoding="utf-8")
                    st.rerun()
                if review_col2.button("停止", width="stretch"):
                    (run_dir / "control.json").write_text(json.dumps({"action": HOOK_STOP}), encoding="utf-8")
                    st.rerun()
            else:
                st.info("当前无待处理复审。")

            st.subheader("事件流")
            events_path = run_dir / "events.jsonl"
            if events_path.exists():
                lines = _read_text(events_path).strip().splitlines()[-20:]
                for line in reversed(lines):
                    try:
                        event = json.loads(line)
                        ts = str(event.get("ts", ""))[-8:]
                        event_type = event.get("type", "?")
                        rest = {key: value for key, value in event.items() if key not in {"ts", "type"}}
                        emoji = {"modeler_done": "✅", "modeler_failed": "❌", "reviewed": "📝"}.get(event_type, "•")
                        st.caption(f"{emoji} {ts} {event_type} {rest}")
                    except Exception:
                        pass

    with tab_solutions:
        if not solution_sets:
            st.info("当前运行还没有产出方案结果。")
        else:
            iter_names = list(solution_sets.keys())
            selected_iter = st.selectbox("选择轮次", iter_names, index=len(iter_names) - 1)
            current_solutions = solution_sets[selected_iter]
            summary_cols = st.columns(len(current_solutions))
            for index, solution in enumerate(current_solutions):
                verdict = solution.get("verdict") or "?"
                emoji = {"PASS": "✅", "REVISE": "🟡", "REJECT": "❌"}.get(verdict, "❓")
                summary_cols[index].markdown(
                    f"**{emoji} {solution.get('agent_id')}**  \n{solution.get('approach')}  \nscore={solution.get('score', '-')}"
                )

            solution_labels = [f"{item.get('agent_id')} | {item.get('approach')} | {item.get('score', '-')}" for item in current_solutions]
            selected_label = st.radio("查看哪个方案", solution_labels, horizontal=True)
            selected_solution = current_solutions[solution_labels.index(selected_label)]
            _render_solution_detail(run_dir, selected_iter, selected_solution)

    with tab_paper:
        st.subheader("论文预览")
        paper_tabs = st.tabs(["阅读版", "结构提纲", "原始 Markdown"])
        with paper_tabs[0]:
            if paper_clean_text:
                st.markdown(paper_clean_text)
            else:
                st.info("当前运行还没有生成 paper.md。")
        with paper_tabs[1]:
            if paper_outline:
                for item in paper_outline:
                    st.write(item)
            elif paper_clean_text:
                st.code(paper_clean_text, language="text")
            else:
                st.info("当前还没有可整理的论文结构。")
        with paper_tabs[2]:
            if paper_text:
                st.code(paper_text, language="markdown")
            else:
                st.info("当前运行还没有生成 paper.md。")

        if isinstance(best_solution_meta, dict) and best_solution_meta:
            with st.expander("最优方案摘要", expanded=False):
                st.json(best_solution_meta)

        if best_solution_text:
            with st.expander("最优代码", expanded=False):
                st.code(best_solution_text, language="python")

    with tab_files:
        st.subheader("文件与下载")
        st.caption("这里会先做一轮文本整理或提取，再展示预览，方便快速阅读。")
        file_items = sorted(run_dir.iterdir())
        file_rows = [
            {
                "名称": item.name,
                "类型": "目录" if item.is_dir() else (item.suffix.lower() or "无后缀"),
                "大小": f"{item.stat().st_size / 1024:.1f} KB" if item.is_file() else "目录",
            }
            for item in file_items
        ]
        if file_rows:
            st.dataframe(file_rows, width="stretch", hide_index=True)

        preview_candidates = [item for item in file_items if item.is_file()]
        if preview_candidates:
            default_preview_name = "paper.md" if any(item.name == "paper.md" for item in preview_candidates) else preview_candidates[0].name
            selected_file_name = st.selectbox(
                "选择文件查看整理版",
                [item.name for item in preview_candidates],
                index=[item.name for item in preview_candidates].index(default_preview_name),
            )
            selected_file = next(item for item in preview_candidates if item.name == selected_file_name)
            preview_mode, preview_text = _preview_text_for_path(selected_file)
            file_tabs = st.tabs(["整理后预览", "下载", "原始内容"])
            with file_tabs[0]:
                if preview_mode == "markdown":
                    st.markdown(preview_text)
                elif preview_mode == "json":
                    st.code(preview_text, language="json")
                elif preview_mode == "python":
                    st.code(preview_text, language="python")
                elif preview_mode == "binary":
                    st.info("这个文件更适合直接下载查看。")
                else:
                    st.code(preview_text, language="text")
            with file_tabs[1]:
                st.download_button(
                    f"下载 {selected_file.name}",
                    data=selected_file.read_bytes(),
                    file_name=selected_file.name,
                    mime="application/octet-stream",
                    width="stretch",
                    key=f"download-{selected_file.name}",
                )
            with file_tabs[2]:
                if preview_mode == "binary":
                    st.info("二进制文件不直接展示原始内容。")
                elif selected_file.suffix.lower() == ".md":
                    st.code(_read_text(selected_file), language="markdown")
                elif selected_file.suffix.lower() == ".py":
                    st.code(_read_text(selected_file), language="python")
                elif selected_file.suffix.lower() == ".json":
                    st.code(_read_text(selected_file), language="json")
                else:
                    st.code(_read_text(selected_file), language="text")
        else:
            st.info("当前运行目录还没有可供下载的文件。")

    if st.checkbox("自动刷新（运行中）", value=True):
        if status.get("phase") != "done":
            time.sleep(1.2)
            st.rerun()
