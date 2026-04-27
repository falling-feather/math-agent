"""Python 代码执行沙箱：子进程隔离 + 超时 + 工作目录限制。

注意：此沙箱依赖操作系统进程隔离，不抗恶意代码。
比赛场景下用于跑自家 LLM 生成的建模代码，已足够。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass


@dataclass
class ExecResult:
    success: bool
    stdout: str
    stderr: str
    returncode: int
    captured: dict | None  # 通过 _RESULT_JSON_ 协议捕获的结构化结果


# 自动追加在用户代码末尾，鼓励模型把关键指标 dump 到 stdout
RESULT_PROTOCOL_EPILOGUE = textwrap.dedent("""
    # === auto-appended result capture ===
    try:
        import json as _json
        if 'RESULT' in dir():
            print('___RESULT_JSON_BEGIN___')
            print(_json.dumps(RESULT, default=str))
            print('___RESULT_JSON_END___')
    except Exception as _e:
        print(f'[sandbox] RESULT 捕获失败: {_e}')
""")


def run_code(code: str, *, timeout: int = 30, workdir: str | None = None) -> ExecResult:
    """在子进程中执行 code。

    建模手代码若想让 critic 拿到结构化结果，请在脚本末尾构造一个名为 RESULT 的 dict，
    例如: ``RESULT = {"R2": 0.93, "MAPE": 0.07}``。
    沙箱会自动以 JSON 形式回传。
    """
    work = workdir or tempfile.mkdtemp(prefix="mathagent_")
    work = os.path.abspath(work)
    os.makedirs(work, exist_ok=True)
    script_path = os.path.join(work, "solution.py")

    final_code = code.rstrip() + "\n" + RESULT_PROTOCOL_EPILOGUE
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(final_code)

    try:
        proc = subprocess.run(
            [sys.executable, script_path],
            cwd=work,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired as e:
        return ExecResult(
            success=False,
            stdout=(e.stdout or "") if isinstance(e.stdout, str) else "",
            stderr=f"[sandbox] 超时 ({timeout}s) 被强制终止",
            returncode=-1,
            captured=None,
        )

    captured = _extract_result(proc.stdout)
    return ExecResult(
        success=proc.returncode == 0,
        stdout=proc.stdout,
        stderr=proc.stderr,
        returncode=proc.returncode,
        captured=captured,
    )


def _extract_result(stdout: str) -> dict | None:
    begin = stdout.find("___RESULT_JSON_BEGIN___")
    end = stdout.find("___RESULT_JSON_END___")
    if begin < 0 or end < 0 or end <= begin:
        return None
    payload = stdout[begin + len("___RESULT_JSON_BEGIN___") : end].strip()
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None
