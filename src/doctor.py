"""自检脚本：扫描可用 API key、解析角色绑定、对每家厂商发一次最小请求验证连通性。

用法：
    & ".\.venv\Scripts\python.exe" -m src.doctor
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

# 让脚本既可作为模块运行，也可直接 python src/doctor.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ[k.strip()] = v.strip().strip('"').strip("'")


_load_dotenv()

from src.config import get_all_models, list_available_models, resolve_role_binding
from src.llm_client import LLMClient


def main() -> int:
    print("=" * 60)
    print("Math-Agent 环境自检")
    print("=" * 60)

    # 1) Key 扫描
    print("\n[1/3] 扫描已配置的 API key ...")
    all_models = get_all_models()
    avail = list_available_models()
    if not avail:
        print("  ✗ 未检测到任何可用 key。请在 .env 中至少设置：")
        for spec in all_models.values():
            print(f"      {spec.api_key_env}  -> {spec.name}")
        return 1
    for spec in all_models.values():
        flag = "✓" if spec.is_available else "·"
        print(f"  {flag} {spec.name:15s}  ({spec.api_key_env})")

    # 2) 角色绑定
    print("\n[2/3] 解析角色绑定 ...")
    try:
        bind = resolve_role_binding()
    except Exception as e:
        print(f"  ✗ 解析失败：{e}")
        return 2
    for role, spec in bind.items():
        print(f"  {role:15s} -> {spec.name}")

    # 3) 连通性测试（每家厂商发一次最小请求）
    print("\n[3/3] 连通性测试（每家厂商一次最小请求）...")
    by_provider: dict[str, object] = {}
    for spec in bind.values():
        by_provider.setdefault(spec.provider, spec)

    failures: list[str] = []
    for provider, spec in by_provider.items():
        print(f"\n  -> {provider} via {spec.name} ({spec.model})")
        try:
            client = LLMClient(spec, max_retries=1)
            t0 = time.time()
            resp = client.chat(
                system="你是一个测试助手，只回复一个汉字。",
                user="请只回复：好",
                temperature=0.0,
            )
            dt = time.time() - t0
            print(f"     ✓ {dt:.2f}s  返回: {resp.strip()[:30]!r}")
        except Exception as e:
            print(f"     ✗ 失败: {e}")
            traceback.print_exc(limit=1)
            failures.append(provider)

    print("\n" + "=" * 60)
    if failures:
        print(f"自检结束：{len(failures)} 家厂商连通失败 -> {failures}")
        return 3
    print("自检通过 ✓ 可以执行: & '.\\.venv\\Scripts\\python.exe' run.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
