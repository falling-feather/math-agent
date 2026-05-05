"""模型与 API 配置。所有 agent 走 OpenAI 兼容协议（包括 Claude）。

支持的厂商及 base_url：
- DeepSeek:  https://api.deepseek.com                             (OpenAI 原生兼容)
- Anthropic: https://api.anthropic.com/v1/                        (Claude 的 OpenAI 兼容端点)
- 通义千问:  https://dashscope.aliyuncs.com/compatible-mode/v1
- Kimi:      https://api.moonshot.cn/v1
- 智谱 GLM:  https://open.bigmodel.cn/api/paas/v4

自适应规则：
- 启动时只注册"环境变量已设置"的厂商
- 角色绑定优先级：环境变量覆盖 > AVAILABLE 厂商中的最佳默认 > 报错提示
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# ModelSpec
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    name: str            # 内部别名（也是环境变量覆盖时使用的值）
    provider: str        # deepseek / anthropic / qwen / kimi / zhipu
    model: str           # 实际模型 ID
    base_url: str
    api_key_env: str     # 从哪个环境变量读 key
    temperature: float = 0.7
    supports_json_mode: bool = True  # 部分端点（如 Anthropic 兼容）不支持 response_format
    request_timeout: float = 120.0   # 单次请求超时（秒）
    extra_body: dict[str, Any] = field(default_factory=dict)  # 透传给 chat.completions（如 thinking 开关）

    @property
    def api_key(self) -> str:
        key = os.getenv(self.api_key_env, "")
        if not key:
            raise RuntimeError(
                f"环境变量 {self.api_key_env} 未设置；无法使用 {self.name}。"
            )
        return key

    @property
    def is_available(self) -> bool:
        return bool(os.getenv(self.api_key_env, "").strip())


DEEPSEEK_BASE_URL = "https://api.deepseek.com"
ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1/"
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
KIMI_BASE_URL = "https://api.moonshot.cn/v1"


# ---------------------------------------------------------------------------
# 角色 → 模型 自适应解析
# ---------------------------------------------------------------------------

# 静态首选顺序：每个角色按列表顺序找到第一个 is_available 的即采用。
ROLE_PREFERENCE: dict[str, list[str]] = {
    # 方向官：需要高质量推理→默认 pro-think
    "planner":         ["deepseek-pro-think", "deepseek-pro"],
    # 5 个建模手：全部默认 deepseek-pro-think（思考模式）
    "modeler_optim":   ["deepseek-pro-think", "deepseek-pro"],
    "modeler_stat":    ["deepseek-pro-think", "deepseek-pro"],
    "modeler_mech":    ["deepseek-pro-think", "deepseek-pro"],
    "modeler_graph":   ["deepseek-pro-think", "deepseek-pro"],
    "modeler_meta":    ["deepseek-pro-think", "deepseek-pro"],
    # 评审：严谨，也用 pro-think
    "critic":          ["deepseek-pro-think", "deepseek-pro"],
    # 蒸馏与写作也默认统一到同一个 deepseek-v4-pro 模型，避免前端暴露多模型概念
    "distiller":       ["deepseek-pro", "deepseek-pro-think"],
    "paper_writer":    ["deepseek-pro", "deepseek-pro-think"],
}


# 环境变量覆盖：例如 CRITIC_MODEL=claude-opus 强制 critic 用 claude-opus
ROLE_ENV_OVERRIDE = {
    "planner":         "PLANNER_MODEL",
    "modeler_optim":   "MODELER_OPTIM_MODEL",
    "modeler_stat":    "MODELER_STAT_MODEL",
    "modeler_mech":    "MODELER_MECH_MODEL",
    "modeler_graph":   "MODELER_GRAPH_MODEL",
    "modeler_meta":    "MODELER_META_MODEL",
    "critic":          "CRITIC_MODEL",
    "distiller":       "DISTILLER_MODEL",
    "paper_writer":    "PAPER_WRITER_MODEL",
}


def get_all_models() -> dict[str, ModelSpec]:
    """按当前环境变量实时构造模型目录。"""
    deepseek_chat_model = os.getenv("DEEPSEEK_CHAT_MODEL", "deepseek-chat").strip() or "deepseek-chat"
    deepseek_reasoner_model = os.getenv("DEEPSEEK_REASONER_MODEL", "deepseek-reasoner").strip() or "deepseek-reasoner"
    deepseek_pro_model = os.getenv("DEEPSEEK_PRO_MODEL", "deepseek-v4-pro").strip() or "deepseek-v4-pro"
    claude_opus_model = os.getenv("CLAUDE_OPUS_MODEL", "claude-opus-4-20250514").strip() or "claude-opus-4-20250514"
    claude_sonnet_model = os.getenv("CLAUDE_SONNET_MODEL", "claude-sonnet-4-20250514").strip() or "claude-sonnet-4-20250514"

    models = [
        ModelSpec(
            name="deepseek-v3",
            provider="deepseek",
            model=deepseek_chat_model,
            base_url=DEEPSEEK_BASE_URL,
            api_key_env="DEEPSEEK_API_KEY",
            temperature=0.7,
            supports_json_mode=True,
        ),
        ModelSpec(
            name="deepseek-r1",
            provider="deepseek",
            model=deepseek_reasoner_model,
            base_url=DEEPSEEK_BASE_URL,
            api_key_env="DEEPSEEK_API_KEY",
            temperature=0.3,
            supports_json_mode=True,
        ),
        ModelSpec(
            name="deepseek-pro",
            provider="deepseek",
            model=deepseek_pro_model,
            base_url=DEEPSEEK_BASE_URL,
            api_key_env="DEEPSEEK_API_KEY",
            temperature=0.4,
            supports_json_mode=True,
            request_timeout=180.0,
            extra_body={"thinking": {"type": "disabled"}},
        ),
        ModelSpec(
            name="deepseek-pro-think",
            provider="deepseek",
            model=deepseek_pro_model,
            base_url=DEEPSEEK_BASE_URL,
            api_key_env="DEEPSEEK_API_KEY",
            temperature=0.3,
            supports_json_mode=True,
            request_timeout=600.0,
            extra_body={"thinking": {"type": "enabled"}},
        ),
        ModelSpec(
            name="claude-opus",
            provider="anthropic",
            model=claude_opus_model,
            base_url=ANTHROPIC_BASE_URL,
            api_key_env="ANTHROPIC_API_KEY",
            temperature=0.7,
            supports_json_mode=False,
        ),
        ModelSpec(
            name="claude-sonnet",
            provider="anthropic",
            model=claude_sonnet_model,
            base_url=ANTHROPIC_BASE_URL,
            api_key_env="ANTHROPIC_API_KEY",
            temperature=0.7,
            supports_json_mode=False,
        ),
        ModelSpec(
            name="qwen-max",
            provider="qwen",
            model="qwen-max",
            base_url=QWEN_BASE_URL,
            api_key_env="DASHSCOPE_API_KEY",
        ),
        ModelSpec(
            name="kimi",
            provider="kimi",
            model="moonshot-v1-32k",
            base_url=KIMI_BASE_URL,
            api_key_env="MOONSHOT_API_KEY",
        ),
    ]
    return {model.name: model for model in models}


def list_known_model_names() -> list[str]:
    return list(get_all_models())


ALL_MODELS: dict[str, ModelSpec] = get_all_models()


def resolve_role_binding() -> dict[str, ModelSpec]:
    """根据当前可用 key + 环境变量覆盖，返回每个角色的最终模型选择。"""
    all_models = get_all_models()
    binding: dict[str, ModelSpec] = {}
    for role, prefs in ROLE_PREFERENCE.items():
        # 1. 环境变量强制覆盖
        override = os.getenv(ROLE_ENV_OVERRIDE[role], "").strip()
        if override:
            if override not in all_models:
                raise RuntimeError(
                    f"{ROLE_ENV_OVERRIDE[role]}={override} 不在已知模型列表 {list(all_models)}"
                )
            spec = all_models[override]
            if not spec.is_available:
                raise RuntimeError(
                    f"角色 {role} 被强制指定为 {override}，但其 key ({spec.api_key_env}) 未设置。"
                )
            binding[role] = spec
            continue

        # 2. 自动从首选列表中挑选第一个可用
        chosen = next((all_models[name] for name in prefs if all_models[name].is_available), None)
        if chosen is None:
            available = [m.name for m in all_models.values() if m.is_available]
            raise RuntimeError(
                f"角色 {role} 找不到可用模型。已配置 key 的模型: {available or '（无）'}\n"
                f"请至少设置以下环境变量之一：{[all_models[name].api_key_env for name in prefs]}"
            )
        binding[role] = chosen
    return binding


def list_available_models() -> list[ModelSpec]:
    return [m for m in get_all_models().values() if m.is_available]


# ---------------------------------------------------------------------------
# 调度参数
# ---------------------------------------------------------------------------

@dataclass
class OrchestratorConfig:
    max_iterations: int = 5
    target_score: float = 85.0
    patience: int = 2
    min_delta: float = 2.0
    sandbox_timeout_sec: int = 30
    max_retries_per_call: int = 3
    workdir: str = "./runs"
