"""模型与 API 配置。所有 agent 走 OpenAI 兼容协议（包括 Claude）。

支持的厂商及 base_url：
- DeepSeek:  https://api.deepseek.com/v1                          (OpenAI 原生兼容)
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


# ---------------------------------------------------------------------------
# 已知模型登记表
# ---------------------------------------------------------------------------

DEEPSEEK_V3 = ModelSpec(
    name="deepseek-v3",
    provider="deepseek",
    model=os.getenv("DEEPSEEK_CHAT_MODEL", "deepseek-chat"),
    base_url="https://api.deepseek.com/v1",
    api_key_env="DEEPSEEK_API_KEY",
    temperature=0.7,
    supports_json_mode=True,
)

DEEPSEEK_R1 = ModelSpec(
    name="deepseek-r1",
    provider="deepseek",
    model=os.getenv("DEEPSEEK_REASONER_MODEL", "deepseek-reasoner"),
    base_url="https://api.deepseek.com/v1",
    api_key_env="DEEPSEEK_API_KEY",
    temperature=0.3,
    supports_json_mode=True,
)

# DeepSeek V4 Pro（默认关闭 thinking 模式 → 速度快；要思考用 deepseek-pro-think）
DEEPSEEK_PRO = ModelSpec(
    name="deepseek-pro",
    provider="deepseek",
    model=os.getenv("DEEPSEEK_PRO_MODEL", "deepseek-v4-pro"),
    base_url="https://api.deepseek.com/v1",
    api_key_env="DEEPSEEK_API_KEY",
    temperature=0.4,
    supports_json_mode=True,
    request_timeout=180.0,
    extra_body={"thinking": {"type": "disabled"}},
)

# DeepSeek V4 Pro（thinking 模式：质量更高但慢 3-10x）
DEEPSEEK_PRO_THINK = ModelSpec(
    name="deepseek-pro-think",
    provider="deepseek",
    model=os.getenv("DEEPSEEK_PRO_MODEL", "deepseek-v4-pro"),
    base_url="https://api.deepseek.com/v1",
    api_key_env="DEEPSEEK_API_KEY",
    temperature=0.3,
    supports_json_mode=True,
    request_timeout=600.0,
    extra_body={"thinking": {"type": "enabled"}},
)

# Anthropic Claude（走 OpenAI 兼容端点）
# 文档：https://docs.anthropic.com/en/api/openai-sdk
CLAUDE_OPUS = ModelSpec(
    name="claude-opus",
    provider="anthropic",
    model=os.getenv("CLAUDE_OPUS_MODEL", "claude-opus-4-20250514"),
    base_url="https://api.anthropic.com/v1/",
    api_key_env="ANTHROPIC_API_KEY",
    temperature=0.7,
    supports_json_mode=False,
)

CLAUDE_SONNET = ModelSpec(
    name="claude-sonnet",
    provider="anthropic",
    model=os.getenv("CLAUDE_SONNET_MODEL", "claude-sonnet-4-20250514"),
    base_url="https://api.anthropic.com/v1/",
    api_key_env="ANTHROPIC_API_KEY",
    temperature=0.7,
    supports_json_mode=False,
)

QWEN_MAX = ModelSpec(
    name="qwen-max",
    provider="qwen",
    model="qwen-max",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key_env="DASHSCOPE_API_KEY",
)

KIMI = ModelSpec(
    name="kimi",
    provider="kimi",
    model="moonshot-v1-32k",
    base_url="https://api.moonshot.cn/v1",
    api_key_env="MOONSHOT_API_KEY",
)


ALL_MODELS: dict[str, ModelSpec] = {
    m.name: m for m in [
        DEEPSEEK_V3, DEEPSEEK_R1, DEEPSEEK_PRO, DEEPSEEK_PRO_THINK,
        CLAUDE_OPUS, CLAUDE_SONNET, QWEN_MAX, KIMI,
    ]
}


# ---------------------------------------------------------------------------
# 角色 → 模型 自适应解析
# ---------------------------------------------------------------------------

# 静态首选顺序：每个角色按列表顺序找到第一个 is_available 的即采用。
ROLE_PREFERENCE: dict[str, list[ModelSpec]] = {
    # 方向官：需要高质量推理→默认 pro-think
    "planner":         [DEEPSEEK_PRO_THINK, DEEPSEEK_PRO, DEEPSEEK_R1, CLAUDE_OPUS, DEEPSEEK_V3, QWEN_MAX, KIMI],
    # 5 个建模手：全部默认 deepseek-pro-think（思考模式）
    "modeler_optim":   [DEEPSEEK_PRO_THINK, DEEPSEEK_PRO, DEEPSEEK_R1, CLAUDE_OPUS, DEEPSEEK_V3, QWEN_MAX, KIMI],
    "modeler_stat":    [DEEPSEEK_PRO_THINK, DEEPSEEK_PRO, DEEPSEEK_R1, CLAUDE_OPUS, DEEPSEEK_V3, QWEN_MAX, KIMI],
    "modeler_mech":    [DEEPSEEK_PRO_THINK, DEEPSEEK_PRO, DEEPSEEK_R1, CLAUDE_OPUS, DEEPSEEK_V3, QWEN_MAX, KIMI],
    "modeler_graph":   [DEEPSEEK_PRO_THINK, DEEPSEEK_PRO, DEEPSEEK_R1, CLAUDE_OPUS, DEEPSEEK_V3, QWEN_MAX, KIMI],
    "modeler_meta":    [DEEPSEEK_PRO_THINK, DEEPSEEK_PRO, DEEPSEEK_R1, CLAUDE_OPUS, DEEPSEEK_V3, QWEN_MAX, KIMI],
    # 评审：严谨，也用 pro-think
    "critic":          [DEEPSEEK_PRO_THINK, DEEPSEEK_PRO, DEEPSEEK_R1, CLAUDE_OPUS, DEEPSEEK_V3, QWEN_MAX, KIMI],
    # 蒸馏：便宜快模型即可
    "distiller":       [DEEPSEEK_V3, CLAUDE_SONNET, KIMI, QWEN_MAX, CLAUDE_OPUS],
    # 论文写手：文风稳定 + 长 context
    "paper_writer":    [DEEPSEEK_PRO, CLAUDE_OPUS, DEEPSEEK_V3, CLAUDE_SONNET, QWEN_MAX, KIMI],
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


def resolve_role_binding() -> dict[str, ModelSpec]:
    """根据当前可用 key + 环境变量覆盖，返回每个角色的最终模型选择。"""
    binding: dict[str, ModelSpec] = {}
    for role, prefs in ROLE_PREFERENCE.items():
        # 1. 环境变量强制覆盖
        override = os.getenv(ROLE_ENV_OVERRIDE[role], "").strip()
        if override:
            if override not in ALL_MODELS:
                raise RuntimeError(
                    f"{ROLE_ENV_OVERRIDE[role]}={override} 不在已知模型列表 {list(ALL_MODELS)}"
                )
            spec = ALL_MODELS[override]
            if not spec.is_available:
                raise RuntimeError(
                    f"角色 {role} 被强制指定为 {override}，但其 key ({spec.api_key_env}) 未设置。"
                )
            binding[role] = spec
            continue

        # 2. 自动从首选列表中挑选第一个可用
        chosen = next((s for s in prefs if s.is_available), None)
        if chosen is None:
            available = [m.name for m in ALL_MODELS.values() if m.is_available]
            raise RuntimeError(
                f"角色 {role} 找不到可用模型。已配置 key 的模型: {available or '（无）'}\n"
                f"请至少设置以下环境变量之一：{[s.api_key_env for s in prefs]}"
            )
        binding[role] = chosen
    return binding


def list_available_models() -> list[ModelSpec]:
    return [m for m in ALL_MODELS.values() if m.is_available]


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
