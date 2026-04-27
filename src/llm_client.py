"""统一的 OpenAI 兼容客户端，带重试与简单日志。"""
from __future__ import annotations

import json
import time
from typing import Any

from openai import OpenAI, APIError, APIConnectionError, RateLimitError

from .config import ModelSpec


class LLMClient:
    def __init__(self, spec: ModelSpec, max_retries: int = 3):
        self.spec = spec
        self.max_retries = max_retries
        self._client = OpenAI(api_key=spec.api_key, base_url=spec.base_url)

    def chat(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        response_json: bool = False,
    ) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        kwargs: dict[str, Any] = {
            "model": self.spec.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.spec.temperature,
            "timeout": self.spec.request_timeout,
        }
        # 仅对声明支持 json_object 的端点启用（Anthropic 兼容端点暂不可靠）
        if response_json and self.spec.supports_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        # 厂商专属字段（如 DeepSeek 的 thinking 开关）
        if self.spec.extra_body:
            kwargs["extra_body"] = self.spec.extra_body

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content or ""
            except (APIError, APIConnectionError, RateLimitError) as e:
                last_err = e
                wait = 2 ** attempt
                print(f"[LLM:{self.spec.name}] 第 {attempt} 次失败 ({type(e).__name__})，{wait}s 后重试")
                time.sleep(wait)
        raise RuntimeError(f"LLM 调用持续失败：{self.spec.name} -> {last_err}")

    def chat_json(self, system: str, user: str, *, temperature: float | None = None) -> dict:
        """要求模型直接返回 JSON 字典。失败时尝试从文本中切片。"""
        # 不支持 json_object 模式时，加一句强约束提升解析成功率
        if not self.spec.supports_json_mode:
            user = user + "\n\n严格要求：只输出一个合法 JSON 对象，不要任何前后缀文字、不要 ```markdown 代码块。"
        raw = self.chat(system, user, temperature=temperature, response_json=True)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # 兜底 1：剥离 ```json ... ``` 包裹
            stripped = raw.strip()
            if stripped.startswith("```"):
                stripped = stripped.split("```", 2)
                if len(stripped) >= 2:
                    body = stripped[1]
                    if body.lower().startswith("json"):
                        body = body[4:]
                    try:
                        return json.loads(body.strip())
                    except json.JSONDecodeError:
                        pass
            # 兜底 2：从首个 { 到末尾 } 之间切片
            start = raw.find("{")
            end = raw.rfind("}")
            if start >= 0 and end > start:
                try:
                    return json.loads(raw[start : end + 1])
                except json.JSONDecodeError:
                    pass
            raise ValueError(f"模型未返回合法 JSON，原始输出前 500 字: {raw[:500]}")
