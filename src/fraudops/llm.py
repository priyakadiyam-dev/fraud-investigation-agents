"""Language model clients behind one small interface."""

from __future__ import annotations

from typing import Protocol

import httpx

from fraudops.config import Settings


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class OpenAICompatible:
    """Works with OpenAI, Groq, vLLM and other servers that share the same API."""

    def __init__(self, base_url: str, api_key: str, model: str):
        self.name = model
        self.client = httpx.Client(base_url=base_url, timeout=45,
                                   headers={"Authorization": f"Bearer {api_key}"})

    def complete(self, system: str, user: str) -> str:
        r = self.client.post("/chat/completions", json={
            "model": self.name, "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class Bedrock:
    def __init__(self, model: str, region: str):
        import boto3
        self.name = model
        self.client = boto3.client("bedrock-runtime", region_name=region)

    def complete(self, system: str, user: str) -> str:
        r = self.client.converse(
            modelId=self.name, system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": 2000})
        return "".join(b.get("text", "") for b in r["output"]["message"]["content"])


def build_llm(s: Settings) -> LLM | None:
    if s.llm_provider == "offline":
        return None
    if not s.llm_model:
        raise ValueError("Set FRAUDOPS_LLM_MODEL when a language model provider is enabled.")
    if s.llm_provider == "openai":
        return OpenAICompatible(s.llm_base_url, s.llm_api_key, s.llm_model)
    if s.llm_provider == "bedrock":
        return Bedrock(s.llm_model, s.aws_region)
    raise ValueError(f"Unknown provider: {s.llm_provider}")
