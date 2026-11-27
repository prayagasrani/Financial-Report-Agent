"""LLM access over any OpenAI-compatible chat-completions API (Groq by default).

``ChatLLM`` exposes ``complete`` (plain completion) and ``run_tools`` (a manual
tool-use loop: the model asks for tools, we execute them and feed results
back until it writes the final answer). Without an API key ``build_llm``
returns ``None`` and the agent runs in offline extractive mode.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from finreport_agent.logging import get_logger

if TYPE_CHECKING:
    from finreport_agent.config import Settings

log = get_logger(__name__)


class ToolOutcome:
    """Result of one tool call: payload + the citation refs it grounds."""

    def __init__(self, payload: object, refs: list[str] | None = None, is_error: bool = False):
        self.payload = payload
        self.refs = refs or []
        self.is_error = is_error

    def as_text(self, limit: int = 4000) -> str:
        if isinstance(self.payload, str):
            return self.payload[:limit]
        return json.dumps(self.payload, default=str)[:limit]


ToolExecuteFn = Callable[[str, dict], ToolOutcome]


class ToolCallError(RuntimeError):
    """The model produced a tool call that failed server-side schema validation."""


class ChatLLM:
    def __init__(self, api_key: str, base_url: str, model: str, max_tokens: int = 2048, client=None):
        import httpx

        self.model = model
        self.max_tokens = max_tokens
        self._client = client or httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=60.0,
        )

    def _chat(self, payload: dict, max_attempts: int = 4) -> dict:
        for attempt in range(max_attempts):
            resp = self._client.post("/chat/completions", json=payload)
            if resp.status_code == 429 and attempt < max_attempts - 1:
                wait = float(resp.headers.get("retry-after") or 0)
                if not wait:
                    m = re.search(r"try again in ([\d.]+)s", resp.text)
                    wait = float(m.group(1)) if m else 10.0
                wait = min(wait + 1.0, 60.0)
                log.warning("llm_rate_limited_retrying", wait_s=round(wait, 1))
                time.sleep(wait)
                continue
            if resp.status_code == 400 and "tool_use_failed" in resp.text:
                if attempt < max_attempts - 1:
                    payload = {**payload, "temperature": min(1.0, payload.get("temperature", 0.2) + 0.4)}
                    log.warning("llm_malformed_tool_call_retrying")
                    continue
                raise ToolCallError(resp.text[:400])
            if resp.status_code >= 400:
                raise RuntimeError(f"LLM API {resp.status_code}: {resp.text[:300]}")
            return resp.json()
        raise RuntimeError("LLM API: retries exhausted")

    def complete(self, prompt: str, system: str | None = None, max_tokens: int | None = None) -> str:
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        data = self._chat({"model": self.model, "max_tokens": max_tokens or self.max_tokens,
                           "messages": messages, "temperature": 0.2})
        return data["choices"][0]["message"].get("content") or ""

    @staticmethod
    def to_openai_tools(tools: list[dict]) -> list[dict]:
        return [
            {"type": "function", "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
            }}
            for t in tools
        ]

    def run_tools(self, system: str, user_message: str, tools: list[dict], execute: ToolExecuteFn,
                  max_iterations: int = 6) -> tuple[str, list[dict]]:
        messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": user_message}]
        evidence: list[dict] = []
        oa_tools = self.to_openai_tools(tools)

        for _ in range(max_iterations):
            try:
                data = self._chat({"model": self.model, "max_tokens": self.max_tokens, "messages": messages,
                                   "tools": oa_tools, "temperature": 0.2})
            except ToolCallError as exc:
                messages.append({"role": "user", "content": (
                    f"Your last tool call was rejected: {exc}. Re-issue it following the JSON schema exactly.")})
                continue
            msg = data["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return msg.get("content") or "", evidence

            messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": tool_calls})
            for tc in tool_calls:
                name = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                outcome = execute(name, args)
                evidence.append({"tool": name, "input": args, "refs": outcome.refs,
                                 "result_snippet": outcome.as_text(1500)})
                content = outcome.as_text(2500)
                messages.append({"role": "tool", "tool_call_id": tc["id"],
                                 "content": f"ERROR: {content}" if outcome.is_error else content})

        log.warning("tool_loop_max_iterations_reached")
        return "", evidence


LLM = ChatLLM


def build_llm(settings: Settings) -> ChatLLM | None:
    if not settings.llm_api_key:
        log.info("llm_disabled_offline_mode")
        return None
    log.info("llm_selected", base_url=settings.llm_base_url, model=settings.llm_model)
    return ChatLLM(settings.llm_api_key, settings.llm_base_url, settings.llm_model, settings.llm_max_tokens)
