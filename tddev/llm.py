"""Unified LLM client: one place for provider calls, retries, tool-calling, and token accounting.

Every LLM interaction in the framework goes through LLMClient.chat(), which returns a
normalized Reply and records usage on the per-run Usage object it was constructed with.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field

from .config import anthropic_auth, api_key

log = logging.getLogger("tddev.llm")

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 529}
MAX_RETRIES = 7


class LLMError(Exception):
    """Raised after retries are exhausted. Callers must classify this as an
    infrastructure error, never as a test/task failure."""


@dataclass
class Usage:
    """Per-run token accumulator, keyed by phase. Owned by one runner thread."""
    by_phase: dict[str, dict[str, int]] = field(default_factory=dict)

    def record(self, phase: str, input_tokens: int, output_tokens: int,
               calls: int = 1) -> None:
        """`calls` is explicit because usage does not always arrive one call at a time:
        the OpenCode agent's tokens are harvested in bulk from its session DB, and
        recording that as a single call reported a 50-turn session as one — right
        tokens, wrong denominator for every cost-per-call comparison."""
        p = self.by_phase.setdefault(phase, {"input": 0, "output": 0, "calls": 0})
        p["input"] += input_tokens
        p["output"] += output_tokens
        p["calls"] += calls

    def totals(self) -> dict[str, int]:
        return {
            "input": sum(p["input"] for p in self.by_phase.values()),
            "output": sum(p["output"] for p in self.by_phase.values()),
        }


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str  # "stop" | "tool_use" | "length"


class LLMClient:
    """Chat with tool-calling for Anthropic and OpenAI-compatible (OpenRouter) providers."""

    def __init__(self, provider: str, model: str, usage: Usage, phase: str, max_tokens: int = 8192):
        self.provider, self.model, self.usage, self.phase = provider, model, usage, phase
        self.max_tokens = max_tokens
        if provider == "anthropic":
            import anthropic
            auth = anthropic_auth()
            self._oauth = "auth_token" in auth
            headers = {"anthropic-beta": "oauth-2025-04-20"} if self._oauth else {}
            self._client = anthropic.Anthropic(**auth, timeout=300.0, max_retries=0,
                                               default_headers=headers)
        elif provider in ("openrouter", "together"):
            import openai
            from .config import TOGETHER_BASE_URL
            base = "https://openrouter.ai/api/v1" if provider == "openrouter" else TOGETHER_BASE_URL
            self._client = openai.OpenAI(base_url=base, api_key=api_key(provider),
                                         timeout=300.0, max_retries=0)
        else:
            raise ValueError(f"unknown provider {provider}")

    # messages: [{"role": "user"|"assistant", "content": str} |
    #            {"role": "tool_result", "tool_call_id": str, "content": str} |
    #            {"role": "assistant_tool_calls", "text": str, "tool_calls": [ToolCall]}]
    # tools:    [{"name", "description", "parameters": <json schema>}]
    def chat(self, messages: list[dict], system: str = "", tools: list[dict] | None = None,
             force_tool: bool = False) -> Reply:
        last_err: Exception | None = None
        for attempt in range(MAX_RETRIES):
            try:
                if self.provider == "anthropic":
                    return self._chat_anthropic(messages, system, tools, force_tool)
                return self._chat_openai(messages, system, tools, force_tool)
            except Exception as e:  # noqa: BLE001 — classified below
                if not _retryable(e) or attempt == MAX_RETRIES - 1:
                    if _retryable(e):
                        break
                    raise LLMError(f"{type(e).__name__}: {e}") from e
                last_err = e
                # Subscription/provider rate limits need patience, not surrender:
                # back off up to 5 minutes per retry for 429s.
                if getattr(e, "status_code", None) == 429:
                    delay = min(300, 30 * 2 ** attempt)
                else:
                    delay = min(60, 2 ** attempt * 5)
                log.warning("LLM call failed (%s), retry %d/%d in %ds", e, attempt + 1, MAX_RETRIES, delay)
                time.sleep(delay)
        raise LLMError(f"retries exhausted: {last_err}")

    # -- providers ---------------------------------------------------------

    def _chat_anthropic(self, messages, system, tools, force_tool) -> Reply:
        amsgs = []
        for m in messages:
            if m["role"] == "assistant_tool_calls":
                content = ([{"type": "text", "text": m["text"]}] if m.get("text") else [])
                content += [{"type": "tool_use", "id": t.id, "name": t.name, "input": t.args}
                            for t in m["tool_calls"]]
                amsgs.append({"role": "assistant", "content": content})
            elif m["role"] == "tool_result":
                amsgs.append({"role": "user", "content": [{
                    "type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}]})
            else:
                amsgs.append({"role": m["role"], "content": m["content"]})
        kwargs = {}
        if tools:
            kwargs["tools"] = [{"name": t["name"], "description": t["description"],
                                "input_schema": t["parameters"]} for t in tools]
            if force_tool:
                kwargs["tool_choice"] = {"type": "any"}
        sys_blocks = []
        if getattr(self, "_oauth", False):
            # Subscription OAuth tokens require the Claude Code identity as the
            # first system block; the real system prompt follows as a second block.
            sys_blocks.append({"type": "text",
                               "text": "You are Claude Code, Anthropic's official CLI for Claude."})
        if system:
            sys_blocks.append({"type": "text", "text": system, "cache_control": {"type": "ephemeral"}})
        if sys_blocks:
            kwargs["system"] = sys_blocks
        # Sonnet 5 rejects `temperature` outright; every other model here is pinned
        # to 0. Both paths are deterministic-by-default, so the experiment's
        # temperature-0 policy is unchanged.
        if not self.model.startswith("claude-sonnet-5"):
            kwargs["temperature"] = 0
        resp = self._client.messages.create(model=self.model, max_tokens=self.max_tokens,
                                            messages=amsgs, **kwargs)
        self.usage.record(self.phase, resp.usage.input_tokens, resp.usage.output_tokens)
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        stop = {"end_turn": "stop", "tool_use": "tool_use", "max_tokens": "length"}.get(resp.stop_reason, "stop")
        return Reply(text=text, tool_calls=calls, stop_reason=stop)

    def _chat_openai(self, messages, system, tools, force_tool) -> Reply:
        omsgs = [{"role": "system", "content": system}] if system else []
        for m in messages:
            if m["role"] == "assistant_tool_calls":
                omsgs.append({"role": "assistant", "content": m.get("text") or None,
                              "tool_calls": [{"id": t.id, "type": "function",
                                              "function": {"name": t.name, "arguments": json.dumps(t.args)}}
                                             for t in m["tool_calls"]]})
            elif m["role"] == "tool_result":
                omsgs.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                omsgs.append({"role": m["role"], "content": m["content"]})
        kwargs = {}
        if tools:
            kwargs["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
                for t in tools]
            if force_tool:
                kwargs["tool_choice"] = "required"
        from .config import NO_THINKING_MODELS, openrouter_routing
        if self.model in NO_THINKING_MODELS:
            kwargs["extra_body"] = {"reasoning": {"enabled": False}}
            # Sending the flag is not enough on OpenRouter: routing decides whether it is
            # honored, and whether the request can be served at all. Unforced calls pin
            # for reasoning compliance (a cost measure); forced-tool calls pin for
            # CAPABILITY — most upstreams reject `tool_choice: required` with images, and
            # leaving that unpinned let a newly-rotated-in upstream answer `400 invalid
            # request params` to 41 of one cell's 66 tester calls.
            if self.provider == "openrouter" and (
                    r := openrouter_routing(self.model, force_tool)):
                kwargs["extra_body"]["provider"] = r
        resp = self._client.chat.completions.create(model=self.model, max_tokens=self.max_tokens,
                                                    messages=omsgs, temperature=0, **kwargs)
        u = resp.usage
        self.usage.record(self.phase, u.prompt_tokens if u else 0, u.completion_tokens if u else 0)
        choice = resp.choices[0]
        calls = []
        for tc in choice.message.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_malformed": tc.function.arguments}
            calls.append(ToolCall(tc.id, tc.function.name, args))
        text = _strip_think(choice.message.content or "")
        stop = {"stop": "stop", "tool_calls": "tool_use", "length": "length"}.get(choice.finish_reason, "stop")
        return Reply(text=text, tool_calls=calls, stop_reason=stop)


def _strip_think(text: str) -> str:
    """Remove <think>...</think> blocks emitted by reasoning models."""
    import re
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _retryable(e: Exception) -> bool:
    status = getattr(e, "status_code", None)
    if status in RETRYABLE_STATUS:
        return True
    name = type(e).__name__
    # JSONDecode/ResponseValidation = provider returned garbage (truncated stream,
    # HTML error page) — transient, retry like a connection error
    return any(s in name for s in ("Connection", "Timeout", "APIConnection", "RemoteProtocol",
                                   "SSL", "JSONDecode", "ResponseValidation"))


def image_block(provider: str, data: bytes, media_type: str = "image/jpeg") -> dict:
    """Provider-specific image content block for multimodal messages."""
    import base64
    b64 = base64.standard_b64encode(data).decode()
    if provider == "anthropic":
        return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}}
    return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}"}}


def extract_json(text: str):
    """Best-effort extraction of the largest balanced JSON object/array from prose."""
    candidates = []
    for open_c, close_c in (("{", "}"), ("[", "]")):
        end = text.rfind(close_c)
        while end != -1:
            depth = 0
            found = False
            for i in range(end, -1, -1):
                if text[i] == close_c:
                    depth += 1
                elif text[i] == open_c:
                    depth -= 1
                    if depth == 0:
                        try:
                            candidates.append((end - i, json.loads(text[i:end + 1])))
                            found = True
                        except json.JSONDecodeError:
                            pass
                        break
            if found:
                break  # last balanced structure of this bracket type is enough
            end = text.rfind(close_c, 0, end)
    if not candidates:
        raise ValueError("no JSON found in reply")
    return max(candidates, key=lambda c: c[0])[1]
