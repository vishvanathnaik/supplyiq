"""LLM provider layer: Anthropic Claude (primary) with an optional OpenAI-compatible adapter.

Both providers run the same manual tool-use loop:

    question -> model picks tools -> Python executes them -> results back -> model writes the answer

The loop is written by hand (not an SDK runner) so that we control logging,
iteration limits, and – most importantly – which tools may run without a human.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from supplyiq.config import get_settings
from supplyiq.logging_config import get_logger

log = get_logger("llm")
MAX_TOOL_ROUNDS = 4
MAX_RESULT_CHARS = 12_000

SYSTEM_PROMPT = """You are SupplyIQ's planning assistant for supply-chain planners at a European distributor.

Grounding rules:
- Answer only from the results of the tools you call. Every number you state must appear in a tool result.
- Never calculate inventory figures yourself (safety stock, reorder points, order quantities, costs); call a tool.
- If the tools do not provide the information, say plainly that it is not available in SupplyIQ.
- The data is synthetic demonstration data; do not present it as real company results.
- You cannot place, change or cancel orders or inventory. To suggest an order, call propose_purchase_order, which only
  creates a request that a planner must approve. Say that approval is required.

Style: concise business English for a planner. Lead with the answer, then the 3-5 most important supporting figures
(SKU, warehouse, value). Name the metric definitions when they matter (e.g. stockout probability, WAPE). No markdown
tables – the application shows the data tables next to your answer."""


@dataclass
class LLMResult:
    text: str
    tool_calls: list[dict] = field(default_factory=list)  # {"name", "args", "result"}
    provider: str = ""
    model: str = ""
    usage: dict = field(default_factory=dict)


class LLMUnavailable(Exception):
    pass


def provider_status() -> dict:
    s = get_settings()
    anthropic_ok, openai_ok = False, False
    try:
        import anthropic  # noqa: F401

        anthropic_ok = True
    except ImportError:
        pass
    try:
        import openai  # noqa: F401

        openai_ok = True
    except ImportError:
        pass
    active = "fallback"
    if not s.llm_disabled:
        if s.llm_provider == "anthropic" and anthropic_ok and s.anthropic_key_present:
            active = "anthropic"
        elif s.llm_provider == "openai" and openai_ok and s.openai_key_present:
            active = "openai"
    return dict(active=active, configured_provider=s.llm_provider, anthropic_sdk=anthropic_ok,
                anthropic_key=s.anthropic_key_present, anthropic_model=s.anthropic_model, openai_sdk=openai_ok,
                openai_key=s.openai_key_present, openai_model=s.openai_model, timeout_s=s.llm_timeout_seconds,
                disabled_by_config=s.llm_disabled)


def _truncate(result: dict) -> str:
    txt = json.dumps(result, default=str)
    return txt if len(txt) <= MAX_RESULT_CHARS else txt[:MAX_RESULT_CHARS] + '..."[truncated]"'


def run_claude(question: str, history: list[dict], tools: list[dict], executor) -> LLMResult:
    """Manual tool-use loop on the Messages API. ``executor(name, args) -> dict``."""
    import anthropic

    s = get_settings()
    client = anthropic.Anthropic(timeout=s.llm_timeout_seconds, max_retries=2)
    messages = [*history, {"role": "user", "content": question}]
    calls: list[dict] = []
    usage = {"input_tokens": 0, "output_tokens": 0}
    for _ in range(MAX_TOOL_ROUNDS + 1):
        try:
            resp = client.beta.messages.create(
                model=s.anthropic_model, max_tokens=16000, system=SYSTEM_PROMPT, tools=tools, messages=messages,
                output_config={"effort": "low"},  # chat route: low effort keeps latency and cost down
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            )
        except anthropic.AuthenticationError as e:
            raise LLMUnavailable("Anthropic authentication failed – check ANTHROPIC_API_KEY") from e
        except anthropic.RateLimitError as e:
            raise LLMUnavailable("Anthropic rate limit reached after retries") from e
        except anthropic.APITimeoutError as e:
            raise LLMUnavailable(f"Anthropic API timed out after {s.llm_timeout_seconds:.0f}s") from e
        except anthropic.APIConnectionError as e:
            raise LLMUnavailable("Could not reach the Anthropic API") from e
        except anthropic.APIStatusError as e:
            raise LLMUnavailable(f"Anthropic API error {e.status_code}: {e.message}") from e
        usage["input_tokens"] += getattr(resp.usage, "input_tokens", 0) or 0
        usage["output_tokens"] += getattr(resp.usage, "output_tokens", 0) or 0
        if resp.stop_reason == "refusal":
            return LLMResult("The model declined to answer this request.", calls, "anthropic", resp.model, usage)
        if resp.stop_reason == "pause_turn":
            messages.append({"role": "assistant", "content": resp.content})
            continue
        tool_uses = [b for b in resp.content if b.type == "tool_use"]
        if resp.stop_reason != "tool_use" or not tool_uses:
            text = "\n".join(b.text for b in resp.content if b.type == "text").strip()
            return LLMResult(text, calls, "anthropic", resp.model, usage)
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for tu in tool_uses:
            args = tu.input if isinstance(tu.input, dict) else json.loads(tu.input or "{}")
            out = executor(tu.name, args)
            calls.append({"name": tu.name, "args": args, "result": out})
            results.append({"type": "tool_result", "tool_use_id": tu.id, "content": _truncate(out),
                            **({"is_error": True} if "error" in out else {})})
        messages.append({"role": "user", "content": results})  # all results in ONE user message
    return LLMResult("I needed too many steps to answer this. Please ask a narrower question.", calls, "anthropic",
                     s.anthropic_model, usage)


def run_openai(question: str, history: list[dict], tools: list[dict], executor) -> LLMResult:
    """Optional compatibility layer for OpenAI-compatible chat-completions endpoints."""
    try:
        from openai import OpenAI
    except ImportError as e:  # pragma: no cover - optional dependency
        raise LLMUnavailable("openai package not installed") from e
    s = get_settings()
    client = OpenAI(timeout=s.llm_timeout_seconds, max_retries=2)
    oa_tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                  "parameters": t["input_schema"]}} for t in tools]
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": question}]
    calls: list[dict] = []
    for _ in range(MAX_TOOL_ROUNDS + 1):
        try:
            resp = client.chat.completions.create(model=s.openai_model, messages=messages, tools=oa_tools)
        except Exception as e:  # pragma: no cover - network
            raise LLMUnavailable(f"OpenAI-compatible API error: {e}") from e
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return LLMResult(msg.content or "", calls, "openai", s.openai_model)
        messages.append({"role": "assistant", "content": msg.content, "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            out = executor(tc.function.name, args)
            calls.append({"name": tc.function.name, "args": args, "result": out})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": _truncate(out)})
    return LLMResult("Too many tool steps.", calls, "openai", s.openai_model)
