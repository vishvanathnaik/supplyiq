"""The planning assistant: orchestrates routing, tool execution, the LLM call and guardrails.

Flow (matches docs/AI_ARCHITECTURE.md):

1. User asks a question.
2. With a live LLM: Claude chooses the analytical tools (tool calling).
   Without one (or if the call fails): the deterministic router picks them.
3. Tools retrieve validated data and compute metrics in Python.
4. Claude (or the template fallback) writes a concise explanation.
5. **Grounding check** – every number in the answer is compared with the
   numbers returned by the tools; unverified figures are flagged in the UI.
6. Write actions are only ever *proposals* waiting for human approval.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from supplyiq.ai import fallback, router
from supplyiq.ai.llm import LLMUnavailable, provider_status, run_claude, run_openai
from supplyiq.ai.tools import anthropic_tool_schemas, execute_tool, numbers_in
from supplyiq.logging_config import get_logger

log = get_logger("assistant")
HISTORY_TURNS = 6

HELP_TEXT = ("I can answer questions grounded in SupplyIQ's data, for example: which SKUs have the highest stockout "
             "risk, which products need replenishment this week, why the forecast for SKU-10042 changed, where we "
             "hold excess inventory, which suppliers create the most lead-time risk, or what a 20% demand increase "
             "would do to inventory.")


@dataclass
class AssistantAnswer:
    text: str
    mode: str  # anthropic | openai | fallback
    tool_calls: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    unverified_numbers: list[str] = field(default_factory=list)
    pending_approvals: list[int] = field(default_factory=list)
    usage: dict = field(default_factory=dict)


_NUM_IN_TEXT = re.compile(r"(?<![\w.\-])(\d[\d,]*(?:\.\d+)?)\s*(%?)")
# methodology constants that legitimately appear in explanations (windows, horizons, thresholds)
ALLOWED_CONSTANTS = {7, 12, 14, 28, 30, 50, 52, 60, 80, 90, 95, 99, 365}


def grounding_check(text: str, tool_calls: list[dict], question: str = "") -> list[str]:
    """Return numbers in ``text`` that cannot be matched (within rounding) to any tool-result value."""
    pool = []
    for c in tool_calls:
        pool.extend(numbers_in(c["result"]))
        pool.extend(numbers_in(c.get("args", {})))
    pool.extend(numbers_in(question))
    unverified = []
    for m in _NUM_IN_TEXT.finditer(text):
        raw, is_pct = m.group(1), m.group(2) == "%"
        try:
            v = float(raw.replace(",", ""))
        except ValueError:
            continue
        # skip trivial numbers, years and methodology constants (SKU codes/dates are excluded by the regex)
        if abs(v) < 10 and float(v).is_integer():
            continue
        if v in ALLOWED_CONSTANTS:
            continue
        if 2000 <= v <= 2100 and float(v).is_integer():
            continue
        cands = [v, v / 100] if is_pct else [v]
        ok = False
        for c in cands:
            tol = max(abs(c) * 0.02, 0.6 if not is_pct else 0.006)
            if any(abs(c - abs(p)) <= tol for p in pool):
                ok = True
                break
            # allow values in thousands/millions ("EUR 1.2m", "45k")
            if any(abs(c * k - p) <= abs(p) * 0.05 for p in pool for k in (1e3, 1e6) if p):
                ok = True
                break
        if not ok:
            unverified.append(raw + ("%" if is_pct else ""))
    return unverified


class PlanningAssistant:
    def __init__(self, ctx, provider: str | None = None):
        self.ctx = ctx
        self.status = provider_status()
        self.mode = provider or self.status["active"]

    def _execute(self, name: str, args: dict) -> dict:
        log.info("tool %s %s", name, args)
        return execute_tool(self.ctx, name, args)

    def ask(self, question: str, history: list[dict] | None = None) -> AssistantAnswer:
        question = (question or "").strip()
        if not question:
            return AssistantAnswer(HELP_TEXT, "fallback")
        if len(question) > 2000:
            question = question[:2000]
        hist = [h for h in (history or []) if h.get("role") in ("user", "assistant") and isinstance(h.get("content"), str)]
        hist = hist[-2 * HISTORY_TURNS:]
        warnings: list[str] = []
        if self.mode in ("anthropic", "openai"):
            try:
                runner = run_claude if self.mode == "anthropic" else run_openai
                res = runner(question, hist, anthropic_tool_schemas(), self._execute)
                ans = AssistantAnswer(res.text, self.mode, res.tool_calls, usage=res.usage)
                if not res.tool_calls:
                    warnings.append("The model answered without querying SupplyIQ data – treat as general guidance.")
                ans.unverified_numbers = grounding_check(res.text, res.tool_calls, question)
                if ans.unverified_numbers:
                    warnings.append("Some figures could not be matched to tool results: "
                                    + ", ".join(ans.unverified_numbers[:8]))
                ans.warnings = warnings
                ans.pending_approvals = [c["result"]["approval_request_id"] for c in res.tool_calls
                                         if c["name"] == "propose_purchase_order" and "approval_request_id" in c["result"]]
                return ans
            except LLMUnavailable as exc:
                log.warning("LLM unavailable, using deterministic fallback: %s", exc)
                warnings.append(f"Live AI unavailable ({exc}); deterministic analytical fallback used.")
        return self._fallback(question, warnings)

    def _fallback(self, question: str, warnings: list[str]) -> AssistantAnswer:
        calls = router.route(question)
        if not calls:
            return AssistantAnswer("I could not map that question to an analysis I can ground in SupplyIQ data. "
                                   + HELP_TEXT, "fallback", warnings=warnings)
        executed, parts = [], []
        for name, args in calls:
            r = self._execute(name, args)
            executed.append({"name": name, "args": args, "result": r})
            parts.append(fallback.narrate(name, r))
        pend = [c["result"]["approval_request_id"] for c in executed
                if c["name"] == "propose_purchase_order" and "approval_request_id" in c["result"]]
        return AssistantAnswer("\n\n".join(parts), "fallback", executed, warnings, pending_approvals=pend)
