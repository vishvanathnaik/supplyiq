"""AI layer: routing, tool validation, grounding check, human approval, and the Claude tool loop (mocked)."""
from types import SimpleNamespace

import pytest

from supplyiq.ai import approvals, llm, router
from supplyiq.ai.assistant import PlanningAssistant, grounding_check
from supplyiq.ai.tools import TOOLS, anthropic_tool_schemas, execute_tool
from supplyiq.db import database as db

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------- router (deterministic fallback)
@pytest.mark.parametrize("q,tool", [
    ("Which SKUs have the highest stockout risk?", "get_stockout_risk"),
    ("Which products need replenishment this week?", "get_replenishment_due"),
    ("Why has forecast demand increased for SKU-10127?", "explain_forecast"),
    ("Which products have excessive inventory?", "get_excess_inventory"),
    ("Which suppliers are creating the greatest lead-time risks?", "get_supplier_risk"),
    ("How would a 20% demand increase affect inventory?", "run_scenario"),
    ("Which products require immediate planner attention?", "get_attention_list"),
])
def test_router_maps_required_questions(q, tool):
    assert router.route(q)[0][0] == tool


def test_router_extracts_entities():
    assert router.extract_sku("why is sku-10042 up") == "SKU-10042"
    assert router.extract_warehouse("stock in Lyon") == "WH-FR"
    assert router.extract_pct("a 15% drop in demand") == -15
    args = dict(router.route("How would a 20% demand increase affect inventory?"))["run_scenario"]
    assert args["demand_change_pct"] == 20


# ---------------------------------------------------------------- tools
def test_tool_schemas_are_valid_for_the_api():
    schemas = anthropic_tool_schemas()
    assert {s["name"] for s in schemas} == set(TOOLS)
    for s in schemas:
        assert s["input_schema"]["type"] == "object" and s["description"]
        assert not any(k.endswith("_") for p in s["input_schema"]["properties"].values() for k in p)


def test_tool_argument_validation(ctx):
    assert "error" in execute_tool(ctx, "no_such_tool", {})
    assert "error" in execute_tool(ctx, "explain_forecast", {})  # missing required
    assert "Invalid SKU" in execute_tool(ctx, "explain_forecast", {"sku_id": "DROP TABLE"})["error"]
    assert "Unknown warehouse" in execute_tool(ctx, "get_stockout_risk", {"warehouse_id": "WH-XX"})["error"]
    out = execute_tool(ctx, "get_stockout_risk", {"limit": 3, "bogus": 1})
    assert "error" not in out


def test_every_read_tool_runs(ctx):
    sku = ctx.selection["sku_id"].iloc[0]
    calls = {"get_kpi_summary": {}, "get_stockout_risk": {}, "get_replenishment_due": {"days": 7},
             "explain_forecast": {"sku_id": sku}, "get_forecast_changes": {}, "get_excess_inventory": {},
             "get_supplier_risk": {}, "run_scenario": {"demand_change_pct": 20}, "get_attention_list": {},
             "get_sku_details": {"sku_id": sku}}
    for name, args in calls.items():
        assert not TOOLS[name].writes
        res = execute_tool(ctx, name, args)
        assert "error" not in res, (name, res)


def test_scenario_tool_inputs_are_bounded(ctx):
    res = execute_tool(ctx, "run_scenario", {"demand_change_pct": 100000})
    assert res["assumptions"]["demand_change_pct"] == 300 and "limited" in res["note"]


# ---------------------------------------------------------------- grounding
def test_grounding_flags_invented_numbers():
    calls = [{"name": "t", "args": {}, "result": {"value": 1234.5, "share": 0.335, "rows": [{"q": 400}]}}]
    text = "Value is 1,234.5 (33.5%), quantity 400 units, but 9,999 units are short and risk is 77%."
    flagged = grounding_check(text, calls)
    assert "9,999" in flagged and "77%" in flagged
    assert "1,234.5" not in flagged and "33.5%" not in flagged and "400" not in flagged


def test_grounding_ignores_ids_dates_and_constants():
    text = "SKU-10042 at WH-FR on 2026-12-01 with 95% service over 30 days in 2026."
    assert grounding_check(text, []) == []


# ---------------------------------------------------------------- human-in-the-loop
def test_proposal_never_creates_a_po_without_approval(ctx):
    rec = ctx.recommendations[ctx.recommendations["recommended_qty"] > 0].iloc[0]
    n_before = len(db.read_table("purchase_orders"))
    res = execute_tool(ctx, "propose_purchase_order", {"sku_id": rec.sku_id, "warehouse_id": rec.warehouse_id})
    assert res["status"] == "PENDING"
    assert len(db.read_table("purchase_orders")) == n_before  # nothing written to purchasing data
    rid = res["approval_request_id"]
    with pytest.raises(ValueError):
        approvals.decide(rid, True, decided_by="  ")  # a named person is required
    out = approvals.decide(rid, True, decided_by="Test Planner")
    assert out["status"] == "APPROVED" and out["result_reference"].startswith("PO-D")
    pos = db.read_table("purchase_orders")
    assert len(pos) == n_before + 1
    assert pos.loc[pos["po_id"] == out["result_reference"], "status"].iloc[0] == "Draft"
    with pytest.raises(ValueError):
        approvals.decide(rid, False, decided_by="Someone")  # cannot be decided twice


def test_rejection_creates_nothing(ctx):
    rec = ctx.recommendations[ctx.recommendations["recommended_qty"] > 0].iloc[-1]
    rid = execute_tool(ctx, "propose_purchase_order", {"sku_id": rec.sku_id, "warehouse_id": rec.warehouse_id})[
        "approval_request_id"]
    n = len(db.read_table("purchase_orders"))
    assert approvals.decide(rid, False, "Test Planner")["result_reference"] is None
    assert len(db.read_table("purchase_orders")) == n


# ---------------------------------------------------------------- assistant
def test_fallback_mode_without_key(ctx):
    a = PlanningAssistant(ctx)
    assert a.mode == "fallback"
    ans = a.ask("Which SKUs have the highest stockout risk?")
    assert ans.mode == "fallback" and ans.tool_calls and "SKU-" in ans.text
    off = a.ask("What's the weather in Paris?")
    assert "could not map" in off.text.lower()
    assert a.ask("").text  # help text, no crash


def test_llm_errors_fall_back_to_deterministic(ctx, monkeypatch):
    def boom(*_a, **_k):
        raise llm.LLMUnavailable("Anthropic API timed out after 45s")

    monkeypatch.setattr("supplyiq.ai.assistant.run_claude", boom)
    ans = PlanningAssistant(ctx, provider="anthropic").ask("Which products have excessive inventory?")
    assert ans.mode == "fallback"
    assert any("timed out" in w for w in ans.warnings)


def test_llm_answer_is_grounding_checked(ctx, monkeypatch):
    def fake(question, history, tools, executor):
        r = executor("get_kpi_summary", {})
        return llm.LLMResult("Inventory is worth EUR 123,456,789 today.", [{"name": "get_kpi_summary", "args": {},
                                                                           "result": r}], "anthropic", "m")

    monkeypatch.setattr("supplyiq.ai.assistant.run_claude", fake)
    ans = PlanningAssistant(ctx, provider="anthropic").ask("How much inventory do we hold?")
    assert "123,456,789" in ans.unverified_numbers
    assert ans.warnings


# ---------------------------------------------------------------- Claude tool loop with a fake client
class _FakeMessages:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def create(self, **kw):
        self.calls.append(kw)
        return self.script.pop(0)


def _block(**kw):
    return SimpleNamespace(**kw)


def test_run_claude_tool_loop(monkeypatch):
    import anthropic

    usage = SimpleNamespace(input_tokens=10, output_tokens=5)
    script = [
        SimpleNamespace(stop_reason="tool_use", model="m", usage=usage, content=[
            _block(type="text", text="Let me check."),
            _block(type="tool_use", id="tu1", name="get_kpi_summary", input={}),
            _block(type="tool_use", id="tu2", name="explain_forecast", input={"sku_id": "bad"})]),
        SimpleNamespace(stop_reason="end_turn", model="m", usage=usage,
                        content=[_block(type="text", text="Done.")]),
    ]
    fake = _FakeMessages(script)
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: SimpleNamespace(beta=SimpleNamespace(messages=fake)))
    executed = []

    def executor(name, args):
        executed.append(name)
        return {"error": "Invalid SKU"} if name == "explain_forecast" else {"ok": 1}

    res = llm.run_claude("q", [], anthropic_tool_schemas(), executor)
    assert res.text == "Done." and executed == ["get_kpi_summary", "explain_forecast"]
    assert res.usage == {"input_tokens": 20, "output_tokens": 10}
    second = fake.calls[1]["messages"]
    results = second[-1]["content"]
    assert second[-1]["role"] == "user" and len(results) == 2  # all tool results in ONE user message
    assert results[1]["is_error"] is True and "is_error" not in results[0]
    assert "temperature" not in fake.calls[0] and "budget_tokens" not in str(fake.calls[0])


def test_run_claude_maps_api_errors(monkeypatch):
    import anthropic
    import httpx

    class Failing:
        def create(self, **kw):
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com"))

    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: SimpleNamespace(beta=SimpleNamespace(messages=Failing())))
    with pytest.raises(llm.LLMUnavailable):
        llm.run_claude("q", [], [], lambda n, a: {})


def test_run_claude_handles_refusal(monkeypatch):
    import anthropic

    resp = SimpleNamespace(stop_reason="refusal", model="m", usage=SimpleNamespace(input_tokens=1, output_tokens=0),
                           content=[])
    monkeypatch.setattr(anthropic, "Anthropic",
                        lambda **kw: SimpleNamespace(beta=SimpleNamespace(messages=_FakeMessages([resp]))))
    assert "declined" in llm.run_claude("q", [], [], lambda n, a: {}).text


def test_provider_status_reports_fallback_without_key():
    s = llm.provider_status()
    assert s["active"] == "fallback" and s["anthropic_key"] is False
