# AI Architecture

Code: `supplyiq/ai/` – `tools.py`, `llm.py`, `assistant.py`, `router.py`, `fallback.py`, `approvals.py`.

## Principle: the model explains, the code calculates, a human decides

```mermaid
sequenceDiagram
    participant P as Planner
    participant A as PlanningAssistant
    participant C as Claude (tool use)
    participant T as SupplyIQ tools (Python)
    participant Q as Approval queue
    P->>A: "Which products need replenishment this week?"
    A->>C: question + history (last 6 turns) + 11 tool schemas + system prompt
    C->>T: get_replenishment_due(days=7)
    T-->>C: structured JSON (rows, totals) – computed by tested code
    C-->>A: short answer citing those figures
    A->>A: grounding check – every number in the answer must match a tool value
    A-->>P: answer + warnings + tool-call panel with the data tables
    P->>A: "Propose an order for SKU-10088 at WH-FR"
    C->>T: propose_purchase_order(...)
    T->>Q: PENDING request (no PO created)
    P->>Q: approve with name → Draft PO
```

## Components

| Component | Responsibility |
|---|---|
| `tools.py` | 11 tools with JSON schemas. Validates arguments (SKU regex, warehouse whitelist, bounded integers and percentages, unknown args dropped). Returns errors as data. Only `propose_purchase_order` is a "write", and it only creates an approval request. |
| `llm.py` | `run_claude`: manual tool-use loop on the Messages API (model `claude-opus-5-5`, `effort: low` for chat latency, server-side fallback beta, timeout 45 s, 2 SDK retries, max 4 tool rounds, tool results truncated to 12k chars). Handles `tool_use`, `pause_turn`, `refusal`; all tool results for a turn go back in **one** user message; failing tools are marked `is_error`. Typed SDK exceptions are mapped to `LLMUnavailable`. `run_openai` is an optional compatibility layer (needs `pip install openai`). |
| `assistant.py` | Chooses live or fallback mode, trims history, runs the grounding check, collects pending approvals, falls back automatically on any `LLMUnavailable`. |
| `router.py` + `fallback.py` | Deterministic mode: regex/keyword routing to the same tools and template narration. Extracts SKU ids, warehouses (including city names), percentages and day counts. |
| `approvals.py` | `create_request`, `list_requests`, `decide(request_id, approve, decided_by)` – a non-empty name is required; a request can be decided once; approval creates a `Draft` PO. |

### Tools

`get_kpi_summary`, `get_stockout_risk`, `get_replenishment_due`, `explain_forecast`, `get_forecast_changes`,
`get_excess_inventory`, `get_supplier_risk`, `run_scenario`, `get_attention_list`, `get_sku_details`,
`propose_purchase_order`.

## Guardrails

| Risk | Control |
|---|---|
| Invented numbers | System prompt rule + **grounding check**: numbers in the answer are compared (within rounding, incl. %, k, m) with all values in tool results and arguments; unmatched numbers are listed as a warning under the answer. Ids, dates, years and method constants (95%, 28 days…) are ignored. |
| LLM doing inventory maths | Prompt forbids it; every quantity is a tool output from tested code. |
| Unauthorised changes | No tool can modify inventory or POs. Proposals → `PENDING` → named human approval → `Draft` PO only. |
| Prompt injection via data | Tools return structured numbers and ids, not free text from external sources; the model has no write tools to abuse. |
| Bad arguments | Validated in `execute_tool`; errors returned as `{"error": ...}` with `is_error` so the model can recover. |
| Outages, timeouts, rate limits, bad key | Mapped to `LLMUnavailable` → automatic deterministic fallback with a visible warning. |
| Cost / latency | `effort: low`, history capped at 6 turns, results truncated, max 4 tool rounds. |
| Secrets | Key only from environment (`ANTHROPIC_API_KEY`, or `ant auth login` on a developer machine); never logged or displayed; the UI shows only *present / not present*. |

## Live vs fallback

The **AI Configuration** page shows the active mode, whether a key and SDK are present, the tool list and the system
prompt. With `SUPPLYIQ_DISABLE_LLM=1` the fallback is forced (used in all tests and CI).

## What was verified

* Fallback answers for the seven reference questions (router tests + manual check in the browser).
* The Claude loop with a fake client: tool execution order, single user message for results, `is_error` flag,
  usage accounting, refusal handling, connection-error mapping (`tests/test_ai.py`).
* Grounding check catches invented numbers and ignores ids/dates/constants.
* Human approval: proposal writes nothing to purchasing data; approval needs a name; double decisions are refused.

**Not verified:** a call to the real Claude API (no key in the build environment). The request shape follows the
current SDK; the first live run should be watched in the logs.

## Example prompts that work in both modes

* Which SKUs have the highest stockout risk?
* Which products need replenishment this week? / …at WH-DE?
* Why has forecast demand increased for SKU-10127?
* Which products have excessive inventory?
* Which suppliers are creating the greatest lead-time risks?
* How would a 20% demand increase affect inventory? / What if supplier lead times rise 30%?
* Which products require immediate planner attention?
* Propose a purchase order for SKU-10088 at WH-FR.
