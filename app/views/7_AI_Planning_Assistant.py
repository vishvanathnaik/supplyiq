import pandas as pd
import streamlit as st

from ui import context, page_header, synthetic_banner
from supplyiq.ai.assistant import PlanningAssistant
from supplyiq.ai.llm import provider_status

page_header("AI Planning Assistant", "Ask in plain language. Answers are computed by SupplyIQ's analytics and only "
            "explained by the language model – it never invents figures or changes orders.")
synthetic_banner()
ctx = context()
status = provider_status()
mode_txt = {"anthropic": f"🟢 Live Claude API ({status['anthropic_model']})",
            "openai": f"🟢 OpenAI-compatible API ({status['openai_model']})",
            "fallback": "🟡 Deterministic analytical fallback (no API key configured)"}[status["active"]]
st.markdown(f"<span class='siq-pill'>{mode_txt}</span>", unsafe_allow_html=True)

SUGGESTIONS = ["Which SKUs have the highest stockout risk?", "Which products need replenishment this week?",
               "Why has forecast demand increased for SKU-10127?", "Which products have excessive inventory?",
               "Which suppliers are creating the greatest lead-time risks?",
               "How would a 20% demand increase affect inventory?", "Which products require immediate planner attention?"]

MODE_LABEL = {"fallback": "Answered by the deterministic analytical fallback (templates over SupplyIQ tools)",
              "anthropic": "Answered by Claude using SupplyIQ tools", "openai": "Answered by the OpenAI-compatible model"}

if "chat" not in st.session_state:
    st.session_state.chat = []

cols = st.columns(4)
clicked = None
for i, q in enumerate(SUGGESTIONS):
    if cols[i % 4].button(q, key=f"sugg{i}", use_container_width=True):
        clicked = q


def render_tool_calls(calls):
    for c in calls:
        with st.expander(f"🔧 {c['name']}({', '.join(f'{k}={v}' for k, v in c['args'].items())})"):
            res = c["result"]
            if "error" in res:
                st.error(res["error"])
                continue
            tables = {k: v for k, v in res.items() if isinstance(v, list) and v and isinstance(v[0], dict)}
            for k, v in tables.items():
                st.caption(k)
                st.dataframe(pd.DataFrame(v), hide_index=True, use_container_width=True)
            scalars = {k: v for k, v in res.items() if k not in tables}
            if scalars:
                st.json(scalars, expanded=False)


for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            meta = msg["meta"]
            for w in meta["warnings"]:
                st.warning(w)
            if meta["pending"]:
                st.info(f"Approval request(s) {meta['pending']} are waiting on the Replenishment Planning page.")
            render_tool_calls(meta["calls"])
            st.caption(MODE_LABEL.get(meta["mode"], meta["mode"]))

prompt = st.chat_input("Ask about stockouts, replenishment, forecasts, excess stock, suppliers or what-if scenarios…")
question = prompt or clicked
if question:
    st.session_state.chat.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Querying planning data…"):
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat[:-1]]
            ans = PlanningAssistant(ctx).ask(question, history)
        st.markdown(ans.text)
        for w in ans.warnings:
            st.warning(w)
        if ans.pending_approvals:
            st.info(f"Approval request(s) {ans.pending_approvals} are waiting on the Replenishment Planning page.")
        render_tool_calls(ans.tool_calls)
        st.caption(MODE_LABEL.get(ans.mode, ans.mode))
    st.session_state.chat.append({"role": "assistant", "content": ans.text,
                                  "meta": {"warnings": ans.warnings, "pending": ans.pending_approvals,
                                           "calls": ans.tool_calls, "mode": ans.mode}})

if st.session_state.chat and st.button("Clear conversation"):
    st.session_state.chat = []
    st.rerun()

with st.expander("How the assistant works (and its guardrails)"):
    st.markdown("""
1. Your question is mapped to **analytical tools** – by Claude's tool calling when an API key is set, otherwise by a
   transparent keyword router.
2. Tools query the validated database and compute every metric **in Python** (safety stock, risk, costs…).
3. Claude receives only the structured tool results and writes a short explanation.
4. A **grounding check** compares every number in the answer with the tool outputs and flags anything unverified.
5. The assistant can only **propose** a purchase order; a named planner must approve it.
""")
