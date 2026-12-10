import streamlit as st

from ui import page_header
from supplyiq.ai.llm import SYSTEM_PROMPT, provider_status
from supplyiq.ai.tools import TOOLS

page_header("AI Configuration", "Which AI engine is active, how it is configured, and what it is allowed to do.")
s = provider_status()
active = s["active"]
if active == "anthropic":
    st.success(f"🟢 **Live Claude API active** – model `{s['anthropic_model']}`, timeout {s['timeout_s']:.0f}s.")
elif active == "openai":
    st.success(f"🟢 **OpenAI-compatible API active** – model `{s['openai_model']}`.")
else:
    st.warning("🟡 **Deterministic analytical fallback active.** All features work; answers use templates over the "
               "same analytical tools instead of a language model.")

c = st.columns(3)
c[0].metric("Configured provider", s["configured_provider"])
c[1].metric("Anthropic key present", "Yes" if s["anthropic_key"] else "No")
c[2].metric("Anthropic SDK installed", "Yes" if s["anthropic_sdk"] else "No")
c = st.columns(3)
c[0].metric("OpenAI key present", "Yes" if s["openai_key"] else "No")
c[1].metric("OpenAI SDK installed", "Yes" if s["openai_sdk"] else "No")
c[2].metric("Disabled by config", "Yes" if s["disabled_by_config"] else "No")

st.markdown("##### Enable the live Claude API")
st.code("""# .env (never commit this file)
ANTHROPIC_API_KEY=sk-ant-...
LLM_PROVIDER=anthropic            # or: openai (needs `pip install openai` and OPENAI_API_KEY)
ANTHROPIC_MODEL=claude-opus-5-5
LLM_TIMEOUT_SECONDS=45
# SUPPLYIQ_DISABLE_LLM=1          # force the deterministic fallback""", language="bash")
st.caption("On your own machine you can instead sign in with `ant auth login` (Anthropic Console account) – the SDK "
           "picks the credentials up automatically. Keys are read from the environment only and never displayed or "
           "logged. Restart the app after changing them.")

st.markdown("##### Tools the assistant may call")
st.dataframe([{"tool": t.name, "description": t.description, "writes data": "proposal only (needs approval)" if t.writes else "no"}
              for t in TOOLS.values()], hide_index=True, use_container_width=True)
with st.expander("System prompt"):
    st.code(SYSTEM_PROMPT, language="text")
