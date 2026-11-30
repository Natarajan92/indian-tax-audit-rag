"""Streamlit chat UI.  Run:  streamlit run app.py"""
import streamlit as st

from src import config
from src.graph import ask, warm_up

st.set_page_config(page_title="Indian Tax Assistant", page_icon="🧾")
st.title("🧾 Indian Tax Assistant")
st.caption("Answers only from official Income Tax Department and GST Council documents (Income-tax Act, 1961, "
           "updated by Finance Act 2026; CGST Act, 2017). Not tax advice. Mode: "
           + ("Nebius LLM" if config.USE_LLM else "offline (no API key: extractive answers)"))


@st.cache_resource(show_spinner="Loading the tax index...")
def _warm():
    warm_up()
    return True


_warm()

with st.sidebar:
    st.subheader("Try asking")
    for ex in ["How much deduction can I claim under section 80TTA?",
               "What is the time limit to buy a new house to claim exemption under section 54?",
               "Are cash gifts received from friends taxable?",
               "Do I have to pay advance tax?",
               "Is there a minimum amount below which a GST refund is not paid?",
               "Which mutual fund should I buy this year?"]:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex
    show_debug = st.checkbox("Show retrieved chunks", value=False)

if "history" not in st.session_state:
    st.session_state.history = []

for role, content in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)

question = st.chat_input("Ask about income tax or GST (deductions, capital gains, TDS, ITR, GST...)")
question = question or st.session_state.pop("pending", None)

if question:
    st.session_state.history.append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        live = st.empty()
        with st.spinner("Searching the tax FAQs..."):
            out = ask(question, on_text=lambda text: live.markdown(text + " ▌"))
        body = out["answer"]
        if out.get("citations"):
            body += "\n\n**Sources**\n" + "\n".join(
                f"- [{c['n']}] [{c['title']}]({c['url']}) `{c['chunk_id']}`" for c in out["citations"])
        if not out.get("refused") and not out.get("timed_out"):
            body += "\n\n_General information from official FAQs, not personal tax advice._"
        live.markdown(body)
        st.caption(f"⏱ {out['timings']}")
        if out.get("fallbacks"):
            notes = {"bm25_only": "keyword search only (semantic search was too slow)",
                     "rerank_failed": "results not reranked (the model was too slow)",
                     "fallback_model": "answered by the backup model"}
            st.caption("⚠️ Reduced quality: " + "; ".join(notes.get(f, f) for f in out["fallbacks"]))
        if out.get("truncated"):
            st.caption("⚠️ The answer was cut off at the length limit.")
        if show_debug:
            for i, d in enumerate(out.get("documents", []), 1):
                graded = "✅" if d in out.get("relevant", []) else "❌"
                score = out.get("scores", {}).get(d.metadata["chunk_id"])
                label = f"{graded} [{i}] {d.metadata['title']} ({d.metadata['chunk_id']})"
                with st.expander(label + (f" · rerank {score:g}/10" if score is not None else "")):
                    st.text(d.page_content)
    st.session_state.history.append(("assistant", body))
