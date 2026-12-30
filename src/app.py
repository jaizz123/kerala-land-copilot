import requests
import os
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Kerala Land Copilot", page_icon="🏡")
st.title("Kerala Land Copilot")
st.caption(
    "Guidance on buying land in Kerala, answered only from the documents in this project, "
    "with citations. This is guidance, not legal advice."
)
debug = st.sidebar.checkbox("Show retrieved passages even when the answer is a refusal")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources: list[dict]) -> None:
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, start=1):
            section = f", section {s['section']}" if s.get("section") else ""
            st.markdown(f"**[{i}] {s['title']}**, page {s['page']}{section}, effective date: {s['effective_date']}")
            if s.get("source_url") and s["source_url"] != "unknown":
                st.markdown(f"[source link]({s['source_url']})")
            st.caption(f"relevance score {s['score']:.3f}")
            st.text(s["text"][:700])
            st.divider()


def is_refusal(text: str) -> bool:
    return text.strip().startswith("I could not find")


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

question = st.chat_input("Ask about buying land in Kerala...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the documents..."):
            try:
                r = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=120)
                r.raise_for_status()
                data = r.json()
            except requests.RequestException:
                data = {"answer": "I could not reach the API. Is it running?", "sources": []}
        st.markdown(data["answer"])
        sources = data["sources"] if (debug or not is_refusal(data["answer"])) else []
        if sources:
            show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": data["answer"], "sources": sources}
    )