import io
import json
import requests
import streamlit as st

API = st.secrets.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="AI-PDF-RAG", layout="wide")
st.title("📄🔎 AI-PDF-RAG")

with st.sidebar:
    st.header("Upload PDFs")
    files = st.file_uploader("Choose PDF(s)", accept_multiple_files=True, type=["pdf"])
    if st.button("Ingest") and files:
        uploaded = []
        for f in files:
            uploaded.append(("files", (f.name, io.BytesIO(f.read()), "application/pdf")))
        r = requests.post(f"{API}/upload", files=uploaded, timeout=600)
        if r.status_code == 200:
            st.success("Ingested:\n" + json.dumps(r.json(), indent=2))
        else:
            st.error(f"Ingest failed: {r.text}")

try:
    status = requests.get(f"{API}/status", timeout=10).json()
except Exception:
    status = {"indexed": 0, "dim": 0}

col1, col2 = st.columns(2)
col1.metric("Vectors indexed", status.get("indexed", 0))
col2.metric("Embedding dim", status.get("dim", 0))

st.divider()

if "chat" not in st.session_state:
    st.session_state.chat = []

for role, content in st.session_state.chat:
    with st.chat_message(role):
        st.markdown(content)

q = st.chat_input("Ask a question about your PDFs…")
if q:
    st.session_state.chat.append(("user", q))
    with st.chat_message("user"):
        st.markdown(q)

    try:
        r = requests.post(f"{API}/query", json={"question": q, "top_k": 5}, timeout=120)
        data = r.json()
    except Exception as e:
        data = {"answer": f"Error contacting API: {e}", "sources": []}

    answer = data.get("answer", "(no answer)")
    sources = data.get("sources", [])

    with st.chat_message("assistant"):
        st.markdown(answer)
        if sources:
            st.markdown("**Sources**")
            for s in sources:
                st.caption(f"{s['pdf']} — page {s['page']} (chunk {s['chunk']})")
    st.session_state.chat.append(("assistant", answer))
