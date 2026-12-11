import streamlit as st
from rag_pipeline import DocumentRAG

st.set_page_config(page_title="Enterprise Document RAG Assistant", layout="wide")
st.title("Enterprise Document RAG Assistant")
st.caption("Semantic + Keyword Retrieval with Cosine-Similarity Hallucination Guardrails")

uploaded_files = st.file_uploader("Upload Technical PDFs", type=["pdf"], accept_multiple_files=True)

if uploaded_files and st.button("Index Documents"):
    rag = DocumentRAG()
    for file in uploaded_files:
        with open(file.name, "wb") as f:
            f.write(file.getbuffer())
        rag.ingest_pdf(file.name)
    rag.build_index()
    st.session_state["rag"] = rag
    st.success(f"Indexed {len(rag.chunks)} chunks across {len(uploaded_files)} PDF(s).")

query = st.text_input("Ask a question grounded in your documents:")
if query and "rag" in st.session_state:
    response = st.session_state["rag"].retrieve(query)
    if response["status"] == "abstained":
        st.warning(response["message"])
    else:
        for item in response["results"]:
            st.markdown(f"**Source:** `{item['source']}` (Page {item['page']}) | **Similarity:** `{item['score']}`")
            st.write(item["text"])
            st.divider()
