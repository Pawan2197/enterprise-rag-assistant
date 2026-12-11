# Enterprise Document RAG Assistant with Hallucination Guardrails

A Retrieval-Augmented Generation (RAG) question-answering assistant built to query technical PDFs and internal policy documents with page-level source citations and similarity-based hallucination filtering.

## Key Features
- **Recursive Document Chunking:** Splits PDFs into overlapping 500-character chunks while preserving source filename and page metadata.
- **Hybrid Retrieval (BM25 + FAISS):** Combines lexical keyword matching (BM25) with dense semantic search (`all-MiniLM-L6-v2` + FAISS) to improve retrieval precision.
- **Hallucination Guardrail:** Enforces a cosine-similarity threshold (`0.45`) so the assistant declines to answer when retrieved context lacks sufficient evidence.

## Tech Stack
- **Language:** Python 3.10+
- **Embeddings & Vector Store:** `sentence-transformers`, `faiss-cpu`, `rank-bm25`
- **Orchestration & UI:** `langchain`, `fastapi`, `streamlit`, `pypdf`

## Quickstart
```bash
pip install -r requirements.txt
streamlit run src/app.py
