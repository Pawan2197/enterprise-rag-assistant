import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


class DocumentRAG:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", similarity_threshold: float = 0.45):
        self.embedder = SentenceTransformer(model_name)
        self.similarity_threshold = similarity_threshold
        self.chunks = []
        self.metadata = []
        self.index = None
        self.bm25 = None

    def ingest_pdf(self, pdf_path: str, chunk_size: int = 500, overlap: int = 50):
        reader = PdfReader(pdf_path)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            for start in range(0, len(text), chunk_size - overlap):
                chunk = text[start : start + chunk_size].strip()
                if len(chunk) > 40:
                    self.chunks.append(chunk)
                    self.metadata.append({"source": pdf_path, "page": page_num})

    def build_index(self):
        embeddings = self.embedder.encode(self.chunks, normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype="float32")
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

        tokenized_corpus = [doc.lower().split() for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 4):
        query_vec = self.embedder.encode([query], normalize_embeddings=True).astype("float32")
        scores, indices = self.index.search(query_vec, top_k)

        if scores[0][0] < self.similarity_threshold:
            return {
                "status": "abstained",
                "message": "Insufficient confidence in indexed documents to answer reliably.",
                "results": []
            }

        results = []
        for score, idx in zip(scores[0], indices[0]):
            results.append({
                "text": self.chunks[idx],
                "score": round(float(score), 3),
                "source": self.metadata[idx]["source"],
                "page": self.metadata[idx]["page"]
            })
        return {"status": "answered", "results": results}
