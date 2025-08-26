import os
from dataclasses import dataclass
from typing import Dict, List

import fitz  # PyMuPDF
import numpy as np
from sentence_transformers import SentenceTransformer

from .utils import clean_text, chunk_text
from .vectorstore import FaissStore


@dataclass
class IngestConfig:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    index_path: str = "data/faiss.index"
    metadata_path: str = "data/metadata.jsonl"
    max_chars: int = 1200
    overlap: int = 150


class Ingestor:
    def __init__(self, cfg: IngestConfig):
        self.cfg = cfg
        # load embedding model
        self.model = SentenceTransformer(cfg.embedding_model)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.store = FaissStore(cfg.index_path, cfg.metadata_path, self.dim)

    def ingest_pdf(self, pdf_path: str) -> Dict[str, int]:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(pdf_path)
        doc = fitz.open(pdf_path)
        all_chunks: List[str] = []
        metadatas: List[Dict] = []
        pdf_name = os.path.basename(pdf_path)

        for pno in range(doc.page_count):
            page = doc.load_page(pno)
            text = page.get_text("text") or ""
            text = clean_text(text)
            if not text:
                continue
            chunks = chunk_text(text, self.cfg.max_chars, self.cfg.overlap)
            for i, ch in enumerate(chunks):
                all_chunks.append(ch)
                metadatas.append({
                    "pdf": pdf_name,
                    "page": pno + 1,
                    "chunk": i,
                    "text": ch[:2000],  # cap for metadata storage
                })

        if not all_chunks:
            return {"pages": doc.page_count, "chunks": 0}

        embeddings = self.model.encode(all_chunks, batch_size=64, show_progress_bar=False)
        vectors = np.array(embeddings, dtype="float32")
        self.store.add(vectors, metadatas)
        return {"pages": doc.page_count, "chunks": len(all_chunks)}

    def status(self) -> Dict[str, int]:
        return {"indexed": self.store.size(), "dim": self.dim}

    def embed_query(self, text: str) -> np.ndarray:
        return np.array(self.model.encode([text], show_progress_bar=False)[0], dtype="float32")

    def search(self, query: str, top_k: int = 5):
        qv = self.embed_query(query)
        return self.store.search(qv, top_k=top_k)
