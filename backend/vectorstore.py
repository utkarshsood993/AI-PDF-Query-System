import json
import os
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np


class FaissStore:
    def __init__(self, index_path: str, metadata_path: str, dim: int):
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.dim = dim

        # ensure directories exist
        idx_dir = os.path.dirname(index_path) or "."
        meta_dir = os.path.dirname(metadata_path) or "."
        os.makedirs(idx_dir, exist_ok=True)
        os.makedirs(meta_dir, exist_ok=True)

        if os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
        else:
            # Use inner-product on normalized vectors to simulate cosine similarity
            self.index = faiss.IndexFlatIP(dim)

        self._metadata: List[Dict[str, Any]] = []
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self._metadata.append(json.loads(line))

    def _persist(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            for row in self._metadata:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
        return vectors / norms

    def add(self, vectors: np.ndarray, metadatas: List[Dict[str, Any]]):
        assert vectors.shape[1] == self.dim
        assert vectors.shape[0] == len(metadatas)
        vectors = self._normalize(vectors.astype("float32"))
        self.index.add(vectors)
        self._metadata.extend(metadatas)
        self._persist()

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> List[Tuple[float, Dict[str, Any]]]:
        assert query_vec.shape[0] == self.dim
        q = query_vec.astype("float32").reshape(1, -1)
        q = self._normalize(q)
        scores, idxs = self.index.search(q, top_k)
        out: List[Tuple[float, Dict[str, Any]]] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            meta = self._metadata[idx]
            out.append((float(score), meta))
        return out

    def size(self) -> int:
        return int(self.index.ntotal)
