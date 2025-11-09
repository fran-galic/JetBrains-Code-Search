from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import numpy as np

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


class EmbeddingSearchEngine:
    """
    Simple embeddings-based search engine.
    Takes a list of documents and provides semantic search using embeddings.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        normalize: bool = True,
    ):
        self.model = SentenceTransformer(model_name)
        self.normalize = normalize
        self.docs: List[Dict[str, Any]] = []
        self.index = None
        self.dim = None

    def _encode(self, texts: List[str]) -> np.ndarray:
        emb = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        if self.normalize:
            emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
        return emb.astype("float32")

    def build(self, docs: List[Dict[str, Any]]):
        """
        docs: list of dicts like {"id": "1", "text": "def add(a,b): return a+b"}
        """
        self.docs = docs
        texts = [d["text"] for d in docs]
        embeddings = self._encode(texts)
        self.dim = embeddings.shape[1]

        if FAISS_AVAILABLE:
            print("FAISS AVAILABLE")
            index = faiss.IndexFlatIP(self.dim)
            index.add(embeddings)
            self.index = index
        else:
            print("FAISS NOT AVAILABLE")
            self.index = embeddings

    def search(self, query: str, top_k: int = 10):
        q_emb = self._encode([query])

        if FAISS_AVAILABLE:
            scores, idxs = self.index.search(q_emb, top_k)
            scores = scores[0]
            idxs = idxs[0]
        else:
            mat = self.index
            scores = (mat @ q_emb.T).squeeze(1)
            idxs = np.argsort(-scores)[:top_k]
            scores = scores[idxs]

        results = []
        for i, s in zip(idxs, scores):
            item = self.docs[i].copy()
            item["score"] = float(s)
            results.append(item)
        return results