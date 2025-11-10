from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import numpy as np

try:
    import faiss

    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


class GenericIndexer:
    """
    Generic vector-based indexing and semantic search engine.

    Supports both FAISS-based retrieval (if available) and fallback to NumPy-based search.
    Uses any SentenceTransformer model for encoding texts into dense vector embeddings.
    """

    def __init__(self, model_name: str, normalize: bool = True):
        """
        Initialize the indexer with a model and normalization option.

        Args:
            model_name: Name of the Hugging Face sentence-transformers model.
            normalize: Whether to apply L2 normalization to embeddings.
        """
        self.model = SentenceTransformer(model_name)
        self.normalize = normalize
        self.index = None
        self.dim = None
        self.documents = []

    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Encode a list of text strings into dense embeddings.

        Args:
            texts: List of input strings to encode.

        Returns:
            A NumPy array of shape (len(texts), embedding_dim) with float32 dtype.
        """
        emb = self.model.encode(texts, convert_to_numpy=True)
        if self.normalize:
            emb /= (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10)
        return emb.astype("float32")

    def build_index(self, documents: List[Dict[str, str]]):
        """
        Build an index from a list of documents.

        Args:
            documents: Each document must contain a "text" field. Other fields are preserved.
        """
        self.documents = documents
        texts = [doc["text"] for doc in documents]
        embeddings = self.encode(texts)
        self.dim = embeddings.shape[1]

        if FAISS_AVAILABLE:
            print("FAISS AVAILABLE")
            index = faiss.IndexFlatIP(self.dim)
            index.add(embeddings)
            self.index = index
        else:
            print("FAISS NOT AVAILABLE")
            self.index = embeddings

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Search the index using a query string and return top_k results.

        Args:
            query: The input text to be used as the search query.
            top_k: Number of top documents to return.

        Returns:
            A list of documents with similarity scores, sorted in descending order.
        """
        q_emb = self.encode([query])
        if FAISS_AVAILABLE:
            scores, idxs = self.index.search(q_emb, top_k)
            scores = scores[0]
            idxs = idxs[0]
        else:
            scores = np.dot(self.index, q_emb.T).squeeze()
            idxs = np.argsort(-scores)[:top_k]
            scores = scores[idxs]

        return [
            {**self.documents[i], "score": float(scores[j])}
            for j, i in enumerate(idxs)
        ]
