from typing import List, Dict, Any
from src.indexers import GenericIndexer

class EmbeddingSearchEngine:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", normalize: bool = True):
        self.indexer = GenericIndexer(model_name=model_name, normalize=normalize)

    def build(self, docs: List[Dict[str, Any]]):
        self.indexer.build_index(docs)

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        return self.indexer.search(query, top_k=top_k)