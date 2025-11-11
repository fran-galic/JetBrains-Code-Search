import pandas as pd
from typing import List, Dict, Any
from search_engine import EmbeddingSearchEngine
from sklearn.metrics import ndcg_score
import numpy as np


def recall_at_k(relevant: List[int], retrieved: List[int], k: int) -> float:
    return int(any(doc_id in relevant for doc_id in retrieved[:k]))


def mrr_at_k(relevant: List[int], retrieved: List[int], k: int) -> float:
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            return 1 / rank
    return 0.0


def evaluate(dataset_path: str, model_name: str, k: int = 10) -> Dict[str, float]:
    df = pd.read_csv(dataset_path)
    print(f"Number of entries in dataset: {len(df)}")
    grouped = df.groupby("query-text")

    queries = []
    documents = []

    for query_text, group in grouped:
        queries.append(query_text)
        docs = [{"id": row["corpus-id"], "text": row["document-text"]} for _, row in group.iterrows()]
        documents.append(docs)

    all_docs = {doc["id"]: doc for docs_per_query in documents for doc in docs_per_query}
    unique_docs = list(all_docs.values())

    engine = EmbeddingSearchEngine(model_name=model_name)
    engine.build(unique_docs)

    recalls, mrrs, ndcgs = [], [], []

    for query, relevant_docs in zip(queries, documents):
        relevant_ids = [doc["id"] for doc in relevant_docs]
        results = engine.search(query, top_k=k)
        retrieved_ids = [doc["id"] for doc in results]

        recalls.append(recall_at_k(relevant_ids, retrieved_ids, k))
        mrrs.append(mrr_at_k(relevant_ids, retrieved_ids, k))

        y_true = np.array([[1 if doc_id in relevant_ids else 0 for doc_id in retrieved_ids]])
        y_score = np.array([[doc["score"] for doc in results]])
        ndcgs.append(ndcg_score(y_true, y_score))

    return {
        "Recall@10": sum(recalls) / len(recalls),
        "MRR@10": sum(mrrs) / len(mrrs),
        "NDCG@10": sum(ndcgs) / len(ndcgs),
    }
