import pandas as pd
from typing import List
from sentence_transformers import InputExample

def load_binary_pairs_from_csv(csv_path: str) -> List[InputExample]:
    """
    Loads sentence pairs where the label is implicitly 1 (i.e., relevant pairs only).
    This works for datasets like CoSQA.
    """
    df = pd.read_csv(csv_path)
    return [
        InputExample(texts=[row["query-text"], row["document-text"]])
        for _, row in df.iterrows()
        if row.get("score", 1) == 1
    ]
