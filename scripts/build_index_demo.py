from src.search_engine import EmbeddingSearchEngine

def main():
    docs = [
        {"id": "1", "text": "def add(a, b): return a + b"},
        {"id": "2", "text": "def multiply(a, b): return a * b"},
        {"id": "3", "text": "def read_file(path):\n    with open(path) as f:\n        return f.read()"},
    ]

    engine = EmbeddingSearchEngine()
    engine.build(docs)

    query = "function that adds two numbers"
    results = engine.search(query, top_k=3)

    print("Query:", query)
    print("Results:")
    for r in results:
        print(f"  - ({r['score']:.3f}) {r['text']}")

if __name__ == "__main__":
    main()
