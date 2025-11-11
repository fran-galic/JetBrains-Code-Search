import argparse
from evaluation import evaluate

def main():
    parser = argparse.ArgumentParser(description="Evaluate search engine on dataset.")
    parser.add_argument("--path", type=str, required=True, help="Path to evaluation CSV dataset")
    parser.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()

    results = evaluate(args.path, args.model_name)
    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

if __name__ == "__main__":
    main()