import argparse
from training.trainer import fine_tune_model
from training.loaders import load_binary_pairs_from_csv

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=False)
    parser.add_argument("--output", required=True)
    parser.add_argument("--loss", default="mnr", choices=["mnr", "triplet"])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--use-validation", action="store_true")
    parser.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")

    args = parser.parse_args()

    fine_tune_model(
        train_path=args.train,
        valid_path=args.valid,
        output_path=args.output,
        loader_fn=load_binary_pairs_from_csv,
        loss_name=args.loss,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        use_validation=args.use_validation,
    )
