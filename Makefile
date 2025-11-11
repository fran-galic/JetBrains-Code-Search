# Default values
train ?= data/cosqa_splits/cosqa_train_merged.csv
valid ?= data/cosqa_splits/cosqa_valid_merged.csv
test ?= data/cosqa_splits/cosqa_test_merged.csv
output ?= models/fine_tuned_model/cosqa_mnr
epochs ?= 2
batch ?= 16
model ?= sentence-transformers/all-MiniLM-L6-v2
loss ?= mnr

run-demo:
	PYTHONPATH=./src uv run python3 scripts/build_index_demo.py

eval-dataset:
	PYTHONPATH=./src uv run python3 scripts/run_evaluation.py --path=$(test) --model-name=$(model)

train-model:
	PYTHONPATH=./src uv run python3 scripts/run_training.py \
		--train=$(train) \
		--output=$(output) \
		--epochs=$(epochs) \
		--batch-size=$(batch) \
		--model-name=$(model) \

