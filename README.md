# JetBrains Code Search

## Overview

This project implements a semantic code search engine based on transformer-generated sentence embeddings, fine-tuned and evaluated using the [CoSQA dataset](https://huggingface.co/datasets/CoIR-Retrieval/cosqa). The goal is to retrieve relevant code snippets given a natural language query.

Although completed by a single contributor, this solution is written with scalability and collaboration in mind. Each design decision is explicitly justified, with components structured in a modular and extensible way.

---

## Project Goals

- Build an end-to-end embeddings-based code search engine
- Fine-tune a transformer model to improve semantic retrieval for code
- Evaluate performance using standard ranking metrics
- Design the system to be modular, scalable, and cleanly organized
- Document the solution and demonstrate results in a structured Jupyter notebook

---

## Project Structure

```
JetBrains-Code-Search/
├── data/                         # CoSQA dataset splits
│   └── cosqa_splits/
│       ├── cosqa_train_merged.csv
│       ├── cosqa_valid_merged.csv
│       └── cosqa_test_merged.csv
├── models/                       # Fine-tuned models
│   └── fine_tuned_model/
│       └── cosqa_mnr/
├── notebooks/                    # Notebooks with final report and data exploration
│   ├── explore_cosqa.ipynb
│   └── final_report.ipynb
├── scripts/                      # Entrypoint scripts for training, indexing, and evaluation
│   ├── build_index_demo.py
│   ├── run_training.py
│   └── run_evaluation.py
├── src/                          # Core source code
│   ├── training/
│   │   ├── __init__.py
│   │   ├── loaders.py
│   │   └── trainer.py
│   ├── evaluation.py
│   ├── indexers.py
│   └── search_engine.py
├── .python-version               # Python version specification
├── Makefile                      # Convenience commands
├── pyproject.toml                # Dependencies and project metadata
├── uv.lock                       # Lock file for reproducibility
└── README.md                     # Project overview and usage guide
```

---

## Key Features

- Modular components for training, search, and evaluation
- Dense vector indexing with FAISS backend
- Evaluation on Recall@10, MRR@10, and NDCG@10
- Fine-tuning using MultipleNegativesRankingLoss for improved task alignment
- Interactive semantic search examples in the final notebook

---

## Setup

This project uses [`uv`](https://github.com/astral-sh/uv) for environment and dependency management based on `pyproject.toml`.

### 1. Clone the repository

```bash
git clone https://github.com/fran-galic/JetBrains-Code-Search.git
cd JetBrains-Code-Search
```

### 2. Install `uv` (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 3. Create and activate a virtual environment

```bash
uv venv
source .venv/bin/activate
```

> You must activate the virtual environment manually before installing dependencies or running scripts.

### 4. Install project dependencies

```bash
uv sync
```

> There is no `requirements.txt`. All dependencies are managed via `pyproject.toml` and resolved into `uv.lock`.

---

## Usage

You can interact with the project either by running scripts manually or using the provided `Makefile`.

### Option A: Manual Execution

#### Run Demo (Build Index and Search)

```bash
PYTHONPATH=./src uv run python3 scripts/build_index_demo.py
```

#### Run Evaluation on CoSQA Dataset

```bash
PYTHONPATH=./src uv run python3 scripts/run_evaluation.py --path=data/cosqa_splits/cosqa_test_merged.csv --model-name=models/fine_tuned_model/cosqa_mnr
```

#### Fine-Tune the Model

```bash
PYTHONPATH=./src uv run python3 scripts/run_training.py \
  --train=data/cosqa_splits/cosqa_train_merged.csv \
  --output=models/fine_tuned_model/cosqa_mnr \
  --epochs=2 \
  --batch-size=16 \
  --model-name=sentence-transformers/all-MiniLM-L6-v2
```

---

### Option B: Using Makefile

A `Makefile` is provided to streamline common tasks. You can invoke the following commands from the project root.

#### Build and Run Semantic Search Demo

```bash
make run-demo
```

#### Evaluate Model on Test Set

```bash
make eval-dataset
```

Uses:
- test set: `data/cosqa_splits/cosqa_test_merged.csv`
- model: `sentence-transformers/all-MiniLM-L6-v2` (or a fine-tuned model)

#### Train Model with Default Parameters

```bash
make train-model
```

You can override parameters on the fly:

```bash
make train-model epochs=3 batch=32 model=models/fine_tuned_model/cosqa_mnr
```

#### Makefile Default Parameters

```makefile
train  ?= data/cosqa_splits/cosqa_train_merged.csv
valid  ?= data/cosqa_splits/cosqa_valid_merged.csv
test   ?= data/cosqa_splits/cosqa_test_merged.csv
output ?= models/fine_tuned_model/cosqa_mnr
epochs ?= 2
batch  ?= 16
model  ?= sentence-transformers/all-MiniLM-L6-v2
loss   ?= mnr
```

---

## Final Report

All experiments, metrics, fine-tuning curves, and query examples are documented in:

```
notebooks/final_report.ipynb
```

Use this notebook as the definitive explanation of the project pipeline and outcomes.

---

## Repository Access

This is a **private repository**.

Access has been granted to:

- `evgenabramov` (Evgeny Abramov)
- `Nikolai-Palchikov` (Nikolai Palchikov)

GitHub URL:  
[https://github.com/fran-galic/JetBrains-Code-Search](https://github.com/fran-galic/JetBrains-Code-Search)

---

## Notes

- The project avoids hard-coding and encourages easy reconfiguration.
- Design choices are justified inside the final report.
- Model components can be swapped or extended with minimal code changes.
- The structure adheres to software engineering best practices for ML projects.

---