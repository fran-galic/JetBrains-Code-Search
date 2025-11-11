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

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

or with `uv`:

```bash
uv pip install -r requirements.txt
```

---

## Usage

### Build Index and Run Search

```bash
python scripts/build_index_demo.py
```

### Run Evaluation

```bash
python scripts/run_evaluation.py
```

### Fine-Tune Model

```bash
python scripts/run_training.py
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