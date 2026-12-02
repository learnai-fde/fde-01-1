# fde-01-1: ML & LLM Fundamentals

Companion repository for LearnAI.dev: FDE Roadmap, Module 01.1.

## What This Project Demonstrates

- Cosine similarity and note ranking: Computes cosine similarity on equal-length vectors, checks for zero/mismatched vectors, and ranks candidate notes.
- Precision, recall, and F1: Evaluates retrieval/classification relevance and handles zero-denominator edge cases safely.

## Project Structure

```text
fde-01-1/
├── .github/
│   └── workflows/
│       └── pytest.yml
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
├── src/
│   └── fde_01_1/
│       ├── __init__.py
│       ├── metrics.py
│       └── similarity.py
└── tests/
    ├── test_metrics.py
    └── test_similarity.py
