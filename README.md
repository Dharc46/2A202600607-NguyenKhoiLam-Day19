# Day 19 GraphRAG Lab

This repository contains a local GraphRAG prototype for the Tech Company Corpus assignment.

## Deliverables

- Source code: `graphrag_lab.py`
- Knowledge graph screenshot: `outputs/knowledge_graph.png`
- 20-question Flat RAG vs GraphRAG benchmark: `outputs/benchmark_results.csv`
- Markdown benchmark table: `outputs/benchmark_results.md`
- Cost and result analysis: `outputs/report.md`
- Extracted graph triples: `outputs/triples.csv`

## Reproduce

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python graphrag_lab.py
```

The downloaded Google Drive archive is stored under `data/`, and the extracted corpus is under `data/dataset/`.
