# GraphRAG Lab Report

## Dataset

- Source: https://drive.google.com/file/d/1IpgD_qRpU1HvGsdgC5ZACGrYpMn3PMGv/view?usp=sharing
- Documents parsed: 70
- Graph nodes: 765
- Graph edges: 752
- Extracted triples: 752

## Knowledge Graph Construction

The pipeline reads the Tech Company Corpus text files, extracts candidate entities from capitalized noun phrases, creates document-to-entity `MENTIONS` edges, and adds relation triples from high-precision patterns such as acquisition, partnership, launch, investment, and competition. Duplicate nodes are normalized by trimming punctuation, company suffixes, and repeated whitespace.

Graph construction used NetworkX because it runs offline and is easy to inspect in a notebook or script. The generated screenshot is `outputs/knowledge_graph.png`.

## Research Questions

1. Entity extraction separates nodes from attributes by identifying stable named things such as companies, products, people, places, and documents as graph nodes. Descriptive values such as dates, market share, revenue, or sentiment are better stored as attributes unless they need to connect multiple facts.
2. Deduplication matters because the same entity can appear under several spellings or suffixes. Without normalization, the graph fragments into duplicate nodes and traversal misses evidence that should be connected.
3. Vector search retrieves text chunks by semantic or lexical similarity, while BFS graph traversal follows explicit relationships. Flat retrieval is good for direct context lookup; graph traversal is better when the answer depends on related entities across multiple hops.

## Cost Analysis

- Build time: 0.35 seconds
- Estimated LLM token usage for graph construction: 0 tokens
- External API cost: $0.00
- Average Flat RAG query time: 13.86 ms
- Average GraphRAG query time: 36.39 ms

This implementation intentionally uses deterministic local extraction instead of an LLM extractor. That makes the graph cheaper and reproducible, but less semantically rich than an LLM-generated graph.

## Benchmark Summary

- Flat RAG passed: 9/20
- GraphRAG passed: 9/20
- Cases where Flat RAG missed expected keywords but GraphRAG passed: 1

GraphRAG is strongest when the question needs multiple linked ideas, for example policy + charging infrastructure + adoption. Flat RAG is faster and often adequate for direct keyword questions, but it can retrieve a relevant document without preserving relationships between entities.

## Flat RAG Hallucination / Miss Cases Improved by GraphRAG

| id | question | expected_keywords | graphrag_sources |
| --- | --- | --- | --- |
| 12 | How are market growth and public policy connected in the documents? | policy market growth incentives | doc_1, doc_26, doc_31, doc_14, doc_7 |

## Deliverable Files

- Source code: `graphrag_lab.py`
- Graph screenshot: `outputs/knowledge_graph.png`
- Full benchmark table: `outputs/benchmark_results.csv`
- Markdown benchmark table: `outputs/benchmark_results.md`
- Extracted triples: `outputs/triples.csv`
