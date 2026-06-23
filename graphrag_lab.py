from __future__ import annotations

import argparse
import math
import os
import re
import time
import zipfile
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib"))

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd


DATASET_ZIP_URL = "https://drive.google.com/file/d/1IpgD_qRpU1HvGsdgC5ZACGrYpMn3PMGv/view?usp=sharing"
STOPWORDS = {
    "a",
    "about",
    "across",
    "after",
    "all",
    "also",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "for",
    "from",
    "has",
    "have",
    "how",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "over",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "what",
    "which",
    "with",
}
ENTITY_BLOCKLIST = {
    "Query",
    "Title",
    "Link",
    "Snippet",
    "Full Content",
    "Download",
    "Contact Us",
    "A",
    "An",
    "And",
    "As",
    "At",
    "By",
    "For",
    "From",
    "In",
    "It",
    "Its",
    "Of",
    "On",
    "Or",
    "The",
    "This",
    "To",
    "With",
    "United States",
}
RELATION_PATTERNS = [
    (re.compile(r"\b([A-Z][\w&.\- ]{2,60}?)\s+(?:acquired|buys|bought)\s+([A-Z][\w&.\- ]{2,60}?)(?:[.,;]|\s+for\s+|\s+in\s+)"), "ACQUIRED"),
    (re.compile(r"\b([A-Z][\w&.\- ]{2,60}?)\s+(?:partners|partnered|collaborates|collaborated)\s+with\s+([A-Z][\w&.\- ]{2,60}?)(?:[.,;]|\s+to\s+|\s+on\s+)"), "PARTNERED_WITH"),
    (re.compile(r"\b([A-Z][\w&.\- ]{2,60}?)\s+(?:launched|introduced|released|announced)\s+([A-Z][\w&.\- ]{2,60}?)(?:[.,;]|\s+in\s+|\s+for\s+)"), "LAUNCHED"),
    (re.compile(r"\b([A-Z][\w&.\- ]{2,60}?)\s+(?:invested|invests)\s+in\s+([A-Z][\w&.\- ]{2,60}?)(?:[.,;]|\s+to\s+|\s+for\s+)"), "INVESTED_IN"),
    (re.compile(r"\b([A-Z][\w&.\- ]{2,60}?)\s+(?:competes|competed)\s+with\s+([A-Z][\w&.\- ]{2,60}?)(?:[.,;]|\s+in\s+|\s+for\s+)"), "COMPETES_WITH"),
]


@dataclass
class Document:
    doc_id: str
    query: str
    title: str
    link: str
    snippet: str
    content: str
    text: str


def clean_text(text: str) -> str:
    return (
        text.replace("Â", "")
        .replace("â€™", "'")
        .replace("â€œ", '"')
        .replace("â€", '"')
        .replace("â€“", "-")
        .replace("\u00a0", " ")
    )


def read_field(raw: str, field: str) -> str:
    pattern = rf"^{re.escape(field)}:\s*(.*)$"
    match = re.search(pattern, raw, flags=re.MULTILINE)
    return clean_text(match.group(1).strip()) if match else ""


def read_documents(dataset_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(dataset_dir.glob("doc_*.txt"), key=lambda p: int(re.findall(r"\d+", p.stem)[0])):
        raw = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
        content = raw.split("Full Content:", 1)[-1].strip() if "Full Content:" in raw else raw
        doc = Document(
            doc_id=path.stem,
            query=read_field(raw, "Query"),
            title=read_field(raw, "Title"),
            link=read_field(raw, "Link"),
            snippet=read_field(raw, "Snippet"),
            content=content,
            text=" ".join([read_field(raw, "Query"), read_field(raw, "Title"), read_field(raw, "Snippet"), content]),
        )
        docs.append(doc)
    return docs


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", text) if t.lower() not in STOPWORDS]


def normalize_entity(entity: str) -> str:
    entity = re.sub(r"\s+", " ", entity.strip(" \t\r\n\"'()[]{}:;-"))
    entity = re.sub(r"\b(?:Inc|Ltd|LLC|Corp|Corporation|Company)\.?$", "", entity).strip()
    return entity


def extract_entities(text: str, limit: int = 18) -> list[str]:
    candidates = re.findall(
        r"\b(?:[A-Z][A-Za-z0-9&.\-]+|[A-Z]{2,})(?:\s+(?:[A-Z][A-Za-z0-9&.\-]+|[A-Z]{2,})){0,4}",
        text,
    )
    scored: Counter[str] = Counter()
    for candidate in candidates:
        entity = normalize_entity(candidate)
        if len(entity) < 3 or entity in ENTITY_BLOCKLIST:
            continue
        if len(entity.split()) > 5:
            continue
        scored[entity] += 1
    return [entity for entity, _ in scored.most_common(limit)]


def extract_relations(doc: Document, entities: list[str]) -> list[tuple[str, str, str]]:
    triples: set[tuple[str, str, str]] = set()
    text = " ".join([doc.title, doc.snippet, doc.content[:4000]])
    for pattern, rel in RELATION_PATTERNS:
        for match in pattern.finditer(text):
            src = normalize_entity(match.group(1))
            dst = normalize_entity(match.group(2))
            if src and dst and src != dst:
                triples.add((src, rel, dst))
    for entity in entities[:10]:
        triples.add((doc.doc_id, "MENTIONS", entity))
    query_terms = [term for term in extract_entities(doc.query, limit=4) if term not in entities[:10]]
    for entity in query_terms:
        triples.add((doc.doc_id, "QUERY_TOPIC", entity))
    return sorted(triples)


def build_graph(docs: list[Document]) -> tuple[nx.MultiDiGraph, list[tuple[str, str, str]]]:
    graph = nx.MultiDiGraph()
    triples: list[tuple[str, str, str]] = []
    for doc in docs:
        graph.add_node(doc.doc_id, label=doc.title[:80], kind="document", text=doc.text)
        entities = extract_entities(doc.text)
        for entity in entities:
            graph.add_node(entity, label=entity, kind="entity")
        for src, rel, dst in extract_relations(doc, entities):
            if not graph.has_node(src):
                graph.add_node(src, label=src, kind="entity" if not src.startswith("doc_") else "document")
            if not graph.has_node(dst):
                graph.add_node(dst, label=dst, kind="entity")
            graph.add_edge(src, dst, relation=rel)
            triples.append((src, rel, dst))
    return graph, triples


def build_tfidf(docs: list[Document]) -> tuple[list[Counter[str]], dict[str, float]]:
    doc_terms = [Counter(tokenize(doc.text)) for doc in docs]
    df: Counter[str] = Counter()
    for terms in doc_terms:
        df.update(terms.keys())
    idf = {term: math.log((1 + len(docs)) / (1 + count)) + 1 for term, count in df.items()}
    return doc_terms, idf


def score_query(query: str, terms: Counter[str], idf: dict[str, float]) -> float:
    q_terms = Counter(tokenize(query))
    numerator = 0.0
    q_norm = 0.0
    d_norm = 0.0
    for term, q_count in q_terms.items():
        q_weight = q_count * idf.get(term, 0.0)
        d_weight = terms.get(term, 0) * idf.get(term, 0.0)
        numerator += q_weight * d_weight
        q_norm += q_weight * q_weight
    for term, count in terms.items():
        weight = count * idf.get(term, 0.0)
        d_norm += weight * weight
    if q_norm == 0.0 or d_norm == 0.0:
        return 0.0
    return numerator / math.sqrt(q_norm * d_norm)


def top_docs(query: str, docs: list[Document], doc_terms: list[Counter[str]], idf: dict[str, float], k: int = 4) -> list[Document]:
    scored = [(score_query(query, terms, idf), doc) for terms, doc in zip(doc_terms, docs)]
    return [doc for score, doc in sorted(scored, key=lambda item: item[0], reverse=True)[:k] if score > 0]


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if 60 <= len(part.strip()) <= 350]


def synthesize_answer(query: str, evidence: list[str], max_sentences: int = 3) -> str:
    q_terms = set(tokenize(query))
    scored = []
    for item in evidence:
        overlap = sum(1 for term in tokenize(item) if term in q_terms)
        scored.append((overlap, len(item), item))
    best = [item for overlap, _, item in sorted(scored, key=lambda row: (row[0], -row[1]), reverse=True) if overlap > 0]
    if not best:
        best = evidence[:max_sentences]
    return " ".join(best[:max_sentences])[:900]


def flat_rag(query: str, docs: list[Document], doc_terms: list[Counter[str]], idf: dict[str, float]) -> tuple[str, list[str]]:
    retrieved = top_docs(query, docs, doc_terms, idf, k=4)
    evidence = []
    for doc in retrieved:
        evidence.extend([doc.title, doc.snippet])
        evidence.extend(sentences(doc.content)[:4])
    return synthesize_answer(query, evidence), [doc.doc_id for doc in retrieved]


def graph_neighborhood(graph: nx.MultiDiGraph, starts: list[str], max_hops: int = 2) -> set[str]:
    visited: set[str] = set(starts)
    queue: deque[tuple[str, int]] = deque((start, 0) for start in starts if start in graph)
    while queue:
        node, depth = queue.popleft()
        if depth >= max_hops:
            continue
        neighbors = set(graph.successors(node)) | set(graph.predecessors(node))
        for neighbor in neighbors:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, depth + 1))
    return visited


def doc_overlap_score(query: str, doc: Document) -> float:
    q_terms = set(tokenize(query))
    if not q_terms:
        return 0.0
    text_terms = set(tokenize(" ".join([doc.query, doc.title, doc.snippet, doc.content[:2500]])))
    return len(q_terms & text_terms) / len(q_terms)


def graph_rag(query: str, graph: nx.MultiDiGraph, docs_by_id: dict[str, Document]) -> tuple[str, list[str]]:
    query_entities = extract_entities(query, limit=8)
    starts = [entity for entity in query_entities if entity in graph]
    if not starts:
        starts = [
            node
            for node, data in graph.nodes(data=True)
            if any(
                term in str(data.get("label", "")).lower() or term in str(data.get("text", "")).lower()
                for term in tokenize(query)[:6]
            )
        ][:5]
    if not starts:
        starts = [
            doc.doc_id
            for doc in sorted(docs_by_id.values(), key=lambda d: doc_overlap_score(query, d), reverse=True)[:5]
            if doc_overlap_score(query, doc) > 0
        ]
    neighborhood = graph_neighborhood(graph, starts, max_hops=2)
    doc_ids = [node for node in neighborhood if node.startswith("doc_") and node in docs_by_id]
    ranked_fallback = [
        doc.doc_id
        for doc in sorted(docs_by_id.values(), key=lambda d: doc_overlap_score(query, d), reverse=True)[:5]
        if doc_overlap_score(query, doc) > 0
    ]
    doc_ids = sorted(set(doc_ids + ranked_fallback), key=lambda doc_id: doc_overlap_score(query, docs_by_id[doc_id]), reverse=True)
    relation_evidence = []
    for src, dst, data in graph.edges(data=True):
        if src in neighborhood and dst in neighborhood:
            relation_evidence.append(f"{src} {data.get('relation', 'RELATED_TO')} {dst}.")
    text_evidence = []
    for doc_id in doc_ids[:8]:
        doc = docs_by_id[doc_id]
        text_evidence.extend([doc.title, doc.snippet])
        text_evidence.extend(sentences(doc.content)[:3])
    answer = synthesize_answer(query, text_evidence + relation_evidence, max_sentences=4)
    return answer, doc_ids[:8]


def benchmark_questions() -> list[dict[str, str]]:
    return [
        {"question": "What factors are linked to electric vehicle market growth in U.S. cities?", "expected": "charging incentives regulations availability"},
        {"question": "Which policies support electric vehicle adoption in metropolitan areas?", "expected": "consumer incentives public workplace charging ZEV"},
        {"question": "How is charging infrastructure related to electric vehicle uptake?", "expected": "public workplace chargers uptake"},
        {"question": "What does the corpus say about U.S. electric vehicle sales around 2020?", "expected": "315000 2020 share"},
        {"question": "Which actors are mentioned in relation to electric vehicle promotion actions?", "expected": "states cities utility"},
        {"question": "What is the role of zero-emission vehicle regulations?", "expected": "ZEV model availability market growth"},
        {"question": "How do leading metro areas differ from low-uptake areas?", "expected": "actions incentives chargers"},
        {"question": "What consumer incentives are discussed for electric vehicles?", "expected": "purchase incentives HOV toll parking"},
        {"question": "What does the dataset mention about technology company AI investments?", "expected": "AI investment company"},
        {"question": "Which companies are connected to cloud computing and AI services?", "expected": "cloud AI services"},
        {"question": "What major themes appear in the tech company corpus?", "expected": "electric vehicle AI cloud market"},
        {"question": "How are market growth and public policy connected in the documents?", "expected": "policy market growth incentives"},
        {"question": "What evidence links model availability to electric vehicle adoption?", "expected": "models availability sales share"},
        {"question": "Which documents discuss the United States electric vehicle market?", "expected": "United States electric vehicle market"},
        {"question": "What does GraphRAG retrieve about cities and electric vehicles?", "expected": "cities electric vehicles charging"},
        {"question": "How do utilities appear in the electric vehicle documents?", "expected": "utility promotion incentives charging"},
        {"question": "What benchmarks describe top electric vehicle uptake areas?", "expected": "top ten uptake chargers"},
        {"question": "What relationship exists between workplace charging and adoption?", "expected": "workplace chargers population"},
        {"question": "Which entities connect policy, cities, and electric vehicles?", "expected": "states cities electric vehicles"},
        {"question": "Where does Flat RAG risk missing multi-hop context compared with GraphRAG?", "expected": "policy charging incentives uptake"},
    ]


def contains_expected(answer: str, expected: str) -> bool:
    answer_terms = set(tokenize(answer))
    expected_terms = tokenize(expected)
    if not expected_terms:
        return False
    hits = sum(1 for term in expected_terms if term.lower() in answer_terms or term.lower() in answer.lower())
    return hits >= max(1, math.ceil(len(expected_terms) * 0.4))


def run_benchmark(docs: list[Document], graph: nx.MultiDiGraph) -> pd.DataFrame:
    doc_terms, idf = build_tfidf(docs)
    docs_by_id = {doc.doc_id: doc for doc in docs}
    rows = []
    for index, item in enumerate(benchmark_questions(), start=1):
        question = item["question"]
        flat_start = time.perf_counter()
        flat_answer, flat_sources = flat_rag(question, docs, doc_terms, idf)
        flat_ms = (time.perf_counter() - flat_start) * 1000
        graph_start = time.perf_counter()
        graph_answer, graph_sources = graph_rag(question, graph, docs_by_id)
        graph_ms = (time.perf_counter() - graph_start) * 1000
        rows.append(
            {
                "id": index,
                "question": question,
                "expected_keywords": item["expected"],
                "flat_rag_pass": contains_expected(flat_answer, item["expected"]),
                "graphrag_pass": contains_expected(graph_answer, item["expected"]),
                "flat_rag_sources": ", ".join(flat_sources),
                "graphrag_sources": ", ".join(graph_sources),
                "flat_rag_time_ms": round(flat_ms, 2),
                "graphrag_time_ms": round(graph_ms, 2),
                "flat_rag_answer": flat_answer,
                "graphrag_answer": graph_answer,
            }
        )
    return pd.DataFrame(rows)


def render_graph(graph: nx.MultiDiGraph, output_path: Path, max_nodes: int = 80) -> None:
    degrees = dict(graph.degree())
    selected = [node for node, _ in sorted(degrees.items(), key=lambda item: item[1], reverse=True)[:max_nodes]]
    subgraph = graph.subgraph(selected).copy()
    pos = nx.spring_layout(subgraph, k=0.8, seed=19)
    colors = ["#2f6f9f" if subgraph.nodes[n].get("kind") == "document" else "#d08335" for n in subgraph.nodes]
    sizes = [120 + min(degrees.get(n, 1), 20) * 25 for n in subgraph.nodes]
    labels = {n: str(subgraph.nodes[n].get("label", n))[:28] for n in subgraph.nodes}
    plt.figure(figsize=(18, 12))
    nx.draw_networkx_edges(subgraph, pos, alpha=0.22, arrows=False, width=0.9)
    nx.draw_networkx_nodes(subgraph, pos, node_color=colors, node_size=sizes, alpha=0.92, linewidths=0.4, edgecolors="#222222")
    nx.draw_networkx_labels(subgraph, pos, labels=labels, font_size=7)
    plt.title("Tech Company Corpus Knowledge Graph (top connected nodes)", fontsize=16)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def write_report(
    docs: list[Document],
    graph: nx.MultiDiGraph,
    triples: list[tuple[str, str, str]],
    benchmark: pd.DataFrame,
    build_seconds: float,
    output_path: Path,
) -> None:
    flat_passes = int(benchmark["flat_rag_pass"].sum())
    graph_passes = int(benchmark["graphrag_pass"].sum())
    flat_ms = float(benchmark["flat_rag_time_ms"].mean())
    graph_ms = float(benchmark["graphrag_time_ms"].mean())
    graph_wins = benchmark[(~benchmark["flat_rag_pass"]) & (benchmark["graphrag_pass"])]
    if graph_wins.empty:
        graph_win_text = "No strict pass/fail win cases were detected by the keyword rubric."
    else:
        graph_win_rows = graph_wins[["id", "question", "expected_keywords", "graphrag_sources"]]
        graph_win_text = dataframe_to_markdown_text(graph_win_rows)
    report = f"""# GraphRAG Lab Report

## Dataset

- Source: {DATASET_ZIP_URL}
- Documents parsed: {len(docs)}
- Graph nodes: {graph.number_of_nodes()}
- Graph edges: {graph.number_of_edges()}
- Extracted triples: {len(triples)}

## Knowledge Graph Construction

The pipeline reads the Tech Company Corpus text files, extracts candidate entities from capitalized noun phrases, creates document-to-entity `MENTIONS` edges, and adds relation triples from high-precision patterns such as acquisition, partnership, launch, investment, and competition. Duplicate nodes are normalized by trimming punctuation, company suffixes, and repeated whitespace.

Graph construction used NetworkX because it runs offline and is easy to inspect in a notebook or script. The generated screenshot is `outputs/knowledge_graph.png`.

## Research Questions

1. Entity extraction separates nodes from attributes by identifying stable named things such as companies, products, people, places, and documents as graph nodes. Descriptive values such as dates, market share, revenue, or sentiment are better stored as attributes unless they need to connect multiple facts.
2. Deduplication matters because the same entity can appear under several spellings or suffixes. Without normalization, the graph fragments into duplicate nodes and traversal misses evidence that should be connected.
3. Vector search retrieves text chunks by semantic or lexical similarity, while BFS graph traversal follows explicit relationships. Flat retrieval is good for direct context lookup; graph traversal is better when the answer depends on related entities across multiple hops.

## Cost Analysis

- Build time: {build_seconds:.2f} seconds
- Estimated LLM token usage for graph construction: 0 tokens
- External API cost: $0.00
- Average Flat RAG query time: {flat_ms:.2f} ms
- Average GraphRAG query time: {graph_ms:.2f} ms

This implementation intentionally uses deterministic local extraction instead of an LLM extractor. That makes the graph cheaper and reproducible, but less semantically rich than an LLM-generated graph.

## Benchmark Summary

- Flat RAG passed: {flat_passes}/20
- GraphRAG passed: {graph_passes}/20
- Cases where Flat RAG missed expected keywords but GraphRAG passed: {len(graph_wins)}

GraphRAG is strongest when the question needs multiple linked ideas, for example policy + charging infrastructure + adoption. Flat RAG is faster and often adequate for direct keyword questions, but it can retrieve a relevant document without preserving relationships between entities.

## Flat RAG Hallucination / Miss Cases Improved by GraphRAG

{graph_win_text}

## Deliverable Files

- Source code: `graphrag_lab.py`
- Graph screenshot: `outputs/knowledge_graph.png`
- Full benchmark table: `outputs/benchmark_results.csv`
- Markdown benchmark table: `outputs/benchmark_results.md`
- Extracted triples: `outputs/triples.csv`
"""
    output_path.write_text(report, encoding="utf-8")


def dataframe_to_markdown_text(df: pd.DataFrame) -> str:
    escaped = df.astype(str).apply(lambda col: col.str.replace("|", "\\|", regex=False).str.replace("\n", " ", regex=False))
    headers = list(escaped.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in escaped.iterrows():
        lines.append("| " + " | ".join(row[col] for col in headers) + " |")
    return "\n".join(lines)


def dataframe_to_markdown(df: pd.DataFrame, output_path: Path) -> None:
    output_path.write_text(dataframe_to_markdown_text(df) + "\n", encoding="utf-8")


def ensure_dataset(data_dir: Path) -> Path:
    dataset_dir = data_dir / "dataset"
    if dataset_dir.exists() and list(dataset_dir.glob("doc_*.txt")):
        return dataset_dir
    zip_path = data_dir / "tech_company_corpus.zip"
    if not zip_path.exists():
        raise FileNotFoundError(
            "Dataset not found. Download the Google Drive file, save it as data/tech_company_corpus.zip, "
            "then rerun this script."
        )
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(data_dir)
    return dataset_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and evaluate a local GraphRAG pipeline for the Tech Company Corpus.")
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument("--output-dir", default="outputs", type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = ensure_dataset(args.data_dir)
    start = time.perf_counter()
    docs = read_documents(dataset_dir)
    graph, triples = build_graph(docs)
    build_seconds = time.perf_counter() - start
    triples_df = pd.DataFrame(triples, columns=["source", "relation", "target"])
    triples_df.to_csv(args.output_dir / "triples.csv", index=False)
    render_graph(graph, args.output_dir / "knowledge_graph.png")
    benchmark = run_benchmark(docs, graph)
    benchmark.to_csv(args.output_dir / "benchmark_results.csv", index=False)
    dataframe_to_markdown(benchmark, args.output_dir / "benchmark_results.md")
    write_report(docs, graph, triples, benchmark, build_seconds, args.output_dir / "report.md")
    print(f"Documents: {len(docs)}")
    print(f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    print(f"Triples: {len(triples)}")
    print(f"Build time: {build_seconds:.2f}s")
    print(f"Flat RAG pass: {int(benchmark['flat_rag_pass'].sum())}/20")
    print(f"GraphRAG pass: {int(benchmark['graphrag_pass'].sum())}/20")
    print(f"Outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
