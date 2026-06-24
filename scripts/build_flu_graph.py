"""Build a FalkorDB knowledge graph from flu literature markdown files.

Complements (does not replace) scripts/build_flu_rag.py: that FAISS index
answers "what's semantically similar to this query"; this graph answers
relational questions ("which models were evaluated on which country with
which method, achieving which metric").

Uses the project's own complete_text() (MLAgentBench/LLM.py, already routes
through OpenRouter with retries) to extract entities/relationships as JSON,
and the official `falkordb` client directly for storage. No LangChain graph
wrappers: langchain_community.graphs.FalkorDBGraph / LLMGraphTransformer /
GraphCypherQAChain depend on the LLM supporting native function calling,
which free OpenRouter models do unreliably (invalid JSON, schema mismatches)
-- and both langchain-community and langchain-experimental are upstream
"sunset" packages besides. This mirrors the direct-client pattern used by
github.com/CodeGraphContext/CodeGraphContext for its FalkorDB backend.

Usage:
    source .venv/bin/activate
    python scripts/build_flu_graph.py
    # Free OpenRouter models are inconsistent at structured JSON output for
    # this; openai/gpt-4o-mini (paid, cheap) is far more reliable for this
    # one-time offline extraction:
    python scripts/build_flu_graph.py --model openai/gpt-4o-mini
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_PROJECT_ROOT, ".env"), override=True)
load_dotenv(override=True)  # also try CWD as fallback
sys.path.insert(0, _PROJECT_ROOT)

from falkordb import FalkorDB
from sentence_transformers import SentenceTransformer

from MLAgentBench.LLM import complete_text
from MLAgentBench.schema import LLMError

MD_DIR = Path(_PROJECT_ROOT) / "literature_flu_md"
LOG_DIR = Path(_PROJECT_ROOT) / "logs" / "build_flu_graph"
LOG_DIR.mkdir(parents=True, exist_ok=True)
CHUNK_SIZE = 512
OVERLAP = 64

# Same embedding model as scripts/build_flu_rag.py -- reused here to find
# *candidate* duplicate entity names extracted across chunks/papers ("WMT 2014
# English-to-German" vs "...translation task"), and, at query time
# (agent_specialized.py::_query_flu_graph), to match queries semantically
# instead of by literal substring.
#
# Embedding similarity alone is NOT a reliable signal for "is this the same
# entity" on short names: measured cosine similarity for "GRU" vs "Gated
# Recurrent Unit" (same entity) is ~0.19, while "WMT 2014 English-to-German"
# vs "WMT 2014 English-to-French" (different entities) is ~0.83 -- the
# same-entity and different-entity ranges overlap, so no fixed threshold can
# separate them. Embeddings are used here only to generate *candidates*
# (recall-oriented, DEDUP_CANDIDATE_MAX_DIST is deliberately loose); an LLM
# call makes the actual same/different judgment for each candidate pair.
#
# Distance is Euclidean, not cosine -- mathematically equivalent ranking for
# L2-normalized vectors (euclidean^2 = 2 - 2*cosine), so this is just a unit
# change, not a behavior change. Holds only as long as embeddings stay
# normalized (normalize_embeddings=True below); revisit if that ever changes.
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
DEDUP_CANDIDATE_MAX_DIST = 0.894  # equivalent to cosine >= 0.6 for normalized vectors
DEDUP_MAX_CANDIDATES = 3  # cap LLM judgment calls per new entity

# Schema kept narrow on purpose: open-ended extraction on a domain this small
# produces a noisy, inconsistent graph. Expand only if a real query needs a
# node/relationship type that's missing.
ALLOWED_NODES = ["Model", "Dataset", "Country", "Metric", "Method", "Paper"]
ALLOWED_RELATIONSHIPS = ["EVALUATED_ON", "ACHIEVES", "USES_METHOD", "CITES", "COMPARED_TO"]

EXTRACTION_PROMPT = """Extract entities and relationships from the text below, for a knowledge \
graph about flu/epidemiological forecasting research.

Allowed node types: {nodes}
Allowed relationship types: {rels}

Return ONLY valid JSON (no prose, no markdown fences) in this exact shape:
{{"nodes": [{{"name": "...", "type": "..."}}], "relationships": [{{"source": "...", "source_type": "...", "target": "...", "target_type": "...", "type": "..."}}]}}

Use the exact node/relationship type strings from the allowed lists above. Omit anything that \
doesn't clearly fit. If nothing fits, return {{"nodes": [], "relationships": []}}.

Text:
{text}
"""

DEDUP_PROMPT = """Are these two names referring to the same real-world {node_type} in the context \
of flu/epidemiological forecasting research?

A: {name_a}
B: {name_b}

Respond with ONLY valid JSON (no prose, no markdown fences): \
{{"same": true_or_false, "canonical_name": "..."}}
If they are the same, canonical_name should be whichever of the two is clearer or more complete.
If they are not the same, canonical_name should just repeat B.
"""


def chunk_file(path: Path) -> list[str]:
    """Same chunking as scripts/build_flu_rag.py, kept independent on purpose
    so this script can run standalone without importing the FAISS build."""
    text = path.read_text(encoding="utf-8", errors="replace")
    words = text.split()
    chunks = []
    for i in range(0, len(words), CHUNK_SIZE - OVERLAP):
        chunk = " ".join(words[i:i + CHUNK_SIZE])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def extract_json(raw: str) -> dict:
    """LLMs (especially free/weak ones) sometimes wrap JSON in prose or
    markdown fences despite instructions. Try a clean parse first, then fall
    back to pulling out the first {...} block."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object found in response: {raw[:200]!r}")
    return json.loads(match.group(0))


def extract_graph(text: str, model: str, log_file: str) -> dict:
    prompt = EXTRACTION_PROMPT.format(
        nodes=", ".join(ALLOWED_NODES), rels=", ".join(ALLOWED_RELATIONSHIPS), text=text,
    )
    raw = complete_text(prompt=prompt, log_file=log_file, model=model, max_tokens_to_sample=1500)
    data = extract_json(raw)
    # Validate against the whitelist here -- node/relationship "type" gets
    # interpolated into Cypher as a label below (Cypher can't parameterize
    # labels), so only ever-allowed-listed strings reach that string format.
    nodes = [n for n in data.get("nodes", []) if n.get("type") in ALLOWED_NODES and n.get("name")]
    rels = [
        r for r in data.get("relationships", [])
        if r.get("type") in ALLOWED_RELATIONSHIPS
        and r.get("source_type") in ALLOWED_NODES
        and r.get("target_type") in ALLOWED_NODES
        and r.get("source") and r.get("target")
    ]
    return {"nodes": nodes, "relationships": rels}


def _llm_same_entity(name_a: str, name_b: str, node_type: str, dedup_model: str) -> str | None:
    """Ask the LLM whether name_a and name_b are the same real-world entity.
    Returns the canonical name to use if they are, None otherwise (fail-safe:
    treat unparseable/uncertain responses as "not the same" so a bad LLM call
    can only cost a duplicate node, never silently merge unrelated entities).
    """
    prompt = DEDUP_PROMPT.format(node_type=node_type, name_a=name_a, name_b=name_b)
    log_file = str(LOG_DIR / "dedup.log")
    try:
        raw = complete_text(prompt=prompt, log_file=log_file, model=dedup_model, max_tokens_to_sample=200)
        data = extract_json(raw)
    except (LLMError, ValueError, json.JSONDecodeError):
        return None
    if data.get("same") and data.get("canonical_name"):
        return data["canonical_name"]
    return None


def get_or_create_node(
    graph, name: str, node_type: str, embed_model, cache: dict, dedup_model: str, aliases: dict,
) -> str:
    """Resolve `name` to a canonical node of `node_type`. `cache` is a
    {node_type: [(name, embedding)]} dict of canonical entities that persists
    across the whole run (passed in from main()), so dedup works across chunks
    and papers, not just within one. `aliases` is a {node_type: {raw_name:
    canonical_name}} memo so a repeated alternate phrasing only costs one LLM
    judgment call, not one per occurrence.

    Embedding similarity alone can't tell "same entity, different phrasing"
    apart from "different entity, similar phrasing" for short names (see the
    module docstring/comments above) -- so it's used only to shortlist
    candidates (DEDUP_CANDIDATE_MAX_DIST, recall-oriented), and an LLM call
    (`dedup_model`, typically a free local Ollama model -- this runs far more
    often than extraction) makes the actual merge decision for each candidate,
    capped at DEDUP_MAX_CANDIDATES per new name to bound cost.
    """
    bucket = cache.setdefault(node_type, [])
    alias_bucket = aliases.setdefault(node_type, {})

    if name in alias_bucket:
        return alias_bucket[name]
    for existing_name, _ in bucket:
        if existing_name == name:
            return name  # exact repeat of a canonical name -- nothing to resolve

    embedding = embed_model.encode(name, normalize_embeddings=True)
    candidates = sorted(
        ((n, float(np.linalg.norm(embedding - e))) for n, e in bucket),
        key=lambda pair: pair[1],  # ascending -- smaller distance = more similar
    )
    for existing_name, dist in candidates[:DEDUP_MAX_CANDIDATES]:
        if dist > DEDUP_CANDIDATE_MAX_DIST:
            break  # sorted ascending -- no remaining candidate can pass either
        canonical = _llm_same_entity(name, existing_name, node_type, dedup_model)
        if canonical:
            alias_bucket[name] = canonical
            return canonical

    graph.query(
        f"MERGE (n:{node_type} {{name: $name}}) SET n.embedding = $embedding",
        {"name": name, "embedding": embedding.tolist()},
    )
    bucket.append((name, embedding))
    return name


def load_into_graph(graph, data: dict, paper: str, embed_model, cache: dict, dedup_model: str, aliases: dict):
    for n in data["nodes"]:
        get_or_create_node(graph, n["name"], n["type"], embed_model, cache, dedup_model, aliases)
    for r in data["relationships"]:
        # Relationships sometimes reference an entity the LLM didn't also list
        # under "nodes" -- get_or_create_node() creates it on demand if so.
        source = get_or_create_node(graph, r["source"], r["source_type"], embed_model, cache, dedup_model, aliases)
        target = get_or_create_node(graph, r["target"], r["target_type"], embed_model, cache, dedup_model, aliases)
        graph.query(
            f"MERGE (a:{r['source_type']} {{name: $source}}) "
            f"MERGE (b:{r['target_type']} {{name: $target}}) "
            f"MERGE (a)-[rel:{r['type']}]->(b) "
            f"SET rel.paper = $paper",
            {"source": source, "target": target, "paper": paper},
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=os.getenv("GRAPH_BUILD_MODEL", "openai/gpt-4o-mini"),
        help="Model used for entity/relationship extraction (routed through OpenRouter via "
             "MLAgentBench.LLM.complete_text). Runs once offline, not per-query. Free models "
             "vary a lot in how reliably they return clean JSON for this.",
    )
    parser.add_argument(
        "--dedup-model",
        default=None,
        help="Model used for the same-entity judgment calls during dedup (see "
             "DEDUP_CANDIDATE_MAX_DIST). Defaults to --model. Tried free local Ollama models "
             "(qwen2.5:7b-instruct, llama3.1:8b) here first to save cost, since this runs far "
             "more often than extraction -- both failed obvious cases (llama3.1:8b couldn't even "
             "tell 'self-attention' and 'Self-attention' are the same entity), so this judgment "
             "call needs --model's reliability, not a cheaper one.",
    )
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Skip clearing the graph before rebuilding. Default clears it -- this corpus is "
             "small enough that incremental updates aren't supported yet.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N papers (alphabetical). Useful to smoke-test before "
             "running the full corpus.",
    )
    args = parser.parse_args()
    dedup_model = args.dedup_model or args.model

    host = os.getenv("FALKORDB_HOST", "localhost")
    port = int(os.getenv("FALKORDB_PORT", "6379"))
    graph_name = os.getenv("FALKORDB_GRAPH_NAME", "flu_literature")

    db = FalkorDB(host=host, port=port)
    graph = db.select_graph(graph_name)

    print(f"Loading embedding model ({EMBED_MODEL_NAME})...", flush=True)
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    cache: dict[str, list[tuple[str, np.ndarray]]] = {}
    aliases: dict[str, dict[str, str]] = {}

    if not args.no_reset:
        print(f"Resetting graph '{graph_name}'...")
        graph.query("MATCH (n) DETACH DELETE n")
    else:
        # Seed the dedup cache from existing nodes so appending more papers
        # still dedupes against what's already in the graph, not just within
        # this run.
        for node_type in ALLOWED_NODES:
            result = graph.query(f"MATCH (n:{node_type}) WHERE n.embedding IS NOT NULL RETURN n.name, n.embedding")
            cache[node_type] = [(name, np.array(emb)) for name, emb in result.result_set]
        seeded = sum(len(v) for v in cache.values())
        if seeded:
            print(f"Seeded dedup cache with {seeded} existing nodes (--no-reset).", flush=True)

    files = sorted(MD_DIR.glob("*.md"))
    if args.limit:
        files = files[:args.limit]
    print(f"Found {len(files)} papers in {MD_DIR}" + (f" (limited to {args.limit})" if args.limit else ""), flush=True)

    total_nodes, total_rels, failed_chunks = 0, 0, 0
    for f in files:
        chunks = chunk_file(f)
        print(f"  {f.stem}: {len(chunks)} chunks", flush=True)
        for i, chunk in enumerate(chunks):
            log_file = str(LOG_DIR / f"{f.stem}.log")
            try:
                data = extract_graph(chunk, args.model, log_file)
            except (LLMError, ValueError, json.JSONDecodeError) as e:
                failed_chunks += 1
                print(f"    chunk {i}: extraction failed -- {e}", flush=True)
                continue
            load_into_graph(graph, data, f.stem, embed_model, cache, dedup_model, aliases)
            total_nodes += len(data["nodes"])
            total_rels += len(data["relationships"])
            print(f"    chunk {i}: +{len(data['nodes'])} nodes, +{len(data['relationships'])} relationships", flush=True)

    unique_nodes = sum(len(v) for v in cache.values())
    print(f"\nDone. Extracted ~{total_nodes} node mentions, ~{total_rels} relationship mentions "
          f"({unique_nodes} unique nodes after dedup) into graph '{graph_name}' "
          f"({failed_chunks} chunks failed extraction).", flush=True)
    print(f"Verify with: redis-cli -p {port} GRAPH.QUERY {graph_name} \"MATCH (n) RETURN count(n)\"", flush=True)


if __name__ == "__main__":
    main()
