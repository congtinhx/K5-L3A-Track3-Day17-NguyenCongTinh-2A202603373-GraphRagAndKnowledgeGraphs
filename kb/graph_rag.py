"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates."""
    g = g or graph()
    q_canon = canon(question)
    candidates: list[tuple[int, str]] = []
    for n, d in g.nodes(data=True):
        if d.get("type") in {"Page", "Section", "Object"}:
            continue
        lbl = canon(d.get("label", ""))
        if not lbl:
            continue
        if len(lbl.split()) == 1 and len(lbl) < 4:
            continue
        if re.search(rf"(?<![a-z0-9_.]){re.escape(lbl)}(?![a-z0-9_.])", q_canon):
            candidates.append((len(lbl), n))
    candidates.sort(key=lambda x: (-x[0], x[1]))
    out = [n for _, n in candidates]
    for c in get_retriever().search(question, k_pages):
        pnode = f"page:{c['slug']}"
        if pnode in g:
            out.append(pnode)
    return list(dict.fromkeys(out))


def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions."""
    seed_set = {s for s in start if s in g}
    visited = set(seed_set)
    frontier = set(seed_set)
    seen_edges: set[tuple] = set()
    edges: list[tuple] = []

    for _ in range(hops):
        next_frontier: set[str] = set()
        for n in frontier:
            if n not in seed_set and g.degree(n) > HUB_DEGREE:
                continue
            inc = list(g.out_edges(n, keys=True, data=True)) + list(g.in_edges(n, keys=True, data=True))
            for u, v, k, d in inc:
                if d.get("relation") in SKIP_RELATIONS:
                    continue
                if (u, v, k) not in seen_edges:
                    seen_edges.add((u, v, k))
                    edges.append((u, v, d))
                other = v if u == n else u
                if other not in visited:
                    visited.add(other)
                    next_frontier.add(other)
        frontier = next_frontier
        if not frontier:
            break
    return visited, edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used)."""
    q_tokens = set(tokenize(question))
    keep_edges = [
        (u, v, d) for u, v, d in edges
        if d.get("layer") == "llm" or d.get("relation") in {"RELATED", "LINKS_TO", "MENTIONS"}
    ]
    keep_edges.sort(key=lambda e: -_edge_score(e[2], q_tokens, g, e[0], e[1]))
    top_edges = keep_edges[:MAX_FACTS]

    fact_lines: list[str] = []
    cite_counts: dict[str, int] = {}
    reached_slugs = sorted(n.split(":", 1)[1] for n in nodes if n.startswith("page:"))
    reached_set = set(reached_slugs)

    for u, v, d in top_edges:
        src = d.get("source", "")
        ev = d.get("evidence", "")
        if d.get("layer") == "llm" and ev:
            fact_lines.append(f'{_label(g, u)} -[{d["relation"]}]-> {_label(g, v)}   [{src}] "{ev}"')
        else:
            fact_lines.append(f'{_label(g, u)} -[{d["relation"]}]-> {_label(g, v)}   [{src}]')
        for slug in {src, u.split(":", 1)[1] if u.startswith("page:") else "", v.split(":", 1)[1] if v.startswith("page:") else ""}:
            if slug in reached_set:
                cite_counts[slug] = cite_counts.get(slug, 0) + 1

    ranked_slugs = sorted(reached_slugs, key=lambda s: (-cite_counts.get(s, 0), s))[:MAX_PAGES]
    ret = get_retriever()
    q_tok_list = tokenize(question)
    all_scores = ret.bm25.scores(q_tok_list)
    by_slug: dict[str, list[tuple[float, dict]]] = {}
    for idx, ch in enumerate(ret.chunks):
        if ch["slug"] in set(ranked_slugs):
            by_slug.setdefault(ch["slug"], []).append((all_scores[idx], ch))

    passages: list[str] = []
    for slug in ranked_slugs:
        candidates = by_slug.get(slug, [])
        if candidates:
            best = max(candidates, key=lambda x: x[0])[1]
            passages.append(f"[{slug}] {best['text']}")

    sections = []
    if fact_lines:
        sections.append("Knowledge graph facts:\n" + "\n".join(fact_lines))
    if passages:
        sections.append("Source passages:\n" + "\n\n".join(passages))
    return "\n\n".join(sections), ranked_slugs


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
