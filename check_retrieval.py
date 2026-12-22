import tempfile

from llama_index.core.schema import TextNode
from llama_index.retrievers.bm25 import BM25Retriever


PAGES = {
    "pump-17": "Pump PX-17 uses a ceramic seal. Replace the seal after 400 hours.",
    "pump-71": "Pump PX-71 uses a graphite seal. Replace the seal after 800 hours.",
    "filter-22": "Filter CF-22 requires a fresh cartridge after every batch.",
}
CASES = [
    ("PX-17 seal replacement", "pump-17"),
    ("PX-71 graphite seal", "pump-71"),
    ("CF-22 cartridge", "filter-22"),
    ("lunar telescope warranty", None),
]


def top_evidence(retriever, query):
    hits = retriever.retrieve(query)
    positive = [hit for hit in hits if hit.score is not None and hit.score > 0]
    if not positive:
        return None
    best = max(hit.score for hit in positive)
    winners = [hit.node for hit in positive if hit.score == best]
    if len(winners) != 1:
        raise ValueError(f"Ambiguous first result for {query!r}")
    return winners[0].node_id, winners[0].get_content()


def main():
    nodes = [TextNode(id_=key, text=value) for key, value in PAGES.items()]
    retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=len(nodes))
    failures = []
    with tempfile.TemporaryDirectory() as directory:
        retriever.persist(directory)
        reloaded = BM25Retriever.from_persist_dir(directory)
        for query, source in CASES:
            expected = (source, PAGES[source]) if source is not None else None
            for stage, index in (("fresh", retriever), ("reloaded", reloaded)):
                actual = top_evidence(index, query)
                if actual != expected:
                    failures.append(f"{stage} {query!r}: expected {expected!r}, got {actual!r}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"{len(CASES) * 2} retrieval checks passed (fresh and reloaded).")


if __name__ == "__main__":
    main()
