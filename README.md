# LlamaIndex retrieval smoke test

Check whether a small document index still returns the expected evidence after a
save and reload. The fixtures model two easily confused pump manuals, a filter
manual, and a query with no lexical match. Each check compares the source ID and
exact passage, so a regression exits with a failing status before any answer is
generated.

Run with Python 3.13 in a virtual environment:

```sh
python -m pip install -r requirements.txt
python check_retrieval.py
```

Expected result: `8 retrieval checks passed (fresh and reloaded).`

The script uses the open-source [LlamaIndex BM25 retriever](https://developers.llamaindex.ai/python/framework/integrations/retrievers/bm25_retriever/).
It needs no API key or model. A positive BM25 score indicates lexical overlap,
so the no-match rule applies only to queries with no overlap. Ambiguous top
scores fail the check. The corpus is synthetic and small enough to rank in full.
For a project-specific check, replace the fixtures with representative passages
and queries from the ingestion pipeline.
