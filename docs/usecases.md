# Use cases

Runnable versions of everything below are in [`examples/`](https://github.com/thiruvikramanpravartak/sphota/tree/main/examples)
(they run in CI).

## 1. Query an old index with a new model (model migration, partial)

```python
from sphota.usecases import CodeIndex

index = CodeIndex()
index.add_texts(docs, model="sentence-transformers/all-MiniLM-L6-v2")  # day 1, model A
index.search("query", model="BAAI/bge-small-en-v1.5")  # day 90, model B
```

Stored items are codes and canonical vectors in the frozen s1 space. A new model only needs an
adapter (minutes on a CPU) to query the old index. Measured limit: on real retrieval (ArguAna,
SciDocs) this keeps 37–61% of the quality of re-embedding the corpus with the new model (paper
§6.1, D-060). Fitting the adapter on 1,000 of your own documents raises that to about 60% on six
other sets (§6.3, D-062). If the old model can still run, querying the old index with it is better.
Use the hub to keep serving while you re-embed, not instead of re-embedding.

## 2. Topic analytics by prefix

```bash
sphota analyze tickets.csv -o report.html --min-count 10
```

A standalone HTML report: L1 → L2 topic tree, counts, bars, samples and multilingual labels.
In SQL: `SELECT sphota_prefix(code, 1), count(*) FROM tickets GROUP BY 1`.

## 3. Cross-lingual search and dedupe

```python
from sphota.usecases import cross_lingual_search, dedupe

cross_lingual_search("வெள்ளம் நகரத் தெருக்களை மூழ்கடித்தது", docs)  # Tamil query, any-language docs
dedupe(texts, level=3)  # groups sharing 3 levels
```

## 4. Semantic cache across models and languages

```python
from sphota.usecases import SemanticCache

cache = SemanticCache(depth=2, path="cache.db")
answer = cache.get_or_compute(question, call_llm)
```

## 5. Prefix router

```python
from sphota.usecases import PrefixRouter

router = PrefixRouter().fit(example_texts, example_routes)  # or rules={"JYZA": "finance"}
router.route("¿Cómo restablezco mi contraseña?").route
```

## 6. Document meaning fingerprints

```python
from sphota import fingerprint, compare, diff

compare(contract_v1, contract_v2)
diff(contract_v1, contract_v2).added
```

## 7. Share codes instead of text (with honest limits)

Codes let partners compare *topics* without exchanging raw text. They still reveal topics:
share only the depth you need (`max_level=1` or `2`) and aggregate. See [Privacy](privacy.md).
