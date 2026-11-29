# Adapters

An adapter maps another embedding model into the frozen s1 space. It is a small linear map
(`.npz`, no code, SHA-256 checksummed) fitted on 40k texts embedded by both the model and the
anchor. Registry adapters run through ONNX Runtime (no torch) when an ONNX export exists.

```python
from sphota import encode, from_vector

encode("The CEO resigned", model="sentence-transformers/all-MiniLM-L6-v2")
from_vector(my_bge_vectors, model="BAAI/bge-small-en-v1.5")  # vectors you already have
```

```bash
sphota adapters                                   # list certified adapters
sphota train-adapter --model intfloat/e5-small-v2 --prefix "query: "
sphota certify --model intfloat/e5-small-v2 --adapter e5-small-v2.sphota-adapter.npz --out cert.json
```

## Registry (space s1)

| model | license | certificate |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 | certified |
| `BAAI/bge-small-en-v1.5` | MIT | certified |
| `thenlper/gte-small` | MIT | certified |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Apache-2.0 | certified-multilingual |
| `sentence-transformers/LaBSE` | Apache-2.0 | certified-multilingual (torch; no small ONNX export) |

`BAAI/bge-m3` was trained and evaluated at a CPU-limited budget (6k pairs) and missed the
neighbourhood threshold (0.53 < 0.55); it is not in the registry. Its codes were the most
cross-lingually consistent of all models (65% L1), so it is the first candidate for a
full-scale adapter.

Full certificates (exact and neighbourhood agreement, fidelity) are in the
[benchmark](benchmark.md) and the [leaderboard](https://github.com/thiruvikramanpravartak/sphota/blob/main/bench/leaderboard/index.html).

## More training data (set v1.3, the default)

**v1.3** is the v1.2 recipe with more data: 400k sentence pairs (Wikipedia and FLORES dev, 12
languages) for every model, plus every MASSIVE-train command (11,492 English; all 12 languages,
about 138k, for multilingual models). Trained on a GPU, re-certified on CPU. Against v1.2 on the
same held-out data (mean of 7 models): FLORES same cell English 39.9% → 46.7%, 12 languages
22.7% → 26.6%; commands same cell English 52.9% → 53.0%, same region 67.6% → 66.6%; migration
recall unchanged; no grade drops. It met its pre-registered rule (D-056, D-061). Per model:
[paper §6](paper/sphota.md). `adapters="v1.2"` selects the previous set. Rebuild:
`python -m sphota.build.adapters_v11 --scale medium --set v1.3` (GPU), then
`--scale small --set v1.3 --certify-only` on the machine that will use it.

## Short commands too (set v1.2)

**v1.2** is the v1.1 recipe with one change: the training pairs also include short voice-assistant
commands (MASSIVE train; 11,492 English, plus 2,000 per other language for multilingual models).
On held-out MASSIVE test commands, the other model's code lands in the anchor's own cell **+23
points more often** on average (region +15). Full sentences (FLORES) do not get worse, and migration
recall is unchanged (D-052, D-053).

| model | commands, same cell, English: v1.1 → v1.2 | commands, same region, English | FLORES same cell, English |
|---|---|---|---|
| all-MiniLM-L6-v2 | 27.4% → **49.8%** | 49.4% → 64.0% | 35.8% → 35.8% |
| bge-small-en-v1.5 | 25.3% → **52.3%** | 47.0% → 66.9% | 36.6% → 37.9% |
| gte-small | 27.9% → **46.9%** | 53.3% → 63.4% | 33.3% → 35.1% |
| paraphrase-multilingual-MiniLM-L12-v2 | 31.6% → **52.2%** | 56.4% → 67.7% | 35.4% → 37.8% |
| LaBSE | 18.0% → **54.6%** | 43.8% → 67.3% | 32.8% → 36.5% |
| multilingual-e5-base | 49.6% → **60.2%** | 69.2% → 74.5% | 52.8% → 53.8% |
| bge-base-en-v1.5 | 28.0% → **53.8%** | 47.2% → 69.0% | 41.1% → 42.5% |

`adapters="v1.1"` (or `SPHOTA_ADAPTERS=v1.1`) selects the set before it. Rebuild:
`python -m sphota.build.adapters_v11 --scale small --set v1.2`.

## Nonlinear adapters (set v1.1)

The five registry models, plus multilingual-e5-base and bge-base-en-v1.5 (v1.1 only), have **v1.1** adapters: the linear map plus a small residual network
(one 1024-unit hidden layer), trained on the same pairs (D-028). They roughly double how often the
other model's code lands in the anchor's own cell, keep migration recall at ~100%, and pass the
same certification. Shipped as numpy-only `.npz` (≈ 9.7 MB in total, float16 hidden weights).

```python
encode("The CEO resigned", model="sentence-transformers/all-MiniLM-L6-v2")              # v1.3 (default)
encode("The CEO resigned", model="sentence-transformers/all-MiniLM-L6-v2", adapters="v1.1")
encode("The CEO resigned", model="sentence-transformers/all-MiniLM-L6-v2", adapters="v1")  # linear
```

```bash
sphota encode -m minilm-l6 "The CEO resigned"                 # v1.3 (default)
SPHOTA_ADAPTERS=v1 python my_app.py                           # the linear set for a process
```

| model | same cell, English: v1 → v1.1 | same cell, 12 languages: v1 → v1.1 | recall@10 (migration) | grade |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | 16.6% → **35.8%** | 5.2% → 8.5% | 99.9% → 99.9% | certified |
| bge-small-en-v1.5 | 13.8% → **36.6%** | 4.9% → 9.8% | 100.0% → 100.0% | certified |
| gte-small | 5.7% → **33.3%** | 3.4% → 9.6% | 99.8% → 100.0% | certified |
| paraphrase-multilingual-MiniLM-L12-v2 | 23.3% → **35.4%** | 24.5% → 32.8% | 100.0% → 100.0% | certified-multilingual |
| LaBSE | 19.2% → **32.8%** | 19.4% → 31.9% | 100.0% → 100.0% | certified-multilingual |
| multilingual-e5-base | — (v1.1 only) → **52.8%** | — → 51.0% | — → 100.0% | certified-multilingual |
| bge-base-en-v1.5 | — (v1.1 only) → **41.1%** | — → 12.4% | — → 100.0% | certified |

v1.1 was the default from D-030 until v1.2 (D-053), and v1.2 until v1.3 (D-061), all before the first public release, so no
stored codes change. The linear `v1` set stays available, frozen inside the release. Codes from the two sets
can differ for the same model, so record which set produced a stored code. Rebuild:
`python -m sphota.build.adapters_v11 --scale small`.

## What certification means

Certification in s1 guarantees **neighbourhood-level interoperability**: the model places most
texts in the anchor's L1 region or one of its 8 nearest regions. It does not guarantee
identical codes (exact L1 agreement is 6–23% for small open models). For precise cross-model
retrieval, store the canonical vector (`c.vector`, 256 floats) next to the code:
`CodeIndex(store_vectors=True)` does this and reaches 96–99% recall@10 across models.

## Per-adapter confidence

Each adapter carries a `temperature_scale` fitted on held-out pairs, so confidence for a noisier
model is wider and `min_confidence` truncates more, instead of being over-confident.

## Proprietary APIs and non-commercial models

Recipes for OpenAI and Cohere embeddings live in `adapters/recipes/` (your key, your adapter; we
do not distribute adapters trained on API outputs). Models with non-commercial weights (e.g.
jina-embeddings-v3) can be adapted locally with `sphota train-adapter` but are not accepted into
the default registry.

## Unsupervised adapters (experiment)

A vec2vec-style adapter trained without paired data is reported in the benchmark; at small scale
it failed completely (top-1 retrieval 0% vs 96.5% supervised). Paired data from the anchor is cheap to produce, so
supervised adapters remain the default.
