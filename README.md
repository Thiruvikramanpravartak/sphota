<div align="center">

# स्फोट Sphota

### Readable, multilingual meaning codes for topic analytics, routing, caching and model migration.

Any text, in any language → a short, frozen, human-readable code plus one of **32 meaning regions**
that stays the same across languages and embedding models most of the time.

[![CI](https://github.com/thiruvikramanpravartak/sphota/actions/workflows/ci.yml/badge.svg)](https://github.com/thiruvikramanpravartak/sphota/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![Space](https://img.shields.io/badge/space-s1%20(frozen)-brightgreen)
![CPU](https://img.shields.io/badge/runs%20on-CPU%20%7C%20browser-orange)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Thiruvikramanpravartak/sphota/badge)](https://scorecard.dev/viewer/?uri=github.com/Thiruvikramanpravartak/sphota)

<img src="docs/assets/atlas.png" alt="The Meaning Atlas: a dark map of glowing topic regions with a sentence located on it" width="860">

*The [Meaning Atlas](atlas/): type a sentence in any language, it is encoded in your browser and lands on its coordinate.*

</div>

```text
"The CEO resigned"               (en)  →  JYZA-7M-X0-A8
"El director ejecutivo dimitió"  (es)  →  JYZA-7M-0Q-BS     same region, same sub-region
"CEOが辞任した"                   (ja)  →  JYZA-7M-X0-A8     identical code
 └──┬─┘ └┬┘ └┬┘ └┬┘
   L1   L2  L3  L4      broad topic → sub-topic → theme → near-paraphrase
```

## The idea

In Bhartṛhari's philosophy of language (*Vākyapadīya*, 5th c.), **sphoṭa** is the meaning that
"bursts forth" as a whole: the same however it is uttered. Sounds, words and languages are
only vehicles.

Today's vehicles are embedding models, and every one of them speaks a private dialect: a vector
from model A means nothing to model B, cannot be read, and must be recomputed for your whole
corpus whenever you upgrade. Sphota gives meaning a **shared address**: a frozen 256-d
canonical space plus a 4-level codebook, published once and never changed, with small
adapters that bring other models into it.

## Quick start (60 seconds, CPU, no config)

```bash
pip install "sphota[encode,cli] @ git+https://github.com/Thiruvikramanpravartak/sphota.git"
```

(Until the first PyPI release; afterwards `pip install "sphota[encode,cli]"`. For anything beyond
a trial, pin the commit: `…/sphota.git@<commit>`.) The first encode downloads the model once
(~470 MB; `SPHOTA_ENCODER=int8` for ~120 MB), then everything runs offline on CPU.

**Best first thing to try:** group a file of messages (support tickets, reviews, survey answers)
by meaning, in any mix of languages:

```bash
sphota analyze messages.csv -o report.html --csv rows.csv   # needs a text/message column
sphota analyze messages.csv --detail coarse                  # fewer, broader groups
```

For files of 200+ messages the groups are fitted to your file and each carries a stable theme
code (`WJX1.2` = theme `WJX1`, group 2) so you can track it over time; each group is named after
its most typical message, and translations of the same complaint usually land together (they do
about twice as often as with fixed themes). Smaller files use the fixed themes. No upload, no API
key; the same runs in the browser in the [Meaning Atlas](atlas/). How well this works, including
where it falls short: [paper §8](docs/paper/sphota.md).

<img src="docs/assets/atlas-groups.png" alt="Meaning Atlas analyzing 600 English and Hindi voice-assistant commands: groups such as 'what is the weather of this week' and 'turn the lights off please', each mixing both languages" width="860">

```python
>>> from sphota import encode
>>> c = encode("The CEO resigned")
>>> c
Sphota('JYZA-7M-X0-A8')
>>> c.label
'Corporate Executive'
>>> c.confidence                       # GPS-style accuracy: how sure each prefix is
[0.8, 0.78, 0.42, 0.14]
>>> encode("The CEO resigned", min_confidence=0.6)
Sphota('JYZA-7M')                      # keep only what we're sure about
```

Codes are plain strings: put them in SQL, URLs, logs, spreadsheets. `c.label` is the general
(Wikipedia-derived) topic of the code's cell; on everyday text it is often off, so check
`c.confident_label()` (None when unsure) and prefer regions or your own examples for display.

```bash
sphota encode "सीईओ ने इस्तीफा दे दिया" --alternates     # any language
sphota analyze tickets.csv -o report.html               # topics of a whole file
sphota certify --model sentence-transformers/all-MiniLM-L6-v2
```

## What you can do with it

| Use case | One line | Notes |
|---|---|---|
| Model migration *(partial)* | `CodeIndex().add_texts(docs, model="A")` … `.search(q, model="B")` | items store code + canonical vector, so a new query model works before re-indexing. On real retrieval (ArguAna, SciDocs) it keeps **37–61%** of re-embedding quality: a fallback while you re-embed, not a replacement ([paper §6.1](docs/paper/sphota.md)) |
| Topic analytics | `sphota analyze data.csv` or drop the file in the [Atlas](atlas/) | groups fitted to your file + stable theme codes, across languages; named by your own messages; HTML report + per-message CSV |
| Use your existing embeddings | `encode(text, model="intfloat/multilingual-e5-base")` | 7 certified adapters (MiniLM, bge-small/base, gte, LaBSE, multilingual MiniLM, e5-base); nonlinear v1.3 set by default (sentences and short commands) ([adapters](docs/adapters.md)) |
| Cross-lingual search & dedupe | `cross_lingual_search(q, docs)`, `dedupe(texts)` | Tamil query → Hindi, Spanish, English docs |
| Semantic cache *(experimental)* | `SemanticCache(depth=2).get_or_compute(q, llm)` | hits across paraphrases and languages; wrong-hit rate not yet measured |
| Routing *(experimental)* | `PrefixRouter().fit(examples, routes).route(text)` | rules written once apply to every language; accuracy not yet measured |
| Document fingerprints | `compare(a, b)`, `diff(a, b).added` | "which topics were added in v2?" |
| SQL / vector DBs | `WHERE code LIKE 'JYZA-7M%'` | Postgres helpers, LangChain, LlamaIndex, Qdrant ([integrations](integrations/)) |
| Share short codes, not text | `encode(t, max_level=1)` | privacy by depth; codes still reveal topics, and stored vectors are as sensitive as the text ([privacy](docs/privacy.md), [threat model](docs/threat-model.md)) |

## What makes it different

* **Precision levels like GPS accuracy.** Calibrated per-level confidence; `min_confidence`
  returns a shorter, correct code instead of a long, wrong one.
* **Boundary-aware.** `c.alternates` and `c.candidates(k)` give the other likely codes with
  probabilities; an optional stable mode; hierarchy-aware `similarity`, `neighbors`, `path`.
* **Multilingual by construction.** Languages are aligned *before* quantizing
  (meaning-LDA on parallel data): +35% relative L1 agreement over plain PCA.
* **Human-readable.** Crockford base32, fixed widths, typo detection (85% of single-symbol
  typos rejected without a checksum), labels in 11 languages (machine-generated; Hindi/Tamil/Bengali quality is mixed); region names also in Telugu, Kannada, Malayalam, Gujarati, Odia, Assamese and Urdu. Measured on 19 Indian languages: 13 work well, Manipuri and Santali do not ([benchmark](docs/benchmark.md)).
* **A standard, not a model.** RFC-style [spec](docs/spec/), golden tests that pin every code,
  `sphota certify` conformance certificates, adapter registry, migration tooling for `s2`.
* **Light.** Parse/compare/distance/labels need only numpy; encoding uses ONNX Runtime (no
  torch); runs in the browser; `sphota bundle` for air-gapped machines.

## What holds (measured on held-out data)

| Layer | Use it for | Measured |
|---|---|---|
| **Region** (`c.region`, 32 regions) | cross-language / cross-model analytics, routing, caching | translation lands in the same region **79%** of the time when confident (69% of sentences), **71%** overall; models agree **64.5%** |
| **Stored canonical vector** (`c.vector`, 256-d) | querying an old index with a new embedding model | sentence matching: **96.5–99.1% recall@10** vs 100% re-embedding; real retrieval: **61% / 37%** of re-embedding nDCG@10 (ArguAna / SciDocs, 7 models) |
| **Fine code** (`JYZA-7M-X0-A8`) | precision *within* one model / language family | translation agreement 46% (L1) → 5% (L4); see below |

The fine code of this release is not a universal "GPS for meaning". Research builds are closer:
see the next section and the Roadmap.

## How many bits of meaning are shared?

The research question behind the project, as one number: how fine can a top-level code be before
it stops agreeing across languages or across embedding models? We call it *shared-address
capacity*, in bits (log₂ of the cell count at which a pre-registered bar is crossed).

| Build | Across languages | Across models | Overall |
|---|---|---|---|
| This release (e5-small anchor, linear adapters) | < 5 bits | 5.6 bits | < 5 bits |
| Research: bge-m3 anchor, linear adapters | 11.3 bits | < 8 bits | < 8 bits |
| Research: bge-m3 anchor, nonlinear adapters | ≥ 10 bits | 8.8–9.0 bits | 8.8–9.0 bits |

Languages are no longer the limit; models are. A stronger anchor and nonlinear adapters together
moved that limit from 5.6 to about 9 bits. Measured on FLORES-200 devtest. On unused data (NTREX-128, run 4) cross-model agreement at 256 cells is 58.9–60.4%, so the research build is just under 8 bits there (D-061).
Definition and numbers: `scripts/capacity.py`, `bench/results/capacity.json`,
[paper §5.5](docs/paper/sphota.md).

## Measured (honest) results

`small`-scale build on CPU, test data never used for fitting (FLORES-200 devtest, 12
languages; STS-B paraphrases). Full tables: [docs/benchmark.md](docs/benchmark.md).

| Measure | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| Translation gets the same prefix (en ↔ 11 languages) | **46%** | 23% | 11% | 5% |
| Paraphrase gets the same prefix (English) | **72%** | 54% | 38% | 28% |
| …when the English code is confident (≥ 0.7; **only 36% of English, 26% of all held-out sentences**) | 67% | | | |
| …when *both* codes are confident (≥ 0.7; 16% of pairs) | 89% | | | |
| *Reference at the same 4096 cells: random hyperplanes (LSH) / chance* | *4% / 0.8%* | | | |

| Model migration on sentence matching (index with model X, query with the anchor; FLORES, an easy test) | recall@10 |
|---|---|
| re-embed everything with one model (baseline) | 100% |
| **Sphota canonical vectors**, all-MiniLM-L6 / bge-small / gte-small / multilingual-MiniLM / LaBSE | **96.5% / 99.1% / 99.0% / 98.5% / 98.3%** |
| Sphota codes only (13 characters, no vectors) | 10–28% (coarse: for grouping/routing, not ranking) |

Utilization: 92% of the 4096 L1 cells used, largest cell 0.3% of data (no codebook collapse).
Speed: 160 sentences/s (fp32 ONNX, 4 vCPU), 310/s int8; 10k vectors/s quantization.

**Limitations.** Discretization cuts some equivalent texts apart: agreement is probabilistic and
falls with depth; very short sentences in some languages get low confidence. Exact code identity
*across models* is modest: 35–54% at L1 for English with the default adapters (6–23% with the
linear set); certification guarantees neighbourhood-level interoperability (spec Part 8). This
repository ships a `small`-scale build (≈78k sentences, 12 languages), and in it fine codes are
within-model precision. Labels are machine-generated. Santali and Manipuri are not supported and
can be placed confidently in wrong regions. Security and privacy limits: [threat model](docs/threat-model.md).

## How it works

```text
text ─▶ anchor model (multilingual-e5-small, 384-d) ─▶ y = (x − μ)·W   (frozen meaning-LDA, 256-d)
other model ─▶ certified adapter (nonlinear, v1.3) ───┘
y ─▶ residual k-means 4096 · 256 · 256 · 256 ─▶ (i1,i2,i3,i4) + calibrated confidence
  ─▶ affine permutation + Crockford base32 ─▶ JYZA-7M-X0-A8
```

Design decisions and the experiments behind them (including negative results) are in
[DECISIONS.md](DECISIONS.md); prior art in
[docs/research/gap-analysis.md](docs/research/gap-analysis.md); where the project stands and what
is missing in [docs/research/strategic-review.md](docs/research/strategic-review.md); the paper
draft in [docs/paper/](docs/paper/sphota.md).

## Compared with alternatives

| | Sphota | Raw embeddings | Semantic IDs (RQ-VAE, recsys) | Embedding adapters (pairwise) | vec2vec | SONAR / LCM | Topic models |
|---|---|---|---|---|---|---|---|
| Open, frozen, versioned standard | **yes** | – | – (private per system) | – | – | – | – (refit per corpus) |
| Human-readable hierarchical codes | **yes** | – | integer tuples | – | – | – | per-run IDs |
| Many models → one space | **hub adapters** | – | – | N² pairwise | pairwise, unpaired | one family | – |
| Multilingual by design | **aligned before quantizing** | model-dependent | – | – | – | yes | – |
| Calibrated confidence / truncation | **yes** | – | – | – | – | – | – |
| Conformance certificates | **yes** | – | – | – | – | – | – |
| Fine-grained ranking | via canonical vectors | **yes** | – | yes | yes | yes | – |

## Project map

| | |
|---|---|
| [`src/sphota/`](src/sphota/) | library (core is numpy-only), CLI, use cases, integrations |
| [`src/sphota/data/v1/`](src/sphota/data/v1/) | the frozen s1 release (checksummed manifest) |
| [`docs/spec/`](docs/spec/) | specification (RFC style) |
| [`atlas/`](atlas/) | Meaning Atlas (Vite + TypeScript + transformers.js) |
| [`examples/`](examples/) | runnable examples (run in CI) |
| [`bench/`](bench/) | results JSON + static [leaderboard](bench/leaderboard/index.html) |
| [`integrations/`](integrations/) | Postgres SQL, docker-compose, integration docs |
| [`launch/`](launch/) | launch kit |

## Roadmap

**North star: a GPS for meaning.** One frozen, open address for any text, in any language, from
any embedding model, at fine resolution. Today that holds at the coarse levels (regions, themes),
and the third GPU run (D-054) passed the gate at 256 cells with a strong anchor, but a confirmation on unused data did not replicate it (D-061).
The bottleneck was agreement *between models*, and nonlinear adapters closed most of it. Research on that bottleneck continues in the open (`bench/results/adapter-study-*.json`,
D-028), and a future space `s2` will be proposed only if it passes the pre-registered bar.

**Research: universal fine-grained coordinates.** Decision gate D-017 (+ D-018: ≥ 256 regions):
coverage ≥ 60%, confident translation agreement ≥ 80%, cross-model ≥ 60%, no language collapse.
GPU runs 1–2 (D-022, D-048): **FAIL**; cross-model agreement was the obstacle (best 59.2%). GPU run 3
(D-054, pre-registered, bge-m3 anchor + nonlinear adapters): **PASS at 256 regions on both
replicates** (61.4–65.3% / 85.8–86.8% / 61.5–61.8% / ≤ 0.1%). The pass is narrow: it fails at 512+
regions and its confidence intervals touch the bar. GPU run 4 (D-061, pre-registered, NTREX-128, three new replicates):
**not replicated**: cross-model 58.9–60.4%, 1 of 3 replicates passes. No `s2` space is proposed. Notebook: `notebooks/kaggle_gpu_gate.ipynb`; results `bench/results/v3-sweep-*.json`.


Next, in order ([strategic review](docs/research/strategic-review.md)):

1. Done: the 256-cell pass did not replicate on unused data (D-061); v1.3 adapters are the new
   default. Next research step: more adapter capacity and data (a lead of +1.5 points), judged on a
   new unused evaluation set.
2. Model migration on real retrieval: measured (D-060, D-062). The hub keeps 37–61% of
   re-embedding quality, and 60–61% after fitting the adapter on 1,000 of your own documents (bar
   90%). The loss is in the adapters. Next: a ranking objective, judged on unused retrieval data.
3. Baselines at equal bits (random hyperplanes, PCA signs, plain k-means), so every number has a
   reference point.
4. Adapters for the embedding models people run in production, fitted and certified in one command.
5. Space `s2`, proposed by RFC only after a confirmed gate pass. Every code names its space, `s1`
   stays loadable, and a migration table ships with `s2`.

## Security

Models are pinned to exact commits and hash-checked before loading; releases are built in an
isolated job, checked file-by-file against the git source and published with provenance
attestations (no stored tokens); the Atlas loads no third-party code. Details and how to verify a
release: [SECURITY.md](SECURITY.md). Report vulnerabilities privately via the Security tab.

## Citing

```bibtex
@misc{sphota2026,
  title  = {How Many Bits of Meaning Do Languages and Embedding Models Share?
            A Pre-Registered Study with a Frozen Multilingual Code},
  author = {{Thiruvikraman G S}},
  year   = {2026},
  note   = {https://github.com/thiruvikramanpravartak/sphota}
}
```

Code: Apache-2.0. Release artifacts derive from CC-BY-SA data (FLORES-200, Wikipedia) and MIT /
Apache-2.0 models; see [NOTICE](NOTICE) and [third-party licenses](docs/LICENSES-THIRD-PARTY.md).
