---
title: "Can Meaning Have Universal Coordinates? A Pre-Registered Gate, an Adapter Bottleneck, a Narrow Pass at 256 Cells, and What a Frozen Multilingual Code Can Still Do"
author: "Thiruvikraman G S"
date: "November 2026 (preprint draft, not yet submitted; cs.CL, cross-list cs.IR)"
---

## Abstract

We tried to build a *universal coordinate system for meaning*: a frozen, open, hierarchical code
(e.g. `JYZA-7M-X0-A8`) that any text in any language receives, reachable from many embedding
models through adapters, so that translations, paraphrases and different models agree on the same
address. Before the decisive experiments we fixed a four-part pass/fail gate on held-out data
(coverage, translation agreement, cross-model agreement, language collapse) and amended it to
require at least 256 top-level cells. The frozen release (4096 cells, multilingual-e5-small anchor)
fails all four criteria; a GPU run at ~450k sentences with LaBSE and bge-m3 anchors removes language
collapse and reaches 88% confident translation agreement at 256 cells, but cross-model agreement
peaks at 50% (bar: 60%). A controlled adapter study then shows that much of this bottleneck is the
*linear* adapter: a small residual MLP trained on the same pairs
roughly doubles same-cell agreement with the anchor (five small models: 16.0% → 34.1% at 4096
cells, 32.6% → 56.1% at 256 cells; multilingual-e5-base: 30.9% → 70.5% at 256 cells), keeps cross-model sentence matching at ~100% recall@10, and is still improving at 40k training
pairs, while ridge is flat. A third, pre-registered GPU run (bge-m3 anchor, nonlinear adapters on
120k pairs, 130 evaluations planned as one sweep with two independent replicates) passes the gate
at 256 cells on both replicates (cross-model 61.8% and 61.5%, both 95% intervals touching 60%), but
**a pre-registered confirmation on unused data (NTREX-128, three new replicates) does not replicate
it**: cross-model agreement is 58.9–60.4%, and the best configuration passes on one replicate of
three. On fresh data, agreement between models sits at the bar, not above it. We summarize every build by one number,
its *shared-address capacity*: the bits of a top-level code that survive a change of language or
of model. It is under 5 bits for the frozen release and 8.8–9.0 bits for the best research build,
with languages no longer the limit (≥ 10 bits); models are. An exploratory configuration without
command scatter reaches 64–65% cross-model and 71–72% on short commands. Models never used in the
design agree with the anchor 67–68% of the time. An evaluation on six public domains (multilingual commands, banking
support, technical Q&A, science, Indian-language reviews and code) shows what a frozen code can
still do: its themes are a competitive zero-setup grouping (V-measure within 0.05–0.09 of per-dataset
k-means on science, technical and review text, and 0.25–0.29 above TF-IDF there), descriptions and
code share a region 77–96% of the time, and codes stay stable across runs. It also shows the limits:
short informal commands share a region across languages only 36–56% of the time, far below FLORES,
and narrow domains (banking intents) need per-dataset refinement. Adapters trained without short
text map it poorly; adding 11.5k commands to adapter training lifts held-out same-cell agreement by
23 points without hurting sentences. Training the space on short
parallel commands lifts their agreement from 42% to 72% at 256 cells but causes language collapse
elsewhere. A six-round pre-registered study of per-file refinement, each round judged once on
fresh data, ends short of its bar (final round: 18 of 26 datasets within 0.05 of an oracle-k
reference) yet beats the frozen themes on 38 of 42 fresh sets and groups translations together
about twice as often. We measure 19 Indian languages
(13 work well; Santali and Manipuri fail, Santali *confidently* wrong), report two practical lessons
on labels, and release the code, artifacts, gate, negative results and every script. As a
model-migration hub on real retrieval (eight public sets), the canonical space itself loses little,
but adapters keep 37–61% of re-embedding nDCG@10, and 60–61% after fine-tuning on 1,000 of the
corpus's own documents (pre-registered bar: 90%).

## 1. Introduction

Embedding vectors are a good *computational* representation of meaning and a poor *data format*:
a vector from model A means nothing to model B, it cannot be read or grouped in SQL, and every model
upgrade forces re-embedding the corpus. A natural ambition is a shared, stable *address* for
meaning, like latitude and longitude: readable, hierarchical, frozen, and the same whichever
language or model produced the text.

This paper asks whether that ambition is achievable with current multilingual encoders and simple,
transparent machinery, and, where it is not, what remains useful. Our answer has four parts:

* **Negative (pre-registered).** A *fine-grained* universal code (hundreds to thousands of top-level
  cells, stable across languages and models) is not supported, on CPU-scale or GPU-scale data, with
  three anchors.
* **Diagnostic.** The binding constraint at fine resolution is agreement *between models*, and a
  large part of it is the adapter, not the models: nonlinear adapters roughly double it.
* **Positive.** A coarse shared partition, the frozen first code block as a grouping key, and the
  continuous canonical space as a migration hub are useful, including on real data far from the
  fitting corpus. On real retrieval the hub keeps only 37–61% of re-embedding quality (§6.1).
* **Sobering.** Real, short, informal text is much harder than the parallel benchmark used to build
  the system; we quantify how much.

We think the negative result and the gap between benchmark and real data are worth publishing on
their own. "Semantic IDs" and shared embedding spaces are active topics, and claims of a universal
meaning code are easy to make on in-sample numbers; ours looked good in-sample too (81% of training
sentences get a confident top-level code versus 26% held out).

The project name comes from Bhartrhari's *sphota* (5th c. CE): meaning that bursts forth whole and
stays the same across its utterances. Our results suggest it stays the same only at a coarse
resolution, for now.

**Contributions.**
1. A complete, open method for a frozen hierarchical meaning code with calibrated per-level
   confidence (§3).
2. A pre-registered decision gate, an amendment closing a granularity loophole, and full results
   across granularity, sample design, anchor and data scale (§4–5).
3. A controlled adapter study identifying the linear adapter as a major part of the cross-model
   bottleneck, and nonlinear adapters that double agreement (§6), leading to a narrow,
   pre-registered pass of the gate at 256 cells (§5.3) that did **not** replicate on unused data
   (§5.3.1), a worked example of adaptive overfitting caught by a confirmation run.
4. *Shared-address capacity*: a single number in bits for how fine a code can be before it stops
   agreeing across languages or models, proposed as a reporting standard (§5.5).
5. A six-domain evaluation on license-clean public data, including code and Indian languages (§7, §9).
6. A six-round pre-registered study of per-file refinement on fresh data each round, reported
   in full although it does not meet its bar (§8), and an experiment showing what training the
   space on short text buys and costs (§5.4).
7. Practical lessons on labels and on releasing open ML artifacts safely (§11), and a fully
   reproducible release with the research protocol (Appendices A and C).

## 2. Related work

**Semantic IDs.** TIGER (Rajput et al., 2023) quantizes item embeddings with an RQ-VAE into codeword
tuples for generative retrieval; DSI (Tay et al., 2022) uses hierarchical k-means document IDs; Singh
et al. (2024) study Semantic IDs for ranking. These codes are private to one system and refit per
catalogue, so they never face the cross-language and cross-model stability test that a *universal*
code must pass. Codebook collapse in RQ-VAE is mitigated by EMA updates and dead-code revival
(Zeghidour et al., 2021; Lee et al., 2022).

**Embedding translation.** vec2vec (Jha et al., 2025) translates between embedding spaces without
paired data, in support of the Platonic representation hypothesis (Huh et al., 2024). Supervised
linear maps between embedding spaces are a long-standing baseline (e.g. cross-lingual word
embedding mapping). Our results are compatible with the hypothesis at the level of *continuous*
geometry (migration works) while showing that *discrete* agreement is far weaker, and that the gap
between linear and nonlinear maps matters at fine resolution.

**Language-agnostic spaces.** LASER, LaBSE (Feng et al., 2022) and SONAR (Duquenne et al., 2023)
embed many languages jointly; Large Concept Models (2024) operate in SONAR space. We quantify how
much of their cross-lingual alignment survives discretization.

**Quantization and hashing.** Product quantization (Jégou et al., 2011) and locality-sensitive
hashing (Charikar, 2002) compress vectors for search within one model; they make no claim that
codes agree across models or languages. Random-hyperplane and PCA-sign codes are the natural
baselines for our capacity measure at equal bits; we report them in §5.5.

**Compatible representations.** Backward-compatible training (Shen et al., 2020) makes a new model's
embeddings comparable with an old one by training the new model; model stitching (Bansal et al.,
2021) connects layers of different networks with simple maps. Our adapters are post-hoc stitches
into a frozen hub space: no model is retrained, and N models need N maps, not N².

**Embedding inversion.** Text embeddings can be inverted to their text with high fidelity (Morris
et al., 2023). A public canonical space with public adapters therefore offers no privacy for
stored vectors; we state this in the threat model and never claim otherwise.

**Adaptive evaluation.** Reusing a test set across decisions inflates apparent performance (Dwork
et al., 2015). We counter it with pre-registration, a single declared primary per run, and a
confirmation on unused data before any change to the standard (§5.3.1, D-055). Here the
confirmation failed, which is the case the protocol exists for.

**Topic models and clustering benchmarks.** BERTopic (Grootendorst, 2022) clusters embeddings and
labels clusters with c-TF-IDF, refitting per corpus. MTEB (Muennighoff et al., 2023) evaluates
embedding clustering with V-measure on per-dataset k-means. Our positive result is close to a
*frozen, multilingual, shared* BERTopic-style partition; we report it against MTEB-style per-dataset
clustering so the cost of freezing is explicit.

## 3. Method

**3.1 Anchor encoder.** `intfloat/multilingual-e5-small` (MIT, 384-d, ~100 languages), input
`"query: " + text`, mean pooling, L2 normalization. Chosen in a bake-off against bge-m3, LaBSE and
paraphrase-multilingual-MiniLM for speed, size and an exact ONNX export (max abs diff 7·10⁻⁸ versus
PyTorch); it runs on a laptop CPU and in the browser. §5 revisits the choice.

**3.2 Canonical space (meaning-LDA).** With unit vectors `x`, `y = (x − μ) W`: PCA to 384
directions, then the generalized eigenvectors of `(S_total, S_within + reg)`, where `S_within` is the
scatter of translations of the same sentence (FLORES-200 dev, 800 meanings × 12 languages; 7.2k
Tatoeba pairs), shrunk toward isotropy (`reg = 0.05`). The top 256 directions are scaled so
within-meaning noise has unit variance. PCA alone gives 34.1% cross-lingual L1 agreement versus
46.1% with meaning-LDA (4096 cells).

**3.3 Quantizer and code.** Residual k-means with 4 levels (4096·256·256·256) on 77.6k sentences
(Wikipedia sample in 12 languages + FLORES dev). Codes are Crockford base32 (widths 4/2/2/2) after a
published affine permutation, so 85% of single-symbol typos are rejected without a checksum. A
separate layer of 32 coarse *regions* (k-means on the canonical space) is stored alongside, outside
the frozen artifact.

**3.4 Confidence.** At each level, a softmax over the 16 nearest centroids' squared distances, with
a temperature fitted by maximum likelihood to predict the *held-out translation's* symbol; the
product over levels is the prefix confidence.

**3.5 Adapters.** Other models enter the canonical space through maps fitted on 40k paired texts
(registry: all-MiniLM-L6-v2, bge-small-en-v1.5, gte-small, paraphrase-multilingual-MiniLM-L12-v2,
LaBSE). The frozen release uses ridge regression on L2-normalized model vectors. Set *v1.1* adds a
residual network on the input, `y = xA + b + gelu(xW₁ + c₁)W₂ + c₂` (one 1024-unit hidden layer,
tanh-approximated GELU, MSE loss, AdamW, 40 epochs), shipped as a NumPy-only file (float16 hidden
weights) and certified with the NumPy forward pass. An unsupervised vec2vec-style adapter failed at
our CPU budget (top-1 retrieval 0% versus 96.5% for ridge on the same texts).

## 4. The decision gate

Owner review of the first release concluded that in-sample numbers did not support a "GPS for
meaning" claim. We therefore fixed the following gate **before** any v2 run. All criteria use
held-out FLORES-200 devtest sentences in 12 languages, never used to fit the space, codebooks,
calibration, labels or adapters.

| # | Criterion | Definition | Bar |
|---|---|---|---|
| 1 | Coverage | share of held-out sentences (all 12 languages) with L1 confidence ≥ 0.7 | ≥ 60% |
| 2 | Translation agreement | among en↔x pairs whose English code has L1 confidence ≥ 0.7, share with the same L1 code (mean over 11 languages) | ≥ 80% |
| 3 | Cross-model agreement | same English text, certified adapter vs anchor, same L1 code (mean over adapters) | ≥ 60% |
| 4 | Language collapse | per language, share of its sentences in L1 cells whose training members are ≥ 80% that language (English excluded) | ≤ 5% for every language |

**Amendment.** A tiny-scale dry run "passed" all four criteria with 16 top-level cells. A gate that
can be passed by making the partition coarse says nothing about coordinates, so the gate must be met
with **≥ 256 top-level cells**, on all 12 languages, with the cell count declared before the run.

## 5. Gate results

**5.1 CPU-scale sweep.** Along a re-clustering sweep of the frozen space, every build at 256, 1024 or
4096 cells fails all four criteria; the closest configurations (3 of 4) use 32–64 cells:

| Build | L1 cells | Coverage | Translation, confident | Cross-model | Worst collapse | Pass |
|---|---|---|---|---|---|---|
| v1 frozen release | 4096 | 29.4% | 65.1% | 15.7% | 33.8% (pt) | 0/4 |
| v1 re-clustered | 1024 | 42.6% | 69.7% | 23.1% | 44.2% (pt) | 0/4 |
| v1 re-clustered | 256 | 49.2% | 74.4% | 32.8% | 54.6% (pt) | 0/4 |
| v1 re-clustered | 64 | 65.0% | 78.3% | 57.1% | 0.0% | 2/4 |
| v1 re-clustered | 32 | 69.0% | 79.3% | 64.5% | 0.0% | 3/4 |
| LaBSE anchor (20k corpus) | 32 | 66.5% | 88.7% | 53.0%* | 0.0% | 3/4 |

\* reduced cross-model panel. Stability is bought with coarseness: each 4× refinement costs roughly
10–25 points, cross-model agreement degrading fastest.

**5.2 Language collapse.** At ≥ 256 cells, k-means spends cells on language identity: 52.8% of
Portuguese test sentences fell into Portuguese-dominated cells (≤ 0.2% for other languages). The
Portuguese Wikipedia sample is unusually homogeneous; a diversified sample cut the worst collapse at
4096 cells only from 33.8% to 26.8%, because the e5 anchor keeps a separable Portuguese direction.
Collapse is invisible in average agreement and should be reported separately.

**5.3 GPU run (medium scale).** One bounded run (Kaggle T4, 12 languages, ~450k sentences,
diversified per-language sample), against the pre-registered bar:

<!-- table:gpu -->
| Run | Anchor | Adapters | L1 cells | Coverage (≥ 60%) | Translation, confident (≥ 80%) | Cross-model (≥ 60%) | Worst collapse (≤ 5%) | Pass |
|---|---|---|---|---|---|---|---|---|
| 1 | multilingual-e5-small | linear | 256 | 46.3% | 74.4% | 31.3% | 40.9% | 0/4 |
| 1 | multilingual-e5-small | linear | 1024 | 39.3% | 71.6% | 24.7% | 31.6% | 0/4 |
| 1 | multilingual-e5-small | linear | 4096 | 26.7% | 66.0% | 16.2% | 34.2% | 0/4 |
| 1 | LaBSE | linear | 256 | 69.4% | 83.5% | 40.1% | 0.2% | 3/4 |
| 1 | LaBSE | linear | 1024 | 55.2% | 83.9% | 29.3% | 0.1% | 2/4 |
| 1 | LaBSE | linear | 4096 | 46.9% | 78.4% | 17.7% | 0.4% | 1/4 |
| 1 | bge-m3 | linear | 256 | 67.2% | 88.0% | 50.2% | 0.1% | 3/4 |
| 1 | bge-m3 | linear | 1024 | 62.8% | 82.6% | 38.0% | 0.1% | 3/4 |
| 1 | bge-m3 | linear | 4096 | 54.5% | 78.6% | 25.3% | 0.2% | 1/4 |
| 2 | LaBSE (+ MASSIVE scatter) | MLP, 20k–40k pairs | 256 | 56.0% | 82.0% | 45.6% | 0.2% | 2/4 |
| 2 | LaBSE (+ MASSIVE scatter) | MLP, 20k–40k pairs | 1024 | 47.0% | 77.6% | 35.0% | 0.3% | 1/4 |
| 2 | LaBSE (+ MASSIVE scatter) | MLP, 20k–40k pairs | 4096 | 27.4% | 80.1% | 26.2% | 0.1% | 2/4 |
| 2 | bge-m3 (+ MASSIVE scatter) | MLP, 40k pairs | 256 | 61.4% | 86.8% | 59.2% | 0.0% | 3/4 |
| 2 | bge-m3 (+ MASSIVE scatter) | MLP, 40k pairs | 1024 | 52.9% | 82.2% | 46.2% | 0.2% | 2/4 |
| 2 | bge-m3 (+ MASSIVE scatter) | MLP, 40k pairs | 4096 | 38.0% | 80.6% | 35.8% | 0.3% | 2/4 |
<!-- /table -->

Run 1 (linear adapters): stronger anchors remove language collapse and lift confident translation
agreement to 88.0% (bge-m3, 256 cells), but cross-model agreement peaks at 50.2%. Run 2, registered
after the adapter study of §6, changed two things at once: nonlinear adapters and short parallel
commands in the scatter (§5.4). bge-m3 at 256 cells then passes coverage (61.4%), translation
(86.8%) and collapse (0.0%) and misses cross-model by 0.8 points (59.2%; per panel model 55.8–
62.0%). We had predicted, from the CPU experiment of §5.4, that the extra scatter would cause
language collapse; it did not with these anchors, so that prediction was wrong. **The gate fails
in both runs.**

**Run 3: one planned sweep.** Run 3 was redesigned to get the most information from one GPU
session (D-050). The expensive step, embedding the corpus and 120k adapter pairs with bge-m3 and
nine other models, was done once. Every cheap factor was swept on top: scatter {none, 800, all
11.5k MASSIVE meanings} × 7 adapter variants × {256, 512, 1024} cells × 2 replicates. Each replicate
re-draws both the k-means and the adapter-training seed. A premortem before the run (D-051) found
that adapters trained only on sentences map short commands poorly. It therefore made the primary
adapter `mlp-120000-h1024+cmd` (MLP, 120k sentence pairs plus 11.5k MASSIVE-train English commands)
and added a command cross-model metric (held-out MASSIVE test). Exactly one combination was the
gate test: all MASSIVE meanings, that adapter, 256 cells; both replicates had to pass.

<!-- table:sweep -->
| Scatter | Adapter | Coverage | Translation, confident | Cross-model | Commands, cross-model | Worst collapse | Pass |
|---|---|---|---|---|---|---|---|
| + all MASSIVE | mlp-120000-h1024+cmd **(primary)** | 61.4% / 65.3% | 86.8% / 85.8% | 61.8% / 61.5% | 73.7% / 59.0% | 0.0% / 0.1% | 4 / 4 |
| + all MASSIVE | mlp-120000-h1024 | 61.4% / 65.3% | 86.8% / 85.8% | 61.6% / 61.6% | 56.6% / 44.9% | 0.0% / 0.1% | 4 / 4 |
| + all MASSIVE | ridge-40000 | 61.4% / 65.3% | 86.8% / 85.8% | 44.8% / 45.6% | 48.4% / 35.0% | 0.0% / 0.1% | 3 / 3 |
| + all MASSIVE | ridge-120000+cmd | 61.4% / 65.3% | 86.8% / 85.8% | 43.6% / 44.2% | 59.9% / 40.4% | 0.0% / 0.1% | 3 / 3 |
| + all MASSIVE | mlp-40000-h1024+cmd | 61.4% / 65.3% | 86.8% / 85.8% | 59.2% / 59.3% | 72.7% / 57.8% | 0.0% / 0.1% | 3 / 3 |
| + all MASSIVE | mlp-80000-h1024+cmd | 61.4% / 65.3% | 86.8% / 85.8% | 60.9% / 60.9% | 73.3% / 58.7% | 0.0% / 0.1% | 4 / 4 |
| + all MASSIVE | mlp-120000-h2048+cmd | 61.4% / 65.3% | 86.8% / 85.8% | 62.1% / 62.4% | 74.4% / 60.7% | 0.0% / 0.1% | 4 / 4 |
| + 800 MASSIVE | mlp-120000-h1024+cmd | 64.5% / 66.7% | 87.4% / 86.4% | 62.6% / 62.2% | 67.0% / 68.3% | 0.1% / 0.1% | 4 / 4 |
| + 800 MASSIVE | mlp-120000-h1024 | 64.5% / 66.7% | 87.4% / 86.4% | 62.1% / 62.6% | 52.2% / 51.3% | 0.1% / 0.1% | 4 / 4 |
| + 800 MASSIVE | ridge-40000 | 64.5% / 66.7% | 87.4% / 86.4% | 45.1% / 47.0% | 41.1% / 38.8% | 0.1% / 0.1% | 3 / 3 |
| + 800 MASSIVE | ridge-120000+cmd | 64.5% / 66.7% | 87.4% / 86.4% | 44.6% / 46.1% | 47.4% / 48.9% | 0.1% / 0.1% | 3 / 3 |
| + 800 MASSIVE | mlp-40000-h1024+cmd | 64.5% / 66.7% | 87.4% / 86.4% | 59.5% / 60.0% | 66.3% / 67.6% | 0.1% / 0.1% | 3 / 3 |
| + 800 MASSIVE | mlp-80000-h1024+cmd | 64.5% / 66.7% | 87.4% / 86.4% | 61.5% / 61.6% | 66.5% / 67.9% | 0.1% / 0.1% | 4 / 4 |
| + 800 MASSIVE | mlp-120000-h2048+cmd | 64.5% / 66.7% | 87.4% / 86.4% | 62.9% / 63.1% | 68.0% / 69.5% | 0.1% / 0.1% | 4 / 4 |
| none | mlp-120000-h1024+cmd | 67.2% / 65.1% | 88.0% / 87.7% | 65.0% / 64.1% | 70.9% / 72.0% | 0.1% / 0.2% | 4 / 4 |
| none | mlp-120000-h1024 | 67.2% / 65.1% | 88.0% / 87.7% | 64.1% / 63.7% | 51.1% / 55.6% | 0.1% / 0.2% | 4 / 4 |
| none | ridge-40000 | 67.2% / 65.1% | 88.0% / 87.7% | 50.1% / 50.2% | 34.7% / 41.6% | 0.1% / 0.2% | 3 / 3 |
| none | ridge-120000+cmd | 67.2% / 65.1% | 88.0% / 87.7% | 50.3% / 49.7% | 51.7% / 55.0% | 0.1% / 0.2% | 3 / 3 |
| none | mlp-40000-h1024+cmd | 67.2% / 65.1% | 88.0% / 87.7% | 62.8% / 61.7% | 70.2% / 72.0% | 0.1% / 0.2% | 4 / 4 |
| none | mlp-80000-h1024+cmd | 67.2% / 65.1% | 88.0% / 87.7% | 64.1% / 63.2% | 71.0% / 72.4% | 0.1% / 0.2% | 4 / 4 |
| none | mlp-120000-h2048+cmd | 67.2% / 65.1% | 88.0% / 87.7% | 65.5% / 65.0% | 71.9% / 73.4% | 0.1% / 0.2% | 4 / 4 |
<!-- /table -->

**The primary passes all four criteria on both replicates** (D-054): coverage 61.4% / 65.3%,
confident translation 86.8% / 85.8%, cross-model 61.8% / 61.5%, worst collapse 0.0% / 0.1%. The
predicted cross-model range (61–63%, written before the run) held. Replicate 0 reproduces run 2's
space and codebook exactly, so the 59.2% → 61.8% gain is the adapter alone. We report the pass with
five qualifications:

1. **Thin margin.** Both 95% intervals (59.7–64.0%, 59.4–63.8%) include the bar.
2. **Only 256 cells.** At 512 and 1024 cells the same configuration fails.
3. **Short commands not confirmed.** Command cross-model agreement was 73.7% and 59.0%; the
   pre-registered 60% for a command claim failed on replicate 1.
4. **Anchor-specific.** The multilingual-e5-large anchor collapses languages with MASSIVE scatter
   (79–80%) and misses coverage without it.
5. **Adaptive use of one test set.** FLORES devtest has now judged three runs. A confirmation on
   unused data comes before any change to the frozen standard (§5.3.1: it did not replicate).

<!-- table:sweepk -->
| Anchor | Scatter | Width D | Cells | Coverage | Translation, confident | Cross-model [95% CI, rep 0] | Worst collapse | Pass |
|---|---|---|---|---|---|---|---|---|
| bge-m3 | massive_full | 256 | 256 | 61.4% / 65.3% | 86.8% / 85.8% | 61.8% / 61.5% [59.7%–64.0%] | 0.0% / 0.1% | 4 / 4 |
| bge-m3 | massive_full | 256 | 512 | 56.4% / 61.3% | 84.8% / 84.1% | 53.1% / 56.7% [50.9%–55.2%] | 0.1% / 0.2% | 2 / 3 |
| bge-m3 | massive_full | 256 | 1024 | 52.9% / 56.0% | 82.2% / 82.8% | 48.8% / 52.6% [46.4%–51.1%] | 0.2% / 0.1% | 2 / 2 |
| bge-m3 | none | 256 | 256 | 67.2% / 65.1% | 88.0% / 87.7% | 65.0% / 64.1% [62.7%–67.2%] | 0.1% / 0.2% | 4 / 4 |
| bge-m3 | none | 256 | 512 | 65.6% / 65.9% | 85.5% / 84.9% | 59.4% / 58.9% [57.1%–61.6%] | 0.1% / 0.1% | 3 / 3 |
| bge-m3 | none | 256 | 1024 | 62.8% / 60.4% | 82.6% / 83.7% | 55.4% / 54.9% [53.1%–57.7%] | 0.1% / 0.1% | 3 / 3 |
| bge-m3 | massive_full | 128 | 256 | 66.1% / 60.9% | 83.7% / 84.2% | 58.7% / 59.4% [56.6%–60.9%] | 0.2% / 0.0% | 3 / 3 |
| bge-m3 | massive_full | 384 | 256 | 62.8% / 65.8% | 84.5% / 84.1% | 58.8% / 60.0% [56.6%–61.0%] | 0.1% / 0.2% | 3 / 4 |
| multilingual-e5-large | massive_full | 256 | 256 | 45.3% / 57.0% | 80.8% / 80.3% | 63.6% / 63.7% [61.4%–66.0%] | 79.7% / 79.0% | 2 / 2 |
| multilingual-e5-large | massive_full | 256 | 512 | 50.0% / 45.1% | 75.5% / 78.2% | 59.6% / 60.1% [57.2%–61.6%] | 78.3% / 79.2% | 0 / 1 |
| multilingual-e5-large | none | 256 | 256 | 59.8% / 57.1% | 82.5% / 83.4% | 60.8% / 61.6% [58.6%–63.0%] | 0.1% / 0.2% | 3 / 3 |
| multilingual-e5-large | none | 256 | 512 | 58.3% / 59.6% | 80.4% / 80.9% | 56.3% / 57.7% [54.1%–58.7%] | 0.1% / 0.0% | 2 / 2 |
<!-- /table -->

**Exploratory findings** (leads, not gate results):
* **No scatter, command-trained adapters** gives the strongest row: 65.0% / 64.1% cross-model,
  70.9% / 72.0% on commands, 4/4 on both replicates.
* **Adapters matter most.** Ridge reaches 44–50%. The MLP reaches 59.2% → 60.9% → 61.7% at
  40k → 80k → 120k pairs.
* **Models never used in the design** (e5-base, bge-base, distiluse, mxbai-large) agree with the
  anchor 67.5% / 67.7% of the time, above the gate panel.
* **Width 256 beats 128 and 384.**

The near-zero command agreement that motivated the premortem (a tiny-scale diagnostic) did not
reproduce at medium scale (56.6% / 44.9% without command pairs). It was a scale artifact, and we
report the falsified prediction.

**5.3.1 Confirmation on unused data (run 4).** We pre-registered a confirmation (D-055) on NTREX-128
(newstest2019 with human translations into all 12 languages; never used before), with three new
replicates that re-draw both the k-means and the adapter-training seed, and two configurations
fixed in advance: C1 is run 3's primary; C2 drops the MASSIVE scatter (run 3's strongest
exploratory row). A configuration is confirmed only if all four criteria pass on all three
replicates.

<!-- table:confirm4 -->
| Configuration | Replicate | Coverage | Translation, confident | Cross-model [95% CI] | Worst collapse | Criteria | FLORES cross-model |
|---|---|---|---|---|---|---|---|
| C2: no scatter | 2 | 58.9% | 85.3% | 59.5% [58.1%–61.1%] | 0.1% | 2/4 | 63.1% |
| C2: no scatter | 3 | 63.7% | 83.5% | 58.9% [57.4%–60.5%] | 0.0% | 3/4 | 64.1% |
| C2: no scatter | 4 | 62.7% | 83.6% | 60.4% [58.9%–62.0%] | 0.1% | 4/4 | 63.0% |
| C1: all-MASSIVE scatter (run 3's primary) | 2 | 59.3% | 81.0% | 52.0% [50.4%–53.5%] | 0.0% | 2/4 | 60.7% |
| C1: all-MASSIVE scatter (run 3's primary) | 3 | 62.5% | 79.9% | 53.2% [51.6%–54.8%] | 0.1% | 2/4 | 60.3% |
| C1: all-MASSIVE scatter (run 3's primary) | 4 | 58.1% | 81.0% | 53.7% [52.1%–55.2%] | 0.0% | 2/4 | 61.2% |
<!-- /table -->

**Neither configuration is confirmed** (D-061). C2 fails cross-model agreement on two replicates
by at most 1.1 points (59.5%, 58.9%; the third is 60.4%), and coverage on one. C1, run 3's primary,
falls to 52–54% cross-model. On FLORES, the same C2 adapters pass on all three replicates
(63.0–64.1%), which shows how much of run 3's margin came from a set that had guided three runs.
We predicted C2 at 60–63% and C1 at 57–60%; both ranges were too high. The command claim (≥ 60%
cross-model on MASSIVE validation) holds for both (64.6–77.9%), and four models never used in the
design agree with the anchor 65.3–65.9% on NTREX. An exploratory continuation (400k pairs, a
2,048-unit hidden layer) reached 61.3% / 61.2% at 256 cells on two replicates, a lead about 1.5
points higher, but failed coverage on one; it was cut short by the session limit. **Run 3's pass
is therefore reported as not replicated, and the frozen standard is unchanged.**

**5.4 Can the space learn short text?** §7 shows that short informal commands agree across
languages far less often than FLORES sentences. The canonical space decides what counts as "the
same meaning" through the translation scatter of meaning-LDA (§3.2), which so far held only
FLORES and Tatoeba. We added parallel MASSIVE *train* commands (aligned across the 12 languages;
texts that occur in the test split removed) and measured held-out MASSIVE *test* commands:

<!-- table:shorttext -->
| MASSIVE meanings in the scatter | Cells | Short commands, same cell as English | Coverage | Translation, confident | Cross-model | Worst collapse |
|---|---|---|---|---|---|---|
| 0 (baseline) | 32 | 51.9% | 63.9% | 78.8% | 62.3% | 0.1% (ar) |
| 0 (baseline) | 256 | 42.4% | 48.1% | 75.8% | 32.9% | 0.0% (hi) |
| 0 (baseline) | 1024 | 40.6% | 37.4% | 71.7% | 21.8% | 51.0% (pt) |
| 800 | 32 | 69.5% | 60.9% | 80.8% | 64.5% | 0.1% (ar) |
| 800 | 256 | 53.5% | 43.2% | 75.8% | 35.7% | 55.3% (pt) |
| 800 | 1024 | 49.3% | 31.1% | 69.8% | 21.5% | 61.5% (pt) |
| 2,500 | 32 | 62.1% | 55.7% | 80.2% | 62.0% | 0.0% (hi) |
| 2,500 | 256 | 55.0% | 37.6% | 72.1% | 35.1% | 75.2% (pt) |
| 2,500 | 1024 | 58.4% | 30.8% | 64.7% | 24.0% | 68.7% (pt) |
| 11,492 | 32 | 83.8% | 58.0% | 77.9% | 66.5% | 0.0% (hi) |
| 11,492 | 256 | 72.3% | 30.7% | 70.8% | 38.6% | 84.9% (pt) |
| 11,492 | 1024 | 50.3% | 19.1% | 69.2% | 28.2% | 77.7% (pt) |
<!-- /table -->

The space learns the new text type quickly: at 256 cells, short commands land in the same cell
as their English version 72% of the time instead of 42%. But at ≥ 256 cells every amount we tried
induces language collapse elsewhere (Portuguese Wikipedia, the homogeneous sample of §5.2), and
FLORES coverage falls. At 32 cells, 800 extra meanings is a clean gain (all four gate criteria
pass, short-command agreement 52% → 69%), which is evidence for a better coarse layer but not a
valid gate result. The scatter is a lever, not a free lunch: it moves agreement toward the text
types it contains.

**5.5 Shared-address capacity.** The gate asks a yes/no question at one granularity. Every
criterion except collapse falls monotonically as cells are added, so each build has a granularity
at which each criterion crosses its bar. We define the *capacity* of a criterion as log₂ of the cell
count at that crossing (linear interpolation in log₂ K between the two measured sizes that bracket
the bar; no extrapolation, so values outside the measured range are reported as bounds), and the
capacity of a build as the minimum over coverage, translation and cross-model agreement. It is a
post-hoc, descriptive summary of results already reported above (D-057), not a new test:

<!-- table:capacity -->
| Build | Coverage | Translation, confident | Cross-model | Capacity (bits) |
|---|---|---|---|---|
| e5-small anchor, linear adapters (frozen s1 re-clustered, CPU) | 6.5 | < 5.0 | 5.6 | **< 5.0** |
| bge-m3 anchor, linear adapters (GPU run 1) | 10.7 | 11.3 | < 8.0 | **< 8.0** |
| bge-m3 anchor, MLP adapters 40k, MASSIVE scatter (GPU run 2) | 8.3 | ≥ 12.0 | < 8.0 | **< 8.0** |
| bge-m3 anchor, MLP adapters 120k + commands, MASSIVE scatter (GPU run 3, primary) | 8.7 | ≥ 10.0 | 8.2 | **8.2** |
| bge-m3 anchor, MLP adapters 120k + commands, no scatter (GPU run 3) | ≥ 10.0 | ≥ 10.0 | 8.8 | **8.8** |
| bge-m3 anchor, MLP adapters 120k h2048 + commands, no scatter (GPU run 3) | ≥ 10.0 | ≥ 10.0 | 9.0 | **9.0** |
| bge-m3 anchor, linear adapters, no scatter (GPU run 3) | ≥ 10.0 | ≥ 10.0 | < 8.0 | **< 8.0** |
<!-- /table -->

Three things follow. The frozen release shares fewer than 5 bits (32 cells), consistent with its
32-region layer. A strong anchor lifts cross-*language* capacity past the largest size measured
(≥ 10–12 bits), so languages stop being the constraint. Cross-*model* capacity is then the
minimum, and it moved from under 8 bits (linear adapters) to 8.8–9.0 bits (nonlinear adapters on
120k pairs), about 450–500 cells. We propose capacity as a reporting standard for semantic-ID and
shared-space work: it is comparable across systems, monotone in quality, and makes the cost of
granularity explicit.

**Baselines at equal bits.** What does a trivial code score? On the same canonical vectors,
held-out data and v1.2 adapters, we compared partitions with the same number of cells (D-059,
pre-registered; FLORES devtest, so descriptive). Cells show translation / cross-model agreement,
every pair counted:

<!-- table:baselines -->
| Method | 32 cells (5 bits) | 256 cells (8 bits) | 4096 cells (12 bits) |
|---|---|---|---|
| k-means on the meaning space (Sphota) | 71.8% / 74.2% | 61.9% / 62.3% | 45.3% / 41.1% |
| random centroids, same space | 56.9% / 54.0% | 50.7% / 48.3% | 34.8% / 29.0% |
| k-means on PCA only (no meaning-LDA) | 47.0% / n/a | 51.3% / n/a | 33.4% / n/a |
| PCA signs | 47.0% / 43.1% | 27.9% / 24.5% | 13.2% / 9.7% |
| random hyperplanes (LSH) | 23.3% / 21.5% | 10.9% / 8.8% | 3.8% / 2.5% |
| *chance, same cell sizes as k-means* | 10.6% | 2.1% | 0.8% |
<!-- /table -->

All four predictions held. Hashing codes lose most agreement (random hyperplanes keep 3.8% of
translations together at 12 bits, against 45.3% for k-means). But random centroids in the same
space already reach 51% at 256 cells against 62% for k-means: **most of the agreement comes from
the meaning space, and k-means adds about ten points.** Meaning-LDA adds 10–25 points over PCA at
every size. A lead, not a gate result: with the v1.2 adapters, the frozen small anchor reaches
59.6% cross-model agreement at 256 cells on the gate panel (32.8% with linear adapters), although
coverage and language collapse still fail there (§5.1).

**Where the bars come from.** The thresholds (60%, 80%, 60%, 5%) were set before any GPU run as
round numbers that a product could rely on, not derived from theory. Readers with other needs can
read their own capacity from the full curves in `bench/results/`.

## 6. The adapter bottleneck

If cross-model agreement is the binding constraint, how much of it is the adapter? We held the
frozen space, the training texts and the held-out FLORES test fixed and varied only the adapter
(agreement = the other model's text, mapped through the adapter, lands in the anchor's cell for the
same text; all 12 languages for multilingual models, English otherwise):

<!-- table:adapters -->
| Model | Adapter | Same cell (4096) | Same cell (256) | Same region (32) |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | rotation | 6.1% | 7.7% | 55.7% |
| all-MiniLM-L6-v2 | linear (v1) | 16.6% | 33.6% | 64.8% |
| all-MiniLM-L6-v2 | residual MLP | 35.8% | 57.5% | 70.5% |
| all-MiniLM-L6-v2 | MLP + L1 code loss | 33.9% | 50.9% | 58.5% |
| all-MiniLM-L6-v2 | MLP + L1/region loss | 35.2% | 51.0% | 64.4% |
| bge-small-en-v1.5 | rotation | 10.5% | 15.0% | 61.0% |
| bge-small-en-v1.5 | linear (v1) | 13.8% | 31.1% | 66.5% |
| bge-small-en-v1.5 | residual MLP | 36.6% | 62.1% | 76.0% |
| bge-small-en-v1.5 | MLP + L1 code loss | 36.1% | 53.9% | 64.6% |
| bge-small-en-v1.5 | MLP + L1/region loss | 37.1% | 54.5% | 69.9% |
| gte-small | rotation | 10.7% | 14.9% | 62.8% |
| gte-small | linear (v1) | 5.7% | 16.7% | 64.2% |
| gte-small | residual MLP | 33.3% | 57.5% | 71.2% |
| gte-small | MLP + L1 code loss | 32.6% | 48.0% | 58.1% |
| gte-small | MLP + L1/region loss | 34.0% | 48.7% | 65.4% |
| paraphrase-multilingual-MiniLM-L12-v2 | rotation | 22.7% | 38.3% | 60.2% |
| paraphrase-multilingual-MiniLM-L12-v2 | linear (v1) | 24.5% | 42.5% | 67.3% |
| paraphrase-multilingual-MiniLM-L12-v2 | residual MLP | 32.8% | 50.4% | 69.8% |
| paraphrase-multilingual-MiniLM-L12-v2 | MLP + L1 code loss | 33.1% | 46.7% | 62.9% |
| paraphrase-multilingual-MiniLM-L12-v2 | MLP + L1/region loss | 33.0% | 46.6% | 69.0% |
| LaBSE | rotation | 12.5% | 25.5% | 58.6% |
| LaBSE | linear (v1) | 19.4% | 39.2% | 65.3% |
| LaBSE | residual MLP | 31.9% | 52.9% | 71.1% |
| LaBSE | MLP + L1 code loss | 35.6% | 53.3% | 67.7% |
| LaBSE | MLP + L1/region loss | 35.1% | 52.9% | 71.4% |
| multilingual-e5-base | rotation | 19.9% | 37.2% | 68.1% |
| multilingual-e5-base | linear (v1) | 14.3% | 30.9% | 69.0% |
| multilingual-e5-base | residual MLP | 51.0% | 70.5% | 82.5% |
| multilingual-e5-base | MLP + L1 code loss | 50.7% | 65.6% | 77.6% |
| multilingual-e5-base | MLP + L1/region loss | 50.1% | 65.1% | 82.2% |
| bge-base-en-v1.5 | rotation | 11.9% | 13.7% | 60.6% |
| bge-base-en-v1.5 | linear (v1) | 16.2% | 35.0% | 67.9% |
| bge-base-en-v1.5 | residual MLP | 41.1% | 64.3% | 75.7% |
| bge-base-en-v1.5 | MLP + L1 code loss | 39.7% | 54.8% | 66.5% |
| bge-base-en-v1.5 | MLP + L1/region loss | 39.1% | 55.2% | 69.0% |
| distiluse-base-multilingual-cased-v2 | rotation | 20.7% | 33.2% | 62.3% |
| distiluse-base-multilingual-cased-v2 | linear (v1) | 28.9% | 46.0% | 68.3% |
| distiluse-base-multilingual-cased-v2 | residual MLP | 36.9% | 52.3% | 69.1% |
| distiluse-base-multilingual-cased-v2 | MLP + L1 code loss | 37.2% | 49.9% | 65.0% |
| distiluse-base-multilingual-cased-v2 | MLP + L1/region loss | 36.8% | 49.6% | 68.1% |
| **mean, 5 small models** | **linear (v1)** | **16.0%** | **32.6%** | **65.6%** |
| **mean, 5 small models** | **residual MLP** | **34.1%** | **56.1%** | **71.7%** |
| **mean, all 8 models** | **linear (v1)** | **17.4%** | **34.4%** | **66.7%** |
| **mean, all 8 models** | **residual MLP** | **37.4%** | **58.4%** | **73.2%** |
<!-- /table -->

The gain holds, and grows, for three larger models added later (D-045): multilingual-e5-base
goes from 14.3% to 51.0% at 4096 cells and from 30.9% to 70.5% at 256 cells; bge-base-en-v1.5 from
35.0% to 64.3% at 256 cells; distiluse-multilingual-v2, already better aligned linearly, gains
less (46.0% → 52.3%). For two of the three, cross-model agreement at 256 cells clears the gate's
60% bar in this setting (re-clustered cells, FLORES devtest), which the full gate has not yet been
re-run to confirm.

A residual MLP roughly doubles fine-level agreement and brings the gate's 256-cell level from 32.6%
to 56.1%, within four points of the 60% bar, *with the small e5 anchor on CPU-scale data*. Training
the adapter directly on the anchor's codes (cross-entropy over the codebook at L1, or at L1 and the
region level) did not beat plain MSE on average: it gains a little at L1 for multilingual models but
gives up coarse agreement. Rotation-only (Procrustes) is far worse than ridge. Data scaling (same
cell, 4096 cells, all languages):

<!-- table:scaling -->
| Training pairs | all-MiniLM-L6-v2: linear | MLP | paraphrase-multilingual-MiniLM-L12-v2: linear | MLP |
|---|---|---|---|---|
| 2,500 | 4.7% | 7.0% | 23.9% | 27.0% |
| 5,000 | 5.0% | 8.2% | 23.9% | 27.3% |
| 10,000 | 5.1% | 9.9% | 24.3% | 29.4% |
| 20,000 | 5.3% | 10.9% | 24.6% | 31.7% |
| 40,000 | 5.2% | 11.9% | 24.5% | 32.8% |
<!-- /table -->

Ridge is flat from 2.5k to 40k pairs; the MLP is still improving at 40k. The shipped v1.1 adapters,
certified with the NumPy forward pass, preserve migration recall:

<!-- table:v11 -->
| Model | Same cell, English (v1 → v1.1) | Same cell, 12 languages (v1 → v1.1) | Migration recall@10 (v1 → v1.1) | Grade |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | 16.6% → 35.8% | 5.2% → 8.5% | 99.9% → 99.9% | certified |
| bge-small-en-v1.5 | 13.8% → 36.6% | 4.9% → 9.8% | 100.0% → 100.0% | certified |
| gte-small | 5.7% → 33.3% | 3.4% → 9.6% | 99.8% → 100.0% | certified |
| paraphrase-multilingual-MiniLM-L12-v2 | 23.3% → 35.4% | 24.5% → 32.8% | 100.0% → 100.0% | certified-multilingual |
| LaBSE | 19.2% → 32.8% | 19.4% → 31.9% | 100.0% → 100.0% | certified-multilingual |
| multilingual-e5-base | n/a → 52.8% | n/a → 51.0% | n/a → 100.0% | certified-multilingual |
| bge-base-en-v1.5 | n/a → 41.1% | n/a → 12.4% | n/a → 100.0% | certified |
<!-- /table -->

We did not re-run the full gate with nonlinear adapters and a strong anchor at GPU scale; given
§5.3 and this section, that is the most promising open experiment.

**Short commands (v1.2, D-051–D-053).** A premortem of the GPU sweep showed that adapters trained
only on sentences map short commands poorly: the other model's vector lands in the anchor's cell
far less often for a voice-assistant command than for a FLORES sentence. Set *v1.2* uses the same
recipe and seed, and adds MASSIVE-train commands (11,492 English, plus 2,000 per other language for
multilingual models; test texts excluded). Nothing was tuned, and the decision rule was registered
before training. Measured on held-out MASSIVE test commands, same-cell agreement in English rises
by **+23.2 points** on average over the 7 models (region +15.2). FLORES agreement does not fall
(English +1.7, all languages +0.4), retrieval R@10 is unchanged, and no grade changes. v1.2 met all
three conditions and became the default.

<!-- table:v12 -->
| Model | Commands, same cell, English | Commands, same cell, 12 languages | Commands, same region, English | FLORES same cell, English | Grade |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | 27.4% → 49.8% | n/a (English model) | 49.4% → 64.0% | 35.8% → 35.8% | certified |
| bge-small-en-v1.5 | 25.3% → 52.3% | n/a (English model) | 47.0% → 66.9% | 36.6% → 37.9% | certified |
| gte-small | 27.9% → 46.9% | n/a (English model) | 53.3% → 63.4% | 33.3% → 35.1% | certified |
| paraphrase-multilingual-MiniLM-L12-v2 | 31.6% → 52.2% | 28.9% → 43.4% | 56.4% → 67.7% | 35.4% → 37.8% | certified-multilingual |
| LaBSE | 18.0% → 54.6% | 16.7% → 49.5% | 43.8% → 67.3% | 32.8% → 36.5% | certified-multilingual |
| multilingual-e5-base | 49.6% → 60.2% | 48.3% → 57.3% | 69.2% → 74.5% | 52.8% → 53.8% | certified-multilingual |
| bge-base-en-v1.5 | 28.0% → 53.8% | n/a (English model) | 47.2% → 69.0% | 41.1% → 42.5% | certified |
<!-- /table -->

### 6.1 The migration hub on real retrieval

Sentence matching on FLORES is an easy test of migration. The use that matters is retrieval: an
index built with one model, queried with another, without re-embedding the corpus. We pre-registered
this test (D-060) on two public sets never used in the project, ArguAna (8,674 documents, 1,406
queries) and SciDocs (25,657 documents, 1,000 queries), with the anchor holding the index and each
of the 7 v1.2 models as the new query model. The claim "switch query models without re-indexing"
needed, on each set, hub nDCG@10 ≥ 0.90 × re-embedding and hub ≥ a pairwise ridge map − 1 point.

<!-- table:retrieval -->
| Condition (nDCG@10, mean of 7 query models) | ArguAna | SciDocs |
|---|---|---|
| re-embed documents and queries with the new model | 0.502 | 0.171 |
| old index, old query model (anchor, raw) | 0.416 | 0.145 |
| hub ceiling: anchor on both sides, through s1 | 0.455 | 0.135 |
| **hub**: anchor documents in s1, new-model queries via v1.2 adapter | **0.300** | **0.054** |
| pairwise ridge map into the anchor's raw space | 0.105 | 0.005 |
| *lead:* same ridge map, scored in s1 | 0.184 | 0.031 |
| hub retention (hub / re-embed, mean of per-model ratios) | 0.61 | 0.37 |
| rule (a) retention ≥ 0.90 / (b) hub ≥ pairwise − 1 pt | fail / pass | fail / pass |
<!-- /table -->

**The claim is not supported on either set.** The hub keeps 61% of re-embedding quality on ArguAna
(per model 50–89%; best multilingual-e5-base, which shares the anchor's family) and 37% on SciDocs
(23–74%). It beats a pairwise ridge map by a wide margin on both, so N adapters are better than N²
linear maps here, but neither is close to re-embedding. Our predictions (retention 0.80–0.95; hub
within ±2 points of the pairwise map) were both wrong.

**Where the loss is.** Not in the canonical space: the anchor scored against itself through s1
matches or beats its own raw index (0.455 vs 0.416 on ArguAna; 0.135 vs 0.145 on SciDocs; predicted
0.90–0.98 of the raw index, held on SciDocs, exceeded on ArguAna). The loss is the adapter: trained
on sentences and short commands, it maps long arguments and paper titles from another model poorly.
Two exploratory leads point the same way: the pairwise map loses much of its gap when scored in s1
(0.184 vs 0.105 on ArguAna), so part of its weakness is the anisotropic raw space; and on the five
models with both, the nonlinear v1.2 adapter beats the linear v1 adapter (0.275 vs 0.223 on
ArguAna). Adapters fitted on in-domain text are tested in §6.3.

### 6.2 More training data: adapter set v1.3

The v1.3 set (D-056) is the v1.2 recipe with 400k sentence pairs per model and every MASSIVE-train
command (all 12 languages for multilingual models), trained on the GPU and re-certified on CPU with
the same held-out data as v1.2:

<!-- table:v13 -->
| Model | FLORES same cell, English | FLORES same cell, 12 languages | Commands, same cell, English | Commands, same region, English | Grade |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | 35.8% → 42.2% | 8.7% → 11.9% | 49.8% → 47.8% | 64.0% → 62.6% | certified |
| bge-small-en-v1.5 | 37.9% → 48.1% | 9.8% → 14.2% | 52.3% → 50.6% | 66.9% → 66.4% | certified |
| gte-small | 35.1% → 43.8% | 9.2% → 12.8% | 46.9% → 49.9% | 63.4% → 63.8% | certified |
| paraphrase-multilingual-MiniLM-L12-v2 | 37.8% → 40.2% | 33.7% → 35.8% | 52.2% → 52.1% | 67.7% → 65.3% | certified-multilingual |
| LaBSE | 36.5% → 43.8% | 34.0% → 39.6% | 54.6% → 53.9% | 67.3% → 65.1% | certified-multilingual |
| multilingual-e5-base | 53.8% → 60.5% | 50.7% → 55.2% | 60.2% → 64.0% | 74.5% → 74.9% | certified-multilingual |
| bge-base-en-v1.5 | 42.5% → 48.2% | 12.5% → 16.6% | 53.8% → 52.8% | 69.0% → 68.0% | certified |
<!-- /table -->

Mean over 7 models: FLORES same cell English +6.8 points, 12 languages +3.9; commands +0.2 (same
cell) and −1.0 (same region, inside the pre-registered 1.0-point limit); no grade drops. It met its
rule and became the default (D-061). More data still helps sentences; commands have plateaued.

### 6.3 Adapters fitted on the user's documents

The realistic product step after §6.1 is to embed a small sample of one's own corpus with the new
model and fine-tune its adapter on it. D-062 pre-registered this on six NanoBEIR sets no run had
used (Touche2020, ClimateFEVER, FEVER, HotpotQA, NQ, DBPedia; 30.3k documents, 299 queries).
Every weight of the v1.3 adapter is fine-tuned on 1,000 sampled documents (pairs: new-model vector,
anchor vector in s1) plus 1,000 general pairs as replay. Queries and relevance labels are never
used for fitting. Two replicates re-draw the sample and the training seed. The rule is the bar of
§6.1: pooled retention ≥ 0.90 and every set ≥ 0.80, on both replicates.

<!-- table:indomain -->
| Condition (nDCG@10, mean of 7 query models) | touche2020 | climatefever | fever | hotpotqa | nq | dbpedia | Pooled |
|---|---|---|---|---|---|---|---|
| re-embed with the new model | 0.425 | 0.277 | 0.777 | 0.679 | 0.544 | 0.536 | 0.540 |
| old index, old query model (anchor, raw) | 0.333 | 0.314 | 0.849 | 0.750 | 0.566 | 0.512 | 0.554 |
| hub ceiling: anchor on both sides, through s1 | 0.350 | 0.267 | 0.770 | 0.709 | 0.530 | 0.577 | 0.534 |
| hub, zero-shot v1.3 adapter | 0.215 | 0.159 | 0.371 | 0.352 | 0.278 | 0.323 | 0.283 |
| **hub, in-domain adapter (1,000 documents), replicate 0** | 0.284 | 0.191 | 0.446 | 0.390 | 0.311 | 0.358 | **0.330** |
| **hub, in-domain adapter (1,000 documents), replicate 1** | 0.283 | 0.195 | 0.431 | 0.385 | 0.299 | 0.358 | **0.325** |
| *lead:* in-domain adapter, 250 documents (seed 0) | 0.271 | 0.191 | 0.408 | 0.364 | 0.294 | 0.332 | 0.310 |
| *lead:* in-domain adapter, 4,000 documents (seed 0) | 0.296 | 0.213 | 0.485 | 0.410 | 0.347 | 0.391 | 0.357 |
| *lead:* ridge map fitted on the 1,000 in-domain pairs only | 0.270 | 0.231 | 0.452 | 0.350 | 0.344 | 0.404 | 0.342 |
| retention, replicate 0 (in-domain hub / re-embed) | 0.67 | 0.69 | 0.57 | 0.57 | 0.57 | 0.67 | 0.61 |
| retention, replicate 1 (in-domain hub / re-embed) | 0.67 | 0.70 | 0.55 | 0.57 | 0.55 | 0.67 | 0.60 |
| rule (a) pooled ≥ 0.90 / (b) every set ≥ 0.80, both replicates |  |  |  |  |  |  | fail / fail |
<!-- /table -->

**The claim is not supported.** Retention is 0.61 and 0.60 (every set 0.55–0.70). Fine-tuning
helps on both replicates (+4.2 to +4.7 nDCG points over zero-shot v1.3), but it closes a fifth of
the gap. Unlike ArguAna, the anchor is not the limit here: its own index (0.554) is as good as
re-embedding (0.540), and the canonical space costs two points (0.534). The adapter keeps 61–62% of
that ceiling (pre-registered bar 0.95, predicted 0.88–0.95). Four of the seven predictions were
falsified (a fifth depends on an unstated unit), including the zero-shot level (predicted 0.70–0.85, measured 0.52) and the worst set.
Two exploratory leads point at the training target rather than the data: 4,000 documents reach only
0.357 (retention 0.66), and a plain ridge map fitted on the same 1,000 pairs (0.342) beats the
fine-tuned nonlinear adapter. Regressing coordinates in s1 does not preserve the neighbour ranking
that retrieval needs. A ranking objective is the obvious next design; it needs a new pre-registration
and retrieval data this project has not used.

## 7. Beyond FLORES: six domains

FLORES sentences are formal, parallel and close to the Wikipedia fitting corpus. We therefore
evaluated on public, license-clean datasets far from it (Appendix B): multilingual voice-assistant
commands (MASSIVE, 59 intents, 14 languages, parallel), banking support queries (Banking77, 77
intents), Stack Exchange titles (technical Q&A, site labels), arXiv titles (science, 12 top-level
categories), product reviews in 13 Indian languages (IndicReviews, 15 categories, parallel) and code
(CodeSearchNet, six programming languages).

**7.1 Grouping.** V-measure (the MTEB clustering metric) and purity of Sphota's fixed groupings
(themes = first code block; regions = 32), next to k-means fitted on each dataset's own anchor
embeddings at the same number of groups (a reference that *sees the data*), at 32 groups, at the
true number of labels, and TF-IDF + k-means:

<!-- table:domains -->
| Domain | Lang. | n | Labels | Sphota themes: V / purity (groups) | k-means, same #groups: V / purity | Sphota regions: V | k-means 32: V | k-means true k: V | TF-IDF: V |
|---|---|---|---|---|---|---|---|---|---|
| Conversational (MASSIVE) | en | 2,974 | 59 | 0.530 / 51% (485) | 0.650 / 77% | 0.291 | 0.618 | 0.660 | 0.493 |
| Conversational (MASSIVE) | hi | 2,974 | 59 | 0.469 / 43% (407) | 0.617 / 70% | 0.237 | 0.515 | 0.583 | 0.363 |
| Conversational (MASSIVE) | ta | 2,974 | 59 | 0.401 / 35% (312) | 0.576 / 62% | 0.194 | 0.417 | 0.468 | 0.367 |
| Customer support (Banking77) | en | 3,080 | 77 | 0.428 / 23% (166) | 0.738 / 67% | 0.161 | 0.593 | 0.706 | 0.591 |
| Technical Q&A (Stack Exchange) | en | 5,000 | 20 | 0.422 / 54% (578) | 0.513 / 78% | 0.210 | 0.607 | 0.570 | 0.132 |
| Science (arXiv titles) | en | 5,000 | 12 | 0.210 / 46% (235) | 0.272 / 64% | 0.110 | 0.309 | 0.302 | 0.063 |
| Product reviews (IndicReviews) | hi | 1,000 | 15 | 0.404 / 63% (196) | 0.478 / 78% | 0.246 | 0.463 | 0.448 | 0.159 |
| Product reviews (IndicReviews) | ta | 1,000 | 15 | 0.378 / 60% (204) | 0.441 / 72% | 0.247 | 0.382 | 0.368 | 0.168 |
| Product reviews (IndicReviews) | bn | 1,000 | 15 | 0.412 / 64% (211) | 0.465 / 76% | 0.266 | 0.433 | 0.414 | 0.152 |
<!-- /table -->

Sphota's frozen themes are a competitive zero-setup grouping: close to per-dataset k-means on
science, reviews and technical Q&A, and far above keyword clustering there. The cost of freezing is
largest on short commands and on banking, a narrow domain whose 77 intents fall into relatively few
general-purpose cells. Regions are too coarse for these label sets. In exchange, theme codes are
identical across runs and files, which per-dataset clustering cannot offer; a per-file refinement
step on top of the stable codes is the natural product answer.

**7.2 Cross-lingual agreement on real text.** Share of parallel items whose translation lands in
the same theme or region as the pivot language:

<!-- table:xling -->
| Data (pivot) | Language | Same theme | Same region |
|---|---|---|---|
| MASSIVE (English) | hi | 36.0% | 47.2% |
| MASSIVE (English) | ta | 25.1% | 38.5% |
| MASSIVE (English) | te | 25.2% | 35.9% |
| MASSIVE (English) | kn | 27.3% | 38.4% |
| MASSIVE (English) | ml | 31.5% | 43.4% |
| MASSIVE (English) | bn | 28.3% | 37.8% |
| MASSIVE (English) | ur | 29.4% | 42.4% |
| MASSIVE (English) | es | 45.6% | 56.1% |
| MASSIVE (English) | fr | 44.9% | 54.1% |
| MASSIVE (English) | de | 41.5% | 52.5% |
| MASSIVE (English) | zh-CN | 31.9% | 50.1% |
| MASSIVE (English) | ar | 30.7% | 44.4% |
| MASSIVE (English) | ru | 42.0% | 51.8% |
| IndicReviews (Hindi) | bn | 46.0% | 70.5% |
| IndicReviews (Hindi) | mr | 45.9% | 71.8% |
| IndicReviews (Hindi) | te | 44.1% | 69.4% |
| IndicReviews (Hindi) | ta | 38.9% | 68.7% |
| IndicReviews (Hindi) | ur | 46.0% | 72.0% |
| IndicReviews (Hindi) | gu | 46.1% | 69.6% |
| IndicReviews (Hindi) | kn | 44.5% | 70.8% |
| IndicReviews (Hindi) | or | 42.2% | 68.6% |
| IndicReviews (Hindi) | ml | 45.9% | 72.8% |
| IndicReviews (Hindi) | pa | 45.4% | 70.3% |
| IndicReviews (Hindi) | as | 35.8% | 63.1% |
| IndicReviews (Hindi) | bd | 9.6% | 47.5% |
<!-- /table -->

Real, short, informal commands are much harder than FLORES: the same command shares the English
region 36–56% of the time (FLORES: ~72%). Longer review sentences hold up better (63–73% against
Hindi). Bodo, which the anchor does not cover, fails.

**7.3 Cross-model agreement on real text.** Multilingual MiniLM through its adapters versus the
anchor, on MASSIVE:

<!-- table:xmodel -->
| MASSIVE language | Adapter | Same theme as anchor | Same region as anchor |
|---|---|---|---|
| en | v1 | 17.2% | 51.1% |
| en | v1.1 | 31.6% | 56.4% |
| hi | v1 | 15.1% | 43.7% |
| hi | v1.1 | 28.3% | 51.9% |
<!-- /table -->

The nonlinear adapters' gain carries over to real data (about twice the same-theme agreement).

**7.4 Code.** A docstring and its function (docstrings stripped from the code in this benchmark):

<!-- table:code -->
| Language | n | Doc and code: same theme | same region | Retrieval R@1 / R@10, raw anchor | canonical space |
|---|---|---|---|---|---|
| python | 1000 | 54.5% | 87.3% | 71.0% / 93.8% | 68.8% / 93.0% |
| java | 1000 | 50.2% | 95.7% | 56.5% / 89.6% | 53.0% / 84.9% |
| javascript | 1000 | 35.8% | 76.7% | 51.5% / 75.2% | 50.5% / 76.1% |
| go | 1000 | 50.5% | 89.2% | 68.9% / 92.8% | 67.8% / 92.4% |
| php | 1000 | 33.5% | 84.9% | 61.1% / 88.6% | 58.5% / 85.4% |
| ruby | 1000 | 40.3% | 83.0% | 59.7% / 85.9% | 57.6% / 83.7% |
<!-- /table -->

A text-trained anchor places code and its description in the same coarse region 77–96% of the time,
and the canonical projection costs only 0–5 points of docstring→code recall@10 against raw anchor
vectors (the candidate pool is the 1000 sampled pairs per language).

## 8. Per-file refinement: six pre-registered rounds

Frozen themes are stable but generic; one file is often narrow (all banking support) or mixed
(the same complaint in four languages). We therefore studied *per-file refinement*: groups fitted
to one file, each tied to a stable theme code, with every message's own code unchanged. Before
building anything we fixed four targets (D-033): **R1** grouping quality within 0.05 V-measure of
k-means that is *told the true number of labels* (or uses our number of groups, whichever is
better), on every dataset; **R2** determinism (row order cannot change the groups; ARI ≥ 0.95);
**R3** in files mixing two languages, translations share a refined group at least as often as they
share a fixed theme; **R4** ≤ 2 s for 3,000 messages.

**Protocol.** Each dataset was split once into dev (30%) and test (70%). Candidates were chosen on
dev only, and each round evaluated **only the dev winner, once, on data no method had touched**:
round 1 on the test splits, rounds 2–6 on new confirmation sets (more MASSIVE languages, the
MASSIVE validation split, new Stack Exchange and arXiv splits, MasakhaNEWS train, FLORES devtest).
Every amendment was committed before the run it affected, and a pipeline smoke test that
accidentally reported test numbers was disclosed (D-034). 95% bootstrap intervals accompany each
headline number in the result files.

<!-- table:refine -->
| Round | Winner (chosen on dev) | Fresh test data | R1 quality | R2 stable | R3 mixed languages | R4 speed |
|---|---|---|---|---|---|---|
| 1 | M3_auto+centre | test splits (22 sets) | 15/22 | fail | 5/8 | pass |
| 2 | M4_kmeans+centre | confirmation set 1 | 16/25 | pass | 7/7 | pass |
| 3 | M4_kmeans_2sqrt+centre | set 2 (13 new MASSIVE languages) | 12/16 | pass | 1/4 | pass |
| 4 | M4_kmeans_2sqrt[canonical,script] | set 3 (24 more languages) | 26/27 | pass | 2/6 | pass |
| 5 | M4_kmeans_2sqrt[raw,language_masked] | set 4 (MASSIVE validation) | 15/16 | pass | 9/9 | pass |
| 6 | M4_kmeans_2sqrt[raw,language_masked] | set 5 (Stack Exchange, arXiv, MasakhaNEWS train, FLORES) | 18/26 | pass | 11/12 | pass |
<!-- /table -->

Each round fixed the failure the previous one exposed: an ordering bug (R2), a silhouette rule
that picked too few groups (R1), script-based language correction that cannot tell English from
Italian (R3; replaced by a 51-language identifier trained on MASSIVE *train*, 94% accurate), and a
dev set that lacked same-script pairs and so could not see that failure (a methodological lesson:
the dev set must contain the failure mode being fixed). **The final method does not meet the
bar** (round 6: R1 18/26, R3 11/12). The residual R1 failure is structural: the reference may use
the true number of labels, and no label-free rule fits both fine label sets (59–77 intents) and
coarse, well-separated ones (12–17 Stack Exchange sites, 7 news topics).

Against what users had before (the fixed themes), the refined groups win on 38 of 42 fresh sets
(mean V-measure gain +0.05 to +0.10; Banking77 0.42 → 0.69–0.74), keep translations together about
twice as often, run in 0.1 s, and lose only on four languages the anchor barely knows (−0.01 to
−0.02). We ship them as the default for files of ≥ 200 messages, in the library and in the browser
(a TypeScript port that agrees exactly with the Python implementation on the same vectors).

## 9. Indian languages

FLORES-200 devtest for 19 Indian languages against English (frozen s1 space):

<!-- table:indic -->
| Language | Region = English | Agreement when both confident | First block = English | Retrieval@1 | Top-region share |
|---|---|---|---|---|---|
| English (reference) | | | | | 36.1% |
| Hindi | 76.4% | 92.2% | 52.7% | 99.9% | 39.8% |
| Bengali | 71.9% | 89.1% | 47.3% | 100.0% | 41.0% |
| Marathi | 72.4% | 89.5% | 48.2% | 99.5% | 39.7% |
| Telugu | 71.3% | 90.1% | 44.7% | 99.6% | 37.5% |
| Tamil | 73.1% | 90.4% | 45.0% | 99.3% | 39.3% |
| Urdu | 72.0% | 88.3% | 45.1% | 99.5% | 42.1% |
| Gujarati | 71.8% | 87.8% | 46.5% | 99.6% | 39.7% |
| Kannada | 73.7% | 90.7% | 50.3% | 99.2% | 39.9% |
| Odia | 72.0% | 86.8% | 45.1% | 99.4% | 40.8% |
| Malayalam | 72.4% | 91.1% | 47.8% | 99.7% | 37.6% |
| Punjabi | 70.2% | 87.5% | 43.3% | 99.1% | 38.6% |
| Assamese | 67.4% | 82.7% | 37.0% | 97.9% | 45.1% |
| Maithili | 71.0% | 89.2% | 46.2% | 99.8% | 43.5% |
| Nepali | 71.2% | 89.7% | 47.0% | 99.2% | 40.8% |
| Sindhi | 62.5% | 78.7% | 34.8% | 98.3% | 47.8% |
| Sanskrit | 63.2% | 82.2% | 34.1% | 95.7% | 52.3% |
| Kashmiri (Arabic) | 61.1% | 77.9% | 30.4% | 91.7% | 49.3% |
| Manipuri (Bengali script) | 45.4% | 55.6% | 15.8% | 62.0% | 68.6% |
| Santali (Ol Chiki) | 36.1% | 34.9% | 1.0% | 2.6% | 97.5% |
<!-- /table -->

Thirteen languages work well (87–92% region agreement when both codes are confident, retrieval@1
≥ 99%), four partly. Manipuri (Bengali script) and Santali (Ol Chiki) fail. Santali is *confidently
wrong*: 94% of its sentences get region confidence ≥ 0.7 while 97.5% land in a single region, so
calibrated confidence does not protect users on scripts the anchor never saw. The library therefore
warns on Ol Chiki and Meetei Mayek input.

## 10. Why fine-grained universal codes fail

Three effects compound. (1) **Boundary mass:** equivalent texts are small clouds, not points; the
fraction of clouds cut by some cell boundary rises with the number of cells. (2) **Adapter error:**
each adapter adds its own displacement, which at fine granularity exceeds the cell radius. §6 shows
this term is partly reducible: nonlinear adapters halve the gap at 256 cells. (3) **Residual
language signal:** at fine granularity k-means can profitably spend cells on language. Confidence
and alternates make (1) visible but do not remove it. A code can be calibrated and honest about its
uncertainty and still not be universal.

## 11. What works, and practical lessons

**Coarse regions and themes.** A frozen first code block is a stable grouping key for analytics
(SQL `GROUP BY`, dashboards, trends over time), routing and cache keys, with finer levels as
optional detail carrying explicit confidence.

**Migration through stored canonical vectors.** Documents indexed with model X through its adapter
and queried with the anchor reach recall@10 of 96.5–99.1% (ridge) and ~100% (v1.1) on FLORES,
versus 100% for re-embedding; codes alone give 10–28%. On real retrieval (§6.1) the same hub keeps
only 37–61% of re-embedding nDCG@10, and 60–61% after fine-tuning on 1,000 in-domain documents
(§6.3), so it is a fallback while re-embedding runs, not a replacement for it. The loss is in the
adapters, not the space.

**Lesson 1: labels from a general corpus mislead out of domain.** Cell names generated from
Wikipedia members describe everyday text badly ("my order hasn't arrived" → *Kali Yuga Tenets and
Authors*; "Messi scored twice in the final" → *Golf Championships*, at L1 confidence 0.79). Hiding
labels below a confidence threshold left 7 of 48 support messages labelled, and those 7 were still
wrong. Naming each group by its most confident member *from the user's own data* works better.

**Lesson 2: machine-translated labels need a semantic check.** Script and length filters miss
fluent nonsense (Bengali *Automotive Innovations* → "Unique Violence"). A ranking test (the
translated name or its back-translation must point to its own label among all labels) removed 30 of
~550 names across 11 languages.

**Lesson 3: releasing open ML artifacts safely.** Pin every downloaded model to a hub commit and
verify file hashes (a silently updated model changes "frozen" codes); never load pickles or remote
model code; serve browser runtimes from the site itself (our in-browser encoder's library fetched a
development build of its runtime from a CDN until a Content Security Policy caught it); build wheels
in an isolated job with hash-pinned tools and refuse any wheel that is not byte-identical to the
tracked source (the 2026 compromises of a widely used Python package shipped a `.pth` startup hook);
publish with provenance attestations and no stored tokens.

## 12. Limitations

Most experiments are CPU-scale (≤ 80k fitting sentences, 12 languages); three GPU runs reached
~450k sentences. Baselines at equal bits (§5.5) use one evaluation set already used for design. Model
migration on retrieval (§6.1, §6.3) is measured on eight English sets of at most ~50 queries each,
at small scale; in-domain adapters were tried with one training target (coordinate regression). Capacity (§5.5) is
interpolated between measured sizes and is a summary, not a test. The only gate pass (§5.3) is at
exactly 256 cells with one heavy anchor (bge-m3,
568M parameters), and it did not replicate on unused data (§5.3.1). No unused parallel evaluation set
remains in reserve for the next confirmation. Run 3's result file was
reconstructed from the run log after a notebook error; every reported number was printed there. Region
and cell labels are machine-generated and not natively reviewed. The six domains are English-heavy
outside MASSIVE and IndicReviews; IndicReviews is machine- or human-translated parallel text whose
translation process we did not audit. Per-dataset k-means is a reference, not a ceiling; stronger
clustering (e.g. HDBSCAN) was not tried. FLORES dev was used to fit the space, so no FLORES-derived
dataset (e.g. SIB-200) appears in §7. The refinement study spent six evaluation rounds on related
benchmark families; although every round used items no method had seen, the method was adapted
between rounds, so later rounds are less independent than the first. The language identifier is
trained on MASSIVE train, a sibling of the MASSIVE test and validation sets used for evaluation.

## 13. Conclusion

Can meaning have universal coordinates? With today's small multilingual encoders, our pre-registered
answer is **no**: the frozen release and every build in two GPU runs fail a fixed, held-out gate at
≥ 256 cells. The failure was not a wall. Most of it was the linear adapter, and a third run with a
strong anchor (bge-m3) and nonlinear adapters passed at 256 cells on both replicates, narrowly, and
**did not replicate on unused data**: there, agreement between models sits at the 60% bar. At 512
cells and beyond, and with a smaller anchor, it fails. At coarse resolution the answer is a qualified
**yes**, with an important caveat measured here for the first time on real text: short informal
messages agree across languages far less often than parallel benchmarks suggest. Two levers we
measured move these numbers, each with a price: teaching the space short parallel text (a 30-point
gain for short commands, paid for by language collapse elsewhere at fine granularity), and fitting
groups per file (better than frozen themes on 38 of 42 fresh sets, but short of an oracle that
knows how many categories the user has in mind). We recommend that
work on semantic IDs and shared meaning spaces report held-out, cross-language and cross-model
agreement *as a function of granularity*, together with language collapse, evaluate on real text
outside the fitting distribution, and fix the bar before running.

## Appendix A. Reproducibility

Every table is generated from `bench/results/*.json` by `scripts/paper_tables.py`; the PDF and LaTeX
are built by `scripts/build_paper.py`. Commands (all accept `--scale {tiny,small,full}`):

| Section | Command | Result file |
|---|---|---|
| §5.1 sweep | `python -m sphota.build.gate sweep --scale small` | `l1-sweep.json`, `anchor-check.json` |
| §5.3 GPU gate (runs 1–2) | `bash scripts/gpu_build_v2.sh --scale medium` | `v2-gate-medium-*.json` |
| §5.3 GPU run 3 | `notebooks/kaggle_gpu_gate.ipynb` (`python -m sphota.build.gate v3sweep --scale medium`) | `v3-sweep-medium-*.json` |
| §5.3.1 GPU run 4 (confirmation) | `notebooks/kaggle_gpu_gate.ipynb` (`python -m sphota.build.gate v3sweep --scale medium --grid confirm4`) | `v4-confirm-medium-bge-m3.json`, `v4-improve-medium-bge-m3.json` |
| §5.5 capacity | `python scripts/capacity.py` | `capacity.json` |
| §5.5 baselines | `python -m sphota.build.baselines --scale small` | `baselines-small.json` |
| §6.2 v1.3 | `python -m sphota.build.adapters_v11 --scale medium --set v1.3` (GPU), then `--scale small --set v1.3 --certify-only` | `adapters-v1.3-medium.json`, `adapters-v1.3-small.json` |
| §6.1 retrieval | `python -m sphota.build.retrieval --scale small` (`--leads` for the leads) | `retrieval-small.json`, `retrieval-leads-small.json` |
| §6.3 in-domain adapters | `python -m sphota.build.indomain --scale small` | `indomain-small.json` |
| §6 adapters | `python -m sphota.build.adapter_study --scale small` | `adapter-study-small.json` |
| §6 v1.1 | `python -m sphota.build.adapters_v11 --scale small` | `adapters-v1.1-small.json` |
| §6 v1.2 | `python -m sphota.build.adapters_v11 --scale small --set v1.2` | `adapters-v1.2-small.json` |
| §7 domains | `python -m sphota.build.domains --scale small` | `domains-small.json` |
| §9 Indian languages | `python -m sphota.build.indic --scale small` | `indic-small.json` |
| §5.4 short text | `python -m sphota.build.gate v2mini --scale small --sizes 32 256 1024 [--extra-parallel massive --extra-n N]` | `shorttext-*.json` |
| §8 refinement | `python -m sphota.build.refine_study --scale small [--round 2..6]` | `refine-study-small.json`, `refine-round*-small.json` |

Code and artifacts: Apache-2.0. Decisions and their rationale: `DECISIONS.md` (D-015 – D-057).

## Appendix C. Research protocol and timeline

All bars, splits, candidate sets and selection rules were committed to `DECISIONS.md` before the
runs they govern; the git history timestamps each entry before its result file. Decision gate:
D-017/D-018 (fixed before any v2 run), D-022 (result). GPU run 2: D-035 (pre-registered, with a
seed-confirmation rule for any pass). GPU run 3: D-049/D-050 (design and primary), D-051 (premortem
amendments, before the run), D-054 (result). Adapter set v1.2: D-052 (rule), D-053 (result). Refinement: D-033 (targets, protocol), D-034 (amendment and
smoke-run disclosure), D-036 – D-041 (rounds 1–6 and the final verdict), D-042 (shipped
implementation; post-hoc implementation check, not a selection step). Short-text experiments
(exploratory): D-043, D-044, including a prediction for GPU run 2 written before its result.
Six evaluation rounds on fresh data were spent; the full sequence is reported, not the best round.

## Appendix B. Datasets and licenses

| Data | Use | License |
|---|---|---|
| FLORES-200 (NLLB Team, 2022) | fitting (dev), gate and adapter tests (devtest) | CC-BY-SA-4.0 |
| Wikipedia 2023-11-01 sample | fitting | CC-BY-SA-4.0 |
| Tatoeba | fitting (translation scatter) | CC-BY-2.0 FR |
| MASSIVE (FitzGerald et al., 2023), via MTEB | §7 conversational | CC-BY-4.0 |
| Banking77 (Casanueva et al., 2020) | §7 customer support | CC-BY-4.0 |
| Stack Exchange titles (Geigle et al., 2021), via MTEB | §7 technical Q&A | CC-BY-SA (Stack Exchange) |
| arXiv titles, via MTEB | §7 science | CC0-1.0 |
| IndicReviews (IndicXTREME), via MTEB | §7 reviews | CC0-1.0 |
| CodeSearchNet (Husain et al., 2019), via MTEB | §7 code | MIT |
| MASSIVE train / validation splits | §5.4 fitting (train), §8 confirmation (validation), language identifier (train) | CC-BY-4.0 |
| MasakhaNEWS (Adelani et al., 2023): MTEB test + original train | §8 | AFL-3.0 |
| ArguAna, SciDocs (BEIR), via MTEB | §6.1 retrieval | CC-BY-SA-4.0 |
| NanoBEIR Touche2020, ClimateFEVER, FEVER, HotpotQA, NQ, DBPedia, via MTEB | §6.3 retrieval | CC-BY-4.0 (sources CC BY / CC BY-SA) |

## References

Casanueva et al. Efficient Intent Detection with Dual Sentence Encoders (Banking77), NLP4ConvAI 2020 ·
Chen et al. BGE M3, 2024 · Doddapaneni et al. Towards Leaving No Indic Language Behind (IndicXTREME),
ACL 2023 · Duquenne et al. SONAR, 2023 · Feng et al. LaBSE, ACL 2022 · FitzGerald et al. MASSIVE,
ACL 2023 · Geigle et al. TWEAC, 2021 · Grootendorst. BERTopic, 2022 · Huh et al. The Platonic
Representation Hypothesis, ICML 2024 · Husain et al. CodeSearchNet Challenge, 2019 · Jha et al.
Harnessing the Universal Geometry of Embeddings, arXiv:2505.12540, 2025 · LCM team. Large Concept
Models, 2024 · Lee et al. RQ-VAE, CVPR 2022 · Muennighoff et al. MTEB, EACL 2023 · NLLB Team.
FLORES-200, 2022 · Rajput et al. TIGER, NeurIPS 2023 · Singh et al. Semantic IDs for ranking, 2024 ·
Tay et al. DSI, NeurIPS 2022 · Wang et al. Multilingual E5, 2024 · Zeghidour et al. SoundStream, 2021 ·
Bhartrhari, Vakyapadiya · Bansal et al. Revisiting Model Stitching, NeurIPS 2021 · Charikar.
Similarity Estimation Techniques from Rounding Algorithms, STOC 2002 · Dwork et al. The Reusable
Holdout, Science 2015 · Jégou et al. Product Quantization for Nearest Neighbor Search, TPAMI 2011 ·
Morris et al. Text Embeddings Reveal (Almost) As Much As Text, EMNLP 2023 · Shen et al. Towards
Backward-Compatible Representation Learning, CVPR 2020.
