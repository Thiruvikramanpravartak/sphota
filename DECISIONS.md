# Decision log

Each entry: decision, alternatives, why. Numbers refer to files in `bench/results/`.

## D-001 Branch
**Decision:** develop and push on `claude/eloquent-johnson-kla3lt` (the session's designated
branch) instead of `build/v1` named in the brief; one draft PR (#1) tracks the work.
**Why:** the execution environment only permits pushing to the designated branch.
**Alternative:** `build/v1`; can be created from this branch with one command
(`git push origin claude/eloquent-johnson-kla3lt:build/v1`).

## D-002 Data sources
**Decision:** FLORES-200 via `mteb/flores` (ungated parquet mirror, CC-BY-SA-4.0), SIB-200
topic labels, Tatoeba via `mteb/tatoeba-bitext-mining` (CC-BY-2.0), STS-B paraphrase pairs,
Wikipedia 20231101 (random row groups of random shards, ≤3 sentences per article).
**Rejected:** Samanantar (CC-BY-NC-4.0 on the Hub), PAWS-X (custom terms), OPUS-100 (license
unknown), `facebook/flores` (gated script dataset).

## D-003 Anchor model: `intfloat/multilingual-e5-small`
**Bake-off (tiny scale, 6 languages, K=256/64/64/64, D=128, FLORES devtest en↔x agreement):**

| Anchor | L1 agree (aligned, rkm) | L2 | CPU sent/s | ONNX size | License |
|---|---|---|---|---|---|
| multilingual-e5-small | 0.617 (0.639 at D=384) | 0.355 | 160 | 470 MB fp32 / 118 MB int8 | MIT |
| paraphrase-multilingual-MiniLM-L12-v2 | 0.619 | 0.386 | ~170 | 470 MB | Apache-2.0 |
| LaBSE | 0.666 | 0.435 | ~45 | 1.9 GB | Apache-2.0 |
| bge-m3 | not completed (encoding the tiny set at 8–15 sent/s exceeded the CPU budget) | | 8–15 | 2.2 GB | MIT |

**Decision:** e5-small. It is within a few points of LaBSE on cross-lingual agreement, ~4×
faster on CPU, has an official fp32 ONNX export (bit-exact with PyTorch: max abs diff 7e-8)
and an int8 export, and runs in the browser via transformers.js; that makes the reference
encoder identical in Python and in the Meaning Atlas, with no adapter error for the default
path. It is also stronger on topical structure than LaBSE (SIB-200 topic NMI 0.50 vs 0.48)
and paraphrase-MiniLM (0.43).
**Alternatives:** LaBSE (best alignment but 4× slower and 1.9 GB, which breaks the 60-second
quick start and the browser demo); bge-m3 (strongest model overall but 568M params, ~10
sentences/s on 4 CPU cores). Both remain available as adapters and are the natural anchor
for a GPU `full`-scale s2.

## D-004 Canonical space: PCA + meaning-LDA alignment, D = 256
**Measured (small scale, 12 languages, K1=4096):** L1 cross-lingual agreement 0.341 with
PCA-whitening vs 0.462 with meaning-LDA (+35% relative); L2 0.083 → 0.222. D = 384 gives
no gain over 256 at K1=1024 (0.549 vs 0.555), so D = 256 (smaller artifacts).
Tiny-scale sweeps: Wiener-style shrinkage of noisy directions and L2-renormalizing after
projection both hurt; lower regularization (0.01–0.05) is better than 0.1–0.5.
**Alternatives:** orthogonal Procrustes to an English pivot (needs a pivot language, does
not remove language-identity directions), contrastive fine-tuning of a projection head
(overfits ~800 meanings × 12 languages on CPU; revisit at full scale), language-mean
centering (needs language ID at encode time).

## D-005 Quantizer: residual k-means, sizes 4096/256/256/256
**Bake-off (tiny):** residual k-means (rkm) vs RQ with EMA + dead-code revival (rqema) vs
hierarchical k-means tree. rqema shows slightly higher raw agreement *only because it uses
fewer codes*: L1 perplexity 0.19–0.23 of K vs 0.29–0.37 for rkm (classic partial collapse even
with revival). The tree's deeper levels degenerate at our data scale (children of a cell with
~25 points), inflating L3/L4 "agreement" because most cells have a single child.
rkm: no collapse (small scale: 92% of 4096 L1 codes used on held-out Wikipedia, perplexity
0.53·K), compact codebooks (4096 + 3×256 centroids), and a simple frozen assignment rule.
**K1:** 4096 vs 1024 at small scale: L1 agreement 0.46 vs 0.55. We keep 4096 because L1
should name a *specific* topic area (the "corporate leadership" granularity), and precision
truncation + calibrated confidence handle uncertainty. Coarser grouping can always be added
on top (merging neighbouring L1 cells with the shipped neighbour table), but L1 cells cannot
be split later without a new space version.

## D-006 Code format
Crockford base32, widths 4/2/2/2 (20/10/10/10 bits), per-level affine permutation of indices
(`a·i + b mod 2^bits`). Makes codes look varied, and the sparse valid set rejects 85% of
single-symbol typos without a check symbol. Optional `s1:` version tag and `.X` mod-37
check symbol (depth folded in). **Alternative:** hex (4096 = 3 hex chars, 256 = 2), shorter
but no typo detection and conflicts with the requested base32.

## D-007 Confidence model
Softmax over the top-16 squared distances with a per-level temperature fitted by maximum
likelihood to predict a *held-out translation's* symbol (proper scoring rule ⇒ calibrated).
Cumulative confidence is the product across levels. **Alternatives:** raw margin
(uncalibrated), isotonic regression on margins (needs more held-out data), Monte-Carlo
noise (slower; used only for stable mode).

## D-008 Stable mode
Deterministic majority vote of nearest centroid under 32 fixed Gaussian perturbations of
scale σ (calibrated on held-out pairs), restricted to the 16 nearest centroids. Optional,
because codes in stable mode differ from default codes for near-boundary inputs.

## D-009 Labels: per-language c-TF-IDF keyphrases
Labels in each language are keyphrases from that language's members of the cell. No MT
model, no LLM (a 0.5B instruct model on CPU would take hours for 4096 + L2 cells and adds a
hallucination risk; recorded as a `full`-scale improvement).

## D-010 Packaging
Release artifacts ship *inside the wheel* (`src/sphota/data/v1`, a few MB) so parse /
distance / labels work offline with numpy only; only the encoder model downloads (from the
Hub, cached). Default encoder: fp32 ONNX of the anchor (reference); `SPHOTA_ENCODER=int8`
for a 4× smaller download.

## D-011 Adapter format
`.npz` with `A`, `b`, JSON `meta` (no pickles), checksummed in the registry. Linear ridge
maps by default (paired texts), optional single residual layer.

## D-012 Cross-model noise in the canonical space: tried, not adopted (negative result)
**Problem:** a linear adapter for all-MiniLM-L6-v2 agreed with the anchor at L1 on only 16.6% of
English test sentences (cosine fidelity 0.55; a 1-hidden-layer MLP reached 24.7%).
**Hypothesis:** the space is noise-whitened against e5's *own* translation scatter, so it
amplifies directions in which e5 is self-consistent but which other models do not encode.
**Experiment:** add the scatter of cross-fitted residuals of linear maps (reference model →
anchor) to `S_within` with weight λ (`fit_space(model_residuals=…)`), holding out bge-small.
At K1=1024 (scratch sweep): λ=1 raised the reference model's L1 agreement 0.196→0.274 and the
held-out model's 0.182→0.214 with unchanged cross-lingual agreement; λ≥3 traded cross-lingual
agreement away (0.533→0.317 at λ=10).
**At the real size (K1=4096, 3 reference models, λ=1):** no gain (MiniLM 0.167 vs 0.166,
bge-small 0.136) and cross-lingual L1 fell 0.462→0.450.
**Decision:** keep λ=0 (the original s1). The rebuild with λ=0 reproduced every golden code
bit-for-bit (reproducibility check). The machinery stays in `build/fit.py` for full-scale
work. Consequence: exact-code agreement across models is modest in s1; certification and the
migration use case are therefore defined on recall-oriented measures (top-3 L1 candidates,
L1 neighbourhood) plus exact agreement, and each adapter carries its own calibrated
confidence temperature so `min_confidence` remains honest (D-013).

## D-013 Realistic conformance thresholds and per-adapter calibration
Thresholds were first set by analogy (L1 ≥ 0.60), which no small open model reaches. They are
re-set from measurements of four models (see spec Part 8): certification requires the anchor's
L1 cell to be among the model's top-3 L1 candidates for a minimum share of English test
sentences and a minimum fidelity; exact agreement is reported, not gated. Each adapter stores a
`temperature_scale` fitted by maximum likelihood on held-out pairs, so confidence for adapted
models is wider (more truncation) instead of over-confident.

## D-014 Labels: LLM names + MarianMT, quality-gated per language
English names come from Qwen2.5-1.5B-Instruct (L1, 4096 cells) and Qwen2.5-0.5B-Instruct (L2,
4186 populated cells; 400 non-English outputs discarded). Translations via opus-mt. Manual spot
check: es/fr/de/pt/ru/zh good; hi/ta/bn mixed (some transliteration noise) — shipped, flagged as
machine-translated, with native c-TF-IDF keyphrases kept in `keywords.json`; **ja dropped**
(opus-mt-en-jap is Bible-domain and produced nonsense), Japanese falls back to English.
L2 labels are translated into hi, ta, bn, es, fr, zh only (CPU budget). Labels are informative
data and can be improved without an RFC (a human review drive is on the roadmap).

## D-015 Owner review: do not launch on the current pitch; label quality gate
Owner review concluded the build is a strong topic-code/analytics tool but does not yet support
"GPS for meaning" claims. Measured follow-up: only 26% of held-out sentences get L1 confidence
≥ 0.7 (81% in-sample), and a confident English code is matched by its translation 67% of the
time. Plan: (1) no publishing; (2) one decisive GPU experiment (full scale, bge-m3 anchor, more
parallel data, stronger alignment) with the bar set in advance (L1 translation agreement ≥ 80%
and cross-model ≥ 60% on the confident portion, plus adequate coverage); (3) if it fails,
position as multilingual topic analytics + routing/caching + vector-based migration.
Labels now pass `sphota.build.label_filter` (offensive/sensitive cells held for review,
wrong-script and degenerate labels removed; 69,642 of 71,440 kept). Native review still required.

## D-016 Portuguese coverage anomaly: language-identity cells (not a data bug)
Investigated the 4.5% (pt) vs 21–36% (others) share of held-out sentences with L1 confidence
≥ 0.7. Data, language tags (`por_Latn`), alignment (en→pt nearest neighbour 99.2%) and encoding
are correct. Cause: **52.8% of Portuguese test sentences fall into Portuguese-dominated L1 cells**
(80–96% Portuguese Wikipedia members; 5 cells hold 53% of pt test sentences) regardless of topic;
for every other language this share is ≤ 0.2% (`bench/results/language-collapse-small.json`).
The pt Wikipedia sample is unusually homogeneous (mean pairwise cosine 0.84 vs ~0.78; dominated
by "Campeonato"/list stubs), so k-means formed language cells and pt points sit between two of
them (median top-2 gap 11.9 vs 23–31). **Not fixed in s1**: fixing it means rebuilding the frozen
space and its labels; it goes into the full-scale run, which must (a) sample Wikipedia with
topic/length diversity per language, (b) report the language-collapse metric, and (c) treat any
language with > 5% of test sentences in own-language cells as a gate failure. Coverage excluding
Portuguese: 27.9% at τ = 0.7 (26.0% including it).

## D-017 Space v2 decision gate (fixed before any v2 run)
All four criteria are measured on **held-out** sentences (FLORES-200 devtest, 12 languages; never
used to fit the space, codebooks, calibration, labels or adapters). A v2 space may be launched as
"GPS for meaning" only if it passes **all four**; otherwise the product is positioned as
multilingual topic analytics + routing/caching + vector-based model migration.

| # | Criterion | Definition | Bar |
|---|---|---|---|
| 1 | Coverage | share of held-out sentences (all 12 languages) with top-level (L1) confidence ≥ 0.7 | ≥ 60% |
| 2 | Translation agreement | among en↔x pairs where the English code has L1 confidence ≥ 0.7, share with the same L1 code (mean over 11 languages) | ≥ 80% |
| 3 | Cross-model agreement | same English text, certified adapter vs anchor, same L1 code (mean over registry adapters) | ≥ 60% |
| 4 | Language collapse | for every language, share of its held-out sentences in L1 cells whose training members are ≥ 80% that language (English excluded) | ≤ 5% for every language |

Reference (s1, small): coverage 26.0%, translation 66.7%, cross-model 6–23% (exact), collapse 52.8%
(Portuguese) → FAIL on all four.

## D-018 CPU experiments against D-017, and a loophole in the gate
**L1 sweep** (v1 canonical vectors, re-clustered top level; `bench/results/l1-sweep.json`): stability is
bought with coarseness. 4096 cells: 29% coverage, 65% confident translation agreement, 16%
cross-model, 34% worst collapse (fails all four). 32 cells: 69% / 79.3% / 64.5% / 0% (passes 3 of
4; translation misses 80% by 0.7 pt).
**v2-mini** (diversified per-language sample: ≤ 40 sentences per title category, near-duplicates
removed, ≤ 8000 per language; same anchor; `bench/results/v2-mini-gate.json`): at 32 cells
63.9% / 78.8% / 62.3% / 0.1% (3 of 4), no better than re-clustering v1. Kept only as an
experimental build in `experiments/v2-mini/` (labels: c-TF-IDF + label filter); frozen v1 untouched.
At 4096 cells the diversified sample cuts the worst collapse only from 33.8% to 26.8% (still
Portuguese), so D-016's cause is partly the anchor itself (e5-small separates Portuguese), not just
the sample. **Anchor check** (`bench/results/anchor-check.json`, same 20k corpus): LaBSE vs e5-small
at 32 cells: coverage 66.5% vs 55.8%, confident translation 88.7% vs 84.2%, cross-model 53.0% vs
60.3%.
**Loophole:** the tiny-scale dry run of `scripts/gpu_build_v2.sh` "passed" all four criteria with
16 top-level cells and 6 languages. The gate can be passed by making the top level coarse enough,
which says nothing about "GPS for meaning". **Amendment (applies to any v2 claim):** the gate must
be met with **≥ 256 top-level cells**, on all 12 evaluation languages, with the cell count declared
before the run. Results at 32–64 cells support a *coarse topic* product, not a coordinate system.

## D-019 Atlas shows the 32 product regions, not its own 24 clusters

The Atlas used to colour the map by 24 agglomerative "continents" made only for the map, while the
product's coarse layer is the 32 regions in `sphota.regions` (R00..R31). The Atlas now colours each
L1 cell by the region of its centroid, opens on the 32-region overview, and names a typed
sentence's region in the browser (`atlas/public/data/regions.json`, mirroring `region_of`). The 2D
layout (t-SNE) is unchanged: `python -m sphota.build.atlas_data --regions-only` re-colours an
existing `map.json`. Regions are looser on the t-SNE layout than the old clusters (63% vs 75% of
5 nearest map neighbours share a group), so each region label sits at its densest cluster of cells,
not its mean position.

## D-020 "Analyze a file" groups by theme (first code block), not by region
The Atlas can now analyze a CSV/TSV/TXT/JSONL file in the browser (up to 3,000 rows). On the bundled
48-message multilingual support sample (`atlas/public/data/sample-feedback.csv`, 10 hand-tagged themes,
en/hi/ta/bn/es), grouping by the 32 regions gives 5 groups, purity 29%, with 60% of messages in one
region (R17); Tamil messages lean to R24 whatever the topic. Grouping by the first code block (L1 cell)
gives 22 groups, purity 83%, largest group 21%, and several groups hold the same complaint in 4–5
languages (payment failed: WJX1; late delivery: FN0K). Regions are fitted on general Wikipedia text, so
one domain falls into a few of them. Decision: the file report groups by theme (L1) by default, names
each theme by its most confident message from the file (the Wikipedia-derived L1 labels are misleading
out of domain), and keeps "32 regions" as a toggle. Follow-up: the same default for `sphota analyze`
on single-domain files, and merging near-duplicate themes.

## D-021 Indian-language coverage: measured, and two languages ruled out
`python -m sphota.build.indic --scale small` measures the frozen s1 space on FLORES-200 devtest
for 19 Indian languages against English (`bench/results/indic-small.json`, docs/benchmark.md).
13 languages work well (87–92% region agreement when both codes are confident, retrieval@1 ≥ 99%);
Assamese, Sindhi, Sanskrit and Kashmiri are partial (78–83%); Manipuri (Bengali script) and Santali
(Ol Chiki) fail. Santali is confidently wrong (94% "confident", 97.5% in one region), so confidence
alone does not protect users there; the docs say so explicitly. Region names were machine-translated
(OPUS-MT) into te, kn, ml, gu, or, as and ur and passed the label filter. Punjabi and Nepali were
dropped: opus-mt-en-inc ignores `>>pan<<`/`>>npi<<` and returned mixed Hindi/Bengali/Marathi
script, which the script check did not fully catch. Follow-ups done: the label filter now rejects labels
with letters from a second non-Latin script, and `encode` warns on Ol Chiki / Meetei Mayek input
(codes unchanged, frozen behaviour).
The new names go on a separate review sheet (`reports/region_names_review_more.csv`).

## D-022 GPU gate result (medium scale, Kaggle T4): FAIL. Positioning is final for v1
Full run (`bench/results/v2-gate-medium-*.json`, table in docs/benchmark.md): no anchor passes all
four D-017 bars at ≥ 256 regions. Best: bge-m3 at 256 regions, 3/4 (coverage 67.2%, confident
translation 88.0%, collapse 0.1%) with cross-model agreement 50.2% vs 60%; LaBSE at 256, 3/4 with
40.1%; e5-small fails everything (collapse 34–41% even with the diversified sample). Cross-model
agreement falls with every 4× refinement for every anchor (bge-m3: 50 → 38 → 25%). Decision, as
pre-registered: Sphota v1 stays "readable multilingual meaning codes for topic analytics, routing,
caching and model migration" (32 regions + themes + stored canonical vectors); fine codes are
within-model precision. No `s2` space is planned on this evidence; the frozen s1 space is unchanged.
What could change it: nonlinear or jointly-trained adapters (cross-model, not anchor, is the
bottleneck); out of scope for v1.

## D-023 Atlas dependencies upgraded; "exact codes" switch
transformers.js 3.7.6 → 4.3.2, Vite 6.4.5 → 8.3.6, TypeScript 5.9.3 → 7.0.2 (build and type check
clean). The browser's default model is the q8 ONNX (~120 MB). Its codes were never identical to
the Python reference: on the 48-message sample, q8 matched Python's full code 22/48 (v3) and 25/48
(v4), and the first block 44/48 vs 42/48. The fp32 ONNX in transformers.js 4 matches Python **48/48**
(`atlas/tests/sample-codes.mjs`). So the upgrade is kept and the Atlas gets an "exact codes" switch
(fp32, ~470 MB; also `?precision=fp32`); q8 stays the default for speed, and the report says which
was used. Stored codes should come from the Python library or exact mode.

## D-024 Cell topic labels are hidden by default for single texts
On everyday text the L1 cell labels (named from Wikipedia topics) mislead: "मेरा ऑर्डर अभी तक नहीं
आया" → "Kali Yuga Tenets and Authors"; "Lionel Messi scored twice in the final" → "Golf
Championships" (L1 confidence 0.79). Hiding labels below L1 confidence 0.7 shows them on only 7 of
the 48 sample messages, and those 7 are still wrong ("payment failed" → "Lottery vs Gambling"), so
confidence alone does not fix it. Decision: `sphota encode` no longer prints cell labels unless
`--labels` is passed (and then only at L1 confidence ≥ 0.7); new `Sphota.confident_label()` and a
`label_confident` field in `to_dict()`; the Atlas sentence panel shows the label only at ≥ 0.7,
marked "nearest general topic". `c.label` itself is unchanged (API stability). For people-facing
names, use themes named by the user's own texts (D-020) or regions.

## D-025 Automatic back-translation check for region names
Machine-translated region names included nonsense that the script/length filter cannot see
(Telugu "Filmography" → "హైటెక్‌గ్రౌంటీ", back-translated "[Picture on page 17]"; Bengali
"Automotive Innovations" → "Unique Violence"; Arabic "Filmography" → "أولاً-", "Firstly-").
Raw anchor-model similarity does not separate good from bad names (all 0.7–0.95), so the check is
a ranking test: among the 32 English region names, the translated name or its OPUS-MT
back-translation must point to its own region within the top 2 (`python -m
sphota.build.label_llm --step region-check`). 30 of ~550 names failed (11 languages; most in Urdu
6, Odia 4, Hindi 3) and were removed, so those regions show in English. The review sheets mark
them for native speakers. Region assignment and English names are unchanged.

## D-026 Supply-chain hardening: pinned, hash-verified models
The library downloaded models from the Hugging Face Hub at whatever revision was current. A
compromised or simply updated model repo would silently change codes (breaking the frozen
standard) or serve a malicious file. Now `sphota/data/models.json` pins every model the library
downloads to a Hub commit (e5-small at 614241f6…, the commit the s1 release was built from) with
the SHA-256 of each file; `hf_file` downloads at that commit and refuses any file whose hash
differs (also inside offline bundles). sentence-transformers models load at a pinned revision with
`trust_remote_code=False`. Verified files are remembered (path, size, mtime) so the 1.3 s hash of
the fp32 model is paid once. Unknown (user-chosen) models are not pinned.

## D-027 Release, CI and Atlas security hardening (before the first public release)
Built against the 2026 LiteLLM incidents (stolen PyPI token via a poisoned CI action; hijacked
pipeline shipping a `.pth` startup hook). CI: every action pinned to a commit SHA (versions ≥ 14
days old; CodeQL held at v4.39.1 for that reason), workflow-level `permissions: {}` or
`contents: read`, `persist-credentials: false`, no caches in jobs that run on tags (zizmor
cache-poisoning findings), zizmor + pip-audit + npm audit + a wheel-content check on every push,
CodeQL and Scorecard workflows, Dependabot with a 14-day cooldown, CODEOWNERS for CI/data. Release:
separate test / build / publish jobs; hash-pinned build tools (`uv pip compile --exclude-newer`);
`scripts/check_wheel.py` (wheel == git-tracked files, no `.pth`); trusted publishing with PEP 740
attestations behind a reviewer-gated environment. Atlas: transformers.js 4 imported the ONNX
Runtime (a dev build) from cdn.jsdelivr.net at run time; it is now served from the site
(`vite.config.ts`), enforced by a CSP that only allows the site and Hugging Face; Google Fonts
removed (the page promised nothing is sent anywhere); browser model pinned to a commit; CSV export
neutralizes spreadsheet formulas. Kaggle notebook no longer puts a GitHub token in the clone URL.
History scanned for credentials: none.

## D-028 Adapter study: nonlinear adapters double cross-model agreement
The GPU gate failed on cross-model agreement (D-022). Holding the space, texts and test set fixed
and changing only the adapter (5 models, held-out FLORES devtest): ridge (shipped) averages 16.0% /
32.6% / 65.6% same-cell agreement at 4096 cells / 256 cells / 32 regions; a residual MLP (ridge +
one 1024-unit GELU layer, MSE) averages 34.1% / 56.1% / 71.7%. Code-aware losses (cross-entropy
towards the anchor's cell at L1, or L1 + regions) did not beat MSE on average: they gain a little
at L1 for multilingual models but give up coarse agreement. Ridge does not improve with more
pairs (2.5k → 40k); the MLP keeps improving (pmMiniLM L1 27.0% → 32.8%). Conclusion: a large part
of the "models disagree" failure was the linear adapter, not the models. The 256-cell level is
now 3.9 points from the gate's 60% bar with the e5 anchor on CPU-scale data. Next: ship MLP
adapters (opt-in, without touching the frozen v1 registry), then a larger paired-data run.

## D-029 Ship the nonlinear adapters as an opt-in set (v1.1), not as a replacement
`build/adapters_v11.py` trains ridge + residual GELU(tanh) adapters for the five registry models and
certifies the shipped numpy forward pass (float16 hidden weights): English same-cell agreement
13.8–23.3% → 32.8–36.6%, all certified (two certified-multilingual), migration recall@10
unchanged (~100%), 9.7 MB total. They live in `sphota/data/adapters/v1.1/` so the frozen v1
registry is untouched (owner rule). Default stays `v1`: switching would change stored codes for
anyone who encoded through an adapter. Making v1.1 the default is an owner decision for the next
minor version.

## D-030 v1.1 adapters become the default before the first release
The owner confirmed nobody uses Sphota yet, so switching the default adapter set cannot change
anyone's stored codes. `DEFAULT_SET = "v1.1"` in `sphota.adapters`; the linear v1 set stays frozen
inside the release and selectable (`adapters="v1"`, `SPHOTA_ADAPTERS=v1`). Release stays on hold
until the owner says it is ready to roll out.

## D-031 Publication intent: code, results and paper will be published
The owner confirmed (2026-11-08) that the project is being built for publication: the open-source
code and artifacts, the benchmark results and a research paper. The rollout date stays the owner's
call ("ready to roll out"). Consequences, binding from now on: every evaluation dataset must have
a license that allows publishing results (recorded per dataset in `docs/benchmark.md`); every
number in the paper must be reproducible by a script in this repository with its result JSON in
`bench/results/`; negative results are reported, not dropped; no private or personal data enters
the repository; the paper and docs use the D-015 positioning, with "GPS for meaning" as the stated
long-term research goal.

## D-032 Six-domain evaluation: what holds outside FLORES
`python -m sphota.build.domains --scale small` (`bench/results/domains-small.json`, license-clean
data, D-031). (1) Grouping: Sphota's frozen themes (first code block) reach V-measure 0.21–0.53,
below k-means fitted on each dataset at the same number of groups (0.27–0.74); the gap is small for
science (−0.06), reviews (−0.05 to −0.07) and technical Q&A (−0.09), larger for short commands
(−0.12 to −0.18) and largest for the narrow banking domain (−0.31). Themes beat TF-IDF clustering on
technical, science and reviews by 0.25–0.29 V, tie on conversational English and lose on banking.
(2) Cross-lingual on real text is harder than FLORES: MASSIVE commands share the English region
36–56% of the time (theme 25–46%); IndicReviews sentences share the Hindi region 63–73% (Bodo,
unsupported, 47.5%). (3) Cross-model on real text: v1.1 adapters raise same-theme agreement
17.2% → 31.6% (en) and 15.1% → 28.4% (hi). (4) Code: docstring and code share a region 77–96% and a
theme 34–55%; docstring→code recall@10 75–94% with raw anchor vectors, 76–93% after the canonical
projection. Product consequence: themes are a good zero-setup, stable-ID view; for best grouping
within one file, a per-file refinement step is the next feature to build. Claims in docs must cite
the real-data numbers, not only FLORES.

## D-033 Pre-registration: per-file refinement targets and evaluation protocol (before any run)
Recorded 2026-11-09, before implementing or evaluating any refinement method. The owner's rule:
**no bar is lowered**. The D-017/D-018 gate stays exactly as defined (coverage ≥ 60%, confident
translation ≥ 80%, cross-model ≥ 60%, collapse ≤ 5%, at ≥ 256 cells).

Targets for per-file refinement (all must hold; a miss is reported as a miss):
* **R1 quality.** On the *test* split of every evaluation dataset (and every evaluated language),
  the refined grouping's V-measure ≥ reference − 0.05, where reference = max(k-means on the
  dataset's own anchor embeddings with the true number of labels; k-means with the same number of
  groups as the refined output). The method never sees labels or the true number of labels.
* **R2 stability.** Every message's main code is identical with and without refinement (100%), and
  refinement is deterministic: the same file gives the same groups; shuffling the rows gives an
  adjusted Rand index ≥ 0.95 against the unshuffled result.
* **R3 languages.** In mixed-language files built from parallel data (pivot + one other language
  in one file), the share of parallel pairs that land in the same refined group must be ≥ the
  share that land in the same fixed theme.
* **R4 speed.** 3,000 messages refined in ≤ 2 s in Python on the reference CPU and ≤ 5 s in the
  browser, encoding excluded.

Protocol:
* Each dataset is split once into dev (30%) and test (70%) by a fixed seed (20261109). Every method
  choice and hyperparameter is made on dev only; each pre-registered candidate is evaluated on test
  once, and all results are reported, pass or fail.
* Uncertainty: 95% bootstrap confidence intervals (1,000 resamples of items) for every headline
  metric; R1 is judged on the point estimate and the CI is reported next to it.
* Candidates declared now: **M1** k-means in the canonical space with k chosen by a silhouette
  sweep; **M2** threshold clustering in the canonical space, the distance threshold expressed in
  translation-noise units (the space's unit, §3.2 of the paper) and fixed once on dev data across
  all datasets; **M3** split-and-merge of the fixed themes (split a theme when its members are
  spread beyond the threshold, merge themes whose centres are within it). Variants of these may be
  tried on dev; anything not listed here is reported as exploratory.
* Datasets must be license-clean (D-031); FLORES-derived sets are excluded from evaluation of
  anything fitted on FLORES dev.

## D-034 Amendment to D-033, recorded before the small-scale test run
Disclosure: a tiny-scale smoke run (300-row subsets, used to check the pipeline) reported its test
split, which showed the unmodified M3 failing R3 (mixed-language files: refinement split language
pairs more often than the fixed themes). Diagnosis on dev data only: on MASSIVE the per-language
mean offset in the canonical space is 6–11 (0.3–0.5 translation units), against 1–2 on FLORES, so
2-means splits mixed groups along language. Changes, all chosen and checked on dev splits; the
small-scale test split has not been evaluated by any method:
* Variants added to M2/M3 (declared family): per-script mean centring (`language="centre"`) and a
  split guard that refuses splits separating scripts (`language="guard"`); script = dominant
  Unicode writing system of the text (label-free). M3_auto: split-and-merge with tau chosen per
  file by silhouette over a fixed grid (label-free).
* tau grid extended to 0.3–1.4 (the dev optimum sat at the old grid edge, 0.6).
* Selection rule: a candidate is eligible only if it passes R3 on dev mixed-language files; among
  eligible candidates, maximize the mean dev gap (V − reference), as before.
* Known risk of centring: if language and topic are correlated in a real file, centring can merge
  topics; the guard does not move vectors and has no such risk.
Targets R1–R4 and their bars are unchanged.

## D-035 Pre-registration: GPU gate run 2 (strongest combination), before it is run
The D-017/D-018 gate is unchanged. Run 2 tests the combination the evidence points to: anchors
LaBSE and bge-m3 (run 1: 3/4 at 256 cells, cross-model 40–50%), nonlinear adapters (D-028: about
2× same-cell agreement), and MASSIVE train commands (11.5k meanings aligned across the 12 gate
languages, test texts excluded) added to the meaning-LDA translation scatter, targeting the
short-text weakness (D-032). Medium scale, sizes 256 / 1024 / 4096, notebook cell 4.
Rules fixed now: (1) 6 configurations are tested (2 anchors × 3 sizes); this number is reported.
(2) A configuration passes only if all four criteria pass. (3) Because 6 tries raise the chance
of a lucky pass, a pass counts as a gate result only after the same configuration also passes a
confirmation run with a different k-means seed (`--seed 1`); otherwise it is reported as
"passed once, not confirmed". (4) Held-out MASSIVE test commands' same-cell agreement is reported
for every configuration as a secondary, non-gate metric. (5) No result changes the frozen s1
space; a confirmed pass would open an RFC for a space s2.

## D-036 Refinement round 1 result (FAIL) and pre-registration of round 2
**Round 1 (D-033/D-034), test split, as registered:** no candidate meets R1–R4.
M3_auto+centre (dev winner): R1 15/22, R2 fails (shuffle ARI 0.08: its silhouette sample depended
on row order, a bug), R3 5/8. M2_bisect τ=1.0+centre: R1 11/22, R2 pass, R3 7/8.
M3_split_merge τ=1.0+centre: R1 8/22, R2 pass, R3 7/8. R4 (Python, 3,000 rows): 1.2 s, pass.
Diagnosis: a fixed distance threshold does not transfer across languages and domains (τ=1.0 gives
8 groups for Banking77's 77 intents and 882 for Stack Exchange's 20 sites); per-file adaptivity
helped most; split-and-merge of the fixed themes inherits their boundaries, and at equal group
counts plain k-means on the file is better. Round 1's test splits are now spent for selection.

**Round 2, registered before any round-2 run:**
* Candidate M4: deterministic k-means on the file's canonical vectors (rows in canonical order,
  k-means++ with a fixed seed, so results do not depend on row order), with per-script centring
  as an option, k chosen label-free by silhouette on a deterministic sample over a fixed grid.
  The M3_auto ordering bug is fixed and M3_auto re-enters as a candidate.
* Selection: on the round-1 dev splits, same rule as D-034 (R3-dev eligible, max mean gap).
* Evaluation: **only the single winner**, once, on a fresh confirmation set never evaluated by any
  method: MASSIVE de, fr, ru, ur, kn, ml (all test items); IndicReviews gu, kn, ml, or, pa, ur;
  MasakhaNEWS ibo, lin, lug, orm, pcm, run, sna, som, tir, xho; Stack Exchange test split #2 and
  arXiv split #2 (5,000 items each); Banking77 train split (3,000 items). R3 on mixed files
  MASSIVE en+{de, fr, ru, ur} and IndicReviews hi+{gu, kn, ml}. Targets R1–R4 unchanged.

## D-037 Refinement round 2 result (FAIL on R1) and pre-registration of round 3
**Round 2 (D-036), fresh confirmation set, winner M4_kmeans+centre, evaluated once:**
R1 16/25 (FAIL), R2 pass (shuffle ARI 1.0), R3 7/7 pass (translations share a refined group
63–80% vs 29–46% for fixed themes), R4 pass (0.31 s for 3,000 rows). Banking77 (train split):
0.742 vs reference 0.741, up from 0.416 with the fixed themes. Diagnosis: the silhouette picks too
few groups (4 for most MasakhaNEWS languages, 12 for MASSIVE de with 59 intents); V-measure falls
quickly below the true group count and stays flat above it, so undershooting is the costly error.
For languages the anchor barely knows (som, tir, xho) the fixed themes beat per-file clustering.

**Round 3, registered before any round-3 run.** Candidates (M4 family, + centre): k chosen by
(a) silhouette (round 2), (b) ⌈√n⌉, (c) ⌈2√n⌉, (d) max(silhouette k, ⌈√n⌉). Selection on the
round-1 dev splits (D-034 rule). The single winner is evaluated once on fresh confirmation set 2:
MASSIVE it, pt, nl, pl, tr, vi, id, ja, ko, fa, he, th, sw (all test items); Stack Exchange test
split #3 and arXiv split #3 (5,000 each); Banking77 train, a disjoint 3,000-item sample; R3 on
MASSIVE en+{it, ja, tr, sw}. This is the third evaluation round of R1–R4; the count is reported.

## D-038 Refinement round 3 result (FAIL on R1, R3) and pre-registration of round 4
**Round 3 (D-037), fresh confirmation set 2, winner M4_kmeans_2sqrt+centre, evaluated once:**
R1 12/16 (misses it, nl, ja, ko by 0.05–0.08), R2 pass, R3 FAIL (en+it 11% vs 29% fixed themes,
en+tr 11% vs 32%, en+sw 14% vs 17%; en+ja passes 60% vs 36%), R4 pass (0.10 s). Diagnosis: with
~2√n groups, k-means separates same-script languages (script centring cannot tell English from
Italian); round 2's coarser silhouette k hid this. Root fix: centre by *language*, not script.

**Round 4, registered before any round-4 run.**
* A language identifier for the anchor: multinomial logistic regression on raw anchor vectors,
  trained on MASSIVE **train** utterances (all 51 locales, test texts excluded) plus FLORES-200
  dev; never on any evaluation split. Shipped as a checksummed `.npz` (NumPy inference).
  Centring groups = predicted language, applied only to languages with ≥ 30 rows in the file.
* Candidates (k = ⌈2√n⌉): (a) canonical space + script centring (round-3 winner);
  (b) canonical space + language centring; (c) raw anchor space + language centring;
  (d) raw anchor space + script centring. Selection on round-1 dev splits (D-034 rule).
* The single winner is evaluated once on fresh confirmation set 3: MASSIVE af, am, az, cy, da, el,
  fi, hu, hy, is, jv, ka, km, lv, mn, ms, my, nb, ro, sl, sq, sv, tl, zh-TW (test items); Stack
  Exchange split #4, arXiv split #4; Banking77 train, a third disjoint sample; R3 on MASSIVE
  en+{da, ro, sv, ms, el, ka}. Fourth round of R1–R4; the count is reported.

## D-039 Refinement round 4 result (FAIL on R3) and pre-registration of round 5
**Round 4 (D-038), fresh confirmation set 3, winner M4_kmeans_2sqrt[canonical, script], evaluated
once:** R1 **26/27** (only Stack Exchange split #4 misses, by 0.006), R2 pass, R3 FAIL 2/6
(same-script pairs: en+da 15% vs 36% fixed themes, en+ro 22% vs 32%, en+sv 30% vs 39%, en+ms
32% vs 37%; en+el and en+ka pass), R4 pass (0.08 s). Language centring was available but not
selected: the dev R3 set held only one same-script pair (en+es), so dev could not see the failure.
Methodological lesson recorded: the dev set must contain the failure mode being fixed. On spent
round-3/4 pairs (now dev data) language centring gives 56–70% vs 29–42% fixed themes.
Script-consistent language prediction added (a Devanagari text can no longer be labelled Bengali).

**Round 5, registered before any round-5 run.** k = ⌈2√n⌉. Candidates: [canonical, script],
[canonical, language], [canonical, language with script mask], [raw, language with script mask].
Dev R1 sets: round-1 dev splits. Dev R3 pairs: round-1 dev pairs plus spent MASSIVE test pairs
en+{da, ro, sv, ms, de, it, tr}. Rule: eligible = all dev R3 pairs pass; maximize mean dev gap.
The single winner is evaluated once on fresh confirmation set 4: the MASSIVE **validation** split
(never used by any step), R1 on en, de, fr, it, tr, ro, sv, hi, ta, ja, ar, ru, sw; Stack Exchange
split #5 and arXiv split #5 (5,000 each); the remaining Banking77 train items not in samples
a–c; R3 on MASSIVE validation en+{de, fr, it, tr, ro, sv, hi, ja, ar}. Fifth round of R1–R4.

## D-040 Refinement round 5 result (FAIL on R1 by one set) and pre-registration of round 6
**Round 5 (D-039), fresh confirmation set 4, winner M4_kmeans_2sqrt[raw, language_masked],
evaluated once:** R1 15/16 (all 13 MASSIVE-validation languages, arXiv #5 and Banking77 pass;
Stack Exchange #5 misses: 0.463 vs bar 0.522), R2 pass, **R3 9/9 pass** (59–76% vs 31–47% fixed
themes), R4 pass (0.12 s). Stack Exchange misses whenever a split has few, well-separated labels
(12–17 sites): ⌈2√n⌉ = 142 groups is then too fine (it passed with 32 labels in round 3).

**Round 6, registered before any round-6 run.** All candidates use [raw, language_masked]; k by
⌈2√n⌉, ⌈1.5√n⌉, ⌈√n⌉, or the geometric mean of the silhouette k and ⌈2√n⌉. Dev pool: round-1
dev splits plus every spent confirmation set of rounds 2–5 (MASSIVE test and validation, Indic
Reviews, MasakhaNEWS, Stack Exchange #2–#5, arXiv #2–#5, Banking77 samples); dev R3 pairs: round-1
dev pairs, MASSIVE test en+X for all 50 other locales, MASSIVE validation en+X, IndicReviews hi+X.
Rule (changed, declared now): eligible = all dev R3 pairs pass; choose the candidate passing R1 on
the most dev sets, tie-break by mean dev gap. The single winner is evaluated once on fresh
confirmation set 5: Stack Exchange splits #6–#10, arXiv splits #6–#10, MasakhaNEWS original *train*
split for its 16 languages (items whose headline appears in the MTEB clustering set removed), and
SIB-200 *test* (FLORES devtest sentences, 7 topics) for eng, hin, tam, ben, swh, yor, nld, pol,
ces, ind, ita, tur, ron, swe, ell, kor, heb; R3 on SIB-200 eng+{nld, pol, ces, ind, ita, tur,
ron, swe, ell, kor, heb, hin}. Sixth round of R1–R4; after it the result is reported as final for
this method family whichever way it goes, and the paper reports all six rounds.
* Amendment to the round-6 plan, before any round-6 run: the MTEB copy of SIB-200 test holds only
  99 sentences per language, too few for R1, so SIB-200 is dropped from R1. R3 uses FLORES-200
  devtest instead (1,012 parallel sentences per language; never used by any refinement step):
  eng+{nld, pol, ces, ind, ita, tur, ron, swe, ell, kor, heb, hin}. R1 confirmation = Stack
  Exchange #6–#10, arXiv #6–#10, MasakhaNEWS train headlines (16 languages).

## D-041 Refinement study: final result (FAIL against the pre-registered bar) and product decision
**Round 6 (D-040, final), fresh confirmation set 5, winner M4_kmeans_2sqrt[raw, language_masked]
(no candidate passed every dev R3 pair: Khmer, Burmese and Bodo pairs failed for all, so the
count rule picked among all candidates), evaluated once:** R1 18/26 (FAIL: Stack Exchange #8–#10;
MasakhaNEWS train amh, eng, fra, pcm, sna), R2 pass, R3 11/12 (FAIL: FLORES eng+ind 37% vs 41%;
the other 11 pairs 77–89% vs 38–53% fixed themes), R4 pass (0.14 s).

**Six rounds, summarized:** R2 and R4 pass from round 2 on; R3 passes 9/9 in round 5 and 11/12 in
round 6; R1 peaks at 26/27 (round 4) and 15/16 (round 5). The residual R1 failure is structural:
the reference may use the *true* number of labels, and no label-free rule for k fits both
fine-grained label sets (59–77 intents) and coarse, well-separated ones (12–17 Stack Exchange
sites, 7 news topics). Per the owner's rule the bar is not lowered: **the refinement does not
meet its pre-registered targets**, and the paper says so.

**Product decision.** Against what users get today (fixed themes), refinement wins on 38 of 42
fresh sets (rounds 5–6; mean V gain +0.05 to +0.10; Banking77 0.42 → 0.69–0.74) and loses only on
four low-resource African languages (−0.01 to −0.02), and it keeps translations together 2× as
often in mixed-language files. So it ships as the default grouping inside one file, with the stable
theme code kept next to every group, and its limits stated in the docs: broad-topic files get more
and finer groups than their natural categories; languages the anchor does not know gain nothing.

## D-042 Shipping per-file refinement
* Library/CLI: `sphota analyze --by auto` (default) uses refined groups for files of ≥ 200
  messages and themes below that (the method was evaluated on files of ~175–5,000 messages; a
  48-message demo file gives noisy groups). Groups carry ids like `WJX1.2` (stable theme + group
  number) and are named by their most typical message; `--csv` writes one row per message (group,
  theme, full code, region), with spreadsheet formulas neutralized. `sphota.api.encode_with_vectors`
  returns codes and raw anchor vectors in one pass.
* Atlas: "Groups" view (default for ≥ 200 rows), same algorithm as the library (port in
  `atlas/src/refine.ts`, language identifier shipped as `langid.bin`/`langid.json`). On the same
  vectors the TypeScript and Python implementations agree exactly (2,100 MASSIVE-validation
  messages: identical groups, language keys and parent themes).
* k-means seeding now uses a portable PRNG (mulberry32), identical in both languages. Post-hoc
  implementation check (not a selection step) on the round-6 confirmation sets: R1 18/26 as in
  round 6, mean |ΔV| = 0.012 (`bench/results/refine-implcheck-small.json`).

## D-043 Short-text fix at CPU scale: large gain on its target, language collapse elsewhere
CPU, small scale, e5 anchor, ridge adapters; only change = MASSIVE train commands (11,492 meanings
× 12 languages, test texts excluded) added to the meaning-LDA translation scatter
(`bench/results/shorttext-{baseline,massive}-small.json`). Held-out MASSIVE test commands in the
same top-level cell as English: 32 cells 52% → 84%, 256 cells 42% → 72%, 1024 cells 41% → 50%.
But at 256 cells worst language collapse rises 0% → 85% (Portuguese Wikipedia), FLORES coverage
falls 48% → 31% and confident translation 76% → 71%; cross-model rises 33% → 39%. The scatter
dominated by one text type over-fits the space to it. **Prediction recorded before GPU run 2's
result is seen:** run 2 (which adds all 11.5k commands) is likely to fail the collapse criterion
at ≥ 256 cells even with LaBSE/bge-m3. Next, exploratory (not pre-registered): fewer commands
(800 and 2,500 meanings) to look for a balance; any balance found would need its own
pre-registered run.

## D-044 Short-text balance sweep (exploratory): the trade-off does not go away
Same setup as D-043 with fewer MASSIVE meanings in the scatter (`shorttext-massive-n{800,2500}`):
at 256 cells, short commands in the same cell as English 42% → 54% (800) / 55% (2,500) / 72%
(11.5k), while worst language collapse goes 0% → 55% / 75% / 85% (always Portuguese Wikipedia,
the sample flagged in D-016). At 32 cells, 800 meanings is a clean gain: 52% → 69% for short
commands and all four gate criteria pass (coverage 60.9%, confident translation 80.8%,
cross-model 64.5%, collapse 0.1%) — not a valid gate result (D-018 needs ≥ 256 cells), but direct
evidence for a better *coarse* layer in a future space. Conclusion for the paper: the
meaning-LDA scatter decides which kinds of text count as "the same"; adding a text type helps it
and, at fine granularity, lets residual language signal in other text types split cells.

## D-045 Larger models: the nonlinear-adapter gain holds and grows
`adapter_study --models intfloat/multilingual-e5-base BAAI/bge-base-en-v1.5
sentence-transformers/distiluse-base-multilingual-cased-v2` (pinned revisions in models.json;
`bench/results/adapter-study-small.json`, merged with the original five). Same-cell agreement with
the anchor, linear → MLP, at 4096 / 256 / 32: e5-base 14.3 → 51.0 / 30.9 → 70.5 / 69.0 → 82.5;
bge-base 16.2 → 41.1 / 35.0 → 64.3 / 67.9 → 75.7; distiluse-v2 28.9 → 36.9 / 46.0 → 52.3 /
68.3 → 69.1. Mean of all 8 models: 17.4 → 37.4 / 34.4 → 58.4 / 66.7 → 73.2. Two of three larger
models exceed 60% at 256 cells in this setting; the full gate (all criteria, all panel models) is
what GPU run 2 tests. mxbai-embed-large (335M) is registered but not run on CPU.

## D-046 Larger-model adapters added to the v1.1 set
`multilingual-e5-base` (certified-multilingual: same first block as the anchor 52.8% English,
51.0% across 12 languages; migration recall@10 100%) and `bge-base-en-v1.5` (certified: 41.1%
English; recall@10 100%), trained and certified like the other v1.1 adapters
(`build/adapters_v11.py`, NumPy forward pass on what ships). Runtime uses pinned, hash-verified
ONNX exports (Xenova/*), identical to the PyTorch embeddings used for training (cosine 1.00000 on
200 FLORES sentences). They exist only in v1.1 (no frozen v1 adapter). distiluse-v2 is not added
(its ONNX export lacks the final dense layer; smaller gain).

## D-047 Group detail setting
`sphota analyze --detail fine|medium|coarse` (⌈2√n⌉ / ⌈√n⌉ / ⌈√n/2⌉ groups) or `--groups N`, and
the same "Detail" selector in the Atlas (re-groups instantly from the vectors already computed).
`fine` stays the default because it is the evaluated setting (D-040/D-041); the others let a user
who knows their file has few, broad categories avoid the over-splitting that caused the R1 misses.
Example (600 MASSIVE validation commands, en + hi): 49 / 25 / 13 groups.

## D-048 GPU gate run 2 result (D-035): FAIL, cross-model 0.8 points short; my collapse prediction was wrong
Kaggle T4, medium scale, 6 configurations (LaBSE, bge-m3 × 256/1024/4096), nonlinear adapters,
MASSIVE train commands in the meaning-LDA scatter (`bench/results/v2-gate-medium-*-mlp-massive.json`).
**No configuration passes all four criteria; no confirmation run is triggered.** Best: bge-m3 at
256 cells — coverage 61.4% PASS, confident translation 86.8% PASS, cross-model **59.2% FAIL** (bar
60%; per model 55.8–62.0%: MiniLM-L6 55.8, gte 59.5, bge-small 59.7, LaBSE 58.9 (adapter capped at
20k pairs), multilingual MiniLM 62.0), collapse 0.0% PASS. Against run 1 (same anchor and cells,
ridge adapters, no MASSIVE): cross-model 50.2% → 59.2%, coverage 67.2% → 61.4%, translation
88.0% → 86.8%. Held-out MASSIVE commands in the same cell as English: bge-m3 75% / 71% / 58%
(256 / 1024 / 4096), LaBSE 88% / 73% / 62%. **The prediction in D-043 (collapse would fail) was
wrong:** collapse stayed ≤ 0.3% with LaBSE and bge-m3; the collapse seen on CPU belongs to the
e5-small anchor. The bar is not lowered: run 2 fails.

## D-049 Pre-registration: GPU gate run 3, recorded before it is run
Rationale fixed in advance: the only failing criterion is cross-model agreement, and the adapter
study (D-028, recorded before run 2) showed nonlinear adapters still improving at 40k pairs while
linear ones are flat. **One change from run 2:** adapter training pairs 40k → 120k for every panel
model, and the CPU-era cap of 20k pairs for LaBSE is lifted on GPU. Everything else as run 2:
anchor bge-m3 only, medium scale, MLP adapters, MASSIVE scatter, cells 256 / 1024 / 4096, same
held-out FLORES devtest, same bars (D-017/D-018). Prediction written now: cross-model at 256 cells
61–63%; coverage, translation and collapse within ±2 points of run 2. Rules: a configuration
passes only if all four criteria pass; a pass counts only after a confirmation run with k-means
seed 1 also passes (D-035 rule); otherwise "passed once, not confirmed". This is the third gate
run (runs 1–3 are all reported). A confirmed pass would open an RFC for a space s2; it would not
change the frozen s1 space.

## D-050 GPU run 3 redesigned as one planned sweep (supersedes the single-change plan of D-049, before any run)
The owner asked for maximum information per unit of compute. The expensive step (embedding the
corpus, 120k adapter pairs and MASSIVE with bge-m3 and the panel models) is done once; everything
cheap is swept on top: meaning-space scatter {none, 800 MASSIVE meanings, all 11.5k} × adapters
{ridge 40k, MLP 40k, MLP 80k, MLP 120k, MLP-2048 120k} × cells {256, 512, 1024} × k-means seeds
{0, 1} = 90 gate evaluations (`python -m sphota.build.gate v3sweep`, bench/results/v3-sweep-medium-bge-m3.json,
written after every block). Smaller adapter sizes are prefixes of one fixed permutation of the 120k
pairs. 4096 cells and LaBSE are dropped (runs 1–2: far from the bar).
**PRIMARY (the only gate test in this run): MASSIVE full scatter + MLP adapters on 120k pairs +
256 cells; a gate PASS requires all four criteria on both seeds.** D-049's prediction stands:
primary cross-model 61–63%, other criteria within ±2 points of run 2. Every other combination is
exploratory: one passing on both seeds at ≥ 256 cells is a lead for a new pre-registered run, not a
gate result. The run also answers, without extra compute: the adapter data-scaling curve at GPU
scale, the capacity effect, the scatter trade-off with a strong anchor, and how fast agreement
falls from 256 to 1024 cells. Third gate run; all are reported.

## D-052 v1.2 adapters: v1.1 recipe plus short-command pairs (pre-registered before training)
D-051 found that adapters trained only on wiki/FLORES sentences map short commands badly, worst
when the space has command scatter. The shipped v1.1 set was trained that way. **v1.2** is the
same recipe: same models, frozen s1 space, ridge + residual MLP, h 1024, 40 epochs, seed 0, same
wiki/FLORES pairs. It adds MASSIVE-train commands (CC BY 4.0; texts that also occur in the test
split are excluded): every English utterance for every model, plus a fixed sample of 2,000 per
other language for multilingual models. Nothing is tuned: no ratio or size is chosen on test.
**Evaluation:** the FLORES devtest certificate (as for v1.1) and held-out **MASSIVE test** commands
(never used to train or tune adapters). For commands: same L1 cell (4096) and same region (32) as
the anchor, English for every model and all 12 languages for multilingual models.
**Decision rule.** v1.2 replaces v1.1 as the default if, averaged over the 7 models, all hold:
(a) command L1 agreement in English rises by ≥ 5 points, and command region agreement does not
fall; (b) FLORES `agreement_same_text_en` and `agreement_same_text` each fall by ≤ 1.0 point, and
no model's grade drops; (c) FLORES retrieval R@10 (English) falls by ≤ 1.0 point. If (a) holds
but (b) or (c) fails, v1.2 ships opt-in (`adapters="v1.2"`) and v1.1 stays the default. If (a)
fails, v1.2 is not shipped. Either way the result is reported.
**Prediction:** command L1 agreement in English +10 to +25 points; FLORES within −1 point.

## D-053 v1.2 adapters pass their pre-registered rule and become the default
Result of D-052 (`bench/results/adapters-v1.2-small.json`, 7 models, held-out MASSIVE test and
FLORES devtest). Means of v1.2 − v1.1:
(a) commands, same L1 cell, English **+23.2 points** (bar ≥ +5); same region, English **+15.2**
(bar ≥ 0). For the multilingual models, 12-language command L1 also rose: +14.5, +32.8, +9.0.
(b) FLORES `agreement_same_text_en` **+1.7**, `agreement_same_text` **+0.4** (bar ≥ −1.0);
grades unchanged for all 7.
(c) FLORES R@10 (English) **±0.0** (bar ≥ −1.0).
Prediction (+10 to +25; FLORES within −1) held. Smallest gain: multilingual-e5-base (+10.6), the
anchor's own family, already best on commands. Largest gain: LaBSE (+36.7).
Two models lost a little 12-language FLORES agreement: gte-small −0.3 and multilingual-e5-base
−0.3 points (within the bar). Every other per-model measure was equal or better.
**Decision:** `DEFAULT_SET = "v1.2"`; v1.1 and v1 stay selectable. Still before the first public
release, so no stored codes change meaning. Package size +15 MB; the v1.1 set is kept because the
paper's §6 tables and D-030 refer to it. One scale only (small), one training seed: this is a
pre-registered single comparison, not a seed study. The GPU sweep (D-051) tests the same idea at
medium scale with a second replicate.

## D-054 GPU run 3 result: the pre-registered primary PASSES the gate on both replicates
Kaggle T4, medium scale, git 79e1c84, 163 min (phase 1) + 58 min (phase 2, e5-large).
Results: `bench/results/v3-sweep-medium-bge-m3.json` and `…-me5-large-anchor2.json`. Both were
**reconstructed from the run log**: every row is printed there, so all four criteria, the CI, the
command metric and the second panel are recovered. Missing: the gate panel's per-model breakdown
and the provenance block. The cause was my error: the notebook's summary cell imported the package
inside the kernel, which started before the editable install. That cell crashed after all compute
had finished, and the crash stopped the zip cell. Fixed: the summary runs as a subprocess, the zip
runs first, the smoke test now runs the summary too, and a CI test forbids in-kernel imports.

**Primary** (massive_full, D 256, `mlp-120000-h1024+cmd`, 256 cells):

| replicate | coverage | translation (conf.) | cross-model [95% CI] | collapse | pass |
|---|---|---|---|---|---|
| 0 | 61.4% | 86.8% | 61.8% [59.7–64.0] | 0.0% | 4/4 |
| 1 | 65.3% | 85.8% | 61.5% [59.4–63.8] | 0.1% | 4/4 |

**Verdict under D-017/D-018/D-050/D-051: PASS, confirmed by both replicates.**
Qualifications, stated with the result:
1. The margin is thin. Both CIs include 60%. The rule is the point estimate (D-017), but a
   replication could fall below.
2. The pass holds at exactly 256 cells. At 512 and 1024 cells the primary fails (cross-model
   53–57% and 49–53%; coverage 56–61% and 53–56%). The fine levels below L1 are not covered.
3. **Short commands: the D-051 claim is not made.** Primary command cross-model was 73.7% and
   59.0%; replicate 1 is below the pre-registered 60%.
4. It is anchor-specific. With multilingual-e5-large the MASSIVE-scatter space collapses languages
   (79–80% worst collapse), and the plain space misses coverage (57–60%). bge-m3 (568M parameters,
   2.2 GB) is far heavier than the frozen anchor (e5-small, 118M).
5. FLORES devtest has now judged three gate runs. The primary was fixed before this run, but the
   series adapted between runs. A confirmation on held-out data never used by any run is required
   before any change to the standard.

**Predictions:** primary cross-model 61–63% held (61.8 / 61.5). "Other criteria within ±2 points of
run 2" held for replicate 0, which reproduces run 2's space and codebook exactly (same seed: 61.4 /
86.8 / 0.0). For replicate 1, coverage was +3.9 (outside the band, favourable). Command cross-model
≥ 60% on the primary failed on replicate 1. "No-command variant ≤ 10% on massive_full" was
**falsified** (56.6 / 44.9%): the near-zero value of D-051 was a tiny-scale artifact and did not
reproduce at medium scale. Command pairs still add 14–17 points there.

**Exploratory findings** (none can change the verdict; leads only):
* *No MASSIVE scatter is better.* Space `none` + `mlp-120000-h1024+cmd` at 256 cells: coverage
  67.2 / 65.1, translation 88.0 / 87.7, cross-model 65.0 / 64.1, collapse 0.1 / 0.2, commands
  70.9 / 72.0. That is 4/4 on both replicates, with the command claim met too, and it is the
  strongest configuration in the run. With command-trained adapters, the space no longer needs
  command scatter.
* Adapter capacity and data: ridge 44–50%, MLP 40k → 80k → 120k pairs 59.2 → 60.9 → 61.7 (massive_full),
  hidden 2048 +0.3 to +0.9. Command pairs change FLORES cross-model by −0.4 to +0.9 and add 14–20
  points on commands.
* Unseen models (second panel: e5-base, bge-base, distiluse, mxbai-large; never used to design
  anything): 67.5 / 67.7% at 256 cells, above the gate panel.
* Space width: D 128 and 384 both below D 256 (58.7–60.0%).
* Twelve combinations pass 4/4 on both replicates at 256 cells (listed in the result file).

**Next step (owner's decision): GPU run 4, a confirmation run, pre-registered before it runs.**
* Fresh held-out evaluation data never used by any run, e.g. NTREX-128 news, CC BY-SA 4.0, for the
  same four criteria.
* Two configurations, both fixed now: the D-051 primary, and `none + mlp-120000-h1024+cmd`.
* Three new replicates.

Until it passes, the positioning and the frozen v1 standard do not change. If it passes, the
D-017 consequence applies: an RFC for space `s2`.

## D-055 GPU run 4: confirmation on unused data + improvement sweep (pre-registered before any run)
Run 3 passed narrowly on FLORES devtest, which three runs have now used (D-054). Run 4 asks whether
the pass holds on data no run has seen. It is again one session that embeds once.

**Part A — confirmation (the only gate tests).** Grid `confirm4`.
* **Evaluation data, new:** NTREX-128 (newstest2019 English and human translations; CC BY-SA 4.0;
  `davidstap/NTREX` pinned to revision fd20d54), all 12 languages, rows present in all 12. No file
  in this repository used NTREX before. FLORES devtest is still computed, for continuity only.
* **Commands, new:** MASSIVE *validation*, English, for the command claim. No gate run and no
  adapter ever used it; the refinement study used it once (D-041, clustering, not codes). Disclosed.
* **Two configurations, fixed now.** Both use the D-051 adapter: MLP h1024, 40 epochs, 120k
  wiki/FLORES pairs plus 11,492 MASSIVE-train English commands. The 120k is a prefix of a fresh
  400k sample, so the texts differ from run 3's.
  **C2:** no MASSIVE scatter, 256 cells. **C1:** all-MASSIVE scatter (run 3's primary), 256 cells.
* **Replicates:** three new ones, seeds 2, 3, 4, each re-drawing the k-means and the
  adapter-training seed.
* **Rule:** a configuration is **CONFIRMED** if all four D-017 criteria pass on NTREX on all three
  replicates. If both are confirmed, C2 is the one an `s2` RFC would use (simpler, larger run-3
  margins; fixed now). If neither is, run 3's pass is reported as **not replicated**, and the
  positioning and v1 standard stay as they are.
* **Command claim** (per configuration): command cross-model ≥ 60% on MASSIVE validation on all
  three replicates.
* **Reported, not decisive:** 95% CIs, FLORES numbers, and the second panel on NTREX.
* **Predictions (before the run).** NTREX is news, longer and further from the Wikipedia fitting
  corpus than FLORES. I expect cross-model 2–5 points below FLORES and coverage a few points
  lower. **C1:** cross-model 57–60%, so it probably fails. **C2:** 60–63%, a borderline pass.
  Command claim: met for C2, uncertain for C1.

**Part C — improvement (exploratory; owner asked for more training data and > 256 cells).** Grid
`improve4`, replicates 2 and 3, cells 256 / 512 / 1024, evaluated on NTREX and FLORES.
* Space none: MLP adapters with 120k, 240k and 400k pairs (h1024), 400k h2048, and 400k h2048 with
  commands in all 12 languages for multilingual models (`+cmdml`, second panel on that one).
* Space massive_full: 400k h2048.

Question: does more data or capacity reach the bar at 512 or 1024 cells? Run 3's best at 512 was
59.4–60.2%. Nothing here is a gate result. Part C also uses NTREX, so any lead it finds needs a
further unused evaluation set before it can be confirmed.
Prediction: 400k pairs add 1–3 points over 120k; 512 cells passes for at least one config on both
replicates; 1024 does not.

## D-056 v1.3 adapters for the frozen s1 standard (pre-registered before training)
The adapter study and run 3 both show MLP adapters still improve with data. **v1.3** is the v1.2
recipe with more data: 400k wiki/FLORES pairs for every model (LaBSE uncapped), plus every
MASSIVE-train command (English, 11,492, for every model; all 12 languages, about 138k, for
multilingual models). Training runs on the Kaggle GPU, medium scale (part B of run 4, after part A).
Size: h1024 as before, so the files are no bigger.
**Decision basis:** a local CPU re-certification (`--certify-only --scale small`) of v1.3 against
v1.2 on identical CPU fp32 embeddings of FLORES devtest and MASSIVE test, which is how users run
it. GPU fp16 training embeddings differ slightly.
**Rule:** v1.3 replaces v1.2 as the default if, averaged over the 7 models:
(a) FLORES same-cell agreement (English) **or** command same-cell agreement (English) rises by
≥ 2.0 points;
(b) none of FLORES same-cell (English), FLORES same-cell (12 languages), command same-cell
(English) or command region (English) falls by more than 1.0 point;
(c) R@10 falls by ≤ 1.0 point, and no grade drops.
Otherwise v1.2 stays the default (v1.3 opt-in if (a) holds; not shipped if (a) fails).
**Prediction:** FLORES same-cell (English) +3 to +8 points; English commands +0 to +4 (the same
English command pairs); 12-language commands up for multilingual models.

## D-057 Strategic review: framing, wedge, threat model, operating notes
A full review of the project (`docs/research/strategic-review.md`). Decisions:
1. **Framing.** The research question becomes a quantity: *shared-address capacity*, the bits of
   a top-level code that survive a change of language or of model (`scripts/capacity.py`,
   `bench/results/capacity.json`, paper §5.5). It is a post-hoc, descriptive summary of results
   already reported, interpolated between measured sizes, never extrapolated. It is not a test and
   changes no verdict. From existing results: < 5 bits for the frozen release; 8.8–9.0 bits for
   the best research build; languages ≥ 10 bits with a strong anchor, so models are the limit.
2. **Wedge.** The migration hub (stored canonical vectors + adapters) is the lead use case. Its
   evidence is sentence matching only; a retrieval benchmark (nDCG@10 on public retrieval sets,
   index with model A, query with B, against re-embedding and a direct A→B map) is the next
   experiment after run 4, to be pre-registered. Semantic cache and routing are labelled
   experimental until measured.
3. **Missing controls.** Baselines at equal bits (random hyperplanes, PCA signs, plain k-means on
   raw vectors) are planned and will be pre-registered. The paper now says so in its limitations.
4. **Threat model** (`docs/threat-model.md`). Stored canonical vectors are embeddings and can be
   inverted to text (Morris et al., 2023); the docs now say so, and "share codes, not text" is
   limited to short codes. An adapter from an untrusted author can be a semantic backdoor that a
   checksum and certification cannot detect; registry adapters remain the default. Codes are
   not a security boundary.
5. **Adapter loading hardened.** Before any array is used, `load_adapter` checks the archive's
   member names, its declared size (zip-bomb safe; `SPHOTA_MAX_ADAPTER_MB`, default 256), the
   meta object, finite floating-point values and every shape. Tests cover eight hostile files.
6. **Stale claims fixed.** The README said both that no configuration passes and that one did,
   and it showed linear adapters after the nonlinear set became default. Corrected. SECURITY.md
   listed a supported release that does not exist; corrected.
7. **Operating notes** (`CLAUDE.md`) rewritten: owner rules, the research discipline used since
   D-033 (rule first, one primary, premortem, one planned run, independent replicates, test-set
   ledger, predictions against outcomes, evidence ladder), the engineering lessons (test the last
   step, assert edits, docs move with code) and security rules.

**Test-set ledger** (which evaluation data has judged which decisions):
* FLORES-200 devtest: frozen release, GPU runs 1–3, adapter sets v1.1–v1.2. It has guided
  decisions and cannot confirm them.
* MASSIVE test: domains study, short-text study, run 3 command metric, adapter set v1.2.
* MASSIVE validation: refinement round 6 (clustering only). Run 4 command claim.
* NTREX-128: unused until run 4 part A. Part C will spend it too, so leads from part C need
  another unused set.
* Reserve (unused, for the next confirmation): none identified yet. Candidates to vet for license
  and overlap: Tatoeba held-out pairs beyond our split, WMT test sets from other years, SIB-200
  (excluded so far because it derives from FLORES).

**Owner decisions this raises** (not taken here): named authors for the paper; repository
settings in `RELEASING.md`; the release date; an API budget for the comparison with LLM topic
labelling (strategic review §2.4).

## D-058 Comparison with LLM topic labelling (pre-registered before the LLM side runs)
Strategic review §2.4: "an LLM can do this" is the competitor the project never answered.
**Data:** 200 MASSIVE test commands × 6 languages (en, hi, ta, es, zh, ar) = 1,200 messages, 52
gold intents (`bench/llm-compare/sample.jsonl`, CC BY 4.0, seed 0). MASSIVE test has been used
before (domains, short text, v1.2), but never to compare with an LLM, and nothing here changes a
Sphota default. MASSIVE has been public since 2022, so the LLM may have seen it in training. That
favours the LLM; disclosed.
**LLM side** (`scripts/llm_label.py`, standard library only; sends nothing but the sample):
taxonomy workflow (proposes ≤ 40 topics from 150 English messages, then assigns all 1,200, 20 per
request), run twice with a regenerated taxonomy, plus once more with run 1's taxonomy; and a
free-text label per message, run twice. Temperature 0. The model is whatever inference endpoint
the owner is permitted to use, recorded by name.
**Sphota side** (`scripts/llm_score.py`): frozen theme (first code block), frozen region, groups
fitted to the file. **Disclosure:** this side was computed before this entry was written. It is
the shipped method with no tuning, and nothing was changed after seeing it: V-measure 0.569 /
0.305 / 0.714; same label as English 0.299 / 0.442 / 0.791; identical on re-encoding 1.000;
58.8 messages/s on 4 vCPUs.
**Measures, the same for all methods:** V-measure against gold intents; number of groups; share
of non-English messages labelled like their English original; repeatability (identical label,
and V-measure between the two groupings); messages per second and tokens per message.
**Not a gate:** reported in the paper whatever the outcome; no claim of superiority is made in
either direction.
**Predictions** for an instruction-tuned LLM of the ~25B class:
* taxonomy: V-measure 0.75–0.85 (above Sphota's 0.71); same label as English 0.80–0.92;
* a regenerated taxonomy: grouping V-measure 0.70–0.85 with run 1, but almost no identical labels
  (names change), so labels from two runs are not comparable;
* free-text labels: 300–700 distinct labels; V-measure 0.70–0.80; same label as English
  0.30–0.55; identical on re-run 0.60–0.90;
* cost: 1–10 messages/s on a GPU server, against about 59/s on 4 CPU cores for Sphota.

## D-059 Baselines at equal bits (pre-registered before running)
The paper's agreement numbers lack a trivial reference. **Question:** at the same number of top-level
cells, how much of Sphota's agreement comes from k-means on the meaning-LDA space, and how much
any partition would give?
**Setting:** frozen s1 canonical space (small scale); FLORES devtest, 12 languages (already used;
this is a description, not a confirmation); cross-model through the v1.2 adapters (7 models,
English). Cells K = 32, 256, 4096 (5, 8, 12 bits).
**Methods on the same canonical vectors:** (a) k-means (the Sphota recipe, seed 0, re-clustered at
K); (b) random hyperplanes (sign of log₂K random directions, seed 0); (c) PCA signs (sign of the
top log₂K principal components); (d) random centroids (K random training points, no k-means);
(e) k-means on PCA-only vectors (no meaning-LDA; cross-language only, since adapters target the
canonical space).
**Measures:** translation agreement (en vs each of 11 languages, all pairs, no confidence filter);
cross-model agreement (English); chance agreement Σp² from each method's cell distribution; lift
= agreement / chance.
**Predictions:** k-means beats hyperplanes and PCA signs at every K on both measures by ≥ 10
points at 8 and 12 bits. PCA signs beat random hyperplanes. Random centroids land between k-means
and the hashing methods. Meaning-LDA beats PCA-only at every K (consistent with §3.2's 46.1 vs
34.1 at 4096).

## D-062 result: in-domain adapters help a little; the migration-hub claim is still not supported
Run: `python -m sphota.build.indomain --scale small` on CPU (3.9 h), `bench/results/indomain-small.json`,
paper §6.3 (`t_indomain`). Six unused NanoBEIR sets, 7 query models, 2 replicates.
**Primary rule: not supported.** (a) pooled retention 0.611 and 0.602 (bar 0.90): fails on both
replicates. (b) per-set retention 0.55–0.70 (bar 0.80): fails on every set and both replicates.
**Secondary:** (c) gain over zero-shot v1.3 holds on both (nDCG@10 0.283 → 0.330 / 0.325,
+4.7 / +4.2 points; retention 0.524 → 0.611 / 0.602). (d) fidelity 0.618 / 0.609 (bar 0.95): fails.
**Where the loss is.** Not in the anchor this time: the anchor's own index (0.554) beats the mean
re-embedding score (0.540), and the space costs little (hub ceiling 0.534). The adapter costs the
rest: zero-shot it keeps 53% of the ceiling, in-domain 61–62%. So the ArguAna concern in the
pre-registration (anchor too weak for the bar) does not apply to these sets; the adapter is the
weak link.
**Predictions against outcomes.**
* Zero-shot v1.3 retention 0.70–0.85: **falsified** (0.524).
* In-domain adds +2 to +6 points: held in nDCG@10 points (+4.2 to +4.7); **falsified** in
  retention points (+7.8 to +8.7). The pre-registration did not name the unit.
* (a) fails on at least one replicate: held (fails on both). (c) holds: held.
* Fidelity 0.88–0.95, (d) fails narrowly: (d) fails, but **not narrowly** (0.61–0.62; falsified).
* Touche is the worst set: **falsified** (0.67, among the best; FEVER, HotpotQA, NQ are worst at
  0.55–0.57).
* ArguAna / SciDocs gain +5 to +15 points: **falsified** (−2.0 and +0.1 nDCG points; exploratory sets).
**Leads (exploratory, seed 0, not results):** 250 / 1,000 / 4,000 in-domain documents give pooled
0.310 / 0.330 / 0.357: more documents help slowly (retention 0.66 at 4,000). A ridge map fitted on
the 1,000 in-domain pairs alone (0.342) beats the fine-tuned nonlinear adapter (0.330). Both point
at the training target (regressing s1 coordinates), not the amount of data. Per model, the adapter
from the anchor's own family (multilingual-e5-base) keeps 0.81; English-only models keep 0.50–0.54.
**Meaning for the product.** On these sets, querying the old index with the old model keeps 1.03 of
re-embedding quality. The hub adds value only where the old model cannot run at query time, and
there it keeps about 60%. It stays "keep serving while you re-embed".
**Ledger:** the six Nano sets are now spent. Unused, license-clean retrieval data in reserve: none
identified (the remaining NanoBEIR sets were excluded for licence reasons in D-062).

## D-062 In-domain adapters for the migration hub (pre-registered before the run)
D-060 found the hub keeps 37–61% of re-embedding nDCG@10, with the loss in the adapters (trained on
sentences), not in the space. Question: does fine-tuning the default adapter on a small sample of
the user's own corpus close the gap? This is the realistic product: embed 1,000 of your documents
with the new model, adapt in seconds, keep the old index.
**Data (primary, never used before):** six NanoBEIR sets packaged by MTEB under CC BY 4.0, chosen
because their sources are CC BY or CC BY-SA: Touche2020 (args.me), ClimateFEVER, FEVER, HotpotQA,
NQ, DBPedia (Wikipedia-based). Pinned revisions in `src/sphota/build/indomain.py`. 30.3k documents,
299 test queries in all (about 50 per set, so per-set numbers are noisy; the decision pools them).
Excluded: NanoArguAna and NanoSCIDOCS (seen in D-060), NanoSciFact (non-commercial source),
NanoNFCorpus, NanoFiQA, NanoMSMARCO, NanoQuora (source licences unclear).
**Disclosure:** the end-to-end smoke test ran on a 144-document subset of NQ with 2 models
(`--smoke`); the pooled 6-set result has not been seen. The base set was switched from v1.2 to v1.3
by the D-056 rule (D-061), before the smoke output was read.
**Exploratory (descriptive only):** ArguAna and SciDocs, already used by D-060.
**Method (fixed now):** base = the v1.3 adapter of each of the 7 registry models. Fine-tune every
weight (AdamW, lr 3e-4, weight decay 1e-4, 20 epochs, batch 128, cosine schedule) on pairs
(B(doc), s1(anchor(doc))) for **1,000 documents sampled from the corpus** plus 1,000 general
training pairs (replay). Queries and qrels are never used for fitting. Replicates: seeds 0 and 1,
each re-drawing the document sample, the replay sample and the training seed.
**Conditions:** re-embed (B both sides), old index, hub ceiling, zero-shot hub v1.2 and v1.3,
**in-domain hub** (per replicate). Exploratory, seed 0: 250 and 4,000 documents; a ridge map fitted
on the in-domain pairs alone.
**Primary rule (bar of D-060, unchanged, plus one added requirement):** supported if on **both**
replicates (a) pooled in-domain hub nDCG@10 ≥ 0.90 × pooled re-embed nDCG@10 (pooled = mean over
the six sets of the mean over 7 models), and (b) every set's retention ≥ 0.80.
**Secondary, pre-registered:** (c) gain over the zero-shot v1.3 hub > 0 on both replicates;
(d) *adapter fidelity* = in-domain hub / hub ceiling ≥ 0.95 on both replicates. The hub can never
beat the anchor's own document vectors; on ArguAna the anchor's index (0.416) is below the mean
re-embedding score (0.502), so (a) may be unreachable for any adapter with this anchor. (d) separates
"the adapter loses" from "the anchor is weak".
**Predictions:** zero-shot v1.3 retention 0.70–0.85 (Wikipedia sets are closer to adapter training
than ArguAna/SciDocs); in-domain adds +2 to +6 points; (a) fails on at least one replicate; (c) holds;
fidelity 0.88–0.95, so (d) fails narrowly; Touche is the worst set. On ArguAna/SciDocs, in-domain
adds more (+5 to +15 points) because zero-shot is further off.
**Ledger:** these six Nano sets are spent by this run; a confirmation of any change it motivates
needs other data.

## D-061 result: GPU run 4 — the run-3 pass did not replicate; v1.3 becomes the default
Kaggle T4, `sphota-run4.zip`: `bench/results/v4-confirm-medium-bge-m3.json`,
`v4-improve-medium-bge-m3.json`, `adapters-v1.3-medium.json`.
**Part A (D-055, the only gate test), NTREX-128, 256 cells, bge-m3 anchor:**

| config | replicate | coverage | translation | cross-model [95% CI] | collapse | criteria |
|---|---|---|---|---|---|---|
| C2 (no scatter) | 2 | 58.9% | 85.3% | 59.5% [58.1–61.1] | 0.1% | 2/4 |
| C2 | 3 | 63.7% | 83.5% | 58.9% [57.4–60.5] | 0.0% | 3/4 |
| C2 | 4 | 62.7% | 83.6% | 60.4% [58.9–62.0] | 0.1% | 4/4 |
| C1 (all-MASSIVE scatter) | 2 / 3 / 4 | 59.3 / 62.5 / 58.1% | 81.0 / 79.9 / 81.0% | 52.0 / 53.2 / 53.7% | ≤ 0.1% | 2/4 each |

**Verdict: neither configuration is confirmed** (C2 passes on 1 of 3 replicates; C1 fails all).
As pre-registered, run 3's pass is reported as **not replicated**; positioning and the v1 standard
stay as they are. The command claim (cross-model ≥ 60% on MASSIVE validation) is met for both
(C2 67.6–68.5%, C1 64.6–77.9%). Reported, not decisive: on FLORES the same C2 adapters reach
63.0–64.1% cross-model and pass 4/4 on all three replicates; the second panel (4 unseen models) on
NTREX gives 65.3–65.9% (C2).
**Predictions vs outcomes:** C2 60–63%, a borderline pass: *falsified* (58.9–60.4%, 1 of 3).
C1 57–60%, probably fails: fails (held), but at 52–54% (*range falsified*). NTREX cross-model 2–5
points below FLORES: held for C2 (2.6–5.2), *falsified* for C1 (7.1–8.7). Coverage a few points
lower on NTREX: held (C2 −4.1 to −2.5). Command claim met for C2: held.
**Reading:** the 256-cell pass on FLORES was partly adaptive to a set that three runs had used.
On fresh data cross-model agreement sits at the bar (≈ 60%), not above it. Capacity across
models for this build is therefore just under 8 bits on NTREX.
**Part B (D-056): v1.3 adapters.** Trained on the GPU at medium scale; decided by a local CPU
re-certification (`python -m sphota.build.adapters_v11 --scale small --set v1.3 --certify-only`,
`adapters-v1.3-small.json`), mean of 7 models, v1.2 → v1.3: FLORES same cell English 39.9 → 46.7%
(+6.8); FLORES 12 languages 22.7 → 26.6% (+3.9); commands same cell English 52.9 → 53.0% (+0.2);
command region English 67.6 → 66.6% (−0.97, inside the 1.0-point limit); R@10 unchanged; no grade
drops. **Rule met: v1.3 replaces v1.2 as the default.** Predictions: FLORES +3 to +8 (held, +6.8);
English commands +0 to +4 (held, +0.2). The region margin is narrow and is disclosed.
**Part C (exploratory, incomplete):** the session's deadline guard stopped it after the first
configuration (none, 400k pairs, h2048, + commands). Leads, not results, on NTREX: cross-model
61.3% / 61.2% at 256 cells (replicates 2, 3), about 1.5 points above C2, but coverage fails on
replicate 2 (58.9%); 512 cells 59.2% / 57.2%; 1024 cells 53.2% / 53.9%. On FLORES 512 cells passes
4/4 on both replicates. Predictions: 400k adds 1–3 points (held as a lead, +1.5); 512 passes for
at least one config on both replicates (*falsified* on NTREX); 1024 does not (held).
**Ledger:** NTREX-128 has now judged run 4 parts A and C. No unused translation set remains in
reserve; the next confirmation needs a new one (D-057 candidates still to vet).

## D-060 result: the migration hub on real retrieval — claim not supported
`bench/results/retrieval-small.json` (`python -m sphota.build.retrieval --scale small`, CPU, 4.5 h).
Mean nDCG@10 over the 7 v1.2 models:

| | ArguAna | SciDocs |
|---|---|---|
| re-embed with the new model | 0.502 | 0.171 |
| old index (anchor, raw) | 0.416 | 0.145 |
| hub ceiling (anchor both sides, s1) | 0.455 | 0.135 |
| **hub** (v1.2 adapter queries, anchor documents in s1) | **0.300** | **0.054** |
| pairwise ridge into anchor raw space | 0.105 | 0.005 |
| retention (mean of per-model ratios) | 0.61 (0.50–0.89) | 0.37 (0.23–0.74) |

**Rule:** (a) fails on both sets; (b) passes on both. **Not supported.** As pre-registered, the README
drops "never re-index" as a headline and states the measured retention.
**Predictions vs outcomes:** retention 0.80–0.95: *falsified* (0.61, 0.37). Below 0.90 on at least
one set: held. Hub ceiling 0.90–0.98 of old index: held on SciDocs (0.93), *falsified* on ArguAna
(1.09, above). Hub within ±2 points of pairwise: *falsified* (hub 19.5 and 4.8 points above).
**Interpretation:** the canonical space does not lose retrieval quality; the adapters do, on text
unlike their training sentences (long arguments, scientific titles).
**Leads (exploratory, `retrieval-leads-small.json`, same vectors, not results):** the ridge map scored
in s1 reaches 0.184 / 0.031 (so the raw-space pairwise is partly weak from anisotropy; the hub still
leads); on the 5 models with a v1 adapter, linear v1 gives 0.223 / 0.036 against v1.2's 0.275 / 0.046.
Next: adapters fitted on in-domain documents, pre-registered on retrieval sets not yet used.
**Test-set ledger:** ArguAna and SciDocs test qrels have now judged one run (this one) and guided
the leads; a confirmation of any adapter change must use other sets (e.g. NFCorpus, FiQA, SciFact).

## D-060 Retrieval benchmark for the migration hub (pre-registered before running)
The wedge (D-057): change the query model without re-indexing. Evidence so far is FLORES
sentence matching only.
**Data:** ArguAna and SciDocs (MTEB versions, CC BY-SA 4.0, pinned revisions), English, standard
test qrels. Never used in this project before. Documents are truncated by each model's own
maximum length. Every model uses its project input convention (e5 models: "query: " on both
sides, as in the frozen space; no other instruction prefixes), identical in all conditions.
**Models:** the anchor (multilingual-e5-small, which holds the existing index) and the 7 v1.2
registry models (the new query model B).
**Conditions, nDCG@10 and recall@100:**
1. *re-embed*: documents and queries with B (raw cosine); the cost the hub avoids.
2. *old index*: documents and queries with the anchor (raw).
3. **hub**: documents with the anchor, projected to s1; queries with B through its v1.2 adapter.
4. *hub ceiling*: documents and queries with the anchor, both projected to s1 (projection loss alone).
5. *pairwise map*: queries with B, ridge-mapped into the anchor's raw space (fitted on the same
   40k training pairs as the adapters); documents raw anchor. This is the N² alternative.
**Rule:** on each dataset, the claim "switch query models without re-indexing" is **supported**
if, averaged over the 7 models, (a) hub nDCG@10 ≥ 0.90 × re-embed nDCG@10, and (b) hub nDCG@10 ≥
pairwise-map nDCG@10 − 1.0 point. Otherwise the README says what retention was measured and drops
"never re-index" as a headline.
**Predictions:** retention 0.80–0.95, below 0.90 on at least one dataset (the 256-d space was fitted
for cross-language agreement, not retrieval); hub ceiling 0.90–0.98 of old index; hub within ±2
points of the pairwise map.

## D-059 result: baselines at equal bits — all four predictions held
`bench/results/baselines-small.json` (`python -m sphota.build.baselines --scale small`). Translation /
cross-model agreement (v1.2 adapters, 7 models), every pair:

| method | 32 cells | 256 | 4096 |
|---|---|---|---|
| k-means, meaning space (Sphota) | 71.8 / 74.2 | 61.9 / 62.3 | 45.3 / 41.1 |
| random centroids, same space | 56.9 / 54.0 | 50.7 / 48.3 | 34.8 / 29.0 |
| k-means, PCA only | 47.0 / – | 51.3 / – | 33.4 / – |
| PCA signs | 47.0 / 43.1 | 27.9 / 24.5 | 13.2 / 9.7 |
| random hyperplanes | 23.3 / 21.5 | 10.9 / 8.8 | 3.8 / 2.5 |
| chance (k-means cell sizes) | 10.6 | 2.1 | 0.8 |

Predictions: k-means ≥ 10 points above hashing at 8 and 12 bits (held, 34–42 points); PCA signs
above hyperplanes (held); random centroids in between (held); meaning-LDA above PCA-only at every
size (held: +10.6 to +24.8). Finding: most agreement comes from the space; k-means adds about ten
points over random centroids.
**Lead (not a gate result):** on the frozen small anchor with v1.2 adapters, cross-model agreement at
256 cells is 59.6% on the gate's 5-model panel (62.3% on 7 models), against 32.8% with linear
adapters (D-022 sweep). Coverage (49.2%) and collapse (54.6%) at 256 cells still fail there.
