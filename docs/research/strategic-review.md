# Strategic review (November 2026)

A full rethink of the project: what it is, where it will lose people, where it fits while the
world builds with AI, what would make it big, and what is missing. Recorded as D-057. This is a
planning document; nothing here is a measured result unless it cites a file in `bench/results/`.

## 1. Verdict

The engineering and the research discipline are ahead of the product story. The repository can
answer "is this claim true?" better than most research code, and cannot yet answer "why would I
use this on Monday?" in one sentence. Three things are true at once:

| Asset | Evidence today | Honest status |
|---|---|---|
| **Migration hub**: store one canonical vector, change embedding models without re-embedding | 96.5–99.1% recall@10 on FLORES sentence matching; **37–61% of re-embedding nDCG@10 on real retrieval** (D-060) | Tested on retrieval and failed the 90% bar. The space is fine; the adapters lose detail on unfamiliar text. |
| **Frozen coarse topic key**: 32 regions and themes, same across languages, deterministic, offline | 79% confident translation agreement, 64.5% cross-model; six-domain study | Works, modest numbers, undersold against its real competitor (an LLM labelling topics). |
| **Measurement**: a pre-registered gate, and now a capacity number | Four GPU runs; one narrow pass that did not replicate on unused data (D-061); `capacity.json` | The most original contribution, and it was not framed as one. The failed confirmation is itself a finding. |

The fine "universal address" is no longer a yes/no dream. It is a quantity: **how many bits of a
top-level code survive a change of language or of model.** From existing results
(`scripts/capacity.py`): about 5 bits for the frozen release, 8–9 bits with a strong anchor and
nonlinear adapters, and at least 10 bits across languages alone. Models, not languages, are the
binding constraint, and a stronger anchor with nonlinear adapters moved it by about three bits.
That sentence is the paper, the roadmap and the pitch.

## 2. Premortem: "It is November 2027. Sphota has 60 stars and no users. Why?"

Ranked by how likely each is to be the cause.

1. **No one-sentence job.** The README offers nine use cases, each shallow. A visitor cannot say
   what they would replace. *Fix:* lead with one wedge (§3A), demote the rest to "also".
2. **The first minute fails.** Install is a git URL, the first call downloads 470 MB, there is no
   hosted demo, and the Atlas is not online. Most visitors leave before a result appears.
   *Fix:* PyPI release, hosted Atlas, a 20-second GIF of the one wedge. (Owner actions.)
3. **The models people use are missing.** Adapters cover seven small open models. Production
   systems run OpenAI, Cohere, Voyage, Gemini, bge-m3 and Qwen3 embeddings. Recipes for two APIs
   exist but were never run. *Fix:* a verified one-command path to fit and certify an adapter
   from the user's own texts, with the cost stated, and first-party adapters for the top open
   models.
4. **"An LLM can do this."** Topic labelling by LLM is the real competitor, and the project never
   answers it. Sphota's edge is determinism, zero marginal cost, offline use, stable keys across
   time and teams, and no text leaving the machine. *Fix:* measure it (cost per million messages,
   run-to-run stability, agreement with LLM labels) and say it.
5. **The numbers read as failure.** "46% translation agreement" with no baseline looks broken.
   Nobody knows what a trivial method scores. *Fix:* baselines at equal bits (random hyperplanes,
   PCA signs, plain k-means) in the paper and the README.
6. **Standard deadlock.** s1 is frozen, s2 is visibly coming. Nobody adopts a standard that is
   about to be replaced. *Fix:* a written compatibility promise: every code carries its space,
   both spaces stay loadable, a migration table ships with s2, and s2 lands only after a
   confirmed gate pass.
7. **First contact embarrasses.** Wikipedia-derived labels on everyday text were wrong often
   enough to be hidden by default. Any surface that still shows them loses trust.
8. **One maintainer.** The project now has a named author (Thiruvikraman G S), but one person, no
   issues, no discussions, no roadmap issues and no contributors still read as a side project. A standard needs visible people. (Owner decision.)
9. **The README contradicted itself.** It said no configuration passes the gate, and that one
   did. It described linear adapters after nonlinear became the default. Fixed with this review.
10. **Research credibility.** One test set judged three runs; one result file was rebuilt from a
    log; no baselines; one T4. Each is disclosed, but together they invite a reject. Run 4
    addresses the first; the paper plan (§5) addresses the rest.
11. **Privacy over-claim.** "Share codes, not text" sat next to a feature that stores vectors.
    Stored canonical vectors are embeddings, and embeddings can be inverted to text. Fixed in the
    threat model with this review.
12. **Breadth without depth.** Semantic cache and routing have code but no accuracy evidence. A
    wrong cache hit is a wrong answer. Either measure them or label them experimental.

## 3. Where it fits while people build with AI

Ordered by fit × evidence. A is the wedge. B is the second act. The rest wait.

**A. The embedding migration hub (wedge).** Every RAG system and every agent memory is locked to
one embedding model. Changing it means re-embedding everything, and model releases are now
frequent. Sphota's canonical space with N adapters replaces N² pairwise maps and re-embedding.
The pain is real, recurring and priced in GPU hours. What is missing is proof on real retrieval:
nDCG@10 on public retrieval sets (not FLORES sentence matching), for index-with-A, query-with-B,
against re-embedding and against a direct A→B map.

*Update (D-060, 2026-11-29):* measured. The hub keeps 61% (ArguAna) and 37% (SciDocs) of
re-embedding quality, below the 90% bar, while beating a pairwise linear map. The canonical space
loses nothing; the adapters, trained on sentences, do. The wedge is weaker than assumed: as it
stands it is "keep serving during re-embedding", not "never re-embed". Whether in-domain adapters
close the gap is the next pre-registered test; if they do not, the coarse topic key (B) becomes
the lead asset.

*Update (D-062, 2026-11-29):* they do not. Fitting the adapter on 1,000 of the corpus's own
documents lifts retention from 0.52 to 0.60–0.61 on six unused sets (bar 0.90). Here the anchor's
own index is as good as re-embedding, so the loss is all in the adapter, and a plain ridge map beats
the fine-tuned one: the training target (coordinate regression) is the likely cause, not the data.
Two pre-registered tests have now failed. By the rule above, the coarse topic key (B) is the lead
asset; the hub stays a measured fallback. One more hub attempt is worth it only with a ranking
objective and retrieval data not yet used, and none that is license-clean is in reserve.

**B. Topic telemetry for LLM applications.** Teams need to know what users ask their assistant,
across languages, without reading the conversations. A frozen code is a label that is comparable
across weeks, teams and companies, which per-run clustering is not. It attaches to a trace as one
attribute. It needs an OpenTelemetry example, an evaluation on real prompts, and the LLM
comparison of §2.4.

**C. Agent tools.** A small read-only MCP server (`encode`, `analyze`, `compare`) gives coding and
data agents a deterministic, free way to group, dedupe and route text. Cheap to build once A or B
is proven.

**D. Dataset and evaluation curation.** Coverage maps ("which regions does my eval set miss?"),
cross-language dedupe, balance checks. Fits the existing Atlas.

**E. Routing and cache keys.** Plausible, unmeasured. Experimental until a benchmark exists.

**Speculative.** Codes as addresses an LLM can emit to reach memory. Interesting, no evidence;
not on the roadmap.

## 4. What would make it big

Standards grow by a wedge, a network effect and a contribution surface.

* **Wedge:** §3A, proven on real retrieval.
* **Network effect from frozen identifiers:** public datasets tagged with codes, so statistics
  are comparable across organisations. One tagged Hugging Face dataset is a start.
* **Contribution surface:** the adapter registry. Each new embedding model is a small,
  certifiable pull request. "Every notable embedding model gets a certified adapter within two
  weeks" keeps the project current without a rebuild.
* **A leaderboard people argue about:** rank embedding models by shared-address capacity and by
  hub retrieval loss. Model authors care where they rank; that brings attention the project
  cannot buy.
* **The paper:** a clear measurement that others can cite is worth more than a tool nobody has
  heard of.

## 5. The paper: what a strong reviewer will ask

| Question | Status | Action |
|---|---|---|
| What is the one claim? | Was a list of findings | Reframed around capacity in bits (done, D-057) |
| Why k-means? What do trivial codes score? | Missing | Baselines at equal bits (planned, pre-register) |
| Is the pass real or adaptive overfitting? | Run 4: not replicated on unused data (D-061) | Reported; framed as the protocol working |
| Does migration work on real retrieval? | Missing | Retrieval benchmark (planned, pre-register) |
| Where do thresholds come from? | Stated as fixed | Say plainly: chosen as round numbers before the runs; report full curves so readers can apply their own |
| Statistics? | CIs in run 3 only | CIs and replicate spread everywhere they are cheap |
| Related work? | Missing quantization, model stitching, backward-compatible embeddings, test-set reuse | Added (done) |
| Who are the authors? | Anonymous | Owner decision before submission |

## 6. Security and trust gaps

Code-level hardening is good (no pickles, pinned and hashed models, pinned CI, wheel check,
attestations, strict CSP, escaped output). The gaps were about claims and inputs:

| Gap | Action |
|---|---|
| Stored canonical vectors can be inverted to text; docs implied they were safer than text | Threat model and privacy docs corrected (done) |
| No single threat model | `docs/threat-model.md` (done) |
| Third-party adapter files: only extension and checksum checked | Structural validation and a size cap on load (done) |
| A third-party adapter can be a semantic backdoor (map trigger phrases to a chosen code) | Documented; registry adapters only by default (done) |
| Codes used as a guardrail | Stated: not a security boundary (done) |
| Unreleased "supported version", unpinned git install | Corrected in SECURITY.md and README (done) |
| Branch protection, signed tags, required reviews, private reporting | Owner settings, listed in RELEASING.md |

## 7. Sequence

1. **Run 4** (done, D-061): the pass did not replicate; v1.3 adapters became the default.
2. **Retrieval benchmark for the migration hub** (CPU, pre-registered): the wedge's proof.
3. **Baselines at equal bits** (CPU, pre-registered): the paper's missing control.
4. **LLM comparison** for topic labelling (needs an API budget; owner decision).
5. **Release mechanics** (owner): PyPI, hosted Atlas, repository settings, authorship.
6. **Then** adapters for widely used models, the telemetry example, the MCP server.

**Stop doing:** adding use cases or integrations before the wedge is proven; describing
unmeasured features as features; launching on "GPS for meaning".
