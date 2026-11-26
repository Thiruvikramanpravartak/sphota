# CLAUDE.md: operating notes for agents and maintainers

Sphota: readable, multilingual meaning codes for topic analytics, routing, caching and model
migration. A frozen, open, hierarchical code (`7F3A-C2-91-0B`) plus 32 regions for any text in any
language, reachable from many embedding models through adapters.

Working memory lives in the repo. Re-read these when resuming, in this order:
**PROGRESS.md** (status, measured numbers) → **PLAN.md** (milestones) → the last ten entries of
**DECISIONS.md** (every non-obvious choice, every pre-registration and result) →
**docs/research/strategic-review.md** (what the project is for and what is missing).

## What the project is (hold this before acting)

* **Thesis.** How many bits of a top-level code survive a change of language or of embedding
  model? Measured as *shared-address capacity* (`scripts/capacity.py`). Models are the binding
  constraint; a stronger anchor and nonlinear adapters moved it. The long-term goal is a "GPS for meaning"; do not pitch it as one
  (D-015). Fine codes are within-model precision until a confirmed gate pass.
* **Three assets, in order of evidence:** the migration hub (stored canonical vectors + adapters),
  the frozen coarse topic key (regions, themes), the measurement itself (gate, capacity).
* **The wedge is the migration hub.** Do not add use cases or integrations until it is proven on
  real retrieval. Unmeasured features are labelled experimental.

## Owner rules (never break; ask if one blocks you)

1. Push to `main`. Never force-push. No pull requests unless asked.
2. Do not publish to PyPI, GitHub Pages or Hugging Face. The rollout date is the owner's call.
3. Never modify the frozen release `src/sphota/data/v1/`. A new space needs an RFC and a
   confirmed gate pass.
4. No secrets in the repo. No file over 50 MB. No pickles anywhere.
5. **The bar is never lowered.** Gate D-017/D-018 and targets R1–R4 stay as written. Raising a bar
   or adding a requirement is allowed.
6. Publication intent (D-031): license-clean data only; every number in the paper comes from a
   script and a JSON file in `bench/results/`; negative results are reported.
7. Do not waste the owner's time or compute. They run GPU jobs by hand on Kaggle.

## Research discipline (how every experiment is run)

1. **Write the decision rule first.** Before any run that could change a claim or a default, add a
   DECISIONS entry with: the question, the data and its prior use, the exact configurations, the
   rule, and a prediction with numbers. Commit it before the run. Git history is the timestamp.
2. **One primary, declared in advance.** Everything else in the run is exploratory and is called a
   lead, never a result. A lead needs its own pre-registered confirmation on data it has not seen.
3. **Premortem before spending compute.** Assume the run failed or misled us and ask why. Read the
   code path against the real environment. Fix what you find, record it as an amendment.
4. **Plan one run, not many.** Compute the expensive thing once (embeddings) and sweep the cheap
   things on top. Put the primary first. Write partial results after every block. Keep a deadline
   guard. Never iterate one change per GPU session.
5. **Replicates are independent** in every random part (clustering seed *and* training seed).
   Report intervals where they are cheap. A pass needs every replicate.
6. **Track test-set reuse.** Each evaluation set has a ledger in DECISIONS: which runs it has
   judged. A set that has guided decisions cannot confirm them. Keep unused data in reserve.
7. **Report predictions against outcomes, including the wrong ones.** A falsified prediction is
   written down as falsified.
8. **Tiny-scale results are diagnostics.** They motivate a design; they are never quoted as
   findings, and they often do not survive a change of scale (D-054).
9. **Evidence ladder for any sentence you write:** *confirmed* (pre-registered, replicated, unused
   data) > *passed once* > *exploratory* > *diagnostic* > *unmeasured*. Say which one it is.

## Engineering discipline

* **Verify, then claim.** Do not write "works" for a path you have not executed. If something was
  not run, say so. Report failures with their output.
* **Test the whole path, including the last step.** Run 3 lost its result file to an untested
  summary cell. A smoke test must exercise every step the real run takes, with every model it
  loads, and must stop the job on failure.
* **Notebooks:** never `import sphota` in the kernel (it starts before the install); use
  `!python -m …`. Write the results archive before any summary. Keep caches out of the output
  directory. A CI test enforces the first two.
* **Edits by script:** assert that the text to replace exists. A silent no-op replacement has
  caused two bugs here.
* **Light core:** numpy only; torch and onnxruntime import lazily. Error messages say what to do
  next. Artifacts are `.npz` (`allow_pickle=False`) or `.json`, checksummed.
* **Every script takes `--scale {tiny,small,medium,full}`.** `small` ships; `medium` is one free
  GPU session.
* **Before every commit:** `ruff check . && ruff format --check . && mypy && pytest -m "not slow"`
  and `python scripts/paper_tables.py --check`. Commit new package data before building a wheel;
  `scripts/check_wheel.py` rejects untracked files on purpose.
* **Docs move with code.** A changed default or result updates README, the relevant doc page, the
  spec part, CHANGELOG, PROGRESS and the paper in the same commit. Stale claims are bugs: after a
  result, grep for sentences it makes false.

## Security discipline

* Threat model: `docs/threat-model.md`. Read it before touching loaders, downloads, CI or the Atlas.
* Models are pinned to a Hub commit in `src/sphota/data/models.json` and loaded with
  `trust_remote_code=False`. A new model gets a pin before its first use.
* Anything read from a user or the network is hostile: validate structure and size, escape on
  output, never build SQL or HTML by concatenating it.
* Stored canonical vectors are embeddings and can be inverted to text. Codes reveal topics. Never
  describe either as anonymous. Codes are not a security boundary.
* CI actions are pinned to commit SHAs; workflows have no default permissions; no long-lived tokens.

## Writing

Plain words, short sentences, numbers with their conditions (data, scale, replicates). State the
result and its limits in the same place. To the owner: lead with what changed and what they must
do; they are not a specialist and read on a phone. No hype words. No model or tool names in
commits, code or docs.

## Architecture

```
text ──encoder──▶ anchor vector (384-d, multilingual-e5-small, "query: " prefix, mean-pool, L2)
                        │  y = (normalize(x) - mu) @ W          (space.npz; PCA + meaning-LDA)
other model ──adapter──▶ canonical vector y (256-d)            (adapter sets v1 / v1.1 / v1.2)
                        │  residual k-means, 4 levels          (codebooks.npz)
                        ▼
          indices (i1,i2,i3,i4) + per-level confidence          (calibration.json temperatures)
                        │  affine permutation + Crockford base32 (codes.py)
                        ▼
                  "7F3A-C2-91-0B"  + labels (labels.json) + geometry (neighbors.npz)
```

* `src/sphota/codes.py`: code format (pure Python). **Frozen.**
* `src/sphota/release.py`: load and SHA-256-verify release artifacts.
* `src/sphota/space.py`: projection, quantization, confidence, stable mode. **Frozen behaviour.**
* `src/sphota/adapters.py`: adapter format, validation, sets and registry (default set: v1.2).
* `src/sphota/api.py`: public API. `encoders.py`: ONNX (default) / torch, pins, offline bundle.
* `src/sphota/refine.py`, `langid.py`: per-file groups; language keys.
* `src/sphota/usecases/`, `integrations/`, `cli.py`: applications on top of the core.
* `src/sphota/build/`: offline pipeline. `gate.py` (gate, sweeps for GPU runs 3–4),
  `adapters_v11.py` (adapter sets v1.1–v1.3), `adapter_study.py`, `domains.py`, `refine_study.py`.
* `src/sphota/data/v1/`: **the frozen release.** `data/adapters/`: adapter sets.
* `atlas/`: Meaning Atlas (Vite + TS). `docs/`: spec, site, paper. `notebooks/`: the Kaggle run.

## Commands

```bash
source .venv/bin/activate                     # uv venv with [dev] extras
pytest -m "not slow"                          # fast tests (no network)
ruff check . && ruff format --check . && mypy
python scripts/paper_tables.py                # regenerate paper/benchmark tables from JSON
python scripts/build_paper.py                 # paper PDF / LaTeX / HTML
python scripts/capacity.py                    # shared-address capacity from existing results
python -m sphota.build.data --scale small     # fetch data (cached in data/)
python -m sphota.build.adapters_v11 --scale small --set v1.2   # train + certify an adapter set
python -m sphota.build.gate v3sweep --scale tiny --grid smoke4 # smoke test of the GPU sweep
cd atlas && npm ci && npm run build           # Meaning Atlas
```

Branch: `main` (owner rule 1).
