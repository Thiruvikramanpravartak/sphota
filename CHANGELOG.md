# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow SemVer.
The *space version* (`s1`) is independent of the library version and is frozen.

## [Unreleased]
### Changed
- Model migration is no longer described as "never re-index": a pre-registered retrieval benchmark
  (D-060, ArguAna and SciDocs) measured 37–61% of re-embedding nDCG@10.
### Added
- `python -m sphota.build.indomain` (D-062): adapters fine-tuned on a sample of the user's corpus,
  measured on six NanoBEIR sets (retention 0.60–0.61, claim not supported).
- `python -m sphota.build.retrieval` (D-060) and `python -m sphota.build.baselines` (D-059).
- 32 cross-language regions (`c.region`, `c.region_label_in(lang)`), names in 18 languages,
  checked by script, offensiveness and back-translation filters.
- `sphota analyze --by theme` (default): groups named by the file's own most confident texts.
- Meaning Atlas: "Analyze a file" (CSV/TSV/TXT/JSONL, in the browser), CSV export, "exact codes"
  switch (fp32 model, identical to Python), 7 more label languages.
- Per-file refined groups (`sphota analyze --by auto`, Atlas "Groups"): groups fitted to one file,
  tied to stable theme codes (`WJX1.2`), language-aware; `--csv` row export;
  `sphota.refine`, `sphota.langid` (51-language identifier), `encode_with_vectors` (D-041/D-042).
- `sphota.unsupported_script()` and a warning when encoding Ol Chiki / Meetei Mayek text.
- `Sphota.confident_label()`; `label_confident` in `to_dict()`.
- Benchmarks: 19 Indian languages (FLORES); GPU decision gate at medium scale (failed, D-022).
- GitHub workflows for PyPI trusted publishing and GitHub Pages (manual).
- `docs/threat-model.md`: adversaries, defences, and what remains (stored vectors can be inverted;
  adapters from untrusted authors; codes are not a security boundary).
- Adapter files are validated before use: expected arrays only, shapes, finite values, and a
  declared-size limit (`SPHOTA_MAX_ADAPTER_MB`).
- `scripts/capacity.py`: shared-address capacity in bits for every measured build (D-057).
- Adapter set **v1.3**, the default (D-056, D-061): 400k sentence pairs and every MASSIVE-train
  command. FLORES same-cell agreement +6.8 points over v1.2; commands and migration recall unchanged.
  `adapters="v1.2"` selects the previous set.
- Adapter set **v1.2** (D-052, D-053): the v1.1 recipe plus short-command training
  pairs. Held-out commands: +23 points same-cell agreement; sentences and migration recall unchanged.
  `adapters="v1.1"` selects the previous set.
- Adapter set **v1.1** (`adapters="v1"` / `SPHOTA_ADAPTERS=v1` for the linear set):
  nonlinear adapters for all five registry models, about twice the same-cell agreement with the
  anchor (D-028, D-030); new adapter kind `mlp2` in spec part 7.
- Supply-chain hardening: pinned, hash-verified model downloads; pinned CI actions; isolated,
  attested releases with a wheel-content check; Atlas serves all code itself under a strict CSP.
### Changed
- Positioning: "readable, multilingual meaning codes for topic analytics, routing, caching and
  model migration" (no longer "GPS for meaning").
- `sphota encode` no longer prints cell topic labels unless `--labels` is given (D-024).
- Atlas: transformers.js 4, Vite 8, TypeScript 7.
### Fixed
- Atlas: negative canvas radius on freshly placed markers.

## [1.0.0rc1]
### Added
- Space v1 (`s1`): frozen canonical projection (meaning-LDA on e5-small), 4-level residual
  codebook (4096/256/256/256), calibrated per-level confidence, labels in 11 languages,
  native keyphrases, L1 neighbour table.
- Certified adapters: all-MiniLM-L6-v2, bge-small-en-v1.5, gte-small, paraphrase-multilingual-
  MiniLM-L12-v2, LaBSE.
- Python SDK and CLI: encode, explain, similarity, neighbors, path, alternates, top-k codes,
  fingerprint/compare/diff, from_vector with adapters, offline bundles.
- Adapters and registry; `train-adapter` and `certify`.
- Benchmark suite and leaderboard; use-case modules; integrations; Meaning Atlas.
