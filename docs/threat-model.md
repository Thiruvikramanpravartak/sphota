# Threat model

What Sphota protects, from whom, and what it does not protect. Read with
[SECURITY.md](https://github.com/thiruvikramanpravartak/sphota/blob/main/SECURITY.md) (how to
report, how releases are made) and [spec Part 9](spec/09-security-privacy.md).

## What is worth protecting

| Asset | Why it matters |
|---|---|
| The user's machine | The library loads model weights and data files; none may run code. |
| The frozen standard | A code must mean the same thing for everyone. A silently changed file breaks that. |
| The user's text | Often personal or confidential. Codes and vectors derived from it carry part of it. |
| Decisions made from codes | Routing, caching and analytics act on codes. A manipulated code misdirects them. |
| The release channel | A poisoned package reaches every user at once. |

## Who might attack, and how

| Adversary | Attack | Defence | What remains |
|---|---|---|---|
| Supply-chain attacker (model hub, package index, CI action) | Replace a model, a wheel or a build step | Models pinned to a commit and hash-checked; CI actions pinned to commit SHAs; no stored tokens; the wheel is built in isolation and must equal the tracked source byte for byte; provenance attestations | A compromise of the pinned commit's host before pinning; the maintainer's own account. Repository settings (branch protection, required review, signed tags) are owner actions listed in `RELEASING.md`. |
| Author of a malicious file (release, adapter, bundle) | Code execution through deserialization; zip bomb; path traversal | `.npz` with `allow_pickle=False` and `.json` only; SHA-256 manifest; bundles cannot reference outside paths; adapter files are checked for expected arrays, shapes, finite values and declared size before use | Large but valid inputs cost memory and time. |
| Author of a **dishonest adapter** | An adapter that maps chosen phrases to a chosen code (a semantic backdoor) while passing certification on ordinary text | Registry adapters only by default, each with a checksum and a certificate; custom adapters are an explicit opt-in | **Not detectable in general.** Use adapters you trained or from a source you trust. A checksum proves integrity, not intent. |
| Author of hostile text (a file to analyze, a message to route) | HTML or spreadsheet-formula injection through reports; steering a text into a chosen region | Reports escape all text; CSV exports neutralize formulas; the Atlas has a strict Content Security Policy and loads no third-party code | **Codes can be steered.** Keyword stuffing moves a text between regions. Codes are not a security boundary. |
| Someone who obtains stored codes | Learn topics; test whether a guessed text is in the dataset | `max_level` limits depth at encoding time; `--min-count` suppresses small groups | Codes reveal topics by design. Full codes of personal data are personal data. |
| Someone who obtains **stored canonical vectors** | Reconstruct the text | None in the library | **Vectors are embeddings, and embeddings can be inverted to text** with high fidelity (Morris et al., 2023). Adapters make the space public, which helps the attacker. Protect stored vectors exactly as you protect the text. |
| A user of the hosted Atlas | — | Text is encoded in the browser; nothing is uploaded; no analytics | The model is fetched from Hugging Face, which sees the request. |

## What Sphota is not

* **Not anonymization, not encryption.** Neither codes nor vectors.
* **Not a guardrail.** Do not use a code or a region for moderation, access control or any
  decision an adversary benefits from changing.
* **Not robust confidence.** Confidence is calibrated on natural translation and paraphrase noise.
  It says nothing about adversarial text.
* **Not unbiased.** The space was fitted on Wikipedia, FLORES and Tatoeba in 12 languages. Some
  languages fail outright (Santali is placed confidently in wrong regions; see the benchmark).
  A confident wrong code about a person's message is a harm; check coverage for your language.

## Using it safely: a short checklist

1. Install a tagged release and verify its attestation (SECURITY.md). Until the first release,
   pin the git commit you install.
2. Set `SPHOTA_OFFLINE=1` in production after the first model download, or ship a bundle.
3. Share codes outside your trust boundary only at `max_level=1` or `2`, aggregated, with a
   minimum group size.
4. Treat stored canonical vectors as you treat the source text.
5. Use registry adapters, or adapters you trained yourself.
6. Never let a code alone authorize anything.
