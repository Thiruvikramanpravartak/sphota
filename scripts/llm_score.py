#!/usr/bin/env python3
# Copyright 2026 The Sphota Authors
# SPDX-License-Identifier: Apache-2.0
"""Score LLM topic labels against Sphota on the same public sample (D-058).

    python scripts/llm_score.py            # needs bench/llm-compare/llm-labels.jsonl + llm-run.json
    python scripts/llm_score.py --sphota-only

Every method produces one label per message. Measured identically for all:
* quality: V-measure against the gold MASSIVE intents (all 1,200 messages), and number of groups;
* cross-language consistency: share of (English, other language) pairs of the same command that
  get the same label;
* repeatability: agreement of a method with itself when re-run (Sphota: encoded twice);
* cost: messages per second on the hardware used, and tokens per message for the LLM.
Writes bench/results/llm-compare.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import v_measure_score

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "bench" / "llm-compare"


def norm(label: object) -> str:
    return " ".join(str(label).lower().replace("_", " ").split()) if label else "(missing)"


def metrics(rows: list[dict], labels: dict[str, str], gold: dict[str, str]) -> dict:
    ids = [r["id"] for r in rows]
    lab = [norm(labels.get(i)) for i in ids]
    y = [gold[r["group"]] for r in rows]
    by_group: dict[str, dict[str, str]] = defaultdict(dict)
    for r, lb in zip(rows, lab):
        by_group[r["group"]][r["lang"]] = lb
    pairs = [g[lg] == g["en"] for g in by_group.values() for lg in g if lg != "en" and "en" in g]
    per_lang = {
        lg: round(float(np.mean([g[lg] == g["en"] for g in by_group.values() if lg in g])), 4)
        for lg in sorted({r["lang"] for r in rows})
        if lg != "en"
    }
    return {
        "v_measure": round(float(v_measure_score(y, lab)), 4),
        "v_measure_en": round(
            float(
                v_measure_score(
                    [g for g, r in zip(y, rows) if r["lang"] == "en"],
                    [x for x, r in zip(lab, rows) if r["lang"] == "en"],
                )
            ),
            4,
        ),
        "groups": len(set(lab)),
        "missing": sum(x == "(missing)" for x in lab),
        "same_label_as_english": round(float(np.mean(pairs)), 4),
        "same_label_as_english_per_lang": per_lang,
    }


def repeat(rows: list[dict], a: dict, b: dict) -> dict:
    la = [norm(a.get(r["id"])) for r in rows]
    lb = [norm(b.get(r["id"])) for r in rows]
    return {
        "identical_label": round(float(np.mean([x == y for x, y in zip(la, lb)])), 4),
        "same_grouping_v_measure": round(float(v_measure_score(la, lb)), 4),
    }


def sphota_labels(rows: list[dict]) -> tuple[dict, dict, float]:
    from sphota.api import encode_with_vectors
    from sphota.usecases.analytics import refined_groups

    texts = [r["text"] for r in rows]
    t0 = time.time()
    codes, X = encode_with_vectors(texts)
    secs = time.time() - t0
    codes2, _ = encode_with_vectors(texts)  # repeatability: encode again
    out = {
        "theme (frozen first block)": {r["id"]: str(c).split("-")[0] for r, c in zip(rows, codes)},
        "region (32, frozen)": {r["id"]: c.region for r, c in zip(rows, codes)},
    }
    g = refined_groups(texts, X, codes)
    out["groups fitted to the file"] = {r["id"]: g["ids"][k] for r, k in zip(rows, g["labels"])}
    again = {
        "theme (frozen first block)": {r["id"]: str(c).split("-")[0] for r, c in zip(rows, codes2)}
    }
    return out, again, len(texts) / secs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sphota-only", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(line) for line in (DIR / "sample.jsonl").open(encoding="utf-8")]
    gold = json.loads((DIR / "gold.json").read_text(encoding="utf-8"))["gold_intent_by_group"]
    res: dict = {
        "design": "D-058",
        "n_messages": len(rows),
        "n_intents": len(set(gold.values())),
        "languages": sorted({r["lang"] for r in rows}),
        "methods": {},
        "repeatability": {},
    }
    sph, again, rate = sphota_labels(rows)
    for name, lab in sph.items():
        res["methods"][f"Sphota: {name}"] = metrics(rows, lab, gold)
    res["repeatability"]["Sphota: theme, encoded twice"] = repeat(
        rows, sph["theme (frozen first block)"], again["theme (frozen first block)"]
    )
    res["cost"] = {
        "Sphota": {"messages_per_second": round(rate, 1), "hardware": "4 vCPU, ONNX fp32, no GPU"}
    }
    labels_p, run_p = DIR / "llm-labels.jsonl", DIR / "llm-run.json"
    if not a.sphota_only:
        if not labels_p.exists():
            sys.exit(f"{labels_p} not found: run scripts/llm_label.py first, or pass --sphota-only")
        runs: dict[str, dict] = defaultdict(dict)
        for line in labels_p.open(encoding="utf-8"):
            r = json.loads(line)
            runs[r["run"]][r["id"]] = r["label"]
        meta = json.loads(run_p.read_text(encoding="utf-8"))
        names = {
            "taxonomy1": "LLM: taxonomy, then assign",
            "open1": "LLM: free-text label per message",
        }
        for key, name in names.items():
            res["methods"][name] = metrics(rows, runs[key], gold)
        res["repeatability"]["LLM: same taxonomy, assigned again"] = repeat(
            rows, runs["taxonomy1"], runs["taxonomy1-fixed"]
        )
        res["repeatability"]["LLM: new taxonomy (a report re-run next month)"] = repeat(
            rows, runs["taxonomy1"], runs["taxonomy2"]
        )
        res["repeatability"]["LLM: free-text labels, run again"] = repeat(
            rows, runs["open1"], runs["open2"]
        )
        st = meta["stats"]
        n_labelled = sum(len(v) for v in runs.values())
        res["cost"]["LLM"] = {
            "model": meta["model"],
            "messages_per_second": round(n_labelled / max(st["seconds"], 1e-9), 2),
            "tokens_per_message": round(
                (st["prompt_tokens"] + st["completion_tokens"]) / max(n_labelled, 1), 1
            ),
            "calls": st["calls"],
            "errors": st["errors"],
            "taxonomy_sizes": {k: len(v) for k, v in meta["taxonomies"].items()},
        }
    out = ROOT / "bench" / "results" / "llm-compare.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in res["methods"].items():
        print(
            f"{k:<42} V {v['v_measure']:.3f}  groups {v['groups']:>4}  same-as-English {v['same_label_as_english']:.3f}"
        )
    for k, v in res["repeatability"].items():
        print(
            f"repeat  {k:<48} identical {v['identical_label']:.3f}  grouping {v['same_grouping_v_measure']:.3f}"
        )
    print(json.dumps(res["cost"]))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
