#!/usr/bin/env python3
# Copyright 2026 The Sphota Authors
# SPDX-License-Identifier: Apache-2.0
"""Shared-address capacity: how many bits of a top-level code survive a change of language or of
embedding model? (D-057; descriptive analysis of existing result files, no new evaluation.)

    python scripts/capacity.py            # writes bench/results/capacity.json

For one build measured at several cell counts K, each gate criterion (coverage >= 60%, confident
translation agreement >= 80%, cross-model agreement >= 60%; D-017) falls as K grows. The capacity
of a criterion is log2 of the K at which it crosses its bar, by linear interpolation in log2 K
between the two measured sizes that bracket the bar. If every measured size passes, the capacity
is reported as a lower bound (">= log2 Kmax"); if none passes, as an upper bound ("< log2 Kmin").
No extrapolation is made. The capacity of a build is the minimum over the three criteria.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "bench" / "results"
BARS = {"coverage": 0.60, "translation_confident": 0.80, "cross_model": 0.60}


def crossing(points: list[tuple[int, float]], bar: float) -> dict:
    """points: (K, value) pairs. First crossing from the coarse side."""
    pts = sorted(points)
    if not pts:
        return {"bound": "none", "bits": None}
    if pts[0][1] < bar:
        return {"bound": "upper", "bits": round(math.log2(pts[0][0]), 2)}
    for (k0, v0), (k1, v1) in itertools.pairwise(pts):
        if v1 < bar:
            x0, x1 = math.log2(k0), math.log2(k1)
            return {"bound": "exact", "bits": round(x0 + (v0 - bar) / (v0 - v1) * (x1 - x0), 2)}
    return {"bound": "lower", "bits": round(math.log2(pts[-1][0]), 2)}


def capacity(series: dict[str, list[tuple[int, float]]]) -> dict:
    out = {
        c: {**crossing(series.get(c, []), bar), "points": sorted(series.get(c, []))}
        for c, bar in BARS.items()
    }
    have = [v for v in out.values() if v["bits"] is not None]
    # the build's capacity is set by its weakest criterion
    worst = min(have, key=lambda v: (v["bits"], v["bound"] != "upper"))
    out["overall"] = {"bits": worst["bits"], "bound": worst["bound"]}
    return out


def fmt(c: dict) -> str:
    if c["bits"] is None:
        return "n/a"
    return {"exact": "", "lower": "≥ ", "upper": "< "}[c["bound"]] + f"{c['bits']:.1f}"


def from_rows(rows: list[dict], keys=("coverage", "translation_confident", "cross_model")) -> dict:
    acc: dict = {k: defaultdict(list) for k in keys}
    for r in rows:
        for k in keys:
            if r.get(k) is not None:
                acc[k][r["K1"]].append(r[k])
    return {k: [(K, sum(v) / len(v)) for K, v in d.items()] for k, d in acc.items()}


def main() -> None:
    builds: dict[str, dict] = {}
    # 1. frozen s1 (multilingual-e5-small anchor, linear adapters), re-clustered (CPU, small scale)
    sweep = json.loads((RES / "l1-sweep.json").read_text(encoding="utf-8"))
    builds["e5-small anchor, linear adapters (frozen s1 re-clustered, CPU)"] = capacity(
        from_rows(sweep)
    )
    # 2. GPU runs 1-2 (medium scale): bge-m3 with linear adapters; with MLP adapters on 40k pairs
    for name, f in [
        ("bge-m3 anchor, linear adapters (GPU run 1)", "v2-gate-medium-bge-m3.json"),
        (
            "bge-m3 anchor, MLP adapters 40k, MASSIVE scatter (GPU run 2)",
            "v2-gate-medium-bge-m3-mlp-massive.json",
        ),
    ]:
        p = RES / f
        if p.exists():
            rows = [
                {"K1": r["K1"], **{k: r[k] for k in BARS if k in r}}
                for r in json.loads(p.read_text(encoding="utf-8"))["results"]
            ]
            builds[name] = capacity(from_rows(rows))
    # 3. GPU run 3 sweep (medium scale): mean over the two replicates
    p = RES / "v3-sweep-medium-bge-m3.json"
    if p.exists():
        rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
        for space, adapter, name in [
            (
                "massive_full",
                "mlp-120000-h1024+cmd",
                "bge-m3 anchor, MLP adapters 120k + commands, MASSIVE scatter (GPU run 3, primary)",
            ),
            (
                "none",
                "mlp-120000-h1024+cmd",
                "bge-m3 anchor, MLP adapters 120k + commands, no scatter (GPU run 3)",
            ),
            (
                "none",
                "mlp-120000-h2048+cmd",
                "bge-m3 anchor, MLP adapters 120k h2048 + commands, no scatter (GPU run 3)",
            ),
            ("none", "ridge-40000", "bge-m3 anchor, linear adapters, no scatter (GPU run 3)"),
        ]:
            sel = [
                r for r in rows if r["space"] == space and r["adapter"] == adapter and r["D"] == 256
            ]
            if sel:
                builds[name] = capacity(from_rows(sel))
    out = {
        "definition": __doc__.split("\n\n")[2].replace("\n", " "),
        "bars": BARS,
        "note": "Descriptive, post hoc (D-057). Evaluation set: FLORES-200 devtest. Collapse (criterion 4) "
        "is not monotone in K and is reported with the gate tables, not here.",
        "builds": {
            k: {**v, "summary": {c: fmt(v[c]) for c in [*BARS, "overall"]}}
            for k, v in builds.items()
        },
    }
    (RES / "capacity.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    for k, v in out["builds"].items():
        print(f"{k}\n    {v['summary']}")


if __name__ == "__main__":
    main()
