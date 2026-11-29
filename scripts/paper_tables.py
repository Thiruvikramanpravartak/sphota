#!/usr/bin/env python3
# Copyright 2026 The Sphota Authors
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the paper's (and docs/benchmark.md's) result tables from ``bench/results/*.json`` (D-031: every number in the
paper comes from a script). Tables live between markers in docs/paper/sphota.md:

    <!-- table:NAME -->
    ...generated...
    <!-- /table -->

    python scripts/paper_tables.py            # rewrite the tables in place
    python scripts/paper_tables.py --check    # exit 1 if the paper is out of date
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"
PAPER = ROOT / "docs" / "paper" / "sphota.md"
TARGETS = [PAPER, ROOT / "docs" / "benchmark.md"]


def pct(x: float | None, d: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def load(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def t_gpu() -> str:
    rows = [
        "| Run | Anchor | Adapters | L1 cells | Coverage (≥ 60%) | Translation, confident (≥ 80%) | Cross-model (≥ 60%) | Worst collapse (≤ 5%) | Pass |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    runs = [
        ("1", "v2-gate-medium-me5-small.json", "multilingual-e5-small", "linear"),
        ("1", "v2-gate-medium-labse.json", "LaBSE", "linear"),
        ("1", "v2-gate-medium-bge-m3.json", "bge-m3", "linear"),
        (
            "2",
            "v2-gate-medium-labse-mlp-massive.json",
            "LaBSE (+ MASSIVE scatter)",
            "MLP, 20k–40k pairs",
        ),
        (
            "2",
            "v2-gate-medium-bge-m3-mlp-massive.json",
            "bge-m3 (+ MASSIVE scatter)",
            "MLP, 40k pairs",
        ),
    ]
    for run, f, name, kind in runs:
        if not (RES / f).exists():
            continue
        for r in load(f)["results"]:
            v = r["verdict"]
            n = sum(x["pass"] for x in v.values())
            rows.append(
                f"| {run} | {name} | {kind} | {r['K1']} | {pct(v['1_coverage']['value'])} | "
                f"{pct(v['2_translation_confident']['value'])} | {pct(v['3_cross_model']['value'])} | "
                f"{pct(v['4_collapse_max']['value'])} | {n}/4 |"
            )
    return "\n".join(rows)


def t_adapters() -> str:
    d = load("adapter-study-small.json")["models"]
    rows = [
        "| Model | Adapter | Same cell (4096) | Same cell (256) | Same region (32) |",
        "|---|---|---|---|---|",
    ]
    for m, v in d.items():
        for k, label in [
            ("procrustes", "rotation"),
            ("ridge", "linear (v1)"),
            ("mlp", "residual MLP"),
            ("mlp+code", "MLP + L1 code loss"),
            ("mlp+hier", "MLP + L1/region loss"),
        ]:
            x = v[k]
            rows.append(
                f"| {m.split('/')[-1]} | {label} | {pct(x['l1_4096']['all'])} | "
                f"{pct(x['cells_256']['all'])} | {pct(x['regions_32']['all'])} |"
            )
    small = [m for m in d if not any(x in m for x in ("e5-base", "bge-base", "distiluse", "mxbai"))]
    for group, members in [("5 small models", small), (f"all {len(d)} models", list(d))]:
        for k, label in [("ridge", "linear (v1)"), ("mlp", "residual MLP")]:
            a = [
                sum(d[m][k][g]["all"] for m in members) / len(members)
                for g in ["l1_4096", "cells_256", "regions_32"]
            ]
            rows.append(
                f"| **mean, {group}** | **{label}** | **{pct(a[0])}** | **{pct(a[1])}** | **{pct(a[2])}** |"
            )
    return "\n".join(rows)


def t_scaling() -> str:
    sc = load("adapter-study-small.json")["scaling"]
    models = list(sc)
    head = (
        "| Training pairs | "
        + " | ".join(f"{m.split('/')[-1]}: linear | MLP" for m in models)
        + " |"
    )
    rows = [head, "|---|" + "---|---|" * len(models)]
    for n in ["2500", "5000", "10000", "20000", "40000"]:
        rows.append(
            f"| {int(n):,} | "
            + " | ".join(
                f"{pct(sc[m][n]['ridge'])} | {pct(sc[m][n].get('mlp+hier', sc[m][n].get('mlp+code')))}"
                for m in models
            )
            + " |"
        )
    return "\n".join(rows)


def t_v11() -> str:
    d = load("adapters-v1.1-small.json")
    rows = [
        "| Model | Same cell, English (v1 → v1.1) | Same cell, 12 languages (v1 → v1.1) | Migration recall@10 (v1 → v1.1) | Grade |",
        "|---|---|---|---|---|",
    ]
    for m, v in d.items():
        a, b = v["v1"], v["v1.1"]

        def first(c, key):  # models added in v1.1 only have no v1 certificate (D-046)
            return c[key][0] if c else None

        rows.append(
            f"| {m.split('/')[-1]} | {pct(first(a, 'agreement_same_text_en'))} → {pct(b['agreement_same_text_en'][0])} | "
            f"{pct(first(a, 'agreement_same_text'))} → {pct(b['agreement_same_text'][0])} | "
            f"{pct(v['retrieval_r10_en']['v1'])} → {pct(v['retrieval_r10_en']['v1.1'])} | {b['grade']} |"
        )
    return "\n".join(rows)


def t_indic() -> str:
    d = load("indic-small.json")
    rows = [
        "| Language | Region = English | Agreement when both confident | First block = English | Retrieval@1 | Top-region share |",
        "|---|---|---|---|---|---|",
    ]
    e = d["english"]
    rows.append(f"| English (reference) | | | | | {pct(e['top_region_share'])} |")
    for m in d["languages"].values():
        rows.append(
            f"| {m['name']} | {pct(m['region_agree'])} | {pct(m['region_agree_confident'])} | "
            f"{pct(m['l1_agree'])} | {pct(m['retrieval_at_1'])} | {pct(m['top_region_share'])} |"
        )
    return "\n".join(rows)


def _dom() -> dict:
    return load("domains-small.json")["domains"]


DOMAIN_NAMES = {
    "conversational": "Conversational (MASSIVE)",
    "customer_support": "Customer support (Banking77)",
    "technical_qa": "Technical Q&A (Stack Exchange)",
    "science": "Science (arXiv titles)",
    "reviews_indic": "Product reviews (IndicReviews)",
}


def t_domains() -> str:
    d = _dom()
    rows = [
        "| Domain | Lang. | n | Labels | Sphota themes: V / purity (groups) | k-means, same #groups: V / purity | Sphota regions: V | k-means 32: V | k-means true k: V | TF-IDF: V |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, name in DOMAIN_NAMES.items():
        for lg, x in d[key]["grouping"].items():
            t, k = x["sphota_themes"], x["kmeans_same_as_themes"]
            rows.append(
                f"| {name} | {lg} | {x['n']:,} | {x['labels']} | {t['v_measure']:.3f} / {pct(t['purity'], 0)} ({t['groups']}) | "
                f"{k['v_measure']:.3f} / {pct(k['purity'], 0)} | {x['sphota_regions']['v_measure']:.3f} | "
                f"{x['kmeans_32']['v_measure']:.3f} | {x['kmeans_k_true']['v_measure']:.3f} | "
                f"{x['tfidf_kmeans_k_true']['v_measure']:.3f} |"
            )
    return "\n".join(rows)


def t_xling() -> str:
    d = _dom()
    c, r = d["conversational"]["cross_lingual_vs_en"], d["reviews_indic"]["cross_lingual_vs_hi"]
    rows = ["| Data (pivot) | Language | Same theme | Same region |", "|---|---|---|---|"]
    rows += [
        f"| MASSIVE (English) | {lg} | {pct(v['same_theme'])} | {pct(v['same_region'])} |"
        for lg, v in c.items()
    ]
    rows += [
        f"| IndicReviews (Hindi) | {lg} | {pct(v['same_theme'])} | {pct(v['same_region'])} |"
        for lg, v in r.items()
    ]
    return "\n".join(rows)


def t_xmodel() -> str:
    x = _dom()["conversational"]["cross_model_pmMiniLM"]
    rows = [
        "| MASSIVE language | Adapter | Same theme as anchor | Same region as anchor |",
        "|---|---|---|---|",
    ]
    for lg in ["en", "hi"]:
        for s in ["v1", "v1.1"]:
            v = x[f"{lg}_{s}"]
            rows.append(f"| {lg} | {s} | {pct(v['same_theme'])} | {pct(v['same_region'])} |")
    return "\n".join(rows)


def t_code() -> str:
    d = _dom()["code"]["per_language"]
    rows = [
        "| Language | n | Doc and code: same theme | same region | Retrieval R@1 / R@10, raw anchor | canonical space |",
        "|---|---|---|---|---|---|",
    ]
    for lg, v in d.items():
        a, c = v["retrieval_raw_anchor"], v["retrieval_canonical"]
        rows.append(
            f"| {lg} | {v['n']} | {pct(v['same_theme'])} | {pct(v['same_region'])} | "
            f"{pct(a['r@1'])} / {pct(a['r@10'])} | {pct(c['r@1'])} / {pct(c['r@10'])} |"
        )
    return "\n".join(rows)


def t_refine() -> str:
    rows = [
        "| Round | Winner (chosen on dev) | Fresh test data | R1 quality | R2 stable | R3 mixed languages | R4 speed |",
        "|---|---|---|---|---|---|---|",
    ]
    r1 = load("refine-study-small.json")
    w = r1["winner"]
    t = r1["test"][w]
    rows.append(
        f"| 1 | {w} | test splits (22 sets) | {t['R1_passed']}/{t['datasets']} | "
        f"{'pass' if t['R2_pass'] else 'fail'} | {sum(x['pass'] for x in t['R3'].values())}/{len(t['R3'])} | "
        f"{'pass' if r1['R4']['R4_python_pass'] else 'fail'} |"
    )
    fresh = {
        2: "confirmation set 1",
        3: "set 2 (13 new MASSIVE languages)",
        4: "set 3 (24 more languages)",
        5: "set 4 (MASSIVE validation)",
        6: "set 5 (Stack Exchange, arXiv, MasakhaNEWS train, FLORES)",
    }
    for n in range(2, 7):
        d = load(f"refine-round{n}-small.json")
        r3 = d["R3"]
        rows.append(
            f"| {n} | {d['winner']} | {fresh[n]} | {d['R1_passed']}/{d['R1_sets']} | "
            f"{'pass' if d['R2_pass'] else 'fail'} | {sum(x['pass'] for x in r3.values())}/{len(r3)} | "
            f"{'pass' if d['R4']['R4_python_pass'] else 'fail'} |"
        )
    return "\n".join(rows)


def t_shorttext() -> str:
    rows = [
        "| MASSIVE meanings in the scatter | Cells | Short commands, same cell as English | Coverage | Translation, confident | Cross-model | Worst collapse |",
        "|---|---|---|---|---|---|---|",
    ]
    for f, label in [
        ("shorttext-baseline-small.json", "0 (baseline)"),
        ("shorttext-massive-n800-small.json", "800"),
        ("shorttext-massive-n2500-small.json", "2,500"),
        ("shorttext-massive-small.json", "11,492"),
    ]:
        for r in load(f)["results"]:
            rows.append(
                f"| {label} | {r['K1']} | {pct(r['massive_xling_same_cell']['mean'])} | {pct(r['coverage'])} | "
                f"{pct(r['translation_confident'])} | {pct(r.get('cross_model'))} | {pct(r['collapse_max'])} ({r['collapse_worst_lang']}) |"
            )
    return "\n".join(rows)


def _sweep_rows(res: dict, k: int, d: int = 256) -> dict:
    out: dict = {}
    for r in res["rows"]:
        if r["K1"] == k and r["D"] == d:
            out.setdefault((r["space"], r["adapter"]), []).append(r)
    return out


def _pair(rs: list, key: str) -> str:
    return " / ".join(pct(r[key]) for r in sorted(rs, key=lambda r: r["seed"]))


def t_sweep() -> str:
    """GPU run 3 (D-050/D-051/D-054): every space x adapter at 256 cells, both replicates."""
    res = load("v3-sweep-medium-bge-m3.json")
    names = {"massive_full": "+ all MASSIVE", "massive800": "+ 800 MASSIVE", "none": "none"}
    rows = [
        "| Scatter | Adapter | Coverage | Translation, confident | Cross-model | Commands, cross-model | Worst collapse | Pass |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (sp, ad), rs in _sweep_rows(res, 256).items():
        star = (
            " **(primary)**"
            if (sp, ad) == (res["primary"]["space"], res["primary"]["adapter"])
            else ""
        )
        rows.append(
            f"| {names[sp]} | {ad}{star} | {_pair(rs, 'coverage')} | {_pair(rs, 'translation_confident')} | "
            f"{_pair(rs, 'cross_model')} | {_pair(rs, 'cross_model_commands')} | "
            f"{_pair(rs, 'collapse_max')} | {' / '.join(str(r['passes']) for r in rs)} |"
        )
    return "\n".join(rows)


def t_sweep_k() -> str:
    """Run 3: the primary adapter across cell counts and widths, plus the e5-large anchor."""
    res = load("v3-sweep-medium-bge-m3.json")
    rows = [
        "| Anchor | Scatter | Width D | Cells | Coverage | Translation, confident | Cross-model [95% CI, rep 0] | Worst collapse | Pass |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    ad = res["primary"]["adapter"]

    def add(anchor, r_all, sp, d, k):
        rs = [r for r in r_all if (r["space"], r["adapter"], r["D"], r["K1"]) == (sp, ad, d, k)]
        if not rs:
            return
        lo, hi = sorted(rs, key=lambda r: r["seed"])[0]["cross_model_ci95"]
        rows.append(
            f"| {anchor} | {sp} | {d} | {k} | {_pair(rs, 'coverage')} | {_pair(rs, 'translation_confident')} | "
            f"{_pair(rs, 'cross_model')} [{pct(lo)}–{pct(hi)}] | {_pair(rs, 'collapse_max')} | "
            f"{' / '.join(str(r['passes']) for r in rs)} |"
        )

    for sp in ("massive_full", "none"):
        for k in (256, 512, 1024):
            add("bge-m3", res["rows"], sp, 256, k)
    for d in (128, 384):
        add("bge-m3", res["rows"], "massive_full", d, 256)
    if (RES / "v3-sweep-medium-me5-large-anchor2.json").exists():
        e5 = load("v3-sweep-medium-me5-large-anchor2.json")
        for sp in ("massive_full", "none"):
            for k in (256, 512):
                add("multilingual-e5-large", e5["rows"], sp, 256, k)
    return "\n".join(rows)


def t_capacity() -> str:
    """Shared-address capacity in bits (D-057; scripts/capacity.py)."""
    d = load("capacity.json")
    rows = [
        "| Build | Coverage | Translation, confident | Cross-model | Capacity (bits) |",
        "|---|---|---|---|---|",
    ]
    for name, b in d["builds"].items():
        s = b["summary"]
        rows.append(
            f"| {name} | {s['coverage']} | {s['translation_confident']} | {s['cross_model']} | "
            f"**{s['overall']}** |"
        )
    return "\n".join(rows)


def t_baselines() -> str:
    """Baselines at equal bits (D-059): translation / cross-model agreement and chance."""
    d = load("baselines-small.json")
    names = {
        "kmeans": "k-means on the meaning space (Sphota)",
        "random_centroids": "random centroids, same space",
        "kmeans_pca_only": "k-means on PCA only (no meaning-LDA)",
        "pca_signs": "PCA signs",
        "hyperplanes": "random hyperplanes (LSH)",
    }
    rows = [
        "| Method | 32 cells (5 bits) | 256 cells (8 bits) | 4096 cells (12 bits) |",
        "|---|---|---|---|",
    ]
    for key, label in names.items():
        cells = []
        for K in ("32", "256", "4096"):
            r = d["methods"][K][key]
            xm = f" / {pct(r['cross_model'])}" if "cross_model" in r else " / n/a"
            cells.append(f"{pct(r['translation'])}{xm}")
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    chance = " | ".join(pct(d["methods"][K]["kmeans"]["chance"]) for K in ("32", "256", "4096"))
    rows.append(f"| *chance, same cell sizes as k-means* | {chance} |")
    return "\n".join(rows)


def t_confirm4() -> str:
    """GPU run 4 part A (D-055/D-061): confirmation on NTREX-128, three new replicates."""
    res = load("v4-confirm-medium-bge-m3.json")
    names = {"none": "C2: no scatter", "massive_full": "C1: all-MASSIVE scatter (run 3's primary)"}
    rows = [
        "| Configuration | Replicate | Coverage | Translation, confident | Cross-model [95% CI] | Worst collapse | Criteria | FLORES cross-model |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in res["rows"]:
        n, f = r["evals"]["ntrex"], r["evals"]["flores"]
        lo, hi = n["cross_model_ci95"]
        rows.append(
            f"| {names[r['space']]} | {r['seed']} | {pct(n['coverage'])} | "
            f"{pct(n['translation_confident'])} | {pct(n['cross_model'])} [{pct(lo)}–{pct(hi)}] | "
            f"{pct(n['collapse_max'])} | {n['passes']}/4 | {pct(f['cross_model'])} |"
        )
    return "\n".join(rows)


def t_v13() -> str:
    """v1.2 -> v1.3 (D-056/D-061): local CPU re-certification, same held-out data."""
    d = load("adapters-v1.3-small.json")
    rows = [
        "| Model | FLORES same cell, English | FLORES same cell, 12 languages | Commands, same cell, English | Commands, same region, English | Grade |",
        "|---|---|---|---|---|---|",
    ]
    for m, v in d.items():
        a, b, c = v["v1.2"], v["v1.3"], v["commands"]
        rows.append(
            f"| {m.split('/')[-1]} | {pct(a['agreement_same_text_en'][0])} → {pct(b['agreement_same_text_en'][0])} | "
            f"{pct(a['agreement_same_text'][0])} → {pct(b['agreement_same_text'][0])} | "
            f"{pct(c['v1.2']['l1_en'])} → {pct(c['v1.3']['l1_en'])} | "
            f"{pct(c['v1.2']['region_en'])} → {pct(c['v1.3']['region_en'])} | {b['grade']} |"
        )
    return "\n".join(rows)


def t_retrieval() -> str:
    """Migration hub on real retrieval (D-060): nDCG@10, mean of the 7 v1.2 models."""
    d = load("retrieval-small.json")
    lead = load("retrieval-leads-small.json")
    rows = [
        "| Condition (nDCG@10, mean of 7 query models) | ArguAna | SciDocs |",
        "|---|---|---|",
    ]

    def cell(name: str, f) -> str:
        return (
            f"| {name} | "
            + " | ".join(f(n, d["datasets"][n]) for n in ("arguana", "scidocs"))
            + " |"
        )

    def mean_lead(n: str, key: str) -> str:
        v = [x[key]["ndcg@10"] for x in lead["datasets"][n].values() if key in x]
        return f"{sum(v) / len(v):.3f}"

    rows += [
        cell(
            "re-embed documents and queries with the new model",
            lambda n, o: f"{o['summary']['reembed_ndcg']:.3f}",
        ),
        cell(
            "old index, old query model (anchor, raw)",
            lambda n, o: f"{o['old_index']['ndcg@10']:.3f}",
        ),
        cell(
            "hub ceiling: anchor on both sides, through s1",
            lambda n, o: f"{o['hub_ceiling']['ndcg@10']:.3f}",
        ),
        cell(
            "**hub**: anchor documents in s1, new-model queries via v1.2 adapter",
            lambda n, o: f"**{o['summary']['hub_ndcg']:.3f}**",
        ),
        cell(
            "pairwise ridge map into the anchor's raw space",
            lambda n, o: f"{o['summary']['pairwise_ndcg']:.3f}",
        ),
        cell(
            "*lead:* same ridge map, scored in s1", lambda n, o: mean_lead(n, "pairwise_canonical")
        ),
        cell(
            "hub retention (hub / re-embed, mean of per-model ratios)",
            lambda n, o: f"{o['summary']['hub_retention_mean']:.2f}",
        ),
        cell(
            "rule (a) retention ≥ 0.90 / (b) hub ≥ pairwise − 1 pt",
            lambda n, o: (
                ("pass" if o["rule"]["a_retention_ge_0.90"] else "fail")
                + " / "
                + ("pass" if o["rule"]["b_hub_ge_pairwise_minus_1pt"] else "fail")
            ),
        ),
    ]
    return "\n".join(rows)


def t_indomain() -> str:
    """In-domain adapters (D-062): nDCG@10 per set, mean of 7 query models."""
    d = load("indomain-small.json")
    sm = d["summary"]
    sets = sm["primary_datasets"]
    ds = d["datasets"]
    models = list(ds[sets[0]]["models"])

    def mean(n: str, f) -> float:
        return sum(f(ds[n]["models"][m]) for m in models) / len(models)

    def row(name: str, f, pooled: str) -> str:
        return f"| {name} | " + " | ".join(f"{f(n):.3f}" for n in sets) + f" | {pooled} |"

    rows = [
        "| Condition (nDCG@10, mean of 7 query models) | " + " | ".join(sets) + " | Pooled |",
        "|---|" + "---|" * (len(sets) + 1),
        row(
            "re-embed with the new model",
            lambda n: mean(n, lambda r: r["reembed"]["ndcg@10"]),
            f"{sm['reembed_ndcg']:.3f}",
        ),
        row(
            "old index, old query model (anchor, raw)",
            lambda n: ds[n]["old_index"]["ndcg@10"],
            f"{sm['old_index_ndcg']:.3f}",
        ),
        row(
            "hub ceiling: anchor on both sides, through s1",
            lambda n: ds[n]["hub_ceiling"]["ndcg@10"],
            f"{sm['hub_ceiling_ndcg']:.3f}",
        ),
        row(
            "hub, zero-shot v1.3 adapter",
            lambda n: mean(n, lambda r: r["hub_v13"]["ndcg@10"]),
            f"{sm['hub_v13_ndcg']:.3f}",
        ),
    ]
    for s in sorted(sm["replicates"]):
        r = sm["replicates"][s]
        rows.append(
            row(
                f"**hub, in-domain adapter (1,000 documents), replicate {s}**",
                lambda n, s=s: mean(n, lambda x: x["hub_indomain"][s]["ndcg@10"]),
                f"**{r['hub_indomain_ndcg']:.3f}**",
            )
        )
    for k in ("250", "4000"):
        rows.append(
            row(
                f"*lead:* in-domain adapter, {int(k):,} documents (seed 0)",
                lambda n, k=k: mean(n, lambda x: x["hub_indomain_n"][k]["ndcg@10"]),
                f"{sum(mean(n, lambda x, k=k: x['hub_indomain_n'][k]['ndcg@10']) for n in sets) / len(sets):.3f}",
            )
        )
    rows.append(
        row(
            "*lead:* ridge map fitted on the 1,000 in-domain pairs only",
            lambda n: mean(n, lambda x: x["ridge_indomain"]["ndcg@10"]),
            f"{sum(mean(n, lambda x: x['ridge_indomain']['ndcg@10']) for n in sets) / len(sets):.3f}",
        )
    )
    for s in sorted(sm["replicates"]):
        r = sm["replicates"][s]
        rows.append(
            f"| retention, replicate {s} (in-domain hub / re-embed) | "
            + " | ".join(f"{r['retention_per_dataset'][n]:.2f}" for n in sets)
            + f" | {r['retention']:.2f} |"
        )
    rows.append(
        "| rule (a) pooled ≥ 0.90 / (b) every set ≥ 0.80, both replicates | "
        + " | ".join("" for _ in sets)
        + " | "
        + ("pass" if all(r["pooled_ge_0.90"] for r in sm["replicates"].values()) else "fail")
        + " / "
        + ("pass" if all(r["every_dataset_ge_0.80"] for r in sm["replicates"].values()) else "fail")
        + " |"
    )
    return "\n".join(rows)


def t_v12() -> str:
    """v1.1 -> v1.2 (D-052): held-out MASSIVE commands and the FLORES certificate."""
    d = load("adapters-v1.2-small.json")
    rows = [
        "| Model | Commands, same cell, English | Commands, same cell, 12 languages | Commands, same region, English | FLORES same cell, English | Grade |",
        "|---|---|---|---|---|---|",
    ]
    for m, v in d.items():
        c, a, b = v["commands"], v["v1.1"], v["v1.2"]
        ml = len(c["v1.2"]["per_lang"]) > 1
        rows.append(
            f"| {m.split('/')[-1]} | {pct(c['v1.1']['l1_en'])} → {pct(c['v1.2']['l1_en'])} | "
            + (
                f"{pct(c['v1.1']['l1_all'])} → {pct(c['v1.2']['l1_all'])}"
                if ml
                else "n/a (English model)"
            )
            + f" | {pct(c['v1.1']['region_en'])} → {pct(c['v1.2']['region_en'])} | "
            f"{pct(a['agreement_same_text_en'][0])} → {pct(b['agreement_same_text_en'][0])} | {b['grade']} |"
        )
    return "\n".join(rows)


TABLES = {
    "gpu": t_gpu,
    "adapters": t_adapters,
    "scaling": t_scaling,
    "v11": t_v11,
    "v12": t_v12,
    "capacity": t_capacity,
    "baselines": t_baselines,
    "retrieval": t_retrieval,
    "confirm4": t_confirm4,
    "v13": t_v13,
    "indomain": t_indomain,
    "sweep": t_sweep,
    "sweepk": t_sweep_k,
    "indic": t_indic,
    "domains": t_domains,
    "xling": t_xling,
    "xmodel": t_xmodel,
    "code": t_code,
    "refine": t_refine,
    "shorttext": t_shorttext,
}


def render(text: str) -> str:
    def sub(m: re.Match) -> str:
        name = m.group(1)
        return f"<!-- table:{name} -->\n{TABLES[name]()}\n<!-- /table -->"

    return re.sub(r"<!-- table:(\w+) -->.*?<!-- /table -->", sub, text, flags=re.S)


if __name__ == "__main__":
    stale = []
    for path in TARGETS:
        src = path.read_text(encoding="utf-8")
        out = render(src)
        if out != src:
            stale.append(path.name)
            if "--check" not in sys.argv:
                path.write_text(out, encoding="utf-8")
    if "--check" in sys.argv:
        if stale:
            print(f"tables out of date in {stale}: run python scripts/paper_tables.py")
        sys.exit(1 if stale else 0)
    print(f"tables refreshed in {', '.join(p.name for p in TARGETS)}")
