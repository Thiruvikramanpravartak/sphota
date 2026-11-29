# Copyright 2026 The Sphota Authors
# SPDX-License-Identifier: Apache-2.0
"""Retrieval benchmark for the migration hub (D-060): change the query model without re-indexing.

    python -m sphota.build.retrieval --scale small      # → bench/results/retrieval-small.json

Datasets: ArguAna and SciDocs (MTEB versions, CC BY-SA 4.0, pinned). The existing index holds the
anchor's documents. For each new query model B (the 7 v1.2 registry models), nDCG@10 and
recall@100 under five conditions:

1. ``reembed``: documents and queries with B (raw cosine): the cost the hub avoids;
2. ``old_index``: documents and queries with the anchor (raw);
3. ``hub``: anchor documents projected to s1; B queries through B's v1.2 adapter;
4. ``hub_ceiling``: anchor documents and anchor queries, both projected to s1;
5. ``pairwise``: B queries ridge-mapped into the anchor's raw space (same training pairs as B's
   adapter); anchor documents raw. The N-squared alternative.

As in BEIR, a document with the same id as the query is never counted (ArguAna).
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from sphota.build import embed
from sphota.build.common import HF_CACHE, ROOT, log

ANCHOR = "intfloat/multilingual-e5-small"
DATASETS = {
    "arguana": ("mteb/arguana", "6c1bcf74b13dfd823aff056b79d4d93e702f19c7"),
    "scidocs": ("mteb/scidocs", "490848228d0a9ca7a7244f5e77d8fe33e6df6974"),
}


def load_dataset(name: str) -> tuple[list[str], list[str], list[str], list[str], dict]:
    from huggingface_hub import hf_hub_download

    repo, rev = DATASETS[name]

    def get(f: str) -> str:
        return hf_hub_download(repo, f, repo_type="dataset", revision=rev, cache_dir=str(HF_CACHE))

    docs = [json.loads(line) for line in open(get("corpus.jsonl"), encoding="utf-8")]
    queries = {
        q["_id"]: q["text"]
        for q in (json.loads(line) for line in open(get("queries.jsonl"), encoding="utf-8"))
    }
    qrels: dict[str, dict[str, int]] = {}
    with open(get("qrels/test.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            qid, did, score = line.rstrip("\n").split("\t")
            if int(score) > 0:
                qrels.setdefault(qid, {})[did] = int(score)
    qids = [q for q in qrels if q in queries]
    doc_ids = [d["_id"] for d in docs]
    doc_texts = [(d.get("title", "") + " " + d.get("text", "")).strip() for d in docs]
    return doc_ids, doc_texts, qids, [queries[q] for q in qids], qrels


def l2n(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def evaluate(Q: np.ndarray, D: np.ndarray, qids, doc_ids, qrels) -> dict:
    Q, D = l2n(Q.astype(np.float32)), l2n(D.astype(np.float32))
    pos = {d: i for i, d in enumerate(doc_ids)}
    ndcg, rec = [], []
    for s in range(0, len(Q), 256):
        S = Q[s : s + 256] @ D.T
        for j, qid in enumerate(qids[s : s + 256]):
            row = S[j]
            if qid in pos:  # BEIR: never count the query's own document
                row[pos[qid]] = -np.inf
            top = np.argpartition(-row, 100)[:100]
            top = top[np.argsort(-row[top])]
            rel = qrels[qid]
            gains = [rel.get(doc_ids[i], 0) for i in top[:10]]
            dcg = sum((2**g - 1) / math.log2(k + 2) for k, g in enumerate(gains))
            ideal = sorted(rel.values(), reverse=True)[:10]
            idcg = sum((2**g - 1) / math.log2(k + 2) for k, g in enumerate(ideal))
            ndcg.append(dcg / idcg if idcg else 0.0)
            found = sum(1 for i in top if doc_ids[i] in rel)
            rec.append(found / len(rel))
    return {"ndcg@10": round(float(np.mean(ndcg)), 4), "recall@100": round(float(np.mean(rec)), 4)}


def run(scale: str, datasets: list[str]) -> dict:
    from sphota.adapters import get_adapter, registry
    from sphota.build.adapters import training_texts
    from sphota.build.adapters_v11 import ALL_MODELS
    from sphota.certify import fit_adapter
    from sphota.release import load_release
    from sphota.space import project

    rel = load_release()
    models = list(registry(adapters="v1.2")["adapters"])
    res: dict = {
        "design": "D-060",
        "scale": scale,
        "anchor": ANCHOR,
        "models": models,
        "datasets": {},
    }
    for name in datasets:
        t0 = time.time()
        doc_ids, docs, qids, queries, qrels = load_dataset(name)
        log(f"{name}: {len(docs)} documents, {len(queries)} queries")
        Da = embed.cached(ANCHOR, f"{name}-corpus", docs, scale)
        Qa = embed.cached(ANCHOR, f"{name}-queries", queries, scale)
        out: dict = {
            "n_docs": len(docs),
            "n_queries": len(queries),
            "old_index": evaluate(Qa, Da, qids, doc_ids, qrels),
            "hub_ceiling": evaluate(project(rel, Qa), project(rel, Da), qids, doc_ids, qrels),
            "models": {},
        }
        Da_can = project(rel, Da)
        for m in models:
            Db = embed.cached(m, f"{name}-corpus", docs, scale)
            Qb = embed.cached(m, f"{name}-queries", queries, scale)
            texts = training_texts(scale, ALL_MODELS[m]["n_train"])
            Xm = embed.cached(m, f"adapter-train-{len(texts)}", texts, scale)
            Xa = embed.cached(ANCHOR, f"adapter-train-{len(texts)}", texts, scale)
            pair = fit_adapter(m, Xm, l2n(Xa))  # ridge: B raw → anchor raw
            r = {
                "reembed": evaluate(Qb, Db, qids, doc_ids, qrels),
                "hub": evaluate(get_adapter(m, "v1.2")(Qb), Da_can, qids, doc_ids, qrels),
                "pairwise": evaluate(pair(Qb), Da, qids, doc_ids, qrels),
            }
            r["hub_retention"] = round(r["hub"]["ndcg@10"] / max(r["reembed"]["ndcg@10"], 1e-9), 4)
            out["models"][m] = r
            log(f"  {name} {m.split('/')[-1]}: {r}")
        ms = out["models"].values()
        mean = lambda cond: round(float(np.mean([x[cond]["ndcg@10"] for x in ms])), 4)
        out["summary"] = {
            "reembed_ndcg": mean("reembed"),
            "hub_ndcg": mean("hub"),
            "pairwise_ndcg": mean("pairwise"),
            "hub_retention_mean": round(float(np.mean([x["hub_retention"] for x in ms])), 4),
        }
        s = out["summary"]
        out["rule"] = {  # D-060, fixed before the run
            "a_retention_ge_0.90": s["hub_ndcg"] >= 0.90 * s["reembed_ndcg"],
            "b_hub_ge_pairwise_minus_1pt": s["hub_ndcg"] >= s["pairwise_ndcg"] - 0.01,
        }
        out["supported"] = all(out["rule"].values())
        out["seconds"] = round(time.time() - t0)
        res["datasets"][name] = out
        log(f"{name}: {out['summary']} rule {out['rule']} → supported={out['supported']}")
    return res


def leads(scale: str, datasets: list[str]) -> dict:
    """Exploratory diagnostics after the D-060 primary (leads, not results; same cached vectors).

    * ``pairwise_canonical``: the same ridge map B→anchor raw, then both sides projected to s1;
      separates "linear vs nonlinear map" from "raw vs canonical space".
    * ``hub_v1_linear``: B queries through the frozen linear v1 adapter.
    * ``pairwise_centered``: the ridge map scored with both sides mean-centred (anisotropy check).
    """
    from sphota.adapters import get_adapter, registry
    from sphota.build.adapters import training_texts
    from sphota.build.adapters_v11 import ALL_MODELS
    from sphota.certify import fit_adapter
    from sphota.release import load_release
    from sphota.space import project

    rel = load_release()
    models = list(registry(adapters="v1.2")["adapters"])
    v1 = set(registry(adapters="v1")["adapters"])
    res: dict = {"design": "D-060 leads (exploratory)", "scale": scale, "datasets": {}}
    for name in datasets:
        doc_ids, docs, qids, queries, qrels = load_dataset(name)
        Da = embed.cached(ANCHOR, f"{name}-corpus", docs, scale)
        Da_can = project(rel, Da)
        mu = l2n(Da).mean(0)
        out: dict = {}
        for m in models:
            Qb = embed.cached(m, f"{name}-queries", queries, scale)
            texts = training_texts(scale, ALL_MODELS[m]["n_train"])
            Xm = embed.cached(m, f"adapter-train-{len(texts)}", texts, scale)
            Xa = embed.cached(ANCHOR, f"adapter-train-{len(texts)}", texts, scale)
            pair = fit_adapter(m, Xm, l2n(Xa))
            Qp = pair(Qb)
            r = {
                "pairwise_canonical": evaluate(project(rel, Qp), Da_can, qids, doc_ids, qrels),
                "pairwise_centered": evaluate(Qp - mu, l2n(Da) - mu, qids, doc_ids, qrels),
            }
            if m in v1:
                r["hub_v1_linear"] = evaluate(
                    get_adapter(m, "v1")(Qb), Da_can, qids, doc_ids, qrels
                )
            out[m] = r
            log(f"  leads {name} {m.split('/')[-1]}: {r}")
        res["datasets"][name] = out
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", choices=["tiny", "small", "medium", "full"], default="small")
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--leads", action="store_true", help="exploratory diagnostics (after the run)")
    a = ap.parse_args()
    if a.leads:
        p = ROOT / "bench" / "results" / f"retrieval-leads-{a.scale}.json"
        p.write_text(json.dumps(leads(a.scale, a.datasets), indent=1), encoding="utf-8")
        log(f"wrote {p}")
        raise SystemExit(0)
    res = run(a.scale, a.datasets)
    p = ROOT / "bench" / "results" / f"retrieval-{a.scale}.json"
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(f"wrote {p}")
