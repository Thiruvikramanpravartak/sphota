# Copyright 2026 The Sphota Authors
# SPDX-License-Identifier: Apache-2.0
"""In-domain adapters for the migration hub (D-062): does a small sample of your own corpus close
the retrieval gap of D-060?

    python -m sphota.build.indomain --scale small          # → bench/results/indomain-small.json
    python -m sphota.build.indomain --smoke                # 2 sets, 400 docs, 2 models, 1 seed

The index holds anchor documents in s1. For each new query model B (the 7 registry models), the v1.3
adapter (the default since D-061) is fine-tuned on pairs (B(doc), s1(anchor(doc))) for N_IN documents sampled from the
corpus being searched, mixed with N_REPLAY general training pairs so it does not forget. Queries
are never used for fitting. Conditions per model: ``reembed`` (B on both sides), ``hub_v12`` and
``hub_v13`` (zero-shot, as in D-060) and ``hub_indomain`` (one per replicate). Exploratory, cheap, seed 0 only:
``hub_indomain_n`` for other sample sizes, and ``ridge_indomain`` (a linear map fitted on the
in-domain pairs alone).

Primary data: six NanoBEIR sets (CC BY 4.0 as packaged by MTEB; sources CC BY / CC BY-SA), never
used in this project. ArguAna and SciDocs (D-060) are run too, as exploratory and descriptive only.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from sphota.build import embed
from sphota.build.common import HF_CACHE, ROOT, log
from sphota.build.retrieval import ANCHOR, evaluate, l2n
from sphota.build.retrieval import load_dataset as load_beir

NANO = {
    "touche2020": ("mteb/NanoTouche2020Retrieval", "ff81c0caff8b6febe1495eae9f2ca3eddad074b8"),
    "climatefever": ("mteb/NanoClimateFeverRetrieval", "ccb5552bc17e87afe0f9479fb4346898213a71db"),
    "fever": ("mteb/NanoFEVERRetrieval", "a6490dfeed0f13c2a052e39c6ddaeb6086afd4a8"),
    "hotpotqa": ("mteb/NanoHotpotQARetrieval", "a38a2615f29adba8b47a42905031aa9c137d8fae"),
    "nq": ("mteb/NanoNQRetrieval", "e3973b405feb9e94d07fd971d690d24d7f45264a"),
    "dbpedia": ("mteb/NanoDBPediaRetrieval", "2d088f80d7a640eac0be5c66408d68c3f782baa1"),
}
SEEN = ("arguana", "scidocs")  # used by D-060: exploratory here
N_IN = 1000  # documents of the user's corpus embedded with the new model
N_REPLAY = 1000  # general training pairs mixed in
EPOCHS = 20
LR = 3e-4
SEEDS = (0, 1)
N_SWEEP = (250, 4000)  # exploratory, seed 0


def load_nano(name: str) -> tuple[list[str], list[str], list[str], list[str], dict]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    repo, rev = NANO[name]

    def get(part: str) -> pd.DataFrame:
        f = hf_hub_download(
            repo,
            f"{part}/train-00000-of-00001.parquet",
            repo_type="dataset",
            revision=rev,
            cache_dir=str(HF_CACHE),
        )
        return pd.read_parquet(f)

    corpus, queries, qr = get("corpus"), get("queries"), get("qrels")
    qrels: dict[str, dict[str, int]] = {}
    for qid, did, score in zip(qr["query-id"], qr["corpus-id"], qr["score"]):
        if int(score) > 0:
            qrels.setdefault(str(qid), {})[str(did)] = int(score)
    qtext = dict(zip(queries["_id"].astype(str), queries["text"]))
    qids = [q for q in qrels if q in qtext]
    doc_ids = corpus["_id"].astype(str).tolist()
    docs = [
        (str(t or "") + " " + str(x or "")).strip() for t, x in zip(corpus["title"], corpus["text"])
    ]
    return doc_ids, docs, qids, [qtext[q] for q in qids], qrels


def fine_tune(ad, X: np.ndarray, Y: np.ndarray, seed: int):
    """Continue training every weight of an MLP adapter on (X, Y); returns a new ``Adapter``."""
    import dataclasses

    import torch

    torch.manual_seed(seed)
    f32 = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), requires_grad=True)
    P = {k: f32(getattr(ad, k)) for k in ("A", "b", "W1", "c1", "W2", "c2")}
    xt = torch.tensor(l2n(X.astype(np.float32)))
    yt = torch.tensor(Y.astype(np.float32))
    var = float(yt.var(0).sum())
    opt = torch.optim.AdamW(list(P.values()), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    act = torch.nn.GELU(approximate="tanh")
    for _ in range(EPOCHS):
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), 128):
            i = perm[s : s + 128]
            x = xt[i]
            pred = x @ P["A"] + P["b"] + act(x @ P["W1"] + P["c1"]) @ P["W2"] + P["c2"]
            loss = ((pred - yt[i]) ** 2).sum(1).mean() / var
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    new = {k: v.detach().numpy() for k, v in P.items()}
    return dataclasses.replace(ad, meta={**ad.meta, "fine_tuned": len(X)}, **new)


def _pooled(out: dict, names: list[str], cond: str, rep: str | None = None) -> float:
    vals = []
    for n in names:
        ms = out[n]["models"].values()
        v = [(x[cond][rep] if rep is not None else x[cond])["ndcg@10"] for x in ms]
        vals.append(float(np.mean(v)))
    return round(float(np.mean(vals)), 4)


def summarize(res: dict) -> dict:
    prim = [n for n in NANO if n in res["datasets"]]
    D = res["datasets"]
    s: dict = {"primary_datasets": prim}
    if not prim:
        return s
    re_ = _pooled(D, prim, "reembed")
    s["reembed_ndcg"] = re_
    s["hub_v12_ndcg"] = _pooled(D, prim, "hub_v12")
    s["hub_v12_retention"] = round(s["hub_v12_ndcg"] / re_, 4)
    s["hub_v13_ndcg"] = _pooled(D, prim, "hub_v13")
    s["hub_v13_retention"] = round(s["hub_v13_ndcg"] / re_, 4)
    s["hub_ceiling_ndcg"] = round(float(np.mean([D[n]["hub_ceiling"]["ndcg@10"] for n in prim])), 4)
    s["old_index_ndcg"] = round(float(np.mean([D[n]["old_index"]["ndcg@10"] for n in prim])), 4)
    s["hub_v13_fidelity"] = round(s["hub_v13_ndcg"] / s["hub_ceiling_ndcg"], 4)
    s["replicates"] = {}
    for seed in res["seeds"]:
        r = str(seed)
        hub = _pooled(D, prim, "hub_indomain", r)
        per = {}
        for n in prim:
            ms = D[n]["models"].values()
            h = float(np.mean([x["hub_indomain"][r]["ndcg@10"] for x in ms]))
            e = float(np.mean([x["reembed"]["ndcg@10"] for x in ms]))
            per[n] = round(h / max(e, 1e-9), 4)
        s["replicates"][r] = {
            "hub_indomain_ndcg": hub,
            "retention": round(hub / re_, 4),
            "retention_per_dataset": per,
            "pooled_ge_0.90": hub >= 0.90 * re_,
            "every_dataset_ge_0.80": all(v >= 0.80 for v in per.values()),
            "gain_over_zero_shot_v13": round(hub - s["hub_v13_ndcg"], 4),
            "fidelity": round(hub / s["hub_ceiling_ndcg"], 4),
        }
    reps = s["replicates"].values()
    s["supported"] = bool(
        len(reps) == len(res["seeds"])
        and len(prim) == len(NANO)
        and all(x["pooled_ge_0.90"] and x["every_dataset_ge_0.80"] for x in reps)
    )
    s["improves_on_every_replicate"] = all(x["gain_over_zero_shot_v13"] > 0 for x in reps)
    s["fidelity_ge_0.95_every_replicate"] = all(x["fidelity"] >= 0.95 for x in reps)
    return s


def run(scale: str, smoke: bool, out_path) -> dict:
    from sphota.adapters import get_adapter, registry
    from sphota.build.adapters import training_texts
    from sphota.build.adapters_v11 import ALL_MODELS
    from sphota.certify import fit_adapter
    from sphota.release import load_release
    from sphota.space import project

    rel = load_release()
    models = list(registry(adapters="v1.2")["adapters"])
    names: list[str] = [*NANO, *SEEN]
    seeds: tuple[int, ...] = SEEDS
    if smoke:
        models, names, seeds = models[:2], ["nq", "arguana"], (0,)
    res: dict = {
        "design": "D-062",
        "scale": scale,
        "smoke": smoke,
        "anchor": ANCHOR,
        "models": models,
        "config": {"n_in": N_IN, "n_replay": N_REPLAY, "epochs": EPOCHS, "lr": LR},
        "seeds": list(seeds),
        "datasets": {},
    }
    for name in names:
        t0 = time.time()
        doc_ids, docs, qids, queries, qrels = load_nano(name) if name in NANO else load_beir(name)
        if smoke:  # keep every relevant document, plus some others
            keep = {d for q in qids for d in qrels[q]}
            idx = [i for i, d in enumerate(doc_ids) if d in keep][:300] + list(range(100))
            idx = sorted(set(idx))
            doc_ids, docs = [doc_ids[i] for i in idx], [docs[i] for i in idx]
        tag = name if not smoke else f"smoke-{name}"
        log(f"{name}: {len(docs)} documents, {len(queries)} queries")
        Da = embed.cached(ANCHOR, f"{tag}-corpus", docs, scale)
        Qa = embed.cached(ANCHOR, f"{tag}-queries", queries, scale)
        Da_can = project(rel, Da)
        out: dict = {
            "role": "primary" if name in NANO else "exploratory (used by D-060)",
            "n_docs": len(docs),
            "n_queries": len(queries),
            "old_index": evaluate(Qa, Da, qids, doc_ids, qrels),
            "hub_ceiling": evaluate(project(rel, Qa), Da_can, qids, doc_ids, qrels),
            "models": {},
        }
        for m in models:
            Db = embed.cached(m, f"{tag}-corpus", docs, scale)
            Qb = embed.cached(m, f"{tag}-queries", queries, scale)
            texts = training_texts(scale, ALL_MODELS[m]["n_train"])
            Xg = embed.cached(m, f"adapter-train-{len(texts)}", texts, scale)
            Yg = project(rel, embed.cached(ANCHOR, f"adapter-train-{len(texts)}", texts, scale))
            ad = get_adapter(m, "v1.3")
            ev = lambda Q: evaluate(Q, Da_can, qids, doc_ids, qrels)
            r: dict = {
                "reembed": evaluate(Qb, Db, qids, doc_ids, qrels),
                "hub_v12": ev(get_adapter(m, "v1.2")(Qb)),
                "hub_v13": ev(ad(Qb)),
                "hub_indomain": {},
            }

            def tuned(n_in: int, seed: int):
                rng = np.random.default_rng(1000 + seed)
                di = rng.choice(len(docs), min(n_in, len(docs)), replace=False)
                gi = rng.choice(len(Xg), N_REPLAY, replace=False)
                X = np.concatenate([Db[di], Xg[gi]])
                Y = np.concatenate([Da_can[di], Yg[gi]])
                return fine_tune(ad, X, Y, seed), di

            for seed in seeds:
                ft, _ = tuned(N_IN, seed)
                r["hub_indomain"][str(seed)] = ev(ft(Qb))
            if not smoke:  # exploratory, seed 0 only
                r["hub_indomain_n"] = {str(n): ev(tuned(n, 0)[0](Qb)) for n in N_SWEEP}
                rng = np.random.default_rng(1000)
                di = rng.choice(len(docs), min(N_IN, len(docs)), replace=False)
                r["ridge_indomain"] = ev(fit_adapter(m, Db[di], Da_can[di])(Qb))
            ret = r["hub_indomain"][str(seeds[0])]["ndcg@10"] / max(r["reembed"]["ndcg@10"], 1e-9)
            r["retention_indomain_seed0"] = round(ret, 4)
            out["models"][m] = r
            log(f"  {name} {m.split('/')[-1]}: {r}")
        out["seconds"] = round(time.time() - t0)
        res["datasets"][name] = out
        res["summary"] = summarize(res)
        out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")  # partial after each set
        log(f"{name} done ({out['seconds']}s); summary so far {res['summary']}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", choices=["tiny", "small", "medium", "full"], default="small")
    ap.add_argument("--smoke", action="store_true", help="quick end-to-end check of every step")
    a = ap.parse_args()
    name = "indomain-smoke" if a.smoke else f"indomain-{a.scale}"
    p = ROOT / "bench" / "results" / f"{name}.json"
    res = run(a.scale, a.smoke, p)
    log(f"wrote {p}; supported={res.get('summary', {}).get('supported')}")
