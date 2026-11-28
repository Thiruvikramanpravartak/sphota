# Copyright 2026 The Sphota Authors
# SPDX-License-Identifier: Apache-2.0
"""Baselines at equal bits (D-059): how much agreement any partition would give.

    python -m sphota.build.baselines --scale small     # → bench/results/baselines-small.json

Same canonical vectors (frozen s1 projection), same held-out data (FLORES devtest, 12 languages),
same adapters (v1.2), and K = 32 / 256 / 4096 cells for every method:

* ``kmeans``: the Sphota recipe, re-clustered at K;
* ``hyperplanes``: sign of log2 K random directions (locality-sensitive hashing);
* ``pca_signs``: sign of the top log2 K principal components;
* ``random_centroids``: K random training points as centroids, no k-means;
* ``kmeans_pca_only``: k-means on a PCA-only space (no meaning-LDA); cross-language only.

Agreement counts every pair (no confidence filter). Chance = sum of squared cell frequencies, so
lift = agreement / chance shows how much better than a same-sized random partition each method is.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from sphota.build import embed
from sphota.build.common import ROOT, log

SIZES = (32, 256, 4096)
ANCHOR = "intfloat/multilingual-e5-small"


def nearest(Y: np.ndarray, C: np.ndarray) -> np.ndarray:
    cn = (C**2).sum(1)
    out = np.empty(len(Y), dtype=np.int64)
    for s in range(0, len(Y), 4096):
        out[s : s + 4096] = np.argmin(cn[None] - 2 * Y[s : s + 4096] @ C.T, axis=1)
    return out


def sign_code(Y: np.ndarray, P: np.ndarray, mu: np.ndarray) -> np.ndarray:
    bits = ((Y - mu) @ P > 0).astype(np.int64)
    return bits @ (1 << np.arange(P.shape[1], dtype=np.int64))


def run(scale: str) -> dict:
    from sphota.adapters import get_adapter, registry
    from sphota.build.adapters import training_texts
    from sphota.build.fit import fit_space, kmeans
    from sphota.build.release import load
    from sphota.release import load_release
    from sphota.space import project

    rel = load_release()
    langs, _dev, test, _wiki, _tat = load(scale)
    texts = training_texts(scale, 40000)
    X_corpus = embed.cached(ANCHOR, f"adapter-train-{len(texts)}", texts, scale)
    Y_corpus = project(rel, X_corpus)
    X_test = {
        lg: embed.cached(ANCHOR, f"flores_devtest_{lg}", test[lg].tolist(), scale) for lg in langs
    }
    Y_test = {lg: project(rel, X_test[lg]) for lg in langs}
    models = list(registry(adapters="v1.2")["adapters"])
    Y_model = {
        m: get_adapter(m, "v1.2")(embed.cached(m, "flores_devtest_en", test["en"].tolist(), scale))
        for m in models
    }
    pca_only = fit_space(X_corpus, None, D=256)  # plain PCA whitening, no meaning-LDA
    Z_corpus = pca_only(X_corpus)
    Z_test = {lg: pca_only(X_test[lg]) for lg in langs}
    mu = Y_corpus.mean(0)
    _, _, Vt = np.linalg.svd(Y_corpus - mu, full_matrices=False)
    rng = np.random.default_rng(0)

    def score(assign_fn, with_models=True) -> dict:
        cell = {lg: assign_fn(Y_test[lg]) for lg in langs}
        trans = {lg: float((cell[lg] == cell["en"]).mean()) for lg in langs if lg != "en"}
        pooled = np.concatenate(list(cell.values()))
        _, counts = np.unique(pooled, return_counts=True)
        chance = float(((counts / counts.sum()) ** 2).sum())
        out = {
            "translation": round(float(np.mean(list(trans.values()))), 4),
            "translation_per_lang": {k: round(v, 4) for k, v in trans.items()},
            "cells_used": len(counts),
            "chance": round(chance, 5),
        }
        out["translation_lift"] = round(out["translation"] / chance, 1)
        if with_models:
            xm = {
                m.split("/")[-1]: float((assign_fn(Y_model[m]) == cell["en"]).mean())
                for m in models
            }
            out["cross_model"] = round(float(np.mean(list(xm.values()))), 4)
            out["cross_model_per_model"] = {k: round(v, 4) for k, v in xm.items()}
            out["cross_model_lift"] = round(out["cross_model"] / chance, 1)
        return out

    res: dict = {
        "scale": scale,
        "design": "D-059",
        "sizes": list(SIZES),
        "models": models,
        "methods": {},
    }
    for K in SIZES:
        b = int(math.log2(K))
        C = kmeans(Y_corpus, K, seed=0, iters=30)
        H = rng.normal(size=(Y_corpus.shape[1], b))
        Cr = Y_corpus[rng.choice(len(Y_corpus), K, replace=False)]
        Cp = kmeans(Z_corpus, K, seed=0, iters=30)
        r = {
            "kmeans": score(lambda Y, C=C: nearest(Y, C)),
            "hyperplanes": score(lambda Y, H=H: sign_code(Y, H, mu)),
            "pca_signs": score(lambda Y, b=b: sign_code(Y, Vt[:b].T, mu)),
            "random_centroids": score(lambda Y, Cr=Cr: nearest(Y, Cr)),
        }
        # PCA-only space: cross-language only (adapters target the canonical space)
        cell = {lg: nearest(Z_test[lg], Cp) for lg in langs}
        pooled = np.concatenate(list(cell.values()))
        _, counts = np.unique(pooled, return_counts=True)
        chance = float(((counts / counts.sum()) ** 2).sum())
        t = float(np.mean([(cell[lg] == cell["en"]).mean() for lg in langs if lg != "en"]))
        r["kmeans_pca_only"] = {
            "translation": round(t, 4),
            "cells_used": len(counts),
            "chance": round(chance, 5),
            "translation_lift": round(t / chance, 1),
        }
        res["methods"][str(K)] = r
        log(
            f"K={K}: "
            + "  ".join(
                f"{k} {v['translation']:.3f}/{v.get('cross_model', float('nan')):.3f}"
                for k, v in r.items()
            )
        )
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", choices=["tiny", "small", "medium", "full"], default="small")
    a = ap.parse_args()
    out = run(a.scale)
    p = ROOT / "bench" / "results" / f"baselines-{a.scale}.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(f"wrote {p}")
