"""Learned verifier in dimension d: gradient boosting on the candidate features (propose.FEATS), as in 2D.

Trained on <train>_scal.npz (10% of the maps held out for validation: certification threshold), tested on
<test>_scal.npz and <test>_maps.jsonl (reference rules on the same clouds). Ablations by feature group.

Usage: python3 rank_d.py --train data/d3_train --test data/d3_test --out results/d3
"""
import argparse, json, os
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

EPS = 0.1
F_GRID = (0.6, 0.7, 0.8, 0.9, 1.0)
GROUPS = {
    "Fourier (basis peaks)": ("re_min", "re_mean", "ab_min", "ab_mean", "pair_min", "pair_mean", "geo", "re_min_rel",
                                  "logN"),
    "matching": ("cost", "dcost", "reassigned", "dummy", "logN"),
    "likelihood": ("ll", "dll", "a_ratio", "copies", "logN"),
    "site occupancy": ("occ0", "occ1", "occ2p", "logN"),
    "Fourier over the whole dual lattice": ("lfs", "lfs_rel", "logN"),
}


def load(prefix):
    t = np.load(prefix + "_scal.npz")
    return t["sc"], t["y"], t["mask"], t["meta"], list(t["scal"])


def fit(sc, y, mask, cols, seed=0):
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, random_state=seed)
    clf.fit(sc[mask][:, cols], y[mask])
    return clf


def decide(clf, sc, y, mask, cols):
    """Per map: confidence (probability of the best candidate) and whether that candidate is right."""
    conf, ok = np.full(len(sc), -1.0), np.zeros(len(sc), bool)
    for k in range(len(sc)):
        if mask[k].any():
            p = clf.predict_proba(sc[k][mask[k]][:, cols])[:, 1]
            i = int(np.argmax(p))
            conf[k], ok[k] = p[i], bool(y[k][mask[k]][i])
    return conf, ok


def cand_probs(clf, sc, mask, cols):
    """Probability of "right candidate" for each candidate (−1 outside the mask), in a single call."""
    P = np.full(mask.shape, -1.0)
    if mask.any():
        P[mask] = clf.predict_proba(sc[mask][:, cols])[:, 1]
    return P


def map_feats(P, sc, mask):
    """Map-level features, to decide whether to answer (classification with a reject option):
    probabilities of the first and second candidates, their gap, the number of candidates, the raw features of the first
    candidate and the gap between its features and the second's."""
    ar = np.arange(len(P))
    o = np.argsort(-P, axis=1)
    i1, i2 = o[:, 0], o[:, 1]
    n = mask.sum(1)
    p1 = P[ar, i1]
    p2 = np.where(n > 1, P[ar, i2], 0.0)
    eps = 1e-6
    X = np.column_stack([p1, p2, p1 - p2, np.log(p1 + eps) - np.log(p2 + eps), n,
                         np.where(mask, P, 0).sum(1), sc[ar, i1], sc[ar, i1] - np.where((n > 1)[:, None], sc[ar, i2], 0)])
    return X, i1


def two_stage(sc, y, mask, cols, tr_idx, folds=3, seed=0):
    """Two-stage certifier. Stage 1: the per-candidate boosting. Stage 2: a per-map boosting that predicts whether the
    first candidate is right, trained on out-of-fold predictions of stage 1 (cross-validation on
    the training set), so that it does not learn from over-optimistic probabilities."""
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, folds, len(tr_idx))
    Xs, ys = [], []
    for k in range(folds):
        a, b = tr_idx[fold != k], tr_idx[fold == k]
        clf = fit(sc[a], y[a], mask[a], cols, seed)
        P = cand_probs(clf, sc[b], mask[b], cols)
        X, i1 = map_feats(P, sc[b], mask[b])
        Xs.append(X)
        ys.append(y[b][np.arange(len(b)), i1] & mask[b].any(1))
    cert = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=seed)
    cert.fit(np.concatenate(Xs), np.concatenate(ys))
    return cert


def best_at(Z, ok, target):
    """Threshold swept on the test set (optimistic, like rule_match.best_at): best right rate with wrong ≤ target."""
    best = 0.0
    for c in np.unique(np.r_[-np.inf, Z[np.isfinite(Z)]]):
        s = Z >= c
        if np.mean(s & ~ok) <= target:
            best = max(best, float(np.mean(s & ok)))
    return best


def threshold_for(conf, ok, target):
    best = np.inf
    for c in np.unique(conf):
        if np.mean((conf >= c) & ~ok) <= target:
            best = min(best, c)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sc, y, mask, meta, names = load(args.train)
    st, yt, mt, metat, _ = load(args.test)
    rules = [json.loads(l) for l in open(args.test + "_maps.jsonl")]
    assert [r["seed"] for r in rules] == [int(m[0]) for m in metat]
    rng = np.random.default_rng(0)
    iva = rng.random(len(sc)) < 0.1                       # validation: 10% of the training maps
    f = metat[:, 1]
    M = len(st)
    se = lambda p: np.sqrt(p * (1 - p) / M)
    cover = (yt & mt).any(1)

    sets = {"all": names}
    sets.update({f"{g} only": [c for c in cols if c in names] for g, cols in GROUPS.items()
                 if any(c in names and c != "logN" for c in cols)})
    res = {}
    for nm, colnames in sets.items():
        cols = [names.index(c) for c in colnames]
        clf = fit(sc[~iva], y[~iva], mask[~iva], cols)
        cv, okv = decide(clf, sc[iva], y[iva], mask[iva], cols)
        ct, okt = decide(clf, st, yt, mt, cols)
        res[nm] = (cv, okv, ct, okt)

    d = int(round(np.median([r["d"] for r in rules])))
    Zr = {m: (np.array([r[m]["Z"] for r in rules], float), np.array([r[m]["d"] < EPS for r in rules])) for m in
          ("base", "geo-phase", "max-ll")}
    if "lfs" in names:                                    # learning-free rule: best global Fourier score
        j = names.index("lfs")
        v = np.where(mt, st[:, :, j], -np.inf)
        i = v.argmax(1)
        Zr["max-lfs"] = (v[np.arange(M), i], yt[np.arange(M), i] & mt.any(1))
    LAB = {"base": "original algorithm", "geo-phase": "geo-phase", "max-ll": "max. likelihood",
           "max-lfs": "max. global Fourier score"}
    rl = [m for m in ("base", "geo-phase", "max-ll", "max-lfs") if m in Zr]
    L = [f"# Learned verifier in dimension {d} (boosting on the candidate features)", "",
         f"Training: `{args.train}` ({(~iva).sum()} maps, validation {iva.sum()}). Test: `{args.test}` ({M} maps "
         f"below R_c). Success = d(T, L) < 0.1. Coverage (true lattice among the candidates): {cover.mean():.1%}.", "",
         "## All methods (threshold swept on the test set, optimistic for all)", "",
         "| wrong ≤ | " + " | ".join(LAB[m] for m in rl) + " | learned (all features) | ceiling |",
         "|---|" + "---|" * (len(rl) + 2)]
    ct, okt = res["all"][2], res["all"][3]
    for tg in (0.01, 0.05, 1.0):
        lab = "no certification" if tg == 1.0 else f"{tg:.0%}"
        L.append(f"| {lab} | " + " | ".join(f"{best_at(*Zr[m], tg):.1%}" for m in rl)
                 + f" | {best_at(ct, okt, tg):.1%} | {cover.mean():.1%} |")
    cv, okv = res["all"][0], res["all"][1]
    L += ["", "## Learned (all features), threshold fixed on validation then applied to the test set (the honest number)", "",
          "| target (validation) | threshold | right lattice | wrong lattice |", "|---|---|---|---|"]
    for tg in (0.01, 0.05):
        c = threshold_for(cv, okv, tg)
        a, b = np.mean((ct >= c) & okt), np.mean((ct >= c) & ~okt)
        L.append(f"| wrong ≤ {tg:.0%} | {c:.3f} | {a:.1%} ± {se(a):.1%} | {b:.1%} ± {se(b):.1%} |")
    L.append(f"| no certification | – | {okt.mean():.1%} ± {se(okt.mean()):.1%} | {1 - okt.mean():.1%} |")

    # Two-stage certifier (classification with a reject option), threshold fixed on validation
    cols = list(range(len(names)))
    tr_idx = np.nonzero(~iva)[0]
    cert = two_stage(sc, y, mask, cols, tr_idx)
    clf_all = fit(sc[~iva], y[~iva], mask[~iva], cols)
    Pv, Pt = cand_probs(clf_all, sc[iva], mask[iva], cols), cand_probs(clf_all, st, mt, cols)
    Xv, iv = map_feats(Pv, sc[iva], mask[iva])
    Xt, it = map_feats(Pt, st, mt)
    c2v = cert.predict_proba(Xv)[:, 1]
    c2t = cert.predict_proba(Xt)[:, 1]
    ok2v = y[iva][np.arange(iva.sum()), iv] & mask[iva].any(1)
    ok2t = yt[np.arange(M), it] & mt.any(1)
    L += ["", "## Two-stage certifier (reject option), threshold fixed on validation", "",
          "Stage 2: a per-map boosting, trained on out-of-fold predictions of stage 1, predicts whether the first "
          "candidate is right (probabilities and gap of the top two, features of the first).", "",
          "| target (validation) | threshold | right lattice | wrong lattice | threshold swept on test: right lattice |",
          "|---|---|---|---|---|"]
    for tg in (0.01, 0.05):
        c = threshold_for(c2v, ok2v, tg)
        a, b = np.mean((c2t >= c) & ok2t), np.mean((c2t >= c) & ~ok2t)
        L.append(f"| wrong ≤ {tg:.0%} | {c:.3f} | {a:.1%} ± {se(a):.1%} | {b:.1%} ± {se(b):.1%} | "
                 f"{best_at(c2t, ok2t, tg):.1%} |")
    L += ["", "By R/R_c, at the certifier's 1% threshold: right / wrong / abstain", "",
          "| R/R_c | right | wrong | abstain |", "|---|---|---|---|"]
    c1 = threshold_for(c2v, ok2v, 0.01)
    for ff in F_GRID:
        s = f == ff
        a, b = np.mean(((c2t >= c1) & ok2t)[s]), np.mean(((c2t >= c1) & ~ok2t)[s])
        L.append(f"| {ff} | {a:.0%} | {b:.1%} | {1 - a - b:.0%} |")
    L += ["", "## By R/R_c, no certification", "",
          "| R/R_c | n | " + " | ".join(LAB[m] for m in rl) + " | learned | ceiling |", "|---|---|" + "---|" * (len(rl) + 2)]
    for ff in F_GRID:
        s = f == ff
        L.append(f"| {ff} | {s.sum()} | " + " | ".join(f"{Zr[m][1][s].mean():.0%}" for m in rl)
                 + f" | {okt[s].mean():.0%} | {cover[s].mean():.0%} |")
    L += ["", "## Ablation: which features?", "", "| features | no certification | wrong ≤ 1% (swept) |", "|---|---|---|"]
    for nm, (cv_, okv_, ct_, okt_) in res.items():
        L.append(f"| {nm} | {okt_.mean():.1%} | {best_at(ct_, okt_, 0.01):.1%} |")
    txt = "\n".join(L) + "\n"
    open(os.path.join(args.out, "rank.md"), "w").write(txt)
    with open(os.path.join(args.out, "rank.jsonl"), "w") as fh:
        for k in range(M):
            rec = {"seed": int(metat[k][0]), "f": float(f[k]), "cover": bool(cover[k]),
                   "learned": {"Z": float(ct[k]), "d": 0.0 if okt[k] else 1.0},
                   "cert2": {"Z": float(c2t[k]), "d": 0.0 if ok2t[k] else 1.0, "thr1": float(c1)}}
            for m in rl:
                rec[m] = {"Z": float(Zr[m][0][k]), "d": 0.0 if Zr[m][1][k] else 1.0}
            fh.write(json.dumps(rec) + "\n")
    print(txt)


if __name__ == "__main__":
    main()
