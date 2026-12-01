"""Out-of-distribution tests: the trained verifiers applied to maps of a different kind.

Nothing is retrained. The ensemble of the 3 trained models (results/seed0, seed1, seed2) is applied to a test set
produced by verif_data.py with other settings (noise level, unknown translation...), with the thresholds fixed on
the original validation set: this is what one would do in practice, without knowing the data has changed.
Compared on the same clouds with the original Fourier algorithm (computed by verif_data.py --rules) and with
gradient boosting on the scalar features (trained on data_verif/train_scal.npz) if scikit-learn is available.

Usage: python3 ood_eval.py --data data_ood/high_noise.npz --name "higher noise" --out results/ood/high_noise
"""
import argparse, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rule_match import best_at, EPS  # noqa: E402
from verif_train3 import SetScorer, predict, decisions, threshold_for  # noqa: E402
from verif_train import device  # noqa: E402


def load_model(d, dev):
    ck = torch.load(os.path.join(d, "verifier3.pt"), map_location="cpu")
    a = ck["args"]
    net = SetScorer(len(ck["scal"]), use_img=a["inputs"] != "scalars", use_sc=a["inputs"] != "img", use_set=not a["no_set"])
    net.load_state_dict(ck["state"])
    return net.to(dev), ck["mu"], ck["sd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--models", nargs="+", default=[f"results/seed{i}" for i in range(3)])
    ap.add_argument("--gbm-train", default="data_verif/train_scal.npz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = device()
    t = np.load(args.data)
    img, sc, y, mask, meta = torch.from_numpy(t["img"]), torch.from_numpy(t["sc"]), t["y"], t["mask"], t["meta"]
    pts, pvs = [], []
    for d in args.models:
        net, mu, sd = load_model(d, dev)
        pts.append(predict(net, img, (sc - mu) / sd, torch.from_numpy(mask), dev))
        pvs.append(np.load(os.path.join(d, "probs.npz"))["pv"])
    pt = np.mean(pts, 0)
    v = np.load(os.path.join(args.models[0], "probs.npz"))
    cv, okv = decisions(np.mean(pvs, 0), v["yv"], v["mv"])          # original validation set (in distribution)
    ct, okt = decisions(pt, y, mask)
    M = len(ct)
    se = lambda p: np.sqrt(p * (1 - p) / M)

    rules_path = args.data.replace(".npz", "_rules.jsonl")
    rules = {r["seed"]: r for r in map(json.loads, open(rules_path))} if os.path.exists(rules_path) else {}
    recs = []
    for k in range(M):
        seed = int(meta[k][0])
        r = {"seed": seed, "f": round(float(meta[k][1]), 1), "cover": bool((y[k] & mask[k]).any()),
             "verif3": {"Z": float(ct[k]), "d": 0.0 if okt[k] else 1.0}}
        for m in ("base", "geo", "geo-phase"):
            if seed in rules:
                r[m] = rules[seed][m]
        recs.append(r)

    try:                                                             # boosting trained in distribution, applied as is
        from sklearn.ensemble import HistGradientBoostingClassifier
        tr = np.load(args.gbm_train)
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0)
        clf.fit(tr["sc"][tr["mask"]], tr["y"][tr["mask"]])
        for k, r in enumerate(recs):
            if mask[k].any():
                p = clf.predict_proba(t["sc"][k][mask[k]])[:, 1]
                i = int(np.argmax(p))
                r["gbm"] = {"Z": float(p[i]), "d": 0.0 if bool(y[k][mask[k]][i]) else 1.0}
            else:
                r["gbm"] = {"Z": -np.inf, "d": 1.0}
    except ImportError:
        pass

    names = [m for m in ("base", "geo", "geo-phase", "gbm", "verif3") if all(m in r for r in recs)]
    label = {"base": "original algorithm", "geo": "geo rule (no phase)", "geo-phase": "geo-phase rule",
             "gbm": "boosting", "verif3": "neural verifier"}
    L = [f"# Out of distribution: {args.name}", "",
         f"`{args.data}`: {M} maps below R_c. Models trained in distribution, not retrained: "
         f"{', '.join(os.path.basename(d) for d in args.models)}. Success = d(T, L) < 0.1. "
         f"Coverage (true lattice among the candidates): {np.mean([r['cover'] for r in recs]):.1%}.", "",
         "## Neural verifier, thresholds fixed on the original validation set", "",
         "| target (validation) | threshold | right lattice | wrong lattice |", "|---|---|---|---|"]
    for tg in (0.01, 0.05):
        c = threshold_for(cv, okv, tg)
        a, b = np.mean((ct >= c) & okt), np.mean((ct >= c) & ~okt)
        L.append(f"| wrong ≤ {tg:.0%} | {c:.3f} | {a:.1%} ± {se(a):.1%} | {b:.1%} ± {se(b):.1%} |")
    a = np.mean(okt)
    L.append(f"| no certification | – | {a:.1%} ± {se(a):.1%} | {1 - a:.1%} |")
    L += ["", "## All methods, threshold swept on this test set (optimistic for all)", "",
          "| wrong ≤ | " + " | ".join(label[n] for n in names) + " |", "|---|" + "---|" * len(names)]
    for tg in (0.01, 0.05, 1.0):
        L.append(f"| {'no certification' if tg == 1.0 else f'{tg:.0%}'} | " + " | ".join(f"{best_at(recs, n, tg):.0%}" for n in names) + " |")
    L += ["", "## By R/R_c, no certification", "", "| R/R_c | n | " + " | ".join(label[n] for n in names) + " | coverage |",
          "|---|---|" + "---|" * (len(names) + 1)]
    for f in sorted({r["f"] for r in recs}):
        g = [r for r in recs if r["f"] == f]
        L.append(f"| {f} | {len(g)} | " + " | ".join(f"{np.mean([x[n]['d'] < EPS for x in g]):.0%}" for n in names)
                 + f" | {np.mean([x['cover'] for x in g]):.0%} |")
    txt = "\n".join(L) + "\n"
    open(os.path.join(args.out, "ood.md"), "w").write(txt)
    with open(os.path.join(args.out, "ood.jsonl"), "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    print(txt)


if __name__ == "__main__":
    main()
