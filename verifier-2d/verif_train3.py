"""Neural verifier: scores the candidate lattices of a map jointly, with an option to abstain.

Inputs (data_verif/*.npz from verif_data.py): three 32 × 32 histograms in the coordinates of each candidate lattice,
and the scalar features. Design:
1. **The candidates of a map see each other.** Attention is permutation-equivariant, the right
   symmetry for a set whose order is arbitrary. Each candidate is encoded (CNN + MLP),
   then 2 transformer layers (pre-norm, LayerNorm) mix the candidates of the map.
2. **A "none of them" option**: one extra learned token. Without it, the softmax forces the probability to spread
   over the candidates even when none is right (~1% of maps), and the confidence is not calibrated
   (cross-entropy rewards calibration when every outcome is modeled).
3. **Kaiming initialization** for layers followed by ReLU, and **gradient clipping**.
4. **Honest validation**: 10% of the training maps, held out with a fixed seed (the same
   for every model of an ensemble). The certification threshold is chosen on validation to target 1% and 5% of
   wrong lattices, then applied as is to the test set. Standard errors √(p(1 − p)/M) and a calibration table.
5. **Ensembles**: --seed changes the initialization and the order; validation and test probabilities
   are saved for verif_ensemble3.py.
6. **Amount of data**: --nmaps limits the number of training maps, to plot
   performance against data size.
Variants: --no-set (no transformer across candidates), --inputs both | img | scalars.

Usage: python3 verif_train3.py --train data_verif/train.npz --test data_verif/test.npz --out results/seed0 --seed 0
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rule_match import best_at, EPS  # noqa: E402
from verif_train import block, device, SWAP  # noqa: E402

VAL_SEED = 1234


class Encoder(nn.Module):
    """Encoding of one candidate: CNN on the histograms (flattened: position matters) and MLP on the features."""

    def __init__(self, n_sc, d, use_img=True, use_sc=True, width=32):
        super().__init__()
        self.use_img, self.use_sc = use_img, use_sc
        dim = 0
        if use_img:
            w = width
            self.cnn = nn.Sequential(block(3, w), nn.MaxPool2d(2), block(w, 2 * w), nn.MaxPool2d(2),
                                     block(2 * w, 4 * w), nn.MaxPool2d(2), nn.Flatten(),
                                     nn.Linear(4 * w * 16, 128), nn.ReLU(inplace=True))
            dim += 128
        if use_sc:
            self.mlp = nn.Sequential(nn.Linear(n_sc, 64), nn.ReLU(inplace=True), nn.Linear(64, 64), nn.ReLU(inplace=True))
            dim += 64
        self.proj = nn.Linear(dim, d)
        for m in self.modules():                                   # Kaiming (6.7960, lec 8)
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, img, sc):
        h = []
        if self.use_img:
            h.append(self.cnn(img))
        if self.use_sc:
            h.append(self.mlp(sc))
        return self.proj(torch.cat(h, 1))


class SetScorer(nn.Module):
    def __init__(self, n_sc, d=128, layers=2, heads=4, use_img=True, use_sc=True, use_set=True, width=32):
        super().__init__()
        self.d = d
        self.enc = Encoder(n_sc, d, use_img, use_sc, width)
        self.none = nn.Parameter(torch.zeros(1, 1, d))
        self.tf = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True),
            layers, enable_nested_tensor=False) if use_set else None
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, img, sc, mask):
        """img [B, NC, 3, 32, 32], sc [B, NC, S], mask [B, NC] -> logits [B, 1 + NC] (indice 0 = aucun candidat)."""
        B, NC = mask.shape
        e = torch.zeros(B, NC, self.d, device=mask.device)
        if mask.any():
            e[mask] = self.enc(img[mask].float(), sc[mask])
        x = torch.cat([self.none.expand(B, 1, self.d), e], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=mask.device), ~mask], 1)
        if self.tf is not None:
            x = self.tf(x, src_key_padding_mask=pad)
        return self.head(x)[..., 0].masked_fill(pad, float("-inf"))


def targets(y, mask):
    """Target [B, 1 + NC]: the right candidates, or "none" if there is none."""
    pos = y & mask
    none = ~pos.any(1, keepdim=True)
    return torch.cat([none, pos], 1)


def loss_fn(z, tgt):
    logp = torch.log_softmax(z, 1)
    return -logp.masked_fill(~tgt, float("-inf")).logsumexp(1).mean()


def augment(img, sc, swap_idx):
    """One of the 8 symmetries of the square, the same for the whole batch (a change of basis describes the same lattice)."""
    k = int(torch.randint(0, 8, (1,)))
    if k & 1:
        img = torch.flip(img, (3,))
    if k & 2:
        img = torch.flip(img, (4,))
    if k & 4:
        img = img.transpose(3, 4)
        sc = sc.clone()
        for a, b in swap_idx:
            sc[..., [a, b]] = sc[..., [b, a]]
    return img, sc


def predict(net, img, sc, mask, dev, bs=32):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(mask), bs):
            z = net(img[i:i + bs].to(dev), sc[i:i + bs].to(dev), mask[i:i + bs].to(dev))
            out.append(torch.softmax(z, 1).cpu())
    return torch.cat(out).numpy()


def decisions(p, y, mask):
    """For each map: confidence (probability of the best candidate) and whether that candidate is right."""
    pc = np.where(mask, p[:, 1:], -1.0)
    i = pc.argmax(1)
    conf = np.where(mask.any(1), pc[np.arange(len(i)), i], -1.0)
    ok = y[np.arange(len(i)), i] & mask.any(1)
    return conf, ok


def threshold_for(conf, ok, target):
    """Smallest threshold whose rate of wrong lattices (answer given and wrong) is ≤ target."""
    best = np.inf
    for c in np.unique(conf):
        if np.mean((conf >= c) & ~ok) <= target:
            best = min(best, c)
    return best


def report(pv, yv, mv, pt, yt, mt, meta_t, out, title, refs):
    cv, okv = decisions(pv, yv, mv)
    ct, okt = decisions(pt, yt, mt)
    M = len(ct)
    se = lambda p: np.sqrt(p * (1 - p) / M)
    L = [f"# {title}", "", f"Test: {M} maps below R_c; validation: {len(cv)} maps. Success = d(T, L) < 0.1.", "",
         "## Threshold chosen on validation, applied to the test set (the honest number)", "",
         "| target (validation) | threshold | test: right lattice | test: wrong lattice |", "|---|---|---|---|"]
    for t in (0.01, 0.05):
        c = threshold_for(cv, okv, t)
        a, b = np.mean((ct >= c) & okt), np.mean((ct >= c) & ~okt)
        L.append(f"| wrong ≤ {t:.0%} | {c:.3f} | {a:.1%} ± {se(a):.1%} | {b:.1%} ± {se(b):.1%} |")
    a = np.mean(okt)
    L.append(f"| no certification | – | {a:.1%} ± {se(a):.1%} | {1 - a:.1%} |")
    recs = [{"seed": int(meta_t[k][0]), "f": round(float(meta_t[k][1]), 1),
             "verif3": {"Z": float(ct[k]), "d": 0.0 if okt[k] else 1.0}} for k in range(M)]
    for r in recs:
        for name, ref in refs.items():
            if r["seed"] in ref:
                r[name] = ref[r["seed"]]
    names = [n for n in ("geo-phase", "net", "gbm", "verif1", "verif3") if all(n in r for r in recs)]
    L += ["", "## Threshold swept on the test set", "",
          "| wrong ≤ | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for t in (0.005, 0.01, 0.02, 0.05, 0.10, 1.0):
        L.append(f"| {'no certification' if t == 1.0 else f'{t:.1%}'} | " + " | ".join(f"{best_at(recs, n, t):.0%}" for n in names) + " |")
    L += ["", "## By R/R_c, no certification: right lattice", "", "| R/R_c | n | " + " | ".join(names) + " |",
          "|---|---|" + "---|" * len(names)]
    for f in sorted({r["f"] for r in recs}):
        g = [r for r in recs if r["f"] == f]
        L.append(f"| {f} | {len(g)} | " + " | ".join(f"{np.mean([x[n]['d'] < EPS for x in g]):.0%}" for n in names) + " |")
    L += ["", "## Calibration (test): announced confidence vs observed rate of right lattices", "",
          "| confidence | maps | mean confidence | observed right lattice |", "|---|---|---|---|"]
    for lo, hi in ((0, .5), (.5, .7), (.7, .9), (.9, .97), (.97, 1.01)):
        s = (ct >= lo) & (ct < hi)
        if s.any():
            L.append(f"| [{lo:.2f}, {min(hi, 1):.2f}) | {int(s.sum())} | {ct[s].mean():.3f} | {okt[s].mean():.3f} |")
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "verif3.md"), "w").write(txt)
    with open(os.path.join(out, "verif3.jsonl"), "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    return txt


def load_refs(args):
    refs = {}
    if os.path.exists(args.ref):
        v2 = {r["seed"]: r for r in map(json.loads, open(args.ref))}
        refs["geo-phase"] = {s: r["geo-phase"] for s, r in v2.items()}
        refs["net"] = {s: r["net"] for s, r in v2.items()}
    if os.path.exists(args.gbm):
        refs["gbm"] = {r["seed"]: r["learned"] for r in map(json.loads, open(args.gbm))}
    if os.path.exists(args.v1):
        refs["verif1"] = {r["seed"]: r["verif"] for r in map(json.loads, open(args.v1))}
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data_verif/train.npz")
    ap.add_argument("--test", default="data_verif/test.npz")
    ap.add_argument("--inputs", choices=("both", "img", "scalars"), default="both")
    ap.add_argument("--no-set", action="store_true", help="ablation: no transformer across candidates")
    ap.add_argument("--nmaps", type=int, default=None, help="number of training maps (data curve)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16, help="maps per batch")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref", default="")
    ap.add_argument("--gbm", default="")
    ap.add_argument("--v1", default="")
    ap.add_argument("--out", default="results/seed0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = device()
    log = open(os.path.join(args.out, "train_log.txt"), "w")

    def say(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()

    d = np.load(args.train)
    scal = [str(s) for s in d["scal"]]
    img, sc, y, mask = (torch.from_numpy(d[k]) for k in ("img", "sc", "y", "mask"))
    g = torch.Generator().manual_seed(VAL_SEED)                     # same validation set for every model
    perm = torch.randperm(len(mask), generator=g)
    nval = max(1, len(mask) // 10)
    iva, itr = perm[:nval], perm[nval:]
    if args.nmaps:
        itr = itr[:args.nmaps]
    mu = sc[itr][mask[itr]].mean(0); sd = sc[itr][mask[itr]].std(0) + 1e-6
    sc = (sc - mu) / sd
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    swap_idx = [(scal.index(a), scal.index(b)) for a, b in SWAP]
    net = SetScorer(len(scal), use_img=args.inputs != "scalars", use_sc=args.inputs != "img", use_set=not args.no_set).to(dev)
    say(f"device {dev}; {len(itr)} training maps, {nval} validation maps; inputs {args.inputs}; "
        f"transformer across candidates: {not args.no_set}; {sum(p.numel() for p in net.parameters())} parameters")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * ((len(itr) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    best = float("inf"); ck = os.path.join(args.out, "verifier3.pt")
    for ep in range(args.epochs):
        net.train(); t0 = time.time(); tot = nb = 0
        order = itr[torch.randperm(len(itr))]
        for i in range(0, len(order), args.bs):
            b = order[i:i + args.bs]
            x, s = augment(img[b], sc[b], swap_idx)
            m = mask[b].to(dev)
            z = net(x.to(dev), s.to(dev), m)
            loss = loss_fn(z, targets(y[b].to(dev), m))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)          # gradient clipping
            opt.step(); sched.step()
            tot += loss.item(); nb += 1
        pv = predict(net, img[iva], sc[iva], mask[iva], dev)
        vl = float(-np.log(np.clip((pv * targets(y[iva], mask[iva]).numpy()).sum(1), 1e-12, None)).mean())
        conf, ok = decisions(pv, y[iva].numpy(), mask[iva].numpy())
        say(f"epoch {ep + 1:3d}  train {tot / max(nb, 1):.4f}  val {vl:.4f}  top-1 val {ok.mean():.3f}  ({time.time() - t0:.0f} s)")
        if vl < best:
            best = vl
            torch.save({"state": net.state_dict(), "mu": mu, "sd": sd, "scal": scal, "args": vars(args), "epoch": ep + 1, "val": vl}, ck)

    c = torch.load(ck, map_location="cpu")
    net.load_state_dict(c["state"])
    pv = predict(net, img[iva], sc[iva], mask[iva], dev)
    t = np.load(args.test)
    timg, tsc, tmask = torch.from_numpy(t["img"]), (torch.from_numpy(t["sc"]) - mu) / sd, torch.from_numpy(t["mask"])
    pt = predict(net, timg, tsc, tmask, dev)
    np.savez(os.path.join(args.out, "probs.npz"), pv=pv, yv=y[iva].numpy(), mv=mask[iva].numpy(),
             pt=pt, yt=t["y"], mt=t["mask"], meta_t=t["meta"])
    title = (f"Neural verifier (seed {args.seed}, inputs {args.inputs}, transformer {not args.no_set}, "
             f"{len(itr)} maps): epoch {c['epoch']}, validation loss {c['val']:.4f}")
    say(report(pv, y[iva].numpy(), mask[iva].numpy(), pt, t["y"], t["mask"], t["meta"], args.out, title, load_refs(args)))


if __name__ == "__main__":
    main()
