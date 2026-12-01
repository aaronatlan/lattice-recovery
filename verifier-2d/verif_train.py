"""Building blocks of the neural verifier (CNN block, device, square symmetries), and a baseline per-candidate scorer.

Inputs (verif_data.py): for each candidate, three 32 × 32 images in the coordinates of the candidate lattice and the
scalar features.
Baseline model: a convolutional branch on the images (32 → 16 → 8 → 4, then flattened: position matters, a blob in the
center does not mean the same as a blob elsewhere) and a dense branch on the standardized features,
concatenated, then a score.
Listwise loss: for each map, softmax of the scores over its candidates, and −log of the total probability given to the
right candidates (maps without a right candidate, ~1%, are ignored in training). The model thus learns to
choose directly, not to classify each candidate in isolation.
Augmentation: the 8 symmetries of the square on the images (flipping the sign of a basis vector or swapping the two
vectors describes the same lattice); swapping the vectors also swaps re1 ↔ re2 and ab1 ↔ ab2.
Variants (ablation): --inputs both | img | scalars.
Answer: the candidate with the highest score; certification: its softmax probability, threshold swept.
The final model (verif_train3.py) reuses block, device and SWAP from this file.

Usage: python3 verif_train.py --train data_verif/train.npz --test data_verif/test.npz --inputs both --out results/verif_base
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rule_match import best_at, EPS  # noqa: E402

SWAP = (("re1", "re2"), ("ab1", "ab2"))


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Verifier(nn.Module):
    def __init__(self, n_sc, use_img=True, use_sc=True, width=32):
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
        self.head = nn.Sequential(nn.Linear(dim, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))

    def forward(self, img, sc):
        h = []
        if self.use_img:
            h.append(self.cnn(img))
        if self.use_sc:
            h.append(self.mlp(sc))
        return self.head(torch.cat(h, 1))[:, 0]


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def scores(net, img, sc, mask, dev, bs=64, aug=None):
    """Scores [B, NC] (−inf outside the mask) for a batch of maps; only valid candidates go through the network."""
    out = []
    for i in range(0, len(mask), bs):
        m = mask[i:i + bs]
        x = img[i:i + bs][m].to(dev).float()
        s = sc[i:i + bs][m].to(dev)
        if aug is not None:
            x, s = aug(x, s)
        z = torch.full(m.shape, float("-inf"), device=dev)
        z[m.to(dev)] = net(x, s)
        out.append(z)
    return torch.cat(out)


def listwise_loss(z, y):
    logp = torch.log_softmax(z, 1)
    pos = logp.masked_fill(~y, float("-inf")).logsumexp(1)
    keep = torch.isfinite(pos)
    return -pos[keep].mean(), keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data_verif/train.npz")
    ap.add_argument("--test", default="data_verif/test.npz")
    ap.add_argument("--inputs", choices=("both", "img", "scalars"), default="both")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32, help="maps per batch")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref", default="")
    ap.add_argument("--gbm", default="")
    ap.add_argument("--out", default="results/verif_base")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = device()
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "train_log.txt"), "w")

    def say(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()

    d = np.load(args.train)
    scal = [str(s) for s in d["scal"]]
    img, sc, y, mask = (torch.from_numpy(d[k]) for k in ("img", "sc", "y", "mask"))
    mu = sc[mask].mean(0); sd = sc[mask].std(0) + 1e-6
    sc = (sc - mu) / sd
    nval = max(1, len(mask) // 20)
    perm = torch.randperm(len(mask))
    iva, itr = perm[:nval], perm[nval:]
    swap_idx = [(scal.index(a), scal.index(b)) for a, b in SWAP]
    say(f"device {dev}; {len(itr)} training maps, {nval} validation maps; inputs: {args.inputs}")

    def aug(x, s):
        k = int(torch.randint(0, 8, (1,)))
        if k & 1:
            x = torch.flip(x, (2,))
        if k & 2:
            x = torch.flip(x, (3,))
        if k & 4:
            x = x.transpose(2, 3)
            s = s.clone()
            for a, b in swap_idx:
                s[:, [a, b]] = s[:, [b, a]]
        return x, s

    net = Verifier(len(scal), use_img=args.inputs != "scalars", use_sc=args.inputs != "img", width=args.width).to(dev)
    say(f"{sum(p.numel() for p in net.parameters())} parameters")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * ((len(itr) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    best = float("inf"); ck = os.path.join(args.out, "verifier.pt")
    for ep in range(args.epochs):
        net.train(); t0 = time.time(); tot = nb = 0
        for i in range(0, len(itr), args.bs):
            b = itr[i:i + args.bs]
            z = scores(net, img[b], sc[b], mask[b], dev, bs=len(b), aug=aug)
            loss, keep = listwise_loss(z, y[b].to(dev))
            if not keep.any():
                continue
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); nb += 1
        net.eval()
        with torch.no_grad():
            z = scores(net, img[iva], sc[iva], mask[iva], dev)
            vl, keep = listwise_loss(z, y[iva].to(dev))
            top1 = y[iva][torch.arange(nval), z.argmax(1).cpu()].float().mean().item()
        say(f"epoch {ep + 1:3d}  train {tot / max(nb, 1):.4f}  val {vl.item():.4f}  top-1 val {top1:.3f}  ({time.time() - t0:.0f} s)")
        if vl.item() < best:
            best = vl.item()
            torch.save({"state": net.state_dict(), "mu": mu, "sd": sd, "scal": scal, "inputs": args.inputs,
                        "width": args.width, "epoch": ep + 1, "val": best}, ck)

    # --- evaluation on the test set -----------------------------------------------------------------------------
    c = torch.load(ck, map_location="cpu")                 # mu, sd stay on CPU, like the test data
    net.load_state_dict(c["state"]); net.eval()
    t = np.load(args.test)
    timg, tsc, ty, tmask = (torch.from_numpy(t[k]) for k in ("img", "sc", "y", "mask"))
    tsc = (tsc - c["mu"]) / c["sd"]
    with torch.no_grad():
        z = scores(net, timg, tsc, tmask, dev).cpu()
    p = torch.softmax(z, 1).numpy()
    meta = t["meta"]
    ref = {r["seed"]: r for r in map(json.loads, open(args.ref))} if os.path.exists(args.ref) else {}
    gbm = {r["seed"]: r for r in map(json.loads, open(args.gbm))} if os.path.exists(args.gbm) else {}
    recs = []
    for k in range(len(meta)):
        seed, f = int(meta[k][0]), float(meta[k][1])
        r = {"seed": seed, "f": round(f, 1)}
        if tmask[k].any():
            i = int(np.argmax(np.where(tmask[k].numpy(), p[k], -1)))
            r["verif"] = {"Z": float(p[k, i]), "d": 0.0 if bool(ty[k, i]) else 1.0}
        else:
            r["verif"] = {"Z": -np.inf, "d": 1.0}
        for m in ("geo-phase", "net"):
            if seed in ref:
                r[m] = ref[seed][m]
        if seed in gbm:
            r["gbm"] = gbm[seed]["learned"]
        r["cover"] = bool((ty[k] & tmask[k]).any())
        recs.append(r)
    with open(os.path.join(args.out, "verif.jsonl"), "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    M = [m for m in ("geo-phase", "net", "gbm", "verif") if all(m in r for r in recs)]
    names = {"geo-phase": "geo-phase", "net": "reference", "gbm": "boosting (11 features)", "verif": f"verifier ({args.inputs})"}
    L = [f"# Neural verifier ({args.inputs}): {len(recs)} test maps below R_c",
         "", f"Model: epoch {c['epoch']}, validation loss {c['val']:.4f}. Success = d(T, L) < 0.1.", "",
         "| wrong ≤ | " + " | ".join(names[m] for m in M) + " |", "|---|" + "---|" * len(M)]
    for tg in (0.005, 0.01, 0.02, 0.05, 0.10, 1.0):
        L.append(f"| {'no certification' if tg == 1.0 else f'{tg:.1%}'} | " + " | ".join(f"{best_at(recs, m, tg):.0%}" for m in M) + " |")
    L += ["", "| R/R_c | n | " + " | ".join(names[m] for m in M) + " | couverture |", "|---|---|" + "---|" * (len(M) + 1)]
    for f in sorted({r["f"] for r in recs}):
        g = [r for r in recs if r["f"] == f]
        L.append(f"| {f} | {len(g)} | " + " | ".join(f"{np.mean([x[m]['d'] < EPS for x in g]):.0%}" for m in M)
                 + f" | {np.mean([x['cover'] for x in g]):.0%} |")
    txt = "\n".join(L) + "\n"
    open(os.path.join(args.out, "verif.md"), "w").write(txt)
    say(txt)


if __name__ == "__main__":
    main()
