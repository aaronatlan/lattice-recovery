"""Training of the neural verifier on maps from 0.3 to 1 R_c (data from gen_data.py).

The model (SetScorer), the loss, the augmentation and the training recipe come from verif_train3.py: CNN + MLP
encoder per candidate, transformer layers across the candidates of a map, a learned "none of them" token, listwise
loss, Kaiming initialization, gradient clipping, AdamW (lr 5e-4, weight decay 1e-4), one-cycle schedule, 30 epochs,
16 maps per batch. Maps have a variable number of distinct candidates, so each batch is padded to its own maximum.

Three separate sets with their own seeds:
- validation: only to select the epoch (lowest validation loss);
- calibration and test: only predicted here. The abstention threshold is chosen on calibration by evaluate.py, so
  that it is fixed before the test set is looked at.
Probabilities are saved in ragged form (p_none [M], p [C]) in probs_<set>.npz.

With --extra, the four likelihood features of likelihood.py are appended to the scalar features of each candidate
(the final model uses them).

Usage: python3 train.py --train data/train.npz --val data/val.npz --pred data/calib.npz data/test.npz \
          --extra features --seed 0 --out results/seed0
"""
import argparse, os, sys, time
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from verif_train3 import SetScorer, targets, loss_fn, augment  # noqa: E402
from verif_train import device, SWAP  # noqa: E402


class Ragged:
    """Ragged data file (gen_data.py); batch(idx) returns tensors padded to the largest candidate count of the batch."""

    def __init__(self, path, mu=None, sd=None, extra=None):
        d = np.load(path)
        self.img = torch.from_numpy(d["img"])
        sc = torch.from_numpy(d["sc"])
        scal = [str(s) for s in d["scal"]]
        if extra:                                    # likelihood features (likelihood.py), same candidate order
            name = os.path.splitext(os.path.basename(path))[0]
            e = np.load(os.path.join(extra, f"{name}.npz"))
            assert len(e["x"]) == len(sc), (path, len(e["x"]), len(sc))
            sc = torch.cat([sc, torch.from_numpy(e["x"].astype(np.float32))], 1)
            scal += [str(s) for s in e["names"]]
        self.y = torch.from_numpy(d["y"])
        self.off = d["off"]
        self.meta = d["meta"]
        self.scal = scal
        self.M = len(self.off) - 1
        if mu is None:
            mu, sd = sc.mean(0), sc.std(0) + 1e-6
        self.mu, self.sd = mu, sd
        self.sc = (sc - mu) / sd

    def batch(self, idx):
        n = [int(self.off[i + 1] - self.off[i]) for i in idx]
        nc = max(1, max(n))
        B = len(idx)
        img = torch.zeros(B, nc, 3, 32, 32, dtype=self.img.dtype)
        sc = torch.zeros(B, nc, self.sc.shape[1])
        y = torch.zeros(B, nc, dtype=torch.bool)
        mask = torch.zeros(B, nc, dtype=torch.bool)
        for b, (i, k) in enumerate(zip(idx, n)):
            s = slice(int(self.off[i]), int(self.off[i]) + k)
            img[b, :k], sc[b, :k], y[b, :k], mask[b, :k] = self.img[s], self.sc[s], self.y[s], True
        return img, sc, y, mask


def predict(net, data, dev, bs=32):
    """Ragged probabilities: p_none [M] and p [C] (same order as the candidates of the file)."""
    net.eval()
    pn, pc = [], []
    with torch.no_grad():
        for i in range(0, data.M, bs):
            idx = list(range(i, min(i + bs, data.M)))
            img, sc, _, mask = data.batch(idx)
            p = torch.softmax(net(img.to(dev), sc.to(dev), mask.to(dev)), 1).cpu()
            pn.append(p[:, 0])
            pc += [p[b, 1:][mask[b]] for b in range(len(idx))]
    return torch.cat(pn).numpy(), (torch.cat(pc).numpy() if pc else np.zeros(0))


def val_loss(pn, pc, data):
    """Validation loss: -log of the mass given to the right candidates (or to "none" if there is none)."""
    L = []
    for i in range(data.M):
        s = slice(int(data.off[i]), int(data.off[i + 1]))
        y = data.y[s].numpy()
        m = pc[s][y].sum() if y.any() else pn[i]
        L.append(-np.log(max(m, 1e-12)))
    return float(np.mean(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--pred", nargs="*", default=[], help="sets to predict with the selected model (calibration, test)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16, help="maps per batch")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", default=None, help="folder of likelihood features (likelihood.py build), <set name>.npz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = device()
    log = open(os.path.join(args.out, "train_log.txt"), "w")

    def say(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()

    tr = Ragged(args.train, extra=args.extra)
    va = Ragged(args.val, tr.mu, tr.sd, extra=args.extra)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    swap_idx = [(tr.scal.index(a), tr.scal.index(b)) for a, b in SWAP]
    net = SetScorer(len(tr.scal)).to(dev)
    say(f"device {dev}; {tr.M} training maps ({len(tr.y)} candidates), {va.M} validation maps; "
        f"{sum(p.numel() for p in net.parameters())} parameters")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * ((tr.M + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    best = float("inf"); ck = os.path.join(args.out, "verifier.pt")
    for ep in range(args.epochs):
        net.train(); t0 = time.time(); tot = nb = 0
        order = torch.randperm(tr.M).tolist()
        for i in range(0, tr.M, args.bs):
            img, sc, y, mask = tr.batch(order[i:i + args.bs])
            x, s = augment(img, sc, swap_idx)
            m = mask.to(dev)
            z = net(x.to(dev), s.to(dev), m)
            loss = loss_fn(z, targets(y.to(dev), m))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item(); nb += 1
        pn, pc = predict(net, va, dev)
        vl = val_loss(pn, pc, va)
        say(f"epoch {ep + 1:3d}  train {tot / max(nb, 1):.4f}  val {vl:.4f}  ({time.time() - t0:.0f} s)")
        if vl < best:
            best = vl
            torch.save({"state": net.state_dict(), "mu": tr.mu, "sd": tr.sd, "scal": tr.scal, "args": vars(args),
                        "epoch": ep + 1, "val": vl}, ck)
    c = torch.load(ck, map_location="cpu")
    net.load_state_dict(c["state"])
    say(f"selected model: epoch {c['epoch']}, validation loss {c['val']:.4f}")
    for path in args.pred:
        ds = Ragged(path, tr.mu, tr.sd, extra=args.extra)
        pn, pc = predict(net, ds, dev)
        name = os.path.splitext(os.path.basename(path))[0]
        np.savez(os.path.join(args.out, f"probs_{name}.npz"), p_none=pn, p=pc, data=os.path.abspath(path))
        say(f"predicted {path}: {ds.M} maps")


if __name__ == "__main__":
    main()
