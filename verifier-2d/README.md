# verifier-2d: Fourier proposes, a neural verifier chooses

The learned method in dimension 2. For each noisy point cloud: candidate lattices from the Fourier map, features per candidate (including the likelihood of the cloud under each candidate), and a neural verifier that picks one candidate or abstains.

## Pipeline

| Step | File | What it does |
|---|---|---|
| Sampling | `nn_data.py`, `nn_data2.py` | Random lattice (Haar measure), noise level and point cloud from a seed; `gen_data.py` sets the radius $R = f\,R_c$ with $f$ from 0.3 to 1 |
| Candidates | `gen_data.py` (`candidates`, `dedup`) | Search tree of $20 \times 10$ over the peaks of $\operatorname{Re} z$ (Hermite disc for $v_1$, covolume band for $v_2$), refined by Newton; candidates within $d_F < 0.02$ of each other merged, about 150 distinct candidates per map |
| Matching | `rule_match.py` (`match_robust`) | One-point-per-site matching between the cloud and a candidate, with a dummy site so it never stalls |
| Features | `gen_data.py`, `verif_data.py` | 14 scalar features (including the number of merged copies) and 3 histograms ($32 \times 32$) per candidate in coordinates $u = T^{-1}w$, ragged format |
| Likelihood | `likelihood.py` | 4 more scalar features per candidate: $T$ and the noise level $a$ refined by EM, then the log-likelihood of the cloud with one point per site (best assignment), its value relative to the best candidate of the map, the estimated $a$, and how far EM moved the candidate |
| Verifier | `verif_train3.py` (model), `train.py` (training) | CNN + MLP encoder per candidate, 2 transformer layers across the candidates of a map, a "none of them" token, listwise loss, square-symmetry augmentation; 32,000 training maps, epoch chosen on a separate validation set |
| Decision | `decision.py`, `evaluate.py` | Ensemble of 3 seeds; answer = most probable candidate, confidence = total probability of the candidates within $d_F < 0.1$ of it; threshold fixed on a separate calibration set |
| Baseline | `baseline.py`, `rule_geo.py` | The original Fourier algorithm on the same clouds |
| Figure | `make_figures.py` | `../docs/figures/verifier_2d.png` from `results/ensemble` |

`verif_train.py` holds shared building blocks (CNN block, device selection, symmetry table).

## Results (test set: 6,400 maps, 800 per value of $R/R_c$ from 0.3 to 1)

Threshold fixed on the calibration set (6,400 other maps, whole range 0.3 to 1), then applied unchanged to the test set. Intervals: 5-95% bootstrap over calibration and test together.

| Range of $R/R_c$ | Target | Right lattice | Wrong lattice |
|---|---|---:|---:|
| 0.4 to 1 (main) | ≤ 1% wrong | 93.1% (92.4 to 93.7) | 1.0% (0.7 to 1.3) |
| 0.4 to 1 | ≤ 5% wrong | 95.0% (94.6 to 95.5) | 3.1% (2.7 to 3.6) |
| 0.3 to 1 | ≤ 1% wrong | 86.8% (85.8 to 87.6) | 1.2% (0.9 to 1.7) |
| 0.6 to 1 | ≤ 1% wrong | 98.2% (97.9 to 98.5) | 0.1% (0.1 to 0.3) |

Per value of $R/R_c$ (threshold for ≤ 1% wrong over the whole range):

| $R/R_c$ | Median $N$ | Coverage | Original algorithm | Always answers | Right | Wrong | Abstains |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 64 | 69.5% | 3.2% | 60.4% | 42.6% | 2.8% | 54.6% |
| 0.4 | 121 | 87.0% | 7.2% | 80.4% | 72.2% | 3.9% | 23.9% |
| 0.5 | 198 | 96.1% | 10.8% | 92.8% | 88.2% | 2.2% | 9.5% |
| 0.6 | 252 | 98.2% | 18.9% | 95.8% | 94.1% | 0.6% | 5.2% |
| 0.7 | 328 | 99.0% | 27.0% | 98.5% | 98.0% | 0.1% | 1.9% |
| 0.8 | 500 | 100.0% | 39.2% | 99.8% | 99.4% | 0.0% | 0.6% |
| 0.9 | 626 | 99.9% | 52.2% | 99.9% | 99.6% | 0.0% | 0.4% |
| 1.0 | 757 | 100.0% | 66.4% | 100.0% | 100.0% | 0.0% | 0.0% |

Coverage is the share of maps whose true lattice is among the candidates: no verifier can do better. At $0.3\,R_c$ it is the limit (64 points in the window), and the verifier abstains on about half of the maps. The 1% target holds on average over the range, not at each radius: wrong answers concentrate at 0.3 and $0.4\,R_c$. The confidence is calibrated: on the 5,190 test maps above 0.97, it states 0.999 and 99.9% are right.

## Why the likelihood features

Same test maps, 0.4 to 1 $R_c$, right answers at an equal rate of wrong ones (threshold swept on the test set for each method, so a comparison of curves; 5-95% paired bootstrap for the gains):

| Method | Always answers | ≤ 1% wrong | ≤ 0.25% wrong |
|---|---:|---:|---:|
| Verifier without the likelihood features (`train.py` without `--extra`, 32,000 maps, 3 seeds) | 94.0% | 90.4% | 87.1% |
| Likelihood alone (most likely candidate, posterior mass as confidence) | 95.4% | 91.2% | 78.7% |
| Verifier with the likelihood features | 95.3% | 93.1% | 90.8% |

The likelihood alone picks the right candidate more often than the network, but its confidence is poor: under its Gaussian, one-point-per-site model it is almost always sure of itself, wrong answers included, so a strict threshold cannot remove them. Given the likelihood as input, the verifier picks as well as the likelihood and keeps a usable confidence. The gain over the same verifier without these features is +2.7 points at 1% wrong (+1.9 to +3.4) and +3.7 at 0.25% (+2.1 to +4.7), mostly at small radii (+12.9 points at $0.4\,R_c$). More training data alone does not give it: from 16,000 to 32,000 maps, the verifier without likelihood gains nothing at 1% wrong.

The price is speed: EM and the assignment on every candidate take about 3.5 s of CPU per map.

## Stored results

- `results/ensemble/results.md`: the full tables (also each seed alone and the calibration table).
- `results/ensemble/test.jsonl`: one line per test map, `{"seed", "f" = R/R_c, "N", "cover", "Z": confidence, "d": 0 if right, "base": lattice distance of the original algorithm}`.
- `results/ensemble/thresholds.json`: thresholds fixed on calibration for 1% and 5% wrong answers.
- `results/baseline/test.jsonl`: the original algorithm on the test maps.

## Usage

The full runs were done on a SLURM cluster (`submit.sh`). The local equivalent:

```bash
for split in train:32000 val:1600 calib:6400 test:6400; do
  python3 gen_data.py --split ${split%:*} --n ${split#*:} --workers 16 --out data/${split%:*}
  python3 likelihood.py compute --data data/${split%:*}.npz --split ${split%:*} --n ${split#*:} --workers 16 \
    --out features/raw/${split%:*}
  python3 likelihood.py build --data data/${split%:*}.npz --raw features/raw/${split%:*} --out features
done
python3 baseline.py --split test --n 6400 --workers 16 --out results/baseline/test.jsonl
for s in 0 1 2; do
  python3 train.py --train data/train.npz --val data/val.npz --pred data/calib.npz data/test.npz --extra features \
    --seed $s --out results/seed$s
done
python3 evaluate.py --runs results/seed0 results/seed1 results/seed2 --calib data/calib.npz --test data/test.npz \
  --baseline results/baseline/test.jsonl --out results/ensemble
python3 make_figures.py
```

`likelihood.py` imports `latd.py` from `../verifier-nd`. The likelihood step is the slow one (about 3.5 s of CPU per map): split it with `--start` and `--n` to run chunks in parallel.
