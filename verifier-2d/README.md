# verifier-2d: Fourier proposes, a neural verifier chooses

The learned method in dimension 2. For each noisy point cloud: candidate lattices from the Fourier map, each refined by hard EM (one point per site), features per candidate (including the likelihood of the cloud under it), and a neural verifier that picks one candidate or abstains.

## Pipeline

| Step | File | What it does |
|---|---|---|
| Sampling | `nn_data.py`, `nn_data2.py` | Random lattice (Haar measure), noise level and point cloud from a seed; `gen_data.py` sets the radius $R = f\,R_c$ with $f$ from 0.3 to 1 |
| Candidates | `gen_data.py` (`candidates`, `dedup`) | Search tree of $20 \times 10$ over the peaks of $\operatorname{Re} z$ (Hermite disc for $v_1$, covolume band for $v_2$), refined by Newton; candidates within $d_F < 0.02$ of each other merged, about 150 distinct candidates per map |
| Refinement | `refine.py` | Each candidate refined by hard EM: best one-point-per-site assignment, then $T$ and the noise level $a$ by least squares, until the assignment no longer changes; duplicates merged again |
| Matching | `rule_match.py` (`match_robust`) | One-point-per-site matching between the cloud and a candidate, with a dummy site so it never stalls |
| Features | `gen_data.py`, `verif_data.py`, `refine.py` | On the refined candidate: 14 scalar features (including the number of merged copies), 4 likelihood features (log-likelihood per point with one point per site, its value relative to the best candidate of the map, the estimated $a$, how far the refinement moved the candidate) and 3 histograms ($32 \times 32$) in coordinates $u = T^{-1}w$, ragged format |
| Verifier | `verif_train3.py` (model), `train.py` (training) | CNN + MLP encoder per candidate, 2 transformer layers across the candidates of a map, a "none of them" token, listwise loss, square-symmetry augmentation; 32,000 training maps, epoch chosen on a separate validation set |
| Decision | `decision.py`, `evaluate.py` | Ensemble of 3 seeds; answer = most probable candidate, confidence = total probability of the candidates within $d_F < 0.1$ of it; threshold fixed on a separate calibration set |
| Baseline | `baseline.py`, `rule_geo.py` | The original Fourier algorithm on the same clouds |
| Figure | `make_figures.py` | `../docs/figures/verifier_2d.png` from `results/ensemble` |

`verif_train.py` holds shared building blocks (CNN block, device selection, symmetry table).

## Results (test set: 6,400 maps, 800 per value of $R/R_c$ from 0.3 to 1)

Threshold fixed on the calibration set (6,400 other maps, whole range 0.3 to 1), then applied unchanged to the test set. Intervals: 5-95% bootstrap over calibration and test together.

| Range of $R/R_c$ | Target | Right lattice | Wrong lattice |
|---|---|---:|---:|
| 0.4 to 1 (main) | ≤ 1% wrong | 99.0% (98.8 to 99.2) | 0.3% (0.2 to 0.5) |
| 0.4 to 1 | ≤ 5% wrong | 99.1% (98.9 to 99.3) | 0.9% (0.7 to 1.1) |
| 0.3 to 1 | ≤ 1% wrong | 96.8% (96.4 to 97.2) | 1.1% (0.8 to 1.4) |
| 0.6 to 1 | ≤ 1% wrong | 99.7% (99.6 to 99.8) | 0.1% (0.0 to 0.2) |

Per value of $R/R_c$ (threshold for ≤ 1% wrong over the whole range):

| $R/R_c$ | Median $N$ | Coverage | Original algorithm | Always answers | Right | Wrong | Abstains |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 64 | 89.5% | 3.2% | 85.2% | 81.5% | 6.8% | 11.8% |
| 0.4 | 121 | 98.0% | 7.2% | 97.1% | 96.6% | 1.4% | 2.0% |
| 0.5 | 198 | 99.4% | 10.8% | 98.2% | 97.9% | 0.4% | 1.8% |
| 0.6 | 252 | 99.4% | 18.9% | 98.9% | 98.9% | 0.4% | 0.8% |
| 0.7 | 328 | 99.6% | 27.0% | 99.6% | 99.6% | 0.1% | 0.2% |
| 0.8 | 500 | 100.0% | 39.2% | 100.0% | 100.0% | 0.0% | 0.0% |
| 0.9 | 626 | 100.0% | 52.2% | 100.0% | 100.0% | 0.0% | 0.0% |
| 1.0 | 757 | 100.0% | 66.4% | 100.0% | 100.0% | 0.0% | 0.0% |

Coverage is the share of maps whose true lattice is among the refined candidates: no verifier can do better. From $0.4\,R_c$ on, the verifier almost always picks the right candidate when it is there. At $0.3\,R_c$ (about 64 points in the window) the limit is the data: started from the true lattice itself, the same refinement reaches $d_F < 0.1$ on only about 92% of the maps. The 1% target holds on average over the range, not at each radius: wrong answers concentrate at $0.3\,R_c$. The confidence is calibrated: on the 6,018 test maps above 0.97, it states 0.999 and 99.9% are right.

## Where the gain comes from

Same test maps, right answers at an equal rate of wrong ones (threshold swept on the test set for each method, so a comparison of curves; 5-95% paired bootstrap for the gains):

| Method | 0.4 to 1, always answers | 0.4 to 1, ≤ 1% wrong | 0.4 to 1, ≤ 0.25% wrong | $0.3\,R_c$ alone, ≤ 1% wrong |
|---|---:|---:|---:|---:|
| Verifier on the raw Fourier candidates (likelihood features computed after a mixture EM) | 95.3% | 93.1% | 90.8% | 36.1% |
| Likelihood alone on the refined candidates (most likely candidate, posterior mass of its neighborhood as confidence) | 99.1% | 99.1% | 98.1% | 57.5% |
| Verifier on the refined candidates | 99.1% | 99.1% | 98.9% | 69.2% |

- **The refinement is what matters.** Fourier finds the right lattice but not precisely enough: below $R_c$ the raw candidates are often just outside the $d_F < 0.1$ tolerance (coverage 87% at $0.4\,R_c$, 70% at $0.3\,R_c$). Hard EM with one point per site brings them back (98% and 90%). With the same verifier, the gain is +6.0 points at 1% wrong over 0.4 to 1 (+5.3 to +6.8) and +8.1 at 0.25% (+6.9 to +9.9). A mixture EM (each point drawn near any site) does not do it: it ignores the one-point-per-site constraint and barely moves the coverage.
- **The verifier is what makes abstention reliable on small maps.** On the refined candidates, the likelihood alone picks exactly as well (99.1% always answering), so above $0.5\,R_c$ the two are the same. With few points the likelihood of the ideal model is too sure of itself, and the verifier abstains better: +11.8 points at $0.3\,R_c$ (+4.0 to +17.8), +2.6 at $0.4\,R_c$, +3.6 at 0.25% wrong over 0.3 to 1.

The price is speed: the refinement takes 1 to 10 s of CPU per map (about 150 candidates), against a few ms for the network.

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
done
python3 baseline.py --split test --n 6400 --workers 16 --out results/baseline/test.jsonl
for s in 0 1 2; do
  python3 train.py --train data/train.npz --val data/val.npz --pred data/calib.npz data/test.npz \
    --seed $s --out results/seed$s
done
python3 evaluate.py --runs results/seed0 results/seed1 results/seed2 --calib data/calib.npz --test data/test.npz \
  --baseline results/baseline/test.jsonl --out results/ensemble
python3 make_figures.py
```

`refine.py` imports `latd.py` from `../verifier-nd`. Data generation is the slow step (1 to 10 s of CPU per map, mostly the refinement): split it with `--start` and `--n` to run chunks in parallel, then join them with `--merge` (as `submit.sh` does).
