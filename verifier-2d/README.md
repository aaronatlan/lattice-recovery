# verifier-2d: Fourier proposes, a neural verifier chooses

The learned method in dimension 2. For each noisy point cloud: candidate lattices from the Fourier map, features per candidate, and a neural verifier that picks one candidate or abstains.

## Pipeline

| Step | File | What it does |
|---|---|---|
| Sampling | `nn_data.py`, `nn_data2.py` | Random lattice (Haar measure), noise level and point cloud from a seed; `gen_data.py` sets the radius $R = f\,R_c$ with $f$ from 0.3 to 1 |
| Candidates | `gen_data.py` (`candidates`, `dedup`) | Search tree of $20 \times 10$ over the peaks of $\operatorname{Re} z$ (Hermite disc for $v_1$, covolume band for $v_2$), refined by Newton; candidates within $d_F < 0.02$ of each other merged, about 150 distinct candidates per map |
| Matching | `rule_match.py` (`match_robust`) | One-point-per-site matching between the cloud and a candidate, with a dummy site so it never stalls |
| Features | `gen_data.py`, `verif_data.py` | 14 scalar features (including the number of merged copies) and 3 histograms ($32 \times 32$) per candidate in coordinates $u = T^{-1}w$, ragged format |
| Verifier | `verif_train3.py` (model), `train.py` (training) | CNN + MLP encoder per candidate, 2 transformer layers across the candidates of a map, a "none of them" token, listwise loss, square-symmetry augmentation; epoch chosen on a separate validation set |
| Decision | `decision.py`, `evaluate.py` | Ensemble of 3 seeds; answer = most probable candidate, confidence = total probability of the candidates within $d_F < 0.1$ of it; threshold fixed on a separate calibration set |
| Baseline | `baseline.py`, `rule_geo.py` | The original Fourier algorithm on the same clouds |
| Figure | `make_figures.py` | `../docs/figures/verifier_2d.png` from `results/ensemble` |

`verif_train.py` holds shared building blocks (CNN block, device selection, symmetry table).

## Results (test set: 6,400 maps, 800 per value of $R/R_c$ from 0.3 to 1)

Threshold fixed on the calibration set (6,400 other maps, whole range 0.3 to 1), then applied unchanged to the test set. Intervals: 5-95% bootstrap over calibration and test together.

| Range of $R/R_c$ | Target | Right lattice | Wrong lattice |
|---|---|---:|---:|
| 0.4 to 1 (main) | ≤ 1% wrong | 89.3% (88.4 to 90.2) | 0.9% (0.6 to 1.2) |
| 0.4 to 1 | ≤ 5% wrong | 92.9% (92.4 to 93.5) | 3.7% (3.2 to 4.2) |
| 0.3 to 1 | ≤ 1% wrong | 82.0% (81.0 to 83.0) | 1.0% (0.7 to 1.4) |
| 0.6 to 1 | ≤ 1% wrong | 96.9% (96.5 to 97.4) | 0.2% (0.1 to 0.4) |

Per value of $R/R_c$ (threshold for ≤ 1% wrong over the whole range):

| $R/R_c$ | Median $N$ | Coverage | Original algorithm | Always answers | Right | Wrong | Abstains |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 64 | 69.5% | 3.2% | 52.8% | 31.2% | 2.0% | 66.8% |
| 0.4 | 121 | 87.0% | 7.2% | 75.1% | 58.4% | 3.6% | 38.0% |
| 0.5 | 198 | 96.1% | 10.8% | 90.2% | 82.0% | 1.2% | 16.8% |
| 0.6 | 252 | 98.2% | 18.9% | 94.0% | 90.1% | 1.0% | 8.9% |
| 0.7 | 328 | 99.0% | 27.0% | 97.8% | 96.5% | 0.1% | 3.4% |
| 0.8 | 500 | 100.0% | 39.2% | 99.4% | 98.6% | 0.1% | 1.2% |
| 0.9 | 626 | 99.9% | 52.2% | 99.5% | 99.4% | 0.0% | 0.6% |
| 1.0 | 757 | 100.0% | 66.4% | 100.0% | 100.0% | 0.0% | 0.0% |

Coverage is the share of maps whose true lattice is among the candidates: no verifier can do better. At $0.3\,R_c$ it is the limit (64 points in the window), and the verifier abstains on two maps out of three. The 1% target holds on average over the range, not at each radius: wrong answers concentrate at 0.3 and $0.4\,R_c$. The confidence is calibrated: on the 4,738 test maps above 0.97, it states 0.998 and 99.9% are right.

## Stored results

- `results/ensemble/results.md`: the full tables (also each seed alone and the calibration table).
- `results/ensemble/test.jsonl`: one line per test map, `{"seed", "f" = R/R_c, "N", "cover", "Z": confidence, "d": 0 if right, "base": lattice distance of the original algorithm}`.
- `results/ensemble/thresholds.json`: thresholds fixed on calibration for 1% and 5% wrong answers.
- `results/baseline/test.jsonl`: the original algorithm on the test maps.

## Usage

The full runs were done on a SLURM cluster (`submit.sh`). The local equivalent:

```bash
python3 gen_data.py --split train --n 16000 --workers 16 --out data/train
python3 gen_data.py --split val   --n 1600  --workers 16 --out data/val
python3 gen_data.py --split calib --n 6400  --workers 16 --out data/calib
python3 gen_data.py --split test  --n 6400  --workers 16 --out data/test
python3 baseline.py --split test --n 6400 --workers 16 --out results/baseline/test.jsonl
for s in 0 1 2; do
  python3 train.py --train data/train.npz --val data/val.npz --pred data/calib.npz data/test.npz --seed $s --out results/seed$s
done
python3 evaluate.py --runs results/seed0 results/seed1 results/seed2 --calib data/calib.npz --test data/test.npz \
  --baseline results/baseline/test.jsonl --out results/ensemble
python3 make_figures.py
```
