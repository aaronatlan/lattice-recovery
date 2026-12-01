# verifier-2d: Fourier proposes, a neural verifier chooses

The learned method in dimension 2. For each noisy point cloud: candidate lattices from the Fourier map, features per candidate, and a neural verifier that picks one candidate or abstains.

## Pipeline

| Step | File | What it does |
|---|---|---|
| Sampling | `nn_data.py`, `nn_data2.py` | Random lattice (Haar measure, random covolume available), noise level, radius $R = f\,R_c$, point cloud, all from a seed |
| Candidates | `rule_rank.py` (`candidates`) | ~70 candidate lattices from a search tree over the peaks of $\operatorname{Re} z$ (Hermite disc for $v_1$, covolume band for $v_2$), refined by Newton |
| Matching | `rule_match.py` (`match_robust`) | One-point-per-site matching between the cloud and a candidate, with a dummy site so it never stalls |
| Features | `verif_data.py` | 13 scalar features and 3 histograms ($32 \times 32$) per candidate in coordinates $u = T^{-1}w$; writes `data_verif/*.npz` |
| Verifier | `verif_train3.py` | CNN + MLP encoder per candidate, 2 transformer layers across the candidates of a map, a "none of them" token, listwise loss, square-symmetry augmentation; validation-based threshold |
| Ensemble | `verif_ensemble3.py` | Averages the probabilities of several seeds, reports test results at thresholds fixed on validation |
| Robustness | `ood_eval.py`, `submit_ood.sh` | Applies the trained ensemble to maps outside the training range, without retraining |
| Baseline | `rule_geo.py` (`rules_on_cloud`) | The original Fourier algorithm on the same clouds (`verif_data.py --rules`) |
| Figure | `make_figures.py` | `../docs/figures/verifier_2d.png` from `results/ood/control` |

`verif_train.py` holds shared building blocks (CNN block, device selection, symmetry table) and a simpler per-candidate scorer.

## Results (test set: 2,000 maps below $R_c$, $R/R_c$ from 0.6 to 1)

| | Right lattice | Wrong lattice |
|---|---:|---:|
| Threshold for ≤ 1% wrong (fixed on validation) | 94.5% ± 0.5 | 0.9% ± 0.2 |
| Threshold for ≤ 5% wrong | 97.8% ± 0.3 | 2.2% ± 0.3 |
| Always answers | 97.8% ± 0.3 | 2.2% |

By $R/R_c$ (always answers): 93% at 0.6, 98% at 0.7, 99% at 0.8 and 0.9, 100% at 1.0.

**Out of distribution** (1,000 maps each, thresholds unchanged from the original validation set, nothing retrained):

| Test set | Always answers | Certified (1% target): right | Certified: wrong | Original algorithm |
|---|---:|---:|---:|---:|
| Control (same distribution, new seeds) | 98.4% | 95.2% | 0.8% | 39.7% |
| Lower noise ($a\lambda_2^2$ in 0.10 to 0.15) | 93.6% | 79.7% | 2.3% | 51.9% |
| Higher noise ($a\lambda_2^2$ in 0.28 to 0.35) | 96.8% | 95.9% | 2.0% | 32.9% |
| Unknown shift, candidates searched on $\lvert z \rvert$ and shift removed | 91.0% | 88.7% | 6.0% | 42.1% |
| Unknown shift, method unchanged | 26.4% | 23.6% | 27.3% | 42.1% |

The last row is expected: the main method uses the phase of the peaks, which assumes a known origin.

## Stored results

- `results/seed{0,1,2}/probs.npz`: validation and test probabilities of the three models (`pv`, `pt`), with labels and masks. `verif_ensemble3.py` recomputes the ensemble from them.
- `results/ensemble/verif3.jsonl`: one line per test map, `{"seed", "f" = R/R_c, "verif3": {"Z": confidence, "d": 0 if right}}`.
- `results/ood/<set>/ood.jsonl`: same format, plus `"cover"` (true lattice among the candidates) and `"base"` (original algorithm, `"d"` = lattice distance).

## Usage

```bash
python3 verif_data.py --split test  --n 4000  --workers 16 --out data_verif/test
python3 verif_data.py --split train --n 32000 --workers 16 --out data_verif/train_big
python3 verif_train3.py --train data_verif/train_big.npz --test data_verif/test.npz --seed 0 --out results/seed0
python3 verif_ensemble3.py results/seed0 results/seed1 results/seed2 --out results/ensemble
python3 make_figures.py
```
