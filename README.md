# Learned lattice recovery below the critical radius

**Fourier proposes, a learned verifier chooses.** Recovering a lattice from a noisy sample of its points, in the regime where the classical Fourier method fails.

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-verifier-EE4C2C?logo=pytorch&logoColor=white)](verifier-2d/verif_train3.py)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-boosting-F7931E?logo=scikitlearn&logoColor=white)](verifier-nd/rank_d.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Dimension 2: recovery rate below R_c](docs/figures/verifier_2d.png)

## The problem

We observe

$$W = \{\, n + \xi_n : n \in L \,\} \cap B_R,$$

where $L \subset \mathbb{R}^d$ is an unknown lattice of covolume 1 and the $\xi_n$ are i.i.d. Gaussian with variance $a/2$ per coordinate. The goal is an estimate $T$ with $d(T, L) < \varepsilon$ with probability at least $1 - \delta$, from as small a window $R$ as possible.

The classical estimator reads $L$ off the Fourier map

$$M_R(\lambda) = \frac{1}{|B_R|} \sum_{w \in W} e^{2 i \pi \langle w, \lambda \rangle},$$

which peaks on the dual lattice $L^*$, with heights $\varphi(\lambda) = e^{-\pi^2 a |\lambda|^2}$ above a noise floor of order $\sqrt{\log K / N}$. Below a critical radius $R_c$, where the weakest basis peak sinks into that floor, the method picks noise peaks and fails. This repository shows that a hybrid method still works well below $R_c$.

## Results

**Dimension 2**, 2,000 test maps with $R$ from $0.6\,R_c$ to $R_c$:

| Method | Correct, at most 1% wrong | Correct, always answers | Correct at $0.6\,R_c$ |
|---|---:|---:|---:|
| Original Fourier algorithm | 14% | 42% | 19% |
| **Fourier + neural verifier** | **94.5% ± 0.5** (0.9% wrong) | **97.8%** | **93%** |
| Ceiling (true lattice among the candidates) | | 98.9% | 97% |

The 1% column uses a confidence threshold fixed on a separate validation set, then applied unchanged to the test set.

**Dimension $d$**, at equal signal-to-floor ratio $\rho = (R/R_c)^{d/2}$ from 0.6 to 1:

| | Original algorithm | Learned verifier | Certified (≤ 1% wrong target) | Ceiling |
|---|---:|---:|---:|---:|
| $d = 2$ | 39.8% | 97.0% | 96.3% (0.9% wrong) | 98.7% |
| $d = 3$ | 22.4% | 90.5% | 84.4% (1.1% wrong) | 93.6% |
| $d = 4$ | 0.9% | 66.0% | 43.5% (1.1% wrong) | 71.8% |

![Dimensions 2, 3 and 4](docs/figures/dims_comparison.png)

The original algorithm collapses as $d$ grows. The hybrid method holds up, and its remaining limit is the candidate list (the ceiling), not the verifier.

## Method

```mermaid
flowchart LR
    W[noisy point cloud W] --> M[Fourier map z = S/√N<br/>NUFFT + Newton refinement]
    M --> C[~70 candidate lattices<br/>search tree over peaks,<br/>covolume constraints]
    C --> F[per candidate:<br/>13 scalar features +<br/>3 histograms in u = T⁻¹w]
    W --> F
    F --> V[neural verifier<br/>CNN + MLP encoder,<br/>transformer across candidates,<br/>'none of them' token]
    V --> D{confidence ≥<br/>threshold?}
    D -- yes --> T[answer T]
    D -- no --> A[abstain]
```

1. **Fourier map and candidates.** Compute $z(\lambda) = S(\lambda)/\sqrt{N}$ on a grid with a Gaussian-gridding NUFFT, refine local maxima with Newton's method on the exact sum, and build about 70 candidate lattices from a search tree over the highest peaks. Lattice geometry prunes the tree: the first dual vector satisfies the Hermite bound, the second lies in a thin band fixed by the covolume, which is read from the point density.
2. **Features per candidate.** 13 scalar features, from the Fourier side (peak heights and phases at the basis vectors and their sums) and from real space (a one-point-per-site matching between $W$ and the candidate lattice). Also 3 histograms of size $32 \times 32$ in candidate coordinates $u = T^{-1} w$: residuals mod 1, neighbor differences, and matching residuals. If the candidate is right, these look the same for every lattice ($\mathbb{Z}^2$ plus noise, one point per site), so the change of coordinates does the equivariance work and the network learns a single question.
3. **Verifier.** A CNN on the histograms and an MLP on the features encode each candidate. Two transformer layers let the candidates of one map interact (permutation-equivariant), and an extra learned "none of them" token allows abstention and keeps the confidence calibrated. Listwise softmax loss over the candidates of a map, 8-fold square-symmetry augmentation, ensemble of 3 seeds. A confidence threshold chosen on validation decides between answering and abstaining.

In dimension $d$, the same pipeline uses LLL reduction, a Hermite / Minkowski-constrained beam search over peaks, an EM refinement of each candidate (maximum likelihood with latent sites), and gradient-boosted trees as the verifier, with a second-stage certifier that decides whether to answer.

## Repository layout

The three folders must stay side by side: scripts add `../fourier` (and `../verifier-2d` for the $d$-dimensional tests) to `sys.path`.

| Folder | Contents | Key files |
|---|---|---|
| [`fourier/`](fourier/) | Core library: simulation, NUFFT Fourier map, peak refinement, lattice distance, the original sequential algorithm, noise floor and $R_c$ | `lattice_fourier.py`, `validate.py`, `run_mc.py` |
| [`verifier-2d/`](verifier-2d/) | Learned method in dimension 2: candidates, matching, features, neural verifier, ensemble, out-of-distribution tests | `rule_rank.py` (candidates, features), `rule_match.py` (matching), `verif_data.py`, `verif_train3.py`, `verif_ensemble3.py`, `ood_eval.py` |
| [`verifier-nd/`](verifier-nd/) | Extension to $\mathbb{R}^d$ ($d = 3, 4$) | `latd.py` (core), `propose.py` (candidates, EM, features), `data_d.py`, `rank_d.py`, `test_latd.py` |
| [`docs/figures/`](docs/figures/) | Figures of this README | built by `verifier-2d/make_figures.py` and `verifier-nd/make_figures_d.py` |

Each folder has a short README with its own usage.

## Quick start

```bash
pip install -r requirements.txt

# Checks of the Fourier core: NUFFT accuracy, noise law, lattice distance (about 10 s)
cd fourier && python3 validate.py && cd ..

# d-dimensional core, including agreement with the 2D code at d = 2 (about 1 s)
cd verifier-nd && python3 test_latd.py && cd ..

# Rebuild the README figures from the stored results
cd verifier-2d && python3 make_figures.py && cd ..
cd verifier-nd && python3 make_figures_d.py && cd ..
```

**Reproducing the 2D verifier.** The full runs were done on a SLURM cluster (`verifier-2d/submit_verif3.sh`). The local equivalent is:

```bash
cd verifier-2d
python3 verif_data.py --split test  --n 4000  --workers 16 --out data_verif/test
python3 verif_data.py --split train --n 32000 --workers 16 --out data_verif/train_big
for s in 0 1 2; do
  python3 verif_train3.py --train data_verif/train_big.npz --test data_verif/test.npz --seed $s --out results/seed$s
done
python3 verif_ensemble3.py results/seed0 results/seed1 results/seed2 --out results/ensemble
```

Training needs a GPU for the full data set (it runs on CPU for small ones). Data generation is CPU only and parallel. In dimension $d$, `verifier-nd/submit_stage.sh` chains `data_d.py` and `rank_d.py` the same way.

## Data and results

Everything is simulated from fixed seeds: test maps use seeds $10^6 + i$, training maps $3 \cdot 10^6 + i$. Datasets (`data*/`, `*.npz` except the stored probabilities) and model checkpoints (`*.pt`) are not versioned. `results/` keeps the per-map evaluation outputs (`.jsonl`) that the tables and figures are built from, plus the validation and test probabilities of the three 2D models (`probs.npz`), from which the ensemble is recomputed.

## Scope and caveats

- Simulation only: Gaussian noise, covolume 1, and in the main 2D setting a known origin (the phase of the peaks is used). With an unknown translation, the verifier keeps about 91% success once the candidates are searched on $|z|$ and the shift is estimated per candidate.
- Error control transfers only partly outside the training range. A threshold set for 1% errors lets 2 to 6% through under a different noise level or a translation; retraining on the target setting restores it.
- Errors concentrate at the smallest radii ($0.6\,R_c$). The 1% guarantee is an average over $R$.
- At low $R$ and high $d$ the bottleneck is candidate coverage. Better proposals are the main way to go further.

## References

- Yakir, O. (2022). Recovering the lattice from its random perturbations. *International Mathematics Research Notices* 2022(8), 6243-6261. [doi:10.1093/imrn/rnaa316](https://doi.org/10.1093/imrn/rnaa316)
- Dutt, A., Rokhlin, V. (1993); Greengard, L., Lee, J.-Y. (2004). Nonuniform fast Fourier transforms (Gaussian gridding).
- Lenstra, A. K., Lenstra, H. W., Lovász, L. (1982). Factoring polynomials with rational coefficients (LLL reduction).
