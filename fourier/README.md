# fourier: the Fourier estimator and the original algorithm

Core library shared by both verifiers.

| File | What it does |
|---|---|
| `lattice_fourier.py` | Lattices (Gauss reduction, dual, random Haar lattices), simulation of $W \cap B_R$, exact $M_R(\lambda)$ and a Gaussian-gridding NUFFT on a grid, noise floor, peak detection and Newton refinement on the exact sum, lattice distance, and `estimate`: the original sequential algorithm (lower a ladder of levels until two independent peaks appear) |
| `validate.py` | Checks: NUFFT vs direct sum, $N\lvert M_R\rvert^2 \sim \mathrm{Exp}(1)$ off the dual, lattice distance on worked examples, full estimator on an easy case |
| `run_mc.py` | Monte Carlo study of the original algorithm: success vs $R$ around the predicted critical radius, for $\mathbb{Z}^2$ and other lattices; also provides the constants used by the verifiers |
| `plotstyle.py` | Shared figure style |

```bash
python3 validate.py
python3 run_mc.py A --workers 4      # writes results/*.jsonl
```

Conventions: $L = B\,\mathbb{Z}^d$ has covolume 1, $\xi_n$ has density $\frac{1}{\pi a} e^{-\lvert x\rvert^2/a}$ (variance $a/2$ per coordinate), so a dual peak has expected height $\varphi(\lambda) = e^{-\pi^2 a \lvert\lambda\rvert^2}$.
