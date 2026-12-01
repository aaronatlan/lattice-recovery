# verifier-nd: the method in dimension d

Extension of "Fourier proposes, a learned verifier chooses" to $\mathbb{R}^d$, tested for $d = 2, 3, 4$. It is a separate model from the 2D one; at $d = 2$ it serves as a control.

## Pipeline

| Step | File | What it does |
|---|---|---|
| Core | `latd.py` | LLL reduction, successive minima, random lattices, simulation, $R_c$ and noise floor in dimension $d$, Fourier map on a grid, Newton refinement, lattice distance over $GL_d(\mathbb{Z})$, matching, ICP and EM refinement |
| Candidates | `propose.py` | Original algorithm; candidate search tree under the Hermite and Minkowski bounds, last vector in the covolume slab; beam search ranked by a Fourier score over the whole dual lattice; EM refinement; merging of candidates that describe the same lattice; per-candidate features |
| Data | `data_d.py`, `merge_d.py` | One data set per configuration: features, labels and reference rules per map |
| Verifier | `rank_d.py` | Gradient-boosted trees on the candidate features, plus a second-stage certifier that decides whether to answer; thresholds fixed on validation; ablations by feature group |
| Tests | `test_latd.py` | Agreement with the validated 2D code at $d = 2$, then consistency and timing in $d = 3, 4$ |
| Figure | `make_figures_d.py` | `../docs/figures/dims_comparison.png` from `results/d{2,3,4}` |

Radii are compared at equal signal-to-floor ratio $\rho = (R/R_c)^{d/2} \in \{0.6, \dots, 1\}$ (option `--grid rho`), so that each dimension faces the same difficulty for the Fourier map.

## Results

| | Original algorithm | Learned verifier | Certified (≤ 1% wrong target) | Ceiling |
|---|---:|---:|---:|---:|
| $d = 2$ (1,000 maps) | 39.8% | 97.0% | 96.3% (0.9% wrong) | 98.7% |
| $d = 3$ (2,000 maps) | 22.4% | 90.5% | 84.4% (1.1% wrong) | 93.6% |
| $d = 4$ (2,000 maps) | 0.9% | 66.0% | 43.5% (1.1% wrong) | 71.8% |

Final configuration: beam search with tree widths (8, 20, 8), EM on the 200 best leaves for $d = 3$; widths (8, 6, 30, 3), EM on 150 for $d = 4$; extra features (site occupancy, global Fourier score); 16,000 training maps. In $d = 4$ the true lattice is mostly lost at the intermediate vector of the tree, which is why coverage, not the verifier, is the limit.

`results/d{2,3,4}/rank.jsonl`: one line per test map with `"f"` (= $\rho$), `"cover"`, `"learned"` (always answers), `"cert2"` (two-stage certifier, with its threshold `thr1`) and `"base"` (original algorithm); `"d" = 0` means the lattice was recovered.

## Usage

```bash
python3 test_latd.py
python3 data_d.py --d 3 --n 2000 --seed0 1000000 --K 8 20 8 --beam 200 --grid rho --extra --workers 16 --out data/d3_test
python3 data_d.py --d 3 --n 16000 --seed0 3000000 --K 8 20 8 --beam 200 --grid rho --extra --workers 16 --out data/d3_train
python3 rank_d.py --train data/d3_train --test data/d3_test --out results/d3
python3 make_figures_d.py
```

On a SLURM cluster, `submit_stage.sh` splits the data generation into chunks (`submit_chunks.sh`) and chains the verifier.
