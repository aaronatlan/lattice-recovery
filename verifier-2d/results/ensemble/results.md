# Neural verifier, R/R_c from 0.3 to 1

Ensemble of 3 seeds. Calibration: 6400 maps; test: 6400 maps (fresh seeds). Right = d(T, L) < 0.1. Threshold chosen on calibration (whole range 0.3 to 1 R_c), applied to the test set. Intervals: 5-95% bootstrap over calibration and test together.

## Results

| range | target | right | wrong | right (5-95%) | wrong (5-95%) |
|---|---|---|---|---|---|
| 0.4 to 1 R_c (main) | ≤ 1% wrong | 93.1% | 1.0% | 92.4% to 93.7% | 0.7% to 1.3% |
| 0.4 to 1 R_c (main) | ≤ 5% wrong | 95.0% | 3.1% | 94.6% to 95.5% | 2.7% to 3.6% |
| 0.3 to 1 R_c | ≤ 1% wrong | 86.8% | 1.2% | 85.8% to 87.6% | 0.9% to 1.7% |
| 0.3 to 1 R_c | ≤ 5% wrong | 90.3% | 4.9% | 89.7% to 90.8% | 4.3% to 5.6% |
| 0.6 to 1 R_c | ≤ 1% wrong | 98.2% | 0.1% | 97.9% to 98.5% | 0.1% to 0.3% |
| 0.6 to 1 R_c | ≤ 5% wrong | 98.7% | 1.0% | 98.4% to 99.0% | 0.8% to 1.3% |

## Per value of R/R_c (threshold for ≤ 1% wrong)

| R/R_c | maps | median N | median candidates | coverage | original algorithm | always answers | right | wrong | abstains |
|---|---|---|---|---|---|---|---|---|---|
| 0.3 | 800 | 64 | 130 | 69.5% | 3.2% | 60.4% | 42.6% | 2.8% | 54.6% |
| 0.4 | 800 | 121 | 144 | 87.0% | 7.2% | 80.4% | 72.2% | 3.9% | 23.9% |
| 0.5 | 800 | 198 | 152 | 96.1% | 10.8% | 92.8% | 88.2% | 2.2% | 9.5% |
| 0.6 | 800 | 252 | 157 | 98.2% | 18.9% | 95.8% | 94.1% | 0.6% | 5.2% |
| 0.7 | 800 | 328 | 161 | 99.0% | 27.0% | 98.5% | 98.0% | 0.1% | 1.9% |
| 0.8 | 800 | 500 | 167 | 100.0% | 39.2% | 99.8% | 99.4% | 0.0% | 0.6% |
| 0.9 | 800 | 626 | 169 | 99.9% | 52.2% | 99.9% | 99.6% | 0.0% | 0.4% |
| 1.0 | 800 | 757 | 171 | 100.0% | 66.4% | 100.0% | 100.0% | 0.0% | 0.0% |

## Each seed alone (threshold for ≤ 1% wrong, 0.4 to 1 R_c)

| seed | right | wrong |
|---|---|---|
| seed0 | 92.9% | 0.9% |
| seed1 | 92.9% | 0.8% |
| seed2 | 92.9% | 1.2% |

## Calibration on the test set: stated confidence against observed accuracy

| confidence | maps | stated | observed |
|---|---|---|---|
| [0.00, 0.50) | 549 | 0.237 | 0.239 |
| [0.50, 0.70) | 189 | 0.601 | 0.619 |
| [0.70, 0.90) | 270 | 0.806 | 0.733 |
| [0.90, 0.97) | 202 | 0.941 | 0.941 |
| [0.97, 1.00) | 5190 | 0.999 | 0.999 |
