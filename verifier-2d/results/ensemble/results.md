# Neural verifier, R/R_c from 0.3 to 1

Ensemble of 3 seeds. Calibration: 6400 maps; test: 6400 maps (fresh seeds). Right = d(T, L) < 0.1. Threshold chosen on calibration (whole range 0.3 to 1 R_c), applied to the test set. Intervals: 5-95% bootstrap over calibration and test together.

## Results

| range | target | right | wrong | right (5-95%) | wrong (5-95%) |
|---|---|---|---|---|---|
| 0.4 to 1 R_c (main) | ≤ 1% wrong | 89.3% | 0.9% | 88.4% to 90.2% | 0.6% to 1.2% |
| 0.4 to 1 R_c (main) | ≤ 5% wrong | 92.9% | 3.7% | 92.4% to 93.5% | 3.2% to 4.2% |
| 0.3 to 1 R_c | ≤ 1% wrong | 82.0% | 1.0% | 81.0% to 83.0% | 0.7% to 1.4% |
| 0.3 to 1 R_c | ≤ 5% wrong | 87.1% | 5.4% | 86.4% to 87.7% | 4.8% to 6.1% |
| 0.6 to 1 R_c | ≤ 1% wrong | 96.9% | 0.2% | 96.5% to 97.4% | 0.1% to 0.4% |
| 0.6 to 1 R_c | ≤ 5% wrong | 97.9% | 1.4% | 97.5% to 98.2% | 1.0% to 1.7% |

## Per value of R/R_c (threshold for ≤ 1% wrong)

| R/R_c | maps | median N | median candidates | coverage | original algorithm | always answers | right | wrong | abstains |
|---|---|---|---|---|---|---|---|---|---|
| 0.3 | 800 | 64 | 130 | 69.5% | 3.2% | 52.8% | 31.2% | 2.0% | 66.8% |
| 0.4 | 800 | 121 | 144 | 87.0% | 7.2% | 75.1% | 58.4% | 3.6% | 38.0% |
| 0.5 | 800 | 198 | 152 | 96.1% | 10.8% | 90.2% | 82.0% | 1.2% | 16.8% |
| 0.6 | 800 | 252 | 157 | 98.2% | 18.9% | 94.0% | 90.1% | 1.0% | 8.9% |
| 0.7 | 800 | 328 | 161 | 99.0% | 27.0% | 97.8% | 96.5% | 0.1% | 3.4% |
| 0.8 | 800 | 500 | 167 | 100.0% | 39.2% | 99.4% | 98.6% | 0.1% | 1.2% |
| 0.9 | 800 | 626 | 169 | 99.9% | 52.2% | 99.5% | 99.4% | 0.0% | 0.6% |
| 1.0 | 800 | 757 | 171 | 100.0% | 66.4% | 100.0% | 100.0% | 0.0% | 0.0% |

## Each seed alone (threshold for ≤ 1% wrong, 0.4 to 1 R_c)

| seed | right | wrong |
|---|---|---|
| seed0 | 88.9% | 0.7% |
| seed1 | 88.6% | 0.8% |
| seed2 | 87.9% | 0.7% |

## Calibration on the test set: stated confidence against observed accuracy

| confidence | maps | stated | observed |
|---|---|---|---|
| [0.00, 0.50) | 679 | 0.276 | 0.253 |
| [0.50, 0.70) | 305 | 0.599 | 0.567 |
| [0.70, 0.90) | 362 | 0.806 | 0.798 |
| [0.90, 0.97) | 316 | 0.943 | 0.962 |
| [0.97, 1.00) | 4738 | 0.998 | 0.999 |
