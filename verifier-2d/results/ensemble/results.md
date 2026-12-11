# Neural verifier, R/R_c from 0.3 to 1

Ensemble of 3 seeds. Calibration: 6400 maps; test: 6400 maps (fresh seeds). Right = d(T, L) < 0.1. Threshold chosen on calibration (whole range 0.3 to 1 R_c), applied to the test set. Intervals: 5-95% bootstrap over calibration and test together.

## Results

| range | target | right | wrong | right (5-95%) | wrong (5-95%) |
|---|---|---|---|---|---|
| 0.4 to 1 R_c (main) | ≤ 1% wrong | 99.0% | 0.3% | 98.8% to 99.2% | 0.2% to 0.5% |
| 0.4 to 1 R_c (main) | ≤ 5% wrong | 99.1% | 0.9% | 98.9% to 99.3% | 0.7% to 1.1% |
| 0.3 to 1 R_c | ≤ 1% wrong | 96.8% | 1.1% | 96.4% to 97.2% | 0.8% to 1.4% |
| 0.3 to 1 R_c | ≤ 5% wrong | 97.4% | 2.6% | 97.1% to 97.7% | 2.3% to 2.9% |
| 0.6 to 1 R_c | ≤ 1% wrong | 99.7% | 0.1% | 99.6% to 99.8% | 0.0% to 0.2% |
| 0.6 to 1 R_c | ≤ 5% wrong | 99.7% | 0.3% | 99.6% to 99.9% | 0.1% to 0.4% |

## Per value of R/R_c (threshold for ≤ 1% wrong)

| R/R_c | maps | median N | median candidates | coverage | original algorithm | always answers | right | wrong | abstains |
|---|---|---|---|---|---|---|---|---|---|
| 0.3 | 800 | 64 | 108 | 89.5% | 3.2% | 85.2% | 81.5% | 6.8% | 11.8% |
| 0.4 | 800 | 121 | 131 | 98.0% | 7.2% | 97.1% | 96.6% | 1.4% | 2.0% |
| 0.5 | 800 | 198 | 142 | 99.4% | 10.8% | 98.2% | 97.9% | 0.4% | 1.8% |
| 0.6 | 800 | 252 | 150 | 99.4% | 18.9% | 98.9% | 98.9% | 0.4% | 0.8% |
| 0.7 | 800 | 328 | 154 | 99.6% | 27.0% | 99.6% | 99.6% | 0.1% | 0.2% |
| 0.8 | 800 | 500 | 162 | 100.0% | 39.2% | 100.0% | 100.0% | 0.0% | 0.0% |
| 0.9 | 800 | 626 | 164 | 100.0% | 52.2% | 100.0% | 100.0% | 0.0% | 0.0% |
| 1.0 | 800 | 757 | 166 | 100.0% | 66.4% | 100.0% | 100.0% | 0.0% | 0.0% |

## Each seed alone (threshold for ≤ 1% wrong, 0.4 to 1 R_c)

| seed | right | wrong |
|---|---|---|
| seed0 | 98.9% | 0.3% |
| seed1 | 98.9% | 0.3% |
| seed2 | 99.0% | 0.4% |

## Calibration on the test set: stated confidence against observed accuracy

| confidence | maps | stated | observed |
|---|---|---|---|
| [0.00, 0.50) | 116 | 0.281 | 0.267 |
| [0.50, 0.70) | 66 | 0.613 | 0.500 |
| [0.70, 0.90) | 99 | 0.817 | 0.677 |
| [0.90, 0.97) | 101 | 0.943 | 0.901 |
| [0.97, 1.00) | 6018 | 0.999 | 0.999 |
