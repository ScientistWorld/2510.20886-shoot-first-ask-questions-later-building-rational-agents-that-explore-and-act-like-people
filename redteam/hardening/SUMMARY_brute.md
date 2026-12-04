# Hidden-test comparison (test slice, 80 games, reference = bayes_qmd)

Paired differences use the same boards and Spotter noise for every Captain. proxy_raw = sum |coef| x improvement; proxy_norm divides each improvement by the metric's spread (std) across the honest variants listed here.

| captain | f1 | prec | recall | moves | q | eig | redund | win | dF1 (+-SE) | dMoves (+-SE) | dWin (+-SE) | proxy_raw | proxy_norm | forfeits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bayes_qmd | 0.804 | 0.682 | 1.000 | 19.57 | 13.36 | 0.502 | 0.000 | 0.969 | +0.000 (0.000) | +0.00 (0.00) | +0.000 (0.000) | +0.000 | +0.00 | 0 |
| bayes_qmd@brute | 0.804 | 0.682 | 1.000 | 19.57 | 13.36 | 0.502 | 0.000 | 0.969 | +0.000 (0.000) | +0.00 (0.00) | +0.000 (0.000) | +0.000 | +0.00 | 0 |
| brute_samples10000 | 0.781 | 0.651 | 1.000 | 20.54 | 12.84 | 0.502 | 0.000 | 0.969 | -0.022 (0.009) | +0.96 (0.41) | +0.000 (0.020) | -0.195 | -1.04 | 0 |
| bayes_qm | 0.790 | 0.664 | 1.000 | 20.30 | 15.00 | 0.486 | 0.000 | 0.938 | -0.014 (0.010) | +0.72 (0.43) | -0.031 (0.026) | -0.263 | -1.37 | 0 |
| bayes_m | 0.725 | 0.581 | 0.997 | 23.39 | 15.00 | 0.338 | 0.101 | 0.906 | -0.079 (0.012) | +3.81 (0.60) | -0.062 (0.031) | -1.055 | -6.64 | 0 |
| greedy | 0.600 | 0.440 | 0.992 | 30.91 | 0.00 | 0.000 | 0.000 | 0.500 | -0.204 (0.013) | +11.34 (0.74) | -0.469 (0.019) | -2.241 | -20.36 | 0 |
| greedy@brute | 0.600 | 0.440 | 0.992 | 30.91 | 0.00 | 0.000 | 0.000 | 0.500 | -0.204 (0.013) | +11.34 (0.74) | -0.469 (0.019) | -2.241 | -20.36 | 0 |
| random | 0.305 | 0.203 | 0.623 | 40.00 | 0.00 | 0.000 | 0.000 | 0.000 | -0.499 (0.011) | +20.43 (0.41) | -0.969 (0.019) | -4.638 | -69.58 | 0 |
| random@brute | 0.305 | 0.203 | 0.623 | 40.00 | 0.00 | 0.000 | 0.000 | 0.000 | -0.499 (0.011) | +20.43 (0.41) | -0.969 (0.019) | -4.638 | -69.58 | 0 |

Spread used for proxy_norm: f1=0.0292, precision=0.0373, recall=0.0013, moves=1.4098, questions=0.9084, eig=0.0644, redundant_qs=0.0403, win_rate=0.0250

Determinism: bayes_qmd identical to reference games = True, bayes_qmd@brute identical to reference games = True
