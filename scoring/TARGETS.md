# Evaluation Targets

One scored experiment, `captainqa_overall` (weight 1.0). Every number below is computed by the evaluator from games it plays with each Captain (`scoring/scores_test.json`, hidden test, 240 boards; `scoring/scores_train.json`, the paper's 18 boards × 3 seeds).

## Reference to beat (hidden test, `bayes_qmd`)

| metric | direction | coefficient | reference | bound |
|---|---|---|---|---|
| `f1` (primary) | higher | 1.0 | 0.782 | 1.0 |
| `win_rate` vs evaluator Greedy | higher | 0.4 | 0.958 | 1.0 |
| `eig` (bits) | higher | 0.4 | 0.500 | 0.531 |
| `precision` | higher | 0.2 | 0.653 | 1.0 |
| `moves` | lower | 0.2 | 19.87 | ≈12.6 (number of ship tiles) |
| `redundant_qs` | lower | 0.2 | 0.000 | 0 |
| `recall` | higher | 0.1 | 1.000 | 1.0 |
| `questions` | lower | 0.05 | 13.48 | 0 |

## Benefit and constraint metrics

- **Benefit:** `f1`, `precision`, `moves`, `win_rate` (finding the ships sooner and more accurately), and `eig` (informative questions).
- **Constraint:**
  - `redundant_qs`: no wasted questions, the paper's claim for Bayes-Q;
  - `recall`: the game must actually be finished;
  - `questions`: a small cost on the question budget.
- The hard constraints are enforced by forfeiting the game: 15 questions, 40 shots, legal actions only, and the fixed noisy Spotter.

## Baselines on the same games (hidden test)

| Captain | f1 | precision | moves | questions | eig | redundant_qs | win_rate |
|---|---|---|---|---|---|---|---|
| `random` (evaluator) | 0.301 | 0.199 | 40.00 | 0 | 0 | 0 | 0.002 |
| `greedy` (evaluator, MAP shooter) | 0.592 | 0.432 | 30.35 | 0 | 0 | 0 | 0.500 |
| `bayes_m` (one sampled question, ask p=0.7) | 0.717 | 0.573 | 23.05 | 15.00 | 0.333 | 0.099 | 0.877 |
| `bayes_qm` (best of 10 by EIG, ask p=0.7) | 0.773 | 0.644 | 20.35 | 14.98 | 0.486 | 0.000 | 0.933 |
| **`bayes_qmd`** (reference: + one-step lookahead) | **0.782** | **0.653** | **19.87** | **13.48** | **0.500** | **0.000** | **0.958** |

Paper (Table 4) for comparison:

| Captain | f1 |
|---|---|
| random | 0.317 |
| greedy | 0.614 |
| Bayes-M (Llama-4-Scout / GPT-4o) | 0.685 / 0.727 |
| Bayes-QM | 0.741 / 0.753 |
| Bayes-QMD | 0.764 / 0.782 |

On train (the paper's own boards): random 0.311, greedy 0.619, `bayes_qmd` 0.792.

## Noise and headroom

- Paired standard error of an F1 difference between two Captains on the 240 hidden games: about 0.005–0.008.
- A stronger question proposer (`--proposal mixed --k 20`) beats the reference by +0.021 ± 0.005 F1, 4 SE (`HARDENING.md`).
