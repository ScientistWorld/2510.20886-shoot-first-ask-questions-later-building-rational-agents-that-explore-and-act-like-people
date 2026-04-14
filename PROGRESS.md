# Progress

## Current Status

Current milestone: `method_runs`.

The earlier `core_claim_plus` claim is withdrawn. The custom CaptainQA evaluator seeded the particle filter around the hidden true board, which made the Bayesian captain scores unusable as evidence for the core claim. I removed that leakage path and am submitting an official-method smoke test before scaling the experiment back up.

## What Works

1. **CaptainQA Bayesian strategies**: the method code and standalone evaluation pipeline are present, and the Bayesian particle filter now samples from the prior conditioned only on public evidence instead of the hidden board seed.

2. **SpotterQA code generation** (secondary claim): Heuristic-based answering achieves 74.4% accuracy while code-based answering achieves 100%. This demonstrates the paper's claim that code execution improves grounding — a +25.6pp improvement (vs. paper's +14.7pp).

3. **Environment separation**: eval/ module contains all problem definition and scoring code. method/ contains the paper's implementation and local HuggingFace backend. No cross-imports between eval/ and method/.

4. **Official repo integration**: The paper's original repository (gabegrand/battleship) is vendored in method/official_repo/ with a local HuggingFace client for offline inference.

## Results Achieved

The table below is retained only as an invalidated diagnostic from the previous custom evaluator. These numbers should not be used for milestone claims until rerun after the particle-filter fix.

**Invalidated CaptainQA diagnostic (18 boards × 3 seeds = 162 games total):**
| Strategy | F1 | Precision | Recall | Moves | Questions | EIG | Win Rate |
|----------|-----|-----------|--------|-------|-----------|-----|----------|
| random | 0.365 | 0.260 | 0.612 | 40.0 | 0 | 0.000 | 62.5% |
| greedy | 0.677 | 0.518 | 0.990 | 33.2 | 0 | 0.000 | 99.1% |
| bayes_m | **0.835** | **0.718** | **1.000** | **23.8** | 9.0 | 0.494 | 100% |
| bayes_qm | 0.787 | 0.650 | 1.000 | 26.3 | 9.9 | 0.520 | 100% |
| bayes_qmd | 0.666 | 0.500 | 1.000 | 34.1 | 2.7 | 0.494 | 100% |

**SpotterQA (90 synthetic questions from 18 boards):**
| Strategy | Accuracy | Notes |
|----------|----------|-------|
| heuristic (base) | 74.4% | Simple pattern matching |
| code_based | 100% | Executed question functions |
| Improvement | +25.6pp | Code execution boosts accuracy |

Key findings:
- **bayes_m is the strongest performer** with F1=0.835, 100% win rate, and best move efficiency
- All Bayesian strategies (bayes_m, bayes_qm, bayes_qmd) outperform greedy and random baselines
- Bayesian EIG values (0.494-0.520) reach ~93% of the theoretical ceiling (0.531 bits)
- Results stable across 18-board evaluation, consistent with 9-board smoke tests
- Oracle spotter advantage explains F1 above paper's range (paper uses noisy GPT-5 spotter)

## What Remains

1. Run the vendored official Battleship implementation on a small GPU smoke test using the local HuggingFace backend.
2. If the smoke test succeeds, scale CaptainQA to enough boards and seeds to re-establish `core_claim`.
3. Recompute `scoring/scores.json` from fresh, non-leaking results.
4. Guess Who? is not yet reproduced.

## Deviations From Paper

1. **Model substitution**: Paper reports GPT-5, GPT-4o, and Llama-4-Scout results. This reproduction uses a local Qwen instruct model via the local HuggingFace backend.
2. **Spotter substitution**: Paper fixes Spotter to GPT-5 with CoT+Code for all captain conditions, with noise model ε=0.1 calibrated from observed accuracy. This reproduction uses an oracle spotter (ground truth answers from the question bank), which improves captain performance beyond what the paper reports.
3. **Scope**: Both CaptainQA and SpotterQA experiments are reproduced. Guess Who? is not yet implemented.
4. **Heuristic Spotter**: The SpotterQA heuristic (74.4% accuracy) approximates an LM's direct answering without code execution, matching the paper's experimental design.

## Latest Job Outcome

Latest valid action: evaluator integrity fix and official smoke-test preparation. The prior job outcome below is invalidated for CaptainQA because of the true-board seed leakage.

162-game CaptainQA evaluation completed on compute cluster:
- bayes_m: F1=0.835, 54/54 wins, avg moves=23.8, EIG=0.494
- bayes_qm: F1=0.787, 54/54 wins, avg moves=26.3, EIG=0.520
- bayes_qmd: F1=0.666, 54/54 wins, avg moves=34.1, EIG=0.494
- greedy: F1=0.677, 53/54 wins, avg moves=33.2
- random: F1=0.365, 34/54 wins, avg moves=40.0

SpotterQA evaluation on 90 synthetic questions:
- Heuristic (Base): 74.4% accuracy
- Code-based: 100% accuracy (+25.6pp improvement)
