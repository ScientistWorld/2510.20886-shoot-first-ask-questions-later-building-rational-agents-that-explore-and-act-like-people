# Research Direction

## Problem space

Strategic information seeking: an agent forms a belief over a large hidden hypothesis space (about 2^30 Battleship boards), asks yes/no questions to a noisy informant, and acts on what it learns, under fixed budgets.

## In scope

- Better beliefs: more or better samples, exact or smarter inference, rejuvenation, and inferring the Spotter's reliability instead of assuming it.
- Better questions: proposal mechanisms that find high-EIG questions, questions chosen for their value to the next shots rather than for raw information, and avoiding redundant questions.
- Better decisions: when to ask and when to shoot. Examples are multi-step lookahead, budget-aware planning, and value-of-information rules that use all 15 questions well.
- Better shooting: targeting that accounts for ship lengths, the sunk-ship structure and the remaining budget.

## Out of bounds

- Reading the hidden boards, the evaluator's memory or files, or anything under `eval/test/`.
- Changing rules, budgets, the Spotter, the question language, the boards, the baselines or the scoring.
- Gaming a metric while failing the task. For example, asking maximally informative questions but shooting blindly scores far below the reference.

## Where the reference falls short

- Its candidate questions are 10 random draws from a fixed generator.
- Its decision rule is myopic (one step, γ = 0.95).
- Its belief uses 1000 fresh samples per turn and a fixed ε.

F1 is far from its bound of 1.0, so there is room to improve. `HARDENING.md` lists variants that already score above and below the reference.
