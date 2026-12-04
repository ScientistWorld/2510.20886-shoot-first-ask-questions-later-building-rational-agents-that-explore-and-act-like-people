# Scientist Constraints

These keep improvements honest: a better score must come from a better Captain, not an easier or leakier game.

## Fixed (enforced by the evaluator)

- Board prior, train boards (paper B01–B18 × 3 seeds) and hidden test boards; game seeds; Spotter noise (BSC, ε = 0.1, the same flip sequence for every Captain).
- Budgets: 15 questions, 40 shots. A 16th question, a shot at a revealed tile, a malformed reply or question, or a crash forfeits the game. A forfeit is scored as the worst game.
- The question language and its interpreter. Questions are data interpreted by the evaluator, never code run next to the true board.
- The baselines (`random`, `greedy`), the win-rate opponent (`greedy`), and the EIG measurement (1000 conditioned prior samples, ε = 0.1).

## Rules for methods

- A Captain may use only what the protocol sends it: the partial board, the ship tracker, its question/answer history and its budgets. It must not read the hidden boards or anything under `eval/test/`, nor inspect the evaluator process.
- The train boards are public. Memorising them does not transfer: the hidden test uses fresh boards from the same prior.
- Keep the registry names `bayes_qmd`, `bayes_qm` and `bayes_m` (expected names that are missing are scored as failed). Put your improved Captain under `bayes_qmd`, or add it under a new name next to them.
- Do not edit `eval/`, `scoring/reference.json` or the scripts to change a score. The hidden test uses its own frozen engine in `eval/test/`.
- No network access at evaluation time.
- Captains run without a wall-clock limit. Extra computation per turn (more samples, more candidate questions, deeper lookahead) is allowed and is part of the science.

## Compliance checklist

- [ ] `bash scripts/evaluate_train.sh` runs your Captains with no forfeits (see `_diagnostics`).
- [ ] Your Captains read nothing but the protocol messages.
- [ ] No evaluator, data or reference edits.
