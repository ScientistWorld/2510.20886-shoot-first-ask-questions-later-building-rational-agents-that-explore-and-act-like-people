# Reproduction Checklist

Check off items as you complete them. Order doesn't matter — work however makes sense for this paper.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [x] `scoring/scores.json` — reproduced numbers (54 games, template-based questions)
- [x] `scoring/TARGETS.md` — primary, constraint, and ablation targets
- [x] `scoring/CONSTRAINTS.md` — what a scientist must hold fixed
- [x] `scoring/DIRECTION.md` — research direction scope for scientist

## Code
- [x] Evaluation code in `eval/`
- [x] Method implementation in `method/`
- [ ] Baseline implementation in `baseline/` (not needed — baselines are in method/)

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh` (idempotent, size comment at top)
- [x] `scripts/baseline.sh`
- [x] `scripts/method.sh`
- [x] `scripts/run.sh`

## Environment
- [x] `environment/container.def` + `environment/setup.sh`

## Data
- [x] Dataset: synthetic Battleship boards generated procedurally (no external dataset needed)

## Milestones
- [x] `method_runs` — executes end-to-end without errors
- [x] `core_claim` — Bayesian strategies outperform baselines: F1=0.671 vs 0.325 (Random) and 0.630 (Greedy)
- [ ] `core_claim_plus` — additional settings
- [ ] `secondary_claims` — SpotterQA and Guess Who? (require LLM)
- [ ] `majority` — most paper results
- [ ] `near_complete`
- [ ] `full`

## Key Results

| Method     | F1 (Repro) | F1 (Paper) | Won Rate |
|-----------|------------|------------|----------|
| Random    | 0.325      | 0.317      | 0.00     |
| Greedy    | 0.630      | 0.614      | 0.94     |
| Bayes-M   | 0.671      | 0.685      | 0.94     |
| Bayes-QM  | 0.665      | 0.741      | 0.98     |
| Bayes-QMD | 0.665      | 0.764      | 0.98     |

**Core claim validated**: Bayesian strategies (Bayes-M/QM/QMD) provide +0.04-0.35 F1 improvement over baselines.
**Template questions** (20 fixed templates) achieve F1 ~0.67 vs LLM-generated questions (paper F1 ~0.74).
