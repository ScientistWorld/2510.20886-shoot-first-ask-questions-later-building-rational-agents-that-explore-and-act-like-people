# Reproduction Checklist

## Briefing
- [x] `briefing/problem.md`
- [x] `briefing/evaluation.md`
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json`
- [x] `scoring/TARGETS.md`
- [x] `scoring/CONSTRAINTS.md`
- [x] `scoring/DIRECTION.md`
- [x] `scoring/scores.json` recomputed from non-leaking standalone SMC results
- [x] `scoring/scores.json` includes active SpotterQA secondary target
- [x] `scores.json`, `scores_train.json`, and `scores_test.json` refreshed in final CPU smoke
- [x] Guess Who? reference retained for context; inactive fixed-roster substitute removed from active scores

## Code
- [x] Official repository available in `method/official_repo/`
- [x] Local Hugging Face backend shim for offline inference
- [x] Method runner writes raw per-game results
- [x] Eval code aggregates raw results without importing `method/`
- [x] Runner supports fixed-Spotter evaluation setup
- [x] CaptainQA standalone SMC pipeline revalidated on compute after particle-filter fix
- [x] Larger CaptainQA run rerun after particle-filter fix
- [x] Guess Who? Bayes-QM benchmark implemented as inactive method-side exploratory artifact

## Scripts
- [x] `scripts/download.sh`
- [x] `scripts/method.sh`
- [x] `scripts/evaluate.sh`
- [x] `scripts/baseline.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/run.sh`

## Environment
- [x] `environment/container.def`
- [x] `environment/setup.sh`

## Milestones
- [x] `method_runs`
- [x] `core_claim`
- [x] `core_claim_plus`
- [x] `secondary_claims`
- [x] Final verification smoke passed
