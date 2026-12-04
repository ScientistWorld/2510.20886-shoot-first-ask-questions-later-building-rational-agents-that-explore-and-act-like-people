# Reproduction Checklist (current gym, after iteration 11 hardening)

## Briefing and scoring
- [x] `briefing/{overview,problem,method,evaluation}.md` describe the CaptainQA game, the Captain protocol and the evaluator-computed metrics
- [x] `scoring/reference.json`: one scored experiment (`captainqa_overall`), paper Table 4 numbers; SpotterQA / Guess Who? under `_paper_context`
- [x] `scoring/{TARGETS,CONSTRAINTS,DIRECTION,EXPERIMENTS}.md`
- [x] `scoring/scores.json`, `scores_train.json`, `scores_test.json` regenerated from the reference registry (job `b1e28a91-ecb`)

## Code
- [x] `eval/engine.py`: board prior + conditional sampler, question language, BSC Spotter, game loop, metrics, subprocess protocol, baselines
- [x] `eval/train/` (paper boards B01-B18 x 3 seeds) and `eval/test/` (240 hidden boards, frozen engine copy), no cross-imports
- [x] `method/bayes.py` + `method/captain_agent.py` + `method/captains.json` (Bayes-QMD reference, Bayes-QM, Bayes-M)

## Scripts
- [x] `scripts/download.sh` (upstream repository, verifies the train boards)
- [x] `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh` (no arguments), `scripts/evaluate.sh`, `scripts/method.sh`, `scripts/baseline.sh`, `scripts/reproduce.sh`, `scripts/run.sh`

## Checks
- [x] `python3 validate.py` passes
- [x] Hardening suite `redteam/hardening/run_hardening.sh` (variants, shortcuts, brute force) — see `HARDENING.md`
