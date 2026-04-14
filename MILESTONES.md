# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-14 00:00] - method_runs
- Found that the prior custom CaptainQA scores were not valid evidence for `core_claim` because the standalone evaluator seeded particles around the hidden true board.
- Removed the true-board seed path from the standalone particle filter and captain wrappers.
- Downgraded the claimed milestone pending a fresh official-method run without that leakage.
