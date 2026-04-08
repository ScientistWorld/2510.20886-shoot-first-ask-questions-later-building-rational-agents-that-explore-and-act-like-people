# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-08 00:25] - none
- Replaced the brittle scratch-based Apptainer definition with a standard `ubuntu:22.04` base and restored the required separation between `environment/container.def` and `environment/setup.sh`
- Fixed CaptainQA scoring to compute post-hoc pairwise `win_rate` from matched board/seed runs instead of misusing per-game board completion as a win metric
- Tightened scoring targets and constraints so they better match the paper's fixed-Spotter CaptainQA setup

### [2026-04-07 21:45] - none
- Audited the previous workspace state and found that the claimed results came from a template-question scaffold rather than the paper's actual LM question-generation pipeline
- Patched the official repository to use a local Hugging Face backend instead of OpenRouter
- Added a method-side offline CaptainQA runner and an eval-side scorer
- Rewired scripts, environment, and scoring files to the faithful offline path

## Stop Justification
