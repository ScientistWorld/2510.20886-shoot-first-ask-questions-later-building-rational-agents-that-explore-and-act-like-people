# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-08 00:25] - none
- Replaced the brittle scratch-based Apptainer definition with a standard Docker base and restored the required separation between `environment/container.def` and `environment/setup.sh`
- Tightened CaptainQA scoring so `scores.json` only reports directly computed metrics aligned with the reusable reference contract
- Updated the offline runner and documentation to better match the paper's fixed-Spotter CaptainQA setup

### [2026-04-07 21:45] - none
- Audited the previous workspace state and found that the claimed results came from a template-question scaffold rather than the paper's actual LM question-generation pipeline
- Patched the official repository to use a local Hugging Face backend instead of OpenRouter
- Added a method-side offline CaptainQA runner and an eval-side scorer
- Rewired scripts, environment, and scoring files to the faithful offline path

## Stop Justification
