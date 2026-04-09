# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-08 00:25] - none
- Replaced the brittle scratch-based Apptainer definition with a standard Docker base and restored the required separation between `environment/container.def` and `environment/setup.sh`
- Tightened CaptainQA scoring so `scores.json` only reports directly computed metrics aligned with the reusable reference contract
- Updated the offline runner and documentation to better match the paper's fixed-Spotter CaptainQA setup

### [2026-04-08 00:40] - none
- Environment build failed before job submission because Docker Hub rate-limited the `nvidia/cuda` base image pull
- Switched `environment/container.def` back to a Docker-Hub-free Ubuntu bootstrap tarball so the container build no longer depends on unauthenticated registry pulls

### [2026-04-08 00:50] - none
- The Ubuntu tarball bootstrap still failed under fakeroot because `tar` tried to preserve source ownerships that are invalid in this namespace
- Updated the `%setup` extraction command to use `--no-same-owner --no-same-permissions` so the bootstrap can unpack cleanly on the cluster

### [2026-04-08 21:13] - none
- The next retry got past container bootstrap and failed in `environment/setup.sh` while `uv pip install --system` tried to install `optimum`
- Trimmed `setup.sh` to the minimal runtime dependencies used by the offline CaptainQA path and switched to `python3 -m pip install --break-system-packages` to avoid the overlay-specific `uv` install failure

### [2026-04-08 21:13] - none
- The follow-up retry still tried to install into `/usr/local`, which failed again under the cluster overlay with `Invalid argument (os error 22)`
- Switched Python dependency installation to an explicit non-system target at `/opt/paper_python` and exported that path from all runtime scripts so the job no longer depends on mutating system site-packages

### [2026-04-08 22:17] - none
- Audited the official planner path and fixed the Bayes-D one-step lookahead to marginalize over noisy observed answers under the paper's BSC(`epsilon`) model
- Added a dedicated `bayes_m` runner path so the smoke test can exercise the full CaptainQA strategy ladder more faithfully

### [2026-04-07 21:45] - none
- Audited the previous workspace state and found that the claimed results came from a template-question scaffold rather than the paper's actual LM question-generation pipeline
- Patched the official repository to use a local Hugging Face backend instead of OpenRouter
- Added a method-side offline CaptainQA runner and an eval-side scorer
- Rewired scripts, environment, and scoring files to the faithful offline path

### [2026-04-08 22:20] - none
- Fixed the remaining environment-setup blocker by switching `environment/setup.sh` to `uv pip install --target /opt/paper_python` with pinned runtime versions and fail-fast shell behavior
- Exported offline Hugging Face flags and `MPLBACKEND=Agg` from the runtime scripts so the CaptainQA smoke test does not depend on internet access or GUI rendering
- Validated the shell entrypoints and package resolution locally without running heavy inference on the login node

### [2026-04-09 14:10] - none
- Audited the scoring contract and confirmed the active optimization target is `captainqa_overall`, matching the runnable evaluation pipeline
- Updated the smoke-test submission to prefer the stronger cached Qwen3-1.7B model, with Qwen2.5-1.5B-Instruct as fallback
- Expanded the 1-board smoke test to include `random` and `greedy` baselines so the first completed job provides a more informative CaptainQA comparison

### [2026-04-09 14:20] - none
- The first compute-node smoke test launched the official offline CaptainQA entrypoint successfully but failed immediately on a Python-version incompatibility in the vendored repo (`enum.StrEnum` under Python 3.10)
- Added a small compatibility backport for `StrEnum` and rewired the active Battleship modules to use it before resubmitting the same targeted smoke test

### [2026-04-09 14:35] - none
- The next compute-node retry advanced into the LM-backed Captain conditions after completing `random` and `greedy`, which confirms the containerized official game loop now starts correctly
- The run then failed while loading the cached `Qwen3-1.7B` tokenizer under the pinned offline transformers stack, so the next retry switches the runtime default back to `Qwen2.5-1.5B-Instruct` and adds a slow-tokenizer fallback in the local HF backend

### [2026-04-09 14:57] - none
- The next smoke test progressed past model loading and entered the CaptainQA question/answer loop, which confirms the official offline runner now reaches live LM question generation and code-based Spotter translation
- The run failed when an LM-generated blank question reached `SpotterPrompt`, so the official repo has been patched to strip and reject empty questions, skip spotter calls for blank questions, and handle no-valid-candidate EIG turns without crashing before the next retry

## Stop Justification
