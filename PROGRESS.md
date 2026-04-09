# Progress

## What Works

1. The official paper repository is vendored under `method/official_repo/`.
2. The captain-side Bayesian algorithm from the paper is now wired through the official code path:
   - `Bayes-Q`: LM-generated questions ranked by EIG over weighted Battleship boards
   - `Bayes-M`: MAP move selection from the same weighted board samples
   - `Bayes-D`: one-step lookahead with discount `gamma`
3. A local Hugging Face chat backend replaces OpenRouter without changing the official captain/spotter strategy code:
   - `method/local_hf_client.py`
   - patched `method/official_repo/battleship/agents.py`
4. Method and evaluation are separated:
   - `method/run_official_captain.py` writes raw per-game outputs
   - `eval/score_captainqa.py` aggregates raw outputs into `scoring/scores.json`
5. Shell scripts now target the offline official runner instead of the broken `eval/run.py` entrypoint.
6. The environment packaging now follows the required split:
   - `environment/container.def` contains only OS-level dependencies
   - `environment/setup.sh` contains Python package installation only, separate from container bootstrap
7. The method runner can keep the Spotter fixed independently of the Captain model, matching the paper's CaptainQA setup more closely.
8. CaptainQA scoring now only reports directly computed per-game metrics that cleanly match the reusable scoring contract.
9. The runtime shell scripts now export a dedicated Python package path (`/opt/paper_python`) so compute jobs can import dependencies without writing into system site-packages.
10. The planner-side Bayes-D implementation now marginalizes over noisy observed answers using the paper's binary symmetric channel parameter `epsilon`, rather than a noiseless partition shortcut.
11. The offline runner now exposes `bayes_m` as its own strategy, matching the paper's CaptainQA strategy ladder more closely.
10. The environment setup now uses `uv pip install --target /opt/paper_python` with pinned runtime versions, copy mode, and fail-fast shell semantics, which matches the cluster overlay constraints better than the previous system-site install path.
11. The runtime scripts now force offline Hugging Face behavior and a non-interactive matplotlib backend so compute jobs do not attempt network access or GUI rendering.
12. The runtime defaults now prefer the stronger cached local Qwen3-1.7B model, falling back to Qwen2.5-1.5B-Instruct when needed.
13. The smoke-test job now includes `random` and `greedy` Captain baselines alongside the LM-based Bayesian variants on the same board.
14. The legacy `method/bayesian.py` and `method/captain.py` shims are now explicitly marked as inactive compatibility modules so the active method path is unambiguous.
15. The official Battleship path now strips and rejects blank LM-generated questions before they reach prompt construction, and the game loop can safely skip empty-question turns instead of crashing.
16. The EIG captain question strategies now tolerate runs where every sampled LM question is invalid, returning a logged null question action instead of dereferencing `None`.
17. The code-based Spotter translation retry loop is now capped at 3 attempts for the narrow smoke-test path so malformed generations do not dominate the test budget.

## Results Achieved

No valid reproduced scores yet from the faithful offline pipeline in this turn.

The previous template-question scaffold has been retired from scoring because it did not implement the paper's actual LM question-generation component and should not be used to claim `core_claim`.

## What Remains

1. Run a smoke test on the compute node to verify the official offline pipeline executes end-to-end with a local Qwen model.
2. If the smoke test passes, scale to a larger CaptainQA run and compare `lm`, `bayes_qm`, and `bayes_qmd`.
3. Tune runtime knobs (`eig_samples`, `eig_k`, prompt length, model choice) to fit within the 10 GPU-hour budget.
4. Optionally expand to SpotterQA once CaptainQA is stable.

## Issues Encountered

1. The workspace previously pointed every main script at `eval/run.py`, which does not exist.
2. The earlier local scaffold replaced LM question generation with fixed templates, so its reported numbers were not milestone-valid for this paper.
3. The official repository is tied to OpenRouter by default; an offline local backend was required because compute nodes have no internet and paid APIs are disallowed.
4. The prior container definition bundled Python installs directly into `container.def`, which violated the environment contract and likely contributed to repeated build instability. This turn moves those installs back into `setup.sh`.
5. The subsequent retry failed before `%post` because Apptainer hit Docker Hub's unauthenticated pull-rate limit while fetching `nvidia/cuda:12.4.1-runtime-ubuntu22.04`.
6. The direct Ubuntu tarball bootstrap then failed in `%setup` because fakeroot could not apply some archived uid/gid ownerships during extraction.
7. After the bootstrap fix, `environment/setup.sh` still failed because `uv pip install --system` hit an overlay filesystem error while installing `optimum`, which is not required by the active offline CaptainQA path.
8. After trimming the dependency list, the install backend still targeted `/usr/local` and failed on the same overlay class; the environment now installs into `/opt/paper_python` instead.
9. The earlier `setup.sh` piped install output through `tail`, which could mask dependency install failures by returning the status code from `tail` instead of the installer.
10. The first compute smoke test failed immediately because the cluster container uses Python 3.10, while the vendored official Battleship repo imported `enum.StrEnum`, which is only available in Python 3.11+.
11. The second compute smoke test got into the LM-backed Captain path and failed while loading the cached `Qwen3-1.7B` tokenizer under the pinned `transformers` version; the next retry switches the default smoke-test model back to the compatible cached `Qwen2.5-1.5B-Instruct` and adds a slow-tokenizer fallback.
12. The third compute smoke test progressed into live Captain question generation but crashed when an LM-produced blank question was passed into `SpotterPrompt`, which requires a non-empty question string.
13. One EIG question-generation path would also have crashed if every sampled candidate question were blank because it dereferenced `best_action_data` without checking whether any valid candidate survived filtering.

## Latest Job Outcome

The first real compute-node run reached the containerized method entrypoint and failed before gameplay started with:

`ImportError: cannot import name 'StrEnum' from 'enum' (/usr/lib/python3.10/enum.py)`

This is a packaging/runtime compatibility bug, not an algorithmic failure. The next retry patches the vendored repo with a small Python-3.10-compatible `StrEnum` fallback and reruns the same 1-board CaptainQA smoke test.

The follow-up compute run progressed farther: `random` and `greedy` completed, and the run then entered the first LM-backed Captain condition before failing in `AutoTokenizer.from_pretrained()` for `Qwen3-1.7B` with:

`Exception: data did not match any variant of untagged enum ModelWrapper`

This indicates a model-stack compatibility issue in the offline local backend rather than a CaptainQA logic bug. The next retry uses the smaller cached Qwen2.5 model by default and falls back from fast to slow tokenizers automatically.

The latest compute run progressed beyond model loading and into the live question loop, but the `lm` captain generated at least one blank question. After repeated code-translation failures, the game crashed with:

`ValueError: SpotterPrompt requires a non-empty question.`

This is another robustness bug in the official offline integration rather than a failure of the paper's Bayesian algorithm itself. The next retry sanitizes LM-generated question strings across the captain, planner, spotter, and game-loop layers so blank questions are skipped cleanly instead of aborting the run.

## Deviations From Paper

1. Model substitution: the paper reports GPT-4o, GPT-5, and Llama-4-Scout. This reproduction uses a local cached Qwen instruct model because paid/internet APIs are unavailable on compute nodes.
2. Spotter substitution: the paper fixes the CaptainQA Spotter to GPT-5 with CoT+Code. This reproduction keeps a single fixed local Spotter implementation for all captain conditions because API access is unavailable.
3. Scope reduction: this turn focuses on CaptainQA first. SpotterQA and Guess Who? are not yet rerun in the faithful offline pipeline.
4. Inference budget reduction: for the current smoke-test debugging phase, the code-based Spotter translation loop now retries up to 3 times instead of 10 to preserve test-node budget while keeping the same translation-based algorithm.

## Latest Retry Plan

1. Avoid Docker Hub entirely during environment build by bootstrapping Ubuntu from the direct `cdimage.ubuntu.com` tarball.
2. Extract the Ubuntu base tarball without preserving archived ownership/perms so it works under the cluster's fakeroot namespace.
3. Keep `setup.sh` limited to the runtime dependencies imported by the offline CaptainQA smoke test and install them into `/opt/paper_python`.
4. Export `/opt/paper_python` from the runtime shell scripts so the method and evaluator see the installed packages.
5. Re-run the same 1-board GPU smoke test once the environment builds.
6. Verify that the corrected Bayes-D planner and newly exposed `bayes_m` both execute inside the official offline path.
6. Keep the smoke test narrow until the official offline run completes once, then expand to a multi-board comparison.
7. Use the 1-board test job to verify that Bayesian variants outperform simple non-question baselines under the fixed local Spotter setup before scaling to more boards.
8. Confirm that the new blank-question guards let `lm`, `bayes_m`, `bayes_qm`, and `bayes_qmd` finish the one-board smoke test and emit a non-empty `scores.json`.
