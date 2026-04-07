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

## Deviations From Paper

1. Model substitution: the paper reports GPT-4o, GPT-5, and Llama-4-Scout. This reproduction uses a local cached Qwen instruct model because paid/internet APIs are unavailable on compute nodes.
2. Scope reduction: this turn focuses on CaptainQA first. SpotterQA and Guess Who? are not yet rerun in the faithful offline pipeline.
