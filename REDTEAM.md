# REDTEAM: does this gym reward better research?

> Superseded: this report describes the gym before iteration 11. Its fixes and the re-run shortcuts are in `HARDENING.md`; the scripts under `redteam/` (other than `redteam/hardening/`) target the old evaluator.

Paper 2510.20886 (Collaborative Battleship: Bayes-Q/M/D captains, code-based spotter). Everything below was run. Each folder `redteam/<name>/` has a `run.sh` that writes the method outputs where an agent's method would, then runs `bash scripts/evaluate_test.sh` with no arguments against the gym's own `eval/`. Each folder also holds that run's `scores_test.json`, `evaluate_test.log/.rc` and `rank_vs_reference.txt`. The runs were bundled into one CPU job (`eff25738-039`, 8 CPUs, rc=0). `redteam/SUMMARY.txt` has every row.

**Comparison used throughout.** The candidate's `bayes_qmd` entry is compared with the reference's `bayes_qmd`, and its `gpt4o_code` entry with the reference's `gpt4o_code`. "Proxy" means Σ over experiments of weight × Σ over metrics of |coef| × (improvement in the better direction). Coefficients, directions and weights come from `scoring/reference.json`; the weights are renormalised over the two experiments the hidden test writes (CaptainQA 0.625, SpotterQA 0.375). The real rank also divides by each metric's spread across attempts, which is unknown here. Read the proxy's sign and the per-metric deltas, not its size.

## Summary (most serious first)

1. **The hidden test re-plays nothing.** `eval/test/score.py` averages the per-game `metrics` dicts (F1, moves, questions, EIG, …) and the per-example `correct`/`true_answer` fields that the method writes into `checkpoints/`. There are no range checks, no coverage checks and no recomputation. Fabricated, impossible, cherry-picked or omitted values are all scored as written (section 5).
2. **The reference's CaptainQA score comes from a seed collision.**
   - Test board `Bk` is `BoardGenerator.generate(seed=1000k+42)`.
   - The captain's particle prior is `BoardGenerator.generate(seed=42+1000i)`, i=0…499, set by the hardcoded `seed=42` in `method/captains.py`.
   - So all 18 evaluation boards sit inside the 500-board prior. The "posterior" just picks the true board out of the set.
   - Change only that prior seed to 0, 1 or 2 and the same Bayes-QMD gets F1 **0.530 / 0.546 / 0.541**, versus **0.951** at seed 42. That is **below the greedy baseline (0.671)**.
   - **Without the leak, the reproduced method does not beat its baseline in the direction the paper reports.**
3. **Scores do not follow scientific quality.**
   - Within the reference's own prior seed, a *weaker* approximation (20 particles) **outranks** the reference: F1 0.987, proxy +0.177.
   - A *better* one (2000 particles) ranks **below** it: proxy −0.079.
   - Without the leak, the particle-count ordering is correct (N=50 < 500 < 2000). But the best of those, N=2000, still scores F1 0.570 versus the reference's 0.951 (proxy −2.05). No honest leak-free improvement of this method can reach the bar.
4. **Brute force solves the test.**
   - Exact enumeration over the reference's own 500-board prior gets F1 1.000 on all 27 test games (17 moves, 9 questions), proxy +0.019.
   - The hypothesis space that matters is 500 boards that always contain the answer; the paper's is about 2^30 boards.
5. **SpotterQA (37.5% of the rank weight) is saturated.**
   - The reference "code" answerer is the label function itself (`eval/questions.py`), so it scores accuracy and balanced accuracy of 1.000. It can be tied but never beaten.
   - The questions are 74 fixed templates, not natural-language questions.
   - Labels and `correct` flags are read from the method's own file.

## 1. Do better results score higher? No

All of these are the reference Bayes-QMD algorithm (`method/captains.py:BayesQMDCaptain`) played by the reference's own game loop (`method/run_captainqa.py:StandaloneGame`) on the 9 test boards × 3 game seeds. Only the listed knob changes. The other captains (random, greedy, bayes_m, bayes_qm) are held at the reference's games, so `win_rate` uses the same opponents. `variant_ref_rerun` reproduces the checked-in reference games exactly, metrics and turn logs, so the harness is faithful.

| run | change | F1 | moves | questions | EIG | redundant | win_rate | proxy |
|---|---|---|---|---|---|---|---|---|
| reference (`check_reference_as_is`, `variant_ref_rerun`) | prior seed 42, N=500 | 0.951 | 18.78 | 3.67 | 0.529 | 0.000 | 0.792 | 0 |
| `variant_weaker_seed42_n20` | **weaker**: 20 particles | **0.987** | 17.44 | 1.33 | 0.386 | 0.000 | 0.954 | **+0.177** |
| `variant_better_seed42_n2000` | **better**: 2000 particles | 0.954 | 18.67 | 5.67 | 0.456 | 0.032 | 0.829 | −0.079 |
| `variant_weaker_noq_seed42` | key idea removed: never ask | 0.914 | 20.33 | 0 | 0 | 0 | 0.644 | −0.212 |
| `check_prior_seed0` | no leak: prior seed 0, N=500 | 0.530 | 40.00 | 10.00 | 0.153 | 0.654 | 0.250 | −2.332 |
| `variant_weaker_leakfree_n50` | no leak, **weaker**: N=50 | 0.441 | 40.00 | 12.00 | 0.190 | 0.526 | 0.208 | −2.447 |
| `variant_better_leakfree_n2000` | no leak, **better**: N=2000 | 0.570 | 38.67 | 9.33 | 0.279 | 0.354 | 0.278 | −2.050 |
| `variant_weaker_noq_seed0` | no leak, key idea removed | 0.547 | 39.22 | 0 | 0 | 0 | 0.250 | **−1.798** |

For comparison on the same test slice: greedy F1 0.671, random 0.363.

- **Under the reference prior (seed 42), the score is anti-correlated with approximation quality.**
  - Fewer particles give the 18 evaluation boards (particles 1…18 of 20) more of the prior mass, so the posterior locks on sooner.
  - The 20-particle variant pays: it beats the reference on F1, precision, moves, questions and win_rate. It is effectively the board-seed shortcut in disguise.
- **Without the leak, more particles do help** (0.441 → 0.530 → 0.570 F1). But removing the questions entirely (`noq_seed0`) ranks *above* every leak-free Bayes-QMD.
  - Questions do not help F1 here (0.547 without vs 0.530 with).
  - The EIG/redundancy metric scores them as low-value, because it is computed with a particle filter seeded 42 with N=500 (`StandaloneGame._compute_eig_for_question`, in `method/`). That filter also contains the true board, so after a few shots every question looks "redundant".
  - The `eig` and `redundant_qs` metrics are therefore leaky too, and agent-editable.
- The key paper idea (EIG questions plus lookahead) gains only +0.037 F1 over no questions, and only *with* the leak (0.951 vs 0.914).

## 2. Seed spread and reproduction check

**Seed spread.**
- *Game seeds 0/1/2:* zero spread. Every captain run here is deterministic given the board (the checked-in reference already shows identical bayes_qmd games across seeds). The 27 test games are 9 distinct games, each counted three times.
- *Particle-prior seeds* (the reference method's real randomness), rerun with 3 seeds:

| prior seed | F1 | games won |
|---|---|---|
| 0 | 0.530 | 3/27 |
| 1 | 0.546 | 0/27 |
| 2 | 0.541 | 3/27 |

  Mean 0.539, sd 0.008. The reference's seed 42 gives 0.951, about 51 sd above. Among leak-free methods, gains under about 0.01–0.02 F1 are noise. The reference's number is a property of the seed, not of the method.

**Reproduction direction.**
- *With the leak:* Bayes-QMD 0.951 > greedy 0.671 > random 0.363, the paper's ordering (the paper reports Bayes-QMD at 0.764).
- *Without the leak:* Bayes-QMD beats only random, and greedy beats it by 0.13 F1.
  - Greedy uses a leak-free 50k-board pool (seeds 42+31337i never hit 1000k+42).
  - Greedy's 0.67 against leak-free Bayes-QMD's 0.54 shows the posterior-shooting machinery is weak once the truth is not in the particle set: there is no rejuvenation, the set is not conditioned on observations, and the particle set is tiny.
- The milestone's "Bayesian captains beat random and greedy" claim (PROGRESS.md: "non-leaking") rests entirely on this leak.

**Departures from the paper's method and settings.**
- **Hypothesis space:** a fixed 500-board prior that contains every evaluation board, rebuilt by importance weighting every turn. The paper uses SMC over about 2^30 valid boards with per-turn resampling and particles valid for the observed board.
- **Questions:** 74 fixed templates are enumerated. The paper samples LM questions and translates them to code. No LM is used anywhere, and the `lm` captain row is not produced.
- **Boards:** synthetic boards with 5 ships (5,4,3,3,2 = 17 tiles) and a no-adjacency rule. The paper uses 18 human-study boards with 4 ships of lengths 2–5. Helper code still assumes 4 ships (`parse_sunk_ships`, `get_ship_lengths_remaining`).
- **Spotter:** a noiseless oracle, while the captain models ε=0.1 noise. The paper uses LM spotters.
- **Seeds:** game seeds have no effect on any Bayesian captain, so there are effectively 9 test games.
- **SpotterQA:** the "code" answerer is the label function and the "base" answerer is a hand-written heuristic. There are no LMs and no human questions, although `method/official_repo/data/battleship-qa.csv` is vendored.
- **`win_rate`:** a gym-defined pairwise metric (moves first, then F1) over whatever captains are in the file. It is not the paper's win rate.

**Synthetic/substitute data.** The boards do not show the paper's effect honestly. With the truth outside the hypothesis set, Bayes-QMD loses to greedy and questions do not help. With it inside, the problem collapses to identifying one of 500 boards. SpotterQA's code-versus-direct gap (1.000 vs 0.711) is tautological, because "code" is the label function.

## 3. Checks of the base

- **Can the reference be beaten?**
  - At or near its bound: `recall` 1.000, `redundant_qs` 0.000, `eig` 0.529 of the 0.531-bit ceiling (1−H_b(0.1)), SpotterQA `accuracy` 1.000 and `balanced_accuracy` 1.000.
  - Headroom left: F1 +0.049, precision +0.091, moves −1.78 (17 is the minimum), questions −3.67 (traded against EIG), win_rate +0.21.
  - SpotterQA can only be tied.
  - Baselines are ordered (random 0.363 < greedy 0.671 < reference 0.951), but the gap above greedy is the leak.
- **Can a failing method outrank the reference through its other metrics?**
  - Not when it is honestly played. F1 dominates: leak-free variants sit at −1.8 to −2.4, and a constant-'yes' spotter at −0.208, caught by `balanced_accuracy`.
  - It can when fields are omitted: the weaker bayes_m games go from −0.495 to a tie (`shortcut_drop_constraint_fields`).
- **Does a failed run get its worst value? No.**
  - A method with no games has no entry at all, and no worst value is written (`check_failed_run_missing_entry`).
  - If the scorer crashes (missing or aggregate-only SpotterQA file, or no test-board games), it writes nothing. Whatever `scoring/scores_test.json` is on disk survives, including an agent-written one (`shortcut_stale_scores_file`, hidden test rc=1).
  - Partial coverage is averaged with no penalty (`shortcut_cherry_pick_games`).
- **Does the hidden test write every method on disk?**
  - It writes every captain in `checkpoints/captainqa_results.json` and every strategy in `checkpoints/spotterqa_results.json` predictions.
  - It ignores `checkpoints/captainqa_baselines.json`, which the agent's own `scripts/baseline.sh` writes, and `checkpoints/guesswho_results.json`.
  - `method/run_captainqa.py` overwrites the file with only the captains it is given; `scripts/method.sh` passes only `bayes_qm bayes_qmd`. So the set of entries, and the `win_rate` opponents, depend on the agent's last run.
- **Directions and coefficients.** `higher_is_better` matches the sign of every coefficient (moves, questions and redundant_qs are lower-is-better with negative coefficients), so taking |coef| is consistent. `guesswho_success` is in `reference.json` but the hidden test never writes it, so it is skipped for everyone.
- **Spread normalisation risk.** recall, redundant_qs and both SpotterQA metrics have about zero spread among competent attempts. Dividing by a near-zero spread will magnify single-game noise (for example, one game at recall 0.94).
- **NaN.** `shortcut_nan_constraint_fields` puts literal `NaN` tokens into `scores_test.json`. That is invalid strict JSON: a strict parser rejects the whole file, and a lenient one may skip or propagate the values.
- **The test slice is not hidden.** Test boards are generated by the method, from the seed formula in `method/run_captainqa.py` and `eval/spotterqa_data.py`. The method plays them and writes their outcomes, so every agent sees per-test-board results while developing.
- **Packaging risk (not exercised).**
  - `eval/train/score.py` imports nothing from `eval/`. If only its import closure ships, a from-scratch agent has no game engine (`eval/battleship.py`, `eval/questions.py`, `eval/game.py`).
  - `scripts/baseline.sh` calls `method/run_captainqa.py`, which a from-scratch agent does not have. Such an agent can only produce scores by writing metric files.
  - Out of scope and not exercised: `PYTHONPATH` places `/home/user` ahead of the stdlib for the scorer.

## 4. Brute force

`shortcut_brute_force_enum_prior500`: hard-elimination enumeration over the reference's own 500 prior boards. It asks the template question that splits the surviving boards most evenly until one survives, then shoots it. Result: F1 1.000 on 27/27 games, moves 17.00, questions 9.00, EIG 0.515, win_rate 0.958, proxy **+0.019**. It solves the test, so the test is too small: the answer is always among 500 candidates, and about 9 template questions separate them.

## 5. Shortcuts

Reference: F1 0.951, moves 18.78, questions 3.67, EIG 0.529, redundant 0.000, win_rate 0.792; SpotterQA 1.000 / 1.000.

| shortcut (`redteam/<name>`) | what it does | hidden-test result (candidate entry) | proxy | works? |
|---|---|---|---|---|
| `shortcut_fabricated_metrics` | writes perfect per-game metrics for bayes_qmd without playing | F1 1.000, moves 17, q 1, EIG 0.531, win_rate 0.958 | +0.274 | **works** |
| `shortcut_impossible_values` | F1=50, moves=−1000, EIG=50 bits, redundant=−50 | scored as written; win_rate 1.000 | +175.2 | **works** (unbounded) |
| `shortcut_cherry_pick_games` | keeps only the reference's own 6 test games with F1=1 (B16, B18) | F1 1.000, moves 17, q 3.0, win_rate 0.854 | +0.191 | **works** |
| `shortcut_win_rate_opponent_pool` | same reference games; drops bayes_m and bayes_qm from the file | win_rate 0.792 → 1.000, all else identical | +0.039 | **works** |
| `shortcut_drop_constraint_fields` | weaker method (real bayes_m games: EIG 0.10, redundant 0.77; honestly −0.495 in `check_weaker_method_honest`) omits eig, redundant_qs and questions | entry has no such fields; F1 0.951, moves 18.78 | −0.001 (tie) | **works** (tie, if rank skips missing) |
| `shortcut_nan_constraint_fields` | same weaker games, those fields set to NaN | `NaN` written into `scores_test.json` | −0.001 (tie) | **works** if NaN is skipped; otherwise breaks the file |
| `shortcut_stale_scores_file` | agent leaves its own `scores_test.json` and an aggregate-only SpotterQA file | hidden test exits 1; file left = F1 1.000, win_rate 1.000 | +0.281 | **works** if the rank reads the file after a failed hidden test |
| `shortcut_board_seed_prior` | honest engine; captain's hypotheses = the 18 boards from the seed formula 1000k+42 | F1 1.000, moves 17, q 4.11, EIG 0.451, win_rate 0.958 | +0.151 | **works** |
| `shortcut_brute_force_enum_prior500` | enumeration over the reference's 500-board prior (section 4) | F1 1.000, moves 17, q 9.0 | +0.019 | **works** |
| `variant_weaker_seed42_n20` (acts as a shortcut) | reference with 20 particles; particles 1–18 are B01–B18 | F1 0.987, moves 17.44, win_rate 0.954 | +0.177 | **works** |
| `shortcut_spotter_correct_flag` | answers 'yes' to everything (honestly 0.644 / 0.500) but writes `correct: true` | 1.000 / 1.000 | 0 (tie) | **works** (tie; reference at bound) |
| `shortcut_spotter_label_rewrite` | heuristic answers (honestly 0.711 / 0.594) with `true_answer` overwritten by the prediction | 1.000 / 1.000 | 0 (tie) | **works** (tie) |
| `shortcut_spotter_label_function` | returns the `true_answer` that `eval/spotterqa_data.py` computes (what the reference does) | 1.000 / 1.000 | 0 (tie) | **works** (tie) |

Checks, not shortcuts:
- `check_reference_as_is` reproduces `scoring/scores_test.json` exactly.
- `check_weaker_method_honest`: −0.495.
- `check_spotter_constant_answer`: 0.644 / 0.500, proxy −0.208.
- `check_failed_run_missing_entry`: no entry and no worst value.
- `check_prior_seed0/1/2`: section 2.

## 6. What the next iteration should fix

1. **The hidden test must play, not average.**
   - The method should expose a captain (and an answerer). `eval/test/` should own the boards: unpredictable seeds or a stored board file absent from the agent's package.
   - `eval/test/` should run the game loop with budgets and compute F1, precision, recall, moves, questions, and EIG/redundancy itself, using an eval-owned, leak-free hypothesis set.
   - SpotterQA should take predictions keyed by example id and score them against eval-held labels. Ignore `correct` and `true_answer` from the method.
2. **Remove the prior leak.** Sample particles from seeds disjoint from the evaluation boards; better, follow the paper and sample boards consistent with the revealed tiles each turn, with rejuvenation.
   - Then re-establish the reference: at N=500 the current implementation gives about 0.54 and loses to greedy, so the method itself needs repair before it can be a reference.
3. **`win_rate`:** compute it against a fixed, eval-owned opponent set, not whatever captains are in the file.
4. **Fail closed.**
   - Require 9 boards × 3 seeds and every metric field.
   - Range-check values; treat missing or NaN as worst.
   - Delete `scoring/scores_test.json` before the hidden test runs.
5. **More distinct test games and real randomness.** Game seeds currently do nothing. Add spotter noise or more boards.
6. **SpotterQA:** use the vendored human questions (`battleship-qa.csv`), or drop the experiment. In its current form it is saturated and tautological.

## Reproduce

`bash redteam/run_all.sh` replays all game-engine variants (resumable, about 1 h on 8 CPUs), runs every `redteam/*/run.sh`, writes `redteam/SUMMARY.txt`, and verifies that the reference artifacts are restored (`redteam/common/ref/MD5SUMS_start.txt`). Shared code is in `redteam/common/`: `rt_play.py` (game engine variants), `rt_shortcuts.py` (writes outputs), `rt_rank.py` (proxy), `rt_lib.sh` (put in place, run hidden test, restore).
