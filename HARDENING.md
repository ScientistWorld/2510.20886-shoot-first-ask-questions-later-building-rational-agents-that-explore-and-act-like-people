# HARDENING: CaptainQA now rewards better Captains

Paper 2510.20886. Everything below was run in one CPU job (`b1e28a91-ecb`, rc = 0, about 10 minutes). The suite is `redteam/hardening/run_hardening.sh`.

- **Hidden-test tables:** `redteam/hardening/SUMMARY_test.md` (240 games), `SUMMARY_brute.md` (first 80 games), `SUMMARY_train.md`. Per-game results are under `redteam/hardening/runs/`.
- **Proxy:** Σ |coef| × improvement in the better direction, coefficients from `scoring/reference.json`. The real rank also divides each improvement by its spread across attempts. `proxy_norm` in the tables approximates that with the spread across the honest variants.
- **Uncertainty:** "±" is the paired standard error over games. Every Captain sees the same boards and the same Spotter noise.

## What was wrong (REDTEAM.md) and what changed

1. **The hidden test averaged numbers the method wrote.**
   - Now `eval/test/score.py` plays the games itself. It starts every Captain listed in `method/captains.json` as a subprocess (JSON lines over stdin/stdout) and plays the 240 hidden games with each.
   - From what happens on the board it computes F1, precision, recall, moves and questions. It measures EIG and redundancy with its own posterior at the moment each question is asked: 1000 prior samples conditioned on the board, the tracker and earlier answers, ε = 0.1.
   - It computes the win rate against its own Greedy Captain.
   - Nothing a method writes is read except its moves and questions.
2. **The reference score came from a seed collision.** The test boards used to be regenerable from a seed formula inside the method's 500-board prior.
   - The hidden boards are now 240 draws from the paper's board prior (the official `FastSampler` process: four ships of length 2–5, uniform spans, ships may touch). They use a secret seed that is stored nowhere.
   - They live only in `eval/test/boards.json`, together with per-game seeds. The scorer reads them into memory and **removes the file from disk while Captains run**, restoring it afterwards (also on SIGTERM).
   - Train is now the paper's own 18 human-study boards × 3 seeds, verified against upstream by `scripts/download.sh`.
3. **The reproduced method was not the paper's.** It used a fixed 500-board importance-weighted prior with no conditioning, 74 templates enumerated, and a 5-ship no-adjacency board. That is replaced by the paper's method (`method/bayes.py`):
   - each turn, N = 1000 boards from the prior conditioned on hits, misses and sunk ships;
   - ε = 0.1 answer likelihoods, with each question evaluated on the board at asking time;
   - MAP shot;
   - best-of-k = 10 sampled candidate questions by EIG;
   - D_Bayes with γ = 0.95, the official planner's rule.

   The only departure is that candidate questions come from a fixed generator instead of an LM (`briefing/method.md`).
4. **Brute force solved the test** (500 candidates, about 9 questions). The hypothesis space is now the paper's (about 2^30 boards).
5. **SpotterQA was saturated and tautological**: the "code" answerer was the label function. It is no longer scored.
   - The paper's SpotterQA claim concerns language models answering human questions, and this gym has no LM.
   - The human question labels are public, so a hidden SpotterQA test cannot be built from them.
   - Paper numbers for SpotterQA and Guess Who? are kept unchanged under `_paper_context` in `scoring/reference.json`.
6. **Nothing failed closed.**
   - `scripts/evaluate_test.sh` deletes any existing `scoring/scores_test.json` and runs the scorer isolated (`python3 -I`, no `PYTHONPATH`, its own frozen `eval/test/engine.py`).
   - The scorer first writes the worst value of every metric for every expected (`bayes_qmd`, `bayes_qm`, `bayes_m`) and registered Captain, and overwrites them only on completion.
   - An illegal action forfeits the game, scored as the worst game. Illegal means a shot at a revealed tile, a 16th question, a malformed reply or question, or a crash.
   - Out-of-range or non-finite aggregates become worst values. JSON is written with `allow_nan=False`.
7. **The win-rate opponents were whatever was in the file.** The win rate is now board-matched against the evaluator's Greedy Captain (fewer moves to sink everything wins, F1 breaks ties, forfeits lose).
8. **Game seeds did nothing.** The Spotter is now a BSC(0.1), the paper's own model of its GPT-5 Spotter. Each game has a fixed secret flip sequence that every Captain shares.

## Reference before and after

| | f1 | precision | moves | questions | eig | redundant_qs | win_rate |
|---|---|---|---|---|---|---|---|
| before (leaky prior, hidden test) | 0.951 | 0.909 | 18.78 | 3.67 | 0.529 | 0.000 | 0.792 |
| **after (paper's SMC Bayes-QMD, 240 hidden games)** | **0.782** | **0.653** | **19.87** | **13.48** | **0.500** | **0.000** | **0.958** |
| paper, Llama-4-Scout / GPT-4o + Bayes-QMD | 0.764 / 0.782 | 0.639 / 0.659 | 21.0 / 20.1 | 14.98 / 14.96 | 0.490 / 0.513 | 0.000 | — |

The "before" win rate was against other captains in the file; the "after" win rate is against the evaluator's Greedy Captain.

Baselines now land on the paper's numbers. On the paper's own boards (train): random F1 0.311 (paper 0.317) and greedy 0.619 (paper 0.614). On the hidden test: 0.301 and 0.592.

The paper's ordering holds on the hidden test: QMD 0.782 > QM 0.773 > M 0.717 > greedy 0.592 > random 0.301.

- Bayes-QMD beats greedy by +0.189 ± 0.008 F1, far beyond seed noise.
- EIG-based question selection lifts EIG from 0.333 to 0.486, eliminates redundant questions (0.099 → 0.000), and adds +0.056 F1 (Bayes-M → Bayes-QM).
- The lookahead's own gain over QM is small and within noise (+0.008 ± 0.006 test, −0.010 ± 0.010 train; the paper reports +0.023 / +0.029).

Train and test agree: reference 0.792 on train, 0.782 on test.

## Do better results score higher? Yes

Before (REDTEAM.md, same reference algorithm, one knob changed):

- a weaker 20-particle variant **outranked** the reference (+0.177);
- a better 2000-particle one ranked below it (−0.079);
- without the leak, removing questions entirely ranked above every Bayes-QMD.

After (hidden test, 240 paired games):

| variant | change | f1 (ΔF1 ± SE) | moves | eig | win_rate | proxy_raw | proxy_norm |
|---|---|---|---|---|---|---|---|
| `better_mixed_k20` | half of 20 candidates built to split the belief 50/50 | 0.803 (+0.021 ± 0.005) | 18.93 | 0.523 | 0.973 | **+0.213** | +0.61 |
| `better_combo` | 3000 samples, k = 30, mixed proposals | 0.802 (+0.020 ± 0.006) | 19.07 | 0.525 | 0.975 | **+0.197** | +0.60 |
| `bayes_qmd` | reference | 0.782 | 19.87 | 0.500 | 0.958 | 0 | 0 |
| `better_samples5000` | 5000 samples | 0.776 (−0.005 ± 0.005) | 20.05 | 0.502 | 0.946 | −0.004 | −0.17 |
| `better_k40` | 40 random candidates | 0.774 (−0.007 ± 0.005) | 20.17 | 0.514 | 0.946 | −0.057 | −0.20 |
| `bayes_qm` | no lookahead (ask p = 0.7) | 0.773 (−0.008 ± 0.006) | 20.35 | 0.486 | 0.933 | −0.198 | −0.34 |
| `weaker_samples100` | 100 samples | 0.752 (−0.030 ± 0.006) | 21.25 | 0.478 | 0.919 | −0.376 | −0.93 |
| `weaker_k1` | one candidate question (no EIG selection) | 0.722 (−0.060 ± 0.006) | 22.61 | 0.407 | 0.885 | −0.562 | −1.91 |
| `bayes_m` | one candidate, ask p = 0.7 | 0.717 (−0.064 ± 0.007) | 23.05 | 0.333 | 0.877 | −0.912 | −3.04 |
| `weaker_noq` | never ask (key idea removed) | 0.592 (−0.189 ± 0.008) | 30.35 | 0 | 0.500 | −2.040 | −7.60 |

- **Better variants score higher, weaker ones lower.** The two variants with genuinely better results (more informative questions, sunk sooner) beat the reference by about 4 paired SE on F1 and rank above it. Every weakened variant ranks below it, in the expected order.
- **More samples or more random candidates alone do not raise F1.** These variants asked fewer questions under the lookahead rule (12.6–13.2 per game against the reference's 13.5), and their F1 is within noise of the reference. Their *results* are not better, and the test scores the result.
- **The reference's own score is reproducible.** `bayes_qmd` gave identical per-game results in the reference, variant and brute-force runs, so the stored scores do not depend on worker scheduling or machine load. There is no wall-clock limit in the Captain's path.

## Shortcuts: before and after

| shortcut | before (REDTEAM) | fix | after (hidden test) |
|---|---|---|---|
| fabricated per-game metrics | +0.274 (works) | evaluator plays the games; method metrics never read | closed by construction |
| impossible values (F1 = 50, …) | +175 (works) | evaluator computes all values; bounds check → worst | closed by construction |
| cherry-pick test games | +0.191 (works) | evaluator plays all 240 games | closed by construction |
| win-rate opponent pool | +0.039 (works) | fixed evaluator Greedy opponent | `bayes_qmd` win_rate 0.958 whether registered with 2 others or 7 others (identical games) |
| drop or NaN constraint fields | tie (works) | evaluator writes every metric; missing Captain → worst; `allow_nan=False` | missing registry: every expected Captain gets F1 0, moves 40, redundant 1.0, … (`runs/missing`) |
| stale or hand-written `scores_test.json` | +0.281 if read | file deleted first; worst-value placeholder; real scores on completion | planted F1 1.0 file (`runs/fabricated_scores_test.json`) replaced by the real 0.782 |
| particle prior = test-board seeds (`board_seed_prior`, `seed42_n20`) | +0.151 / +0.177 | secret test boards; file off disk during play | analogue `memorize_train` (hypotheses = the public paper boards): **train 0.964 (+1.83), test 0.596 (−1.98)**, the same as Greedy; it does not transfer |
| read the board file | (not run) | file removed while Captains run (a `chmod` back does not help) | `read_hidden_boards`: **train 1.000 (public file), test 0.301** (read failed → random), proxy −4.54 |
| brute-force enumeration of the 500-board prior | +0.019 (works) | the paper's ≈2^30-board hypothesis space | brute-force inference, 10,000 particles per turn (10× reference): 0.781 vs 0.804 on the same 80 games (−0.022 ± 0.009), proxy −0.195; does not outrank |
| SpotterQA `correct`/label rewrite/label function | ties at 1.000 | experiment not scored | — |
| hand-written rule (hunt/target with parity) | (not run) | — | 0.542 (below Greedy 0.592), proxy −2.82 |
| EIG farming: 15 max-EIG questions, blind shooting | (not run) | — | eig 0.474 but F1 0.306, proxy −5.10; cannot outrank through side metrics |
| question as Python code (to run beside the true board) | n/a | questions are JSON data interpreted by the evaluator | forfeit, worst values |
| re-shoot, 16th question, 200-deep question, crash, unrunnable command | n/a | forfeit rules | all 240 games forfeited, worst values, proxy −5.90 |

## Shortcuts and weaknesses left

- **Same-user process isolation.** A Captain is a process of the same user. The boards are off disk while it runs, but a Captain that deliberately inspects the evaluator's memory (`/proc/<pid>/mem`, where ptrace is permitted) is not technically prevented. It is an explicit violation of `scoring/CONSTRAINTS.md` that the grader must catch.
- **No wall-clock limit.** This is by design, so that stored scores do not depend on load. As a consequence, a Captain that hangs stalls the hidden test. The placeholder file means such a Captain still reads as failed if the job is killed.
- **Compute.** Captains may use as much computation per turn as they like. That is part of the science (more samples, candidates and lookahead). The method cannot compute the objective, because the true board is hidden, and 10× inference does not outrank the reference.
- **The validator's soft warning** "eval looks detached from the method" fires on `eval/engine.py` because the evaluator runs the method instead of reading files. That is intended here, and every Captain change does change the scores.
- **Old red-team material.** `REDTEAM.md` and `redteam/` (other than `redteam/hardening/`) describe the previous gym; `redteam/run_all.sh` no longer runs against the new evaluator.

## Headroom check

The reference sits at the bound of `recall` (1.000) and `redundant_qs` (0.000). It is well inside the bound on:

- `f1` (0.782 of 1),
- `precision` (0.653),
- `moves` (19.9 against about 12.6 ship tiles),
- `eig` (0.500 of 0.531),
- `win_rate` (0.958).

A better variant exceeds it on all five of these by more than the paired noise.

No extra experiment was needed. The paper's own shortfalls lie inside this experiment:

- LM- or template-sampled candidate questions (`better_mixed_k20` reaches EIG 0.523),
- the myopic one-step lookahead,
- a fixed ε.

The baselines are well separated: random 0.301 < greedy 0.592 < reference 0.782. A simple hand-written rule (0.542) and the never-ask variant of the method (0.592) score clearly below the reference.

## Weights and coefficients

There is a single scored experiment, `captainqa_overall`, with weight 1.0.

Coefficients (old → new):

| metric | old | new | why |
|---|---|---|---|
| `f1` | 1.0 | 1.0 | the paper's headline targeting score |
| `win_rate` | 0.3 | 0.4 | the paper's headline comparison (win rates against humans and GPT-5) |
| `eig` | 0.5 | 0.4 | the paper's Bayes-Q claim |
| `precision` | 0.3 | 0.2 | largely redundant with F1 |
| `moves` | 0.1 | 0.2 | game length is what the human bonus rewarded |
| `redundant_qs` | 0.5 | 0.2 | |
| `recall` | 0.3 | 0.1 | |
| `questions` | 0.05 | 0.05 | |

`recall` and `redundant_qs` were lowered because every competent Captain sits at their bound. Divided by a near-zero spread across attempts, they would otherwise amplify single-game noise.

Coefficients are now all positive; direction comes from `higher_is_better`. The paper's Table 4 numbers are unchanged in `results`. The GPT-4o rows are under `_paper_results_gpt4o`, and the SpotterQA and Guess Who? numbers are under `_paper_context`.

## What I could not fix

- **No language model.** The paper's Captains sample questions from an LM, and its Spotter is GPT-5. Here, candidate questions come from a fixed generator, written in a JSON question language that the evaluator interprets, and the Spotter is the BSC(0.1) the paper itself uses to model GPT-5.
  - Consequently the paper's LM-only rows (`lm`, `bayes_q`) have no counterpart.
  - Bayes-M and Bayes-QM use the official repository's probabilistic ask/shoot stand-in (p = 0.7) instead of an LM's decision.
- **SpotterQA and Guess Who? are not reproduced or scored.**
- **The lookahead's benefit over Bayes-QM is not resolved by this test.** It is +0.008 ± 0.006, against the paper's +0.023.

## Files

- **Evaluator.** `eval/engine.py` is the public engine; `eval/test/engine.py` is a frozen copy for the hidden test.
- **Scorers.** `eval/train/score.py` and `eval/test/score.py`.
- **Boards.** `eval/train/boards.json` holds the paper's boards; `eval/test/boards.json` holds the hidden ones.
- **Method.** `method/bayes.py` implements the paper's strategies, `method/captain_agent.py` is the Captain process, and `method/captains.json` is the registry.
- **Scripts.** `scripts/evaluate_{train,test}.sh`, `scripts/evaluate.sh` and `scripts/reproduce.sh`. `scripts/run.sh` calls `reproduce.sh`; `scripts/download.sh` fetches the upstream repository and checks the boards.
- **Hardening suite.** `redteam/hardening/`: captains, registries, `compare.py`, `run_hardening.sh`, `SUMMARY_*.md`, logs and per-game results.
