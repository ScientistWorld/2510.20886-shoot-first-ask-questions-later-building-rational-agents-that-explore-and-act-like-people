# Paper's Method (reference implementation: `method/bayes.py`)

The Captain maintains a belief over hidden boards and uses it for three decisions (paper Sec. 3.1, App. B).

## Belief: sequential Monte Carlo

Each turn, N = 1000 boards are drawn from the board prior conditioned on the revealed board and the ship tracker. Ships are placed most-constrained first, each on a uniformly chosen span that covers all of its revealed tiles, no water and no other ship's tiles, with lengths from the tracker. This is the official `FastSampler`, available as `eval.engine.sample_boards`. Each board s_j is then weighted by the noisy-answer likelihood of every earlier question:

w_j ∝ Π_t [(1−ε) 1{f_q_t(s_j) = a_t} + ε 1{f_q_t(s_j) ≠ a_t}],  ε = 0.1.

Each question is evaluated with the board as it was when it was asked.

## Bayes-M (moves)

Shoot argmax over hidden tiles u of p_hit(u) = Σ_j w_j 1{u holds a ship in s_j}.

## Bayes-Q (questions)

Sample k = 10 candidate questions and ask the one with the largest EIG_ε(q) = H_b(ε + (1−2ε) p̂) − H_b(ε), where p̂ = Σ_j w_j f_q(s_j).

## Bayes-D (ask or shoot)

Take the best question q*. For each noisy answer a, re-weight the samples and find the new best hit probability. Ask iff γ · Σ_a Pr(a) max_u p_hit(u | a) > max_u p_hit(u), with γ = 0.95. Otherwise shoot the MAP tile.

## Captains in the registry

| name | decision | question | move |
|---|---|---|---|
| `bayes_qmd` (reference, the paper's full method) | D_Bayes, γ = 0.95 | best of k = 10 by EIG | MAP |
| `bayes_qm` | ask with probability 0.7 per turn | best of k = 10 by EIG | MAP |
| `bayes_m` | ask with probability 0.7 per turn | one sampled question (k = 1) | MAP |

The evaluator's `random` and `greedy` baselines (the paper's move-only Random and Greedy Captains) are scored alongside.

## Departures from the paper

- **No language model.** The paper samples candidate questions from an LM (Llama-4-Scout, GPT-4o) and translates them to Python. Here candidate questions are drawn from `propose_question`, a fixed generator of the question kinds people and LMs ask: rows, columns, single tiles, blocks, halves/quadrants, a ship's orientation, location or length, and tile counts. They are written directly in the evaluator's question language. Bayes-Q's selection rule is unchanged. Where the paper's Bayes-M and Bayes-QM let the LM decide whether to ask, the registry uses the official repository's probabilistic stand-in (ask with p = 0.7). The paper's LM-only rows (`lm`, `bayes_q`) have no counterpart.
- **Sampler details.** The sampler enforces two consistency conditions that `FastSampler` leaves to chance. An unsunk ship keeps at least one hidden tile. No ship covers a tile revealed as another ship. Dead-end samples are rejected, and the batch is topped up until N boards are found (at most 8N attempts).
- **Spotter.** A binary symmetric channel with ε = 0.1, which is the paper's own model of its fixed GPT-5 Spotter.

## Known limits of the paper's method (headroom)

- Candidate questions are random proposals scored by EIG; better proposals push EIG towards its 0.531-bit ceiling.
- The decision rule looks only one step ahead.
- The belief uses a finite sample, and the noise level is fixed rather than inferred.
