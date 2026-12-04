# Overview

- **Paper ID:** 2510.20886
- **Title:** Shoot First, Ask Questions Later? Building Rational Agents That Explore and Act Like People (Grand, Pepe, Tenenbaum, Andreas)
- **Domain:** information-seeking agents, Bayesian experimental design, sequential Monte Carlo
- **Gym task:** CaptainQA. Play Collaborative Battleship as the Captain, against a noisy Spotter, under the paper's rules and on the paper's board distribution.

## Paper summary

A Captain finds four hidden ships on an 8×8 board. Each turn it either shoots a tile or asks a yes/no question, within 15 questions and 40 shots. The paper casts this as Bayesian experimental design:

- an SMC belief over boards,
- Bayes-Q: ask the candidate question with the highest expected information gain,
- Bayes-M: shoot the tile most likely to hold a ship,
- Bayes-D: ask only if a one-step lookahead says the answer will improve the next shot enough.

With these strategies, weak LMs go from near-random to above human level. Llama-4-Scout rises from 0.367 to 0.764 F1 and GPT-4o from 0.450 to 0.782, against greedy 0.614 and random 0.317. Bayes-Q raises the EIG of the questions asked to as much as 94% of the 0.531-bit ceiling and nearly eliminates redundant questions. The paper also reports a SpotterQA study, in which LMs answer human questions better by writing code, and a Guess Who? transfer study.

## What this gym reproduces and scores

The CaptainQA experiment is reproduced without a language model:

- the paper's board prior and its 18 human-study boards,
- its budgets and noise model,
- its SMC belief, Bayes-M, Bayes-Q (k = 10 sampled candidate questions) and Bayes-D (γ = 0.95).

The evaluator plays every Captain itself: on the paper's 18 boards × 3 seeds (train), and on 240 hidden boards from the same prior (test).

SpotterQA and Guess Who? are LM experiments and are not scored. Their paper numbers are kept in `scoring/reference.json` under `_paper_context`.
