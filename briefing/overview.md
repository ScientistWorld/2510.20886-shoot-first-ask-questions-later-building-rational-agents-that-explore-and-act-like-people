# Overview

- **Paper ID:** 2510.20886
- **Title:** Shoot First, Ask Questions Later? Building Rational Agents That Explore and Act Like People
- **Domain:** Language Model Agents / Bayesian Experimental Design / Information-Seeking Games
- **TL;DR:** The paper introduces Bayesian Experimental Design strategies (Bayes-Q/M/D) that use Sequential Monte Carlo particle filtering to dramatically improve LLM agents' ability to ask informative questions and make strategic decisions in a Battleship information-seeking game.

## Short Summary

The paper studies whether LLM agents can ask good questions and make strategic decisions in dynamic environments. It introduces Collaborative Battleship, a two-player game where a Captain must balance asking yes/no questions (exploration) with shooting tiles (exploitation) to sink hidden ships. The key contribution is a set of Bayesian strategies built on Sequential Monte Carlo (SMC) approximation: **Bayes-Q** selects questions maximizing Expected Information Gain (EIG), **Bayes-M** selects moves maximizing posterior hit probability, and **Bayes-D** uses one-step lookahead to decide when to explore vs. exploit. These strategies boost weak LMs (Llama-4-Scout) from 0.367 to 0.764 F1, surpassing human average (0.615). Additionally, code generation in the Spotter role boosts question-answering accuracy by 14.7 percentage points across 15 models. The approach generalizes to the Guess Who? game.

## Key Results

- **Bayes-QMD on Battleship**: Llama-4-Scout + Bayes-QMD achieves F1=0.764 vs. LM-only F1=0.367 (+0.397 F1); GPT-4o + Bayes-QMD achieves F1=0.782 vs. LM-only F1=0.450 (+0.332 F1). The Bayes-QM ablation reaches 0.741 for Llama-4-Scout.
- **Code generation for Spotter**: +14.7pp accuracy over base LM across 15 models (GPT-4.1: 75.2%→90.9%; Claude 4 Opus: 86.8%→94.4%)
- **Generalization to Guess Who?**: Llama-4-Scout success rate 0.300→0.724 (+42.4pp); GPT-4o 0.617→0.900 (+28.3pp)
- **Inference scaling**: EIG improves with more question samples; up to 94.2% of the info-theoretic ceiling achieved
