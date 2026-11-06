# Shoot First, Ask Questions Later? Building Rational Agents that Explore and Act Like People

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.20886"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.20886-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.20886](https://arxiv.org/abs/2510.20886) |
|:---|:---|
| **Domain** | Language Model Agents / Bayesian Experimental Design / Information-Seeking Games |
| **TL;DR** | The paper introduces Bayesian Experimental Design strategies (Bayes-Q/M/D) that use Sequential Monte Carlo particle filtering to dramatically improve LLM agents' ability to ask informative questions and make strategic decisions in a Battleship information-seeking game. |

## Summary

The paper studies whether LLM agents can ask good questions and make strategic decisions in dynamic environments. It introduces Collaborative Battleship, a two-player game where a Captain must balance asking yes/no questions (exploration) with shooting tiles (exploitation) to sink hidden ships. The key contribution is a set of Bayesian strategies built on Sequential Monte Carlo (SMC) approximation: **Bayes-Q** selects questions maximizing Expected Information Gain (EIG), **Bayes-M** selects moves maximizing posterior hit probability, and **Bayes-D** uses one-step lookahead to decide when to explore vs. exploit. These strategies boost weak LMs (Llama-4-Scout) from 0.367 to 0.764 F1, surpassing human average (0.615). Additionally, code generation in the Spotter role boosts question-answering accuracy by 14.7 percentage points across 15 models. The approach generalizes to the Guess Who? game.

## Problem

How well can agents gather information through yes/no questions and use the answers to make decisions under uncertainty? The environment evaluates three abilities:

- ask questions that reduce uncertainty about a hidden state,
- answer grounded yes/no questions accurately when given the hidden state,
- balance information gathering against acting within a fixed budget.

The problem is intentionally framed around game-like settings because the hidden state, legal actions, and success conditions are unambiguous.

## The paper's method

The paper introduces **Bayesian Experimental Design (BED) strategies** that enhance LLM agents for information-seeking tasks. The key insight is that asking good questions and making strategic moves can be formalized as Bayesian inference: maintain a particle approximation of possible board states, evaluate questions by their Expected Information Gain (EIG), and select moves by posterior hit probability.

## Key results of the paper

- **Bayes-QMD on Battleship**: Llama-4-Scout + Bayes-QMD achieves F1=0.764 vs. LM-only F1=0.367 (+0.397 F1); GPT-4o + Bayes-QMD achieves F1=0.782 vs. LM-only F1=0.450 (+0.332 F1). The Bayes-QM ablation reaches 0.741 for Llama-4-Scout.
- **Code generation for Spotter**: +14.7pp accuracy over base LM across 15 models (GPT-4.1: 75.2%→90.9%; Claude 4 Opus: 86.8%→94.4%)
- **Generalization to Guess Who?**: Llama-4-Scout success rate 0.300→0.724 (+42.4pp); GPT-4o 0.617→0.900 (+28.3pp)
- **Inference scaling**: EIG improves with more question samples; up to 94.2% of the info-theoretic ceiling achieved

## Run it

```bash
pip install sciworld
sw research 2510.20886 --mode innovate --agent claude-code
sw evaluate 2510.20886
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

