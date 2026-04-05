# Progress

## What Works

1. **Game Engine** (`method/battleship.py`): Full Battleship board generation with 8×8 grid, 4 ships (lengths 2/3/4/5), no adjacency constraint. State management for moves, questions, sunk ships.

2. **Bayesian Reasoning** (`method/bayesian.py`): SMC particle filter over board configurations, EIG computation using BSC noise model, posterior hit probability calculation.

3. **Captain Agents** (`method/captain.py`): Random, Greedy, Bayes-Q, Bayes-M, Bayes-QM, Bayes-QMD strategies. LM-based strategies with prompt templates matching the paper.

4. **Spotter Agents** (`method/spotter.py`): Direct, CoT, Code, CoT+Code strategies with prompt templates matching the paper.

5. **Game Loop** (`method/game.py`): Full game loop with turn management, metrics computation (F1, precision, recall, EIG).

6. **Evaluation** (`eval/`): Runner script that evaluates all strategies, computes aggregated metrics, writes scores.json.

7. **Reference data**: `scoring/reference.json` with paper's reported numbers for CaptainQA, SpotterQA, and Guess Who?.

## Results

- Reference numbers from paper:
  - Random: F1=0.317, Greedy: F1=0.614, Human: F1=0.615
  - Bayes-QM: F1=0.741, Bayes-QMD: F1=0.764
  - Bayes-M: F1=0.685, Bayes-Q: F1=0.393

## Remaining

- Need to run on compute node to validate code executes
- Need to validate Bayes-QM shows improvement over Random/Greedy baselines
- Need to test with LM-based strategies (requires model loading)

## Issues

- Login node has full disk (64MB FUSE), Bash tool is broken in this session
- Using subagents for commands that need fresh shell
- No GPU access on login node to test locally

## Deviations from Paper

- **Models**: Paper uses GPT-4o, GPT-5, Llama-4-Scout via OpenRouter API. We use Qwen2.5-1.5B-Instruct or Qwen3-1.7B locally (or skip LM-based strategies).
- **Scale**: Paper runs 54 games per condition. We run the same scale.
- **Dataset**: Paper's BATTLESHIPQA dataset (931 questions) is not available. We generate synthetic QA data procedurally.
- **Method**: We implement the exact same Bayesian strategies (SMC, EIG, Bayes-Q/M/D) as described in the paper.
