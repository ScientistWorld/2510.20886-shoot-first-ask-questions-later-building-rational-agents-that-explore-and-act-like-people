# Evaluation

## Metrics

### F1 Targeting Score (CaptainQA)
The board is treated as a binary classification problem: ship tiles are positive, water tiles are negative. Precision = hits/(hits + false_alarms), Recall = hits/(hits + misses). F1 = 2 × P × R / (P + R). Computed over the full board at game end.

### Expected Information Gain (EIG)
For a question q evaluated against particle j, the "yes" probability is p̂ = Σ w_j × 1{f_j(board_j) = 1}. EIG = H_b(ε + (1-2ε)p̂) - H_b(ε) where H_b is binary entropy and ε=0.1 is the BSC noise parameter. Higher EIG = more informative question. Maximum possible EIG ≈ 0.531 bits.

### Win Rate
Fraction of games where all ships are sunk within 40 moves. Ties broken by F1 score.

### SpotterQA Accuracy
Fraction of questions where the Spotter's answer matches the gold annotation. 931 gold questions from human-human games.

### Guess Who? Success Rate
Fraction of games (out of 60) where the correct character is guessed within 8 questions.

## Baselines and Targets

| Method | F1 Score | EIG | Notes |
|--------|-----------|-----|-------|
| Human (avg) | 0.615 | 0.351 | N=42 participants |
| Random | 0.317 | — | Random tile selection |
| Greedy | 0.614 | — | Highest posterior hit prob |
| LM-only | 0.367–0.716 | 0.242–0.470 | Varies by model |
| Bayes-QM | 0.741–0.753 | 0.479–0.501 | Key result |
| Bayes-QMD | 0.764–0.782 | 0.490–0.513 | Full strategy |

SpotterQA: Code generation + CoT boosts accuracy by ~14.7pp over base across 15 models.

## Evaluation Protocol

1. Generate 18 random Battleship boards (8×8, ships lengths 2/3/4/5, no adjacency)
2. Run 3 games per board (54 total) with fixed random seed
3. Use oracle Spotter (ground truth answers) to isolate Captain quality
4. Evaluate F1, EIG, moves, questions per game; aggregate with mean/std
5. For SpotterQA: evaluate on gold question set or synthetic QA pairs
