# Paper's Method

## Key Contribution
The paper introduces **Bayesian Experimental Design (BED) strategies** that enhance LLM agents for information-seeking tasks. The key insight is that asking good questions and making strategic moves can be formalized as Bayesian inference: maintain a particle approximation of possible board states, evaluate questions by their Expected Information Gain (EIG), and select moves by posterior hit probability.

## Approach

### Sequential Monte Carlo (SMC) Particle Filter
The belief state π_t(s) = Pr(S=s | x, H_{1:t}) over possible Battleship boards is approximated by a weighted particle set. Each particle is a valid board configuration consistent with revealed information. After each observation, particles are reweighted via the BSC(ε) noise model and resampled to keep the particle approximation usable over turns. The local implementation uses an effective-sample-size trigger for resampling.

### Bayes-Q (Question Selection)
Candidate questions Q are generated (from an LM or templates). Each question q is mapped to a function f_q(s) that evaluates to 1 ("yes") or 0 ("no") on board s. EIG_ε(q | x, H) = I(S; Ã | x, H) = H_b(ε + (1-2ε)p̂) - H_b(ε), where p̂ is the weighted fraction of particles where f_q(s)=1. The question with maximum EIG is selected.

### Bayes-M (Move Selection)
For each unrevealed tile u, the posterior hit probability is p_hit(u | x, H) = Σ_j w_j × 1{u contains ship in board_j}. The tile with maximum p_hit is selected.

### Bayes-D (Decision Making)
One-step lookahead compares: if we ask q*, will γ × E[p_hit(u*_{t+1} | x, H, q*, Ã_t)] > p_hit(u*_t | x, H)? If yes, ask; otherwise, shoot.

### Code Generation for Spotter
The Spotter agent generates Python code that computes the answer to a question by operating on the true_board and partial_board numpy arrays. Executing this code grounds the answer in the actual game state, boosting accuracy from ~67% to ~88% (GPT-4o) and closing the gap with human performance.

## Main Claims
1. Bayes-QM boosts weak LMs (Llama-4-Scout) from 0.367 to 0.741 F1 — surpassing human average (0.615)
2. Code generation boosts Spotter accuracy by 14.7pp absolute over base across 15 models
3. Bayesian methods generalize to Guess Who? (success rate 0.300→0.724 for Llama-4-Scout)
