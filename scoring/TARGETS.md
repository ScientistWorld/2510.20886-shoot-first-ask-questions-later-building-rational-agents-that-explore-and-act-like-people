# Evaluation Targets

## Primary: captainqa_f1
**CaptainQA F1 Score** — Overall targeting accuracy in full Battleship games.
- **Metric**: F1 (higher is better)
- **Paper target**: 0.741 (Bayes-QM), 0.764 (Bayes-QMD) vs 0.614 (Greedy) vs 0.367 (LM-only)
- **What it tests**: Whether the Bayesian strategies (SMC particles for move selection + EIG-based question ranking) meaningfully improve game performance

## Primary: spotterqa_accuracy
**SpotterQA Accuracy** — Answer accuracy on gold annotated questions from human games.
- **Metric**: Accuracy (higher is better)
- **Paper target**: ~0.88 (GPT-4o CoT+Code) vs 0.677 (base)
- **What it tests**: Whether code generation helps grounded question answering

## Constraint: bayes_m_ablation
**Bayes-M Ablation** — Move selection without question optimization.
- **Metric**: F1 gap between Bayes-QM and Bayes-M (higher gap means Bayes-Q contributes)
- **Paper target**: Bayes-QM (0.741) vs Bayes-M (0.685) = 0.056 gap
- **What it tests**: That question selection (Bayes-Q) contributes independently of move selection (Bayes-M)

## Ablation: bayes_q_ablation
**Bayes-Q Ablation** — Question selection without move optimization.
- **Metric**: F1 gap between Bayes-QM and Bayes-Q-only
- **Paper target**: Bayes-QM (0.741) vs Bayes-Q (0.393) = 0.348 gap
- **What it tests**: That move selection (Bayes-M) is the dominant contributor to game performance

## Ablation: eig_improvement
**EIG Improvement** — Expected information gain of questions.
- **Metric**: EIG (higher is better, ceiling ~0.531 bits with ε=0.1)
- **Paper target**: 0.469-0.501 (Bayes-Q) vs 0.242-0.296 (LM-only)
- **What it tests**: That Bayesian question selection improves question informativeness

## Generalization: guesswho_success
**Guess Who? Success Rate** — Whether Bayesian methods generalize to a different information-seeking game.
- **Metric**: Success rate (higher is better)
- **Paper target**: Llama-4-Scout Bayes-QM 0.724 vs LM 0.300; GPT-4o Bayes-QM 0.900 vs LM 0.617
- **What it tests**: Domain transfer of the Bayesian framework
