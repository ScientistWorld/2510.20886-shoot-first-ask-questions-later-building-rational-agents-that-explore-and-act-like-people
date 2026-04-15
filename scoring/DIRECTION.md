# Research Direction

## Problem Space

This gym is about strategic information seeking with yes/no questions. Future scientists should improve agents that infer hidden states from limited observations, ask useful questions, and decide when to act.

The acceptable research direction is broad within that space: a scientist may improve question generation, question ranking, answer grounding, uncertainty tracking, action selection, stopping decisions, or transfer to related yes/no hypothesis games.

## In Scope

- Better strategies for choosing which yes/no question to ask next.
- Better ways to use noisy or partial answers while maintaining the task's information boundary.
- Better action policies that convert gathered information into correct and efficient decisions.
- Better calibration of when to ask more questions versus when to act.
- Generalization studies on fixed-rule yes/no identification games, including the provided Guess Who? benchmark.

## Out of Bounds

- Changing board sizes, ship rules, rosters, answer functions, budgets, or scoring formulas to make the benchmark easier.
- Reading hidden labels, target boards, or target identities before the method would legitimately observe them.
- Optimizing for an unimportant metric while degrading the primary task metric or violating constraints.
- Replacing the benchmark with a different task family that no longer evaluates yes/no information seeking.
- Using paid APIs or evaluation-time internet access.

## Practical Guidance

Meaningful improvements should be visible in `scoring/scores.json` as higher primary metrics with stable or improved constraint metrics. For CaptainQA, this usually means higher `f1` and `win_rate` without excessive questions or redundant questions. For SpotterQA, it means higher answer accuracy on the same examples. For Guess Who?, it means higher final success on the same roster and target sequence.
