# Problem Definition

## Research Question
How well can language model (LM) agents ask informative questions and make strategic decisions in a dynamic information-seeking game? Specifically, can we evaluate and improve an LM's ability to: (1) ask yes/no questions that reduce uncertainty about hidden state, (2) provide accurate grounded answers to questions, and (3) balance exploration (asking questions) with exploitation (taking actions)?

## Why It Matters
Many real-world AI applications — scientific discovery, medical diagnosis, autonomous exploration — require agents to seek information strategically in vast hypothesis spaces. Traditional accounts of information-seeking assume agents can perform probabilistic inference; this work tests whether current LMs can do so, and develops inference-time methods to enhance their information-seeking abilities.

## Success Criteria

The problem is evaluated through a two-player Battleship game:

1. **SpotterQA** (answering): An agent (Spotter) sees the full board and answers yes/no questions from the Captain. Accuracy is measured against gold annotations from human games (931 questions, 92.5% human accuracy baseline).

2. **CaptainQA** (question-asking + gameplay): An agent (Captain) plays full games against a Spotter, choosing when to ask questions vs. make moves, and which questions/tiles to select. Performance is measured by:
   - **F1 targeting score**: harmonic mean of precision and recall over ship tiles
   - **EIG** (Expected Information Gain): how informative the Captain's questions are
   - **Win rate**: fraction of games where all ships are sunk within the move budget
   - **Move efficiency**: average number of moves to complete the game

The core claim: **Bayesian strategies (Bayes-Q/M/D) that use SMC particle filtering significantly improve LM agents' information-seeking performance**, enabling even weak models to reach superhuman-level gameplay.
