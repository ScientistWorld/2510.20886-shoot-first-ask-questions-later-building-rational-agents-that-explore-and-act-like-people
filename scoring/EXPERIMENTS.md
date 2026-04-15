# Experiment Overview

This file describes the scientific purpose of each experiment in `scores.json`. It is method-agnostic: the experiments define tasks, inputs, outputs, and metrics, not a required solution algorithm.

## captainqa_overall

This experiment measures full-game Battleship performance for captain agents. Each captain plays the same set of hidden 8 x 8 boards with the same public rules, budgets, and spotter behavior. On each turn, the captain may ask a yes/no question or shoot at a tile.

The primary metric is `f1`, which measures final ship-tile identification quality. Supporting metrics measure precision, recall, move efficiency, question use, question informativeness, redundant questions, and pairwise win rate. The experiment tests whether an agent can gather useful information and convert it into efficient actions without changing the game or using hidden board access.

## spotterqa_accuracy

This experiment isolates yes/no board-question answering. Each answerer receives the same full board, public game state, and question, then returns a yes/no answer.

The metric is `accuracy`. The experiment tests whether an answerer can reliably ground natural-language questions in the board state.

## guesswho_success

This experiment measures transfer to a different yes/no information-seeking game. Each agent receives the same fixed roster, hidden target identities, answer function, and question budget, then makes a final identity guess.

The primary metric is `success_rate`. The supporting `eig` metric measures how informative the asked questions are under the fixed roster. The experiment tests whether an information-seeking strategy remains useful outside the Battleship board domain.
