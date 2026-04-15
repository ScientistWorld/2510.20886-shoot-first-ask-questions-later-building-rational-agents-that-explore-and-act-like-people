# Problem Definition

## Research Question

How well can agents gather information through yes/no questions and use the answers to make decisions under uncertainty? The environment evaluates three abilities:

- ask questions that reduce uncertainty about a hidden state,
- answer grounded yes/no questions accurately when given the hidden state,
- balance information gathering against acting within a fixed budget.

The problem is intentionally framed around game-like settings because the hidden state, legal actions, and success conditions are unambiguous.

## Battleship Setting

The main task is an 8 x 8 Battleship game. A hidden board contains ships of fixed lengths. A captain observes only public game history and can either ask a yes/no question to a spotter or shoot at a tile. The spotter sees the full board and answers the captain's question. The captain succeeds by identifying ship tiles efficiently before the move budget is exhausted.

All captain strategies must be evaluated against the same board set, game rules, question budget, move budget, and spotter behavior. The captain must not read the hidden board except through spotter answers and shot outcomes.

## Spotter Question Answering

The answerer task receives a full Battleship board, the public game state, and a yes/no question. It must return the correct yes/no answer. This isolates grounded question answering from captain planning.

## Guess Who? Setting

The transfer task uses a fixed roster of people described by discrete attributes. An agent asks a limited number of yes/no attribute questions and then guesses the hidden person. All methods use the same roster, targets, question budget, and answer function.

## Success Criteria

The gym rewards methods that:

- identify hidden targets with high final accuracy,
- use questions that are informative rather than redundant,
- act efficiently under fixed budgets,
- maintain the same data, rules, and hidden-information constraints across comparisons.
