#!/usr/bin/env python3
"""Quick smoke test for the Battleship game engine."""

import sys
sys.path.insert(0, '/home/user')

print("Testing Battleship game engine...")

# Test board generation
from method.battleship import BoardGenerator, HIDDEN, WATER, Board

board = BoardGenerator.generate(seed=42)
print(f"  Board generated: {len(board.ships)} ships")
for ship in board.ships:
    print(f"    {ship.color}: length={ship.length}, cells={ship.cells}")

# Test board state
fb = board.get_full_board()
print(f"  Full board shape: {fb.shape}")
print(f"  Ship cells: {int((fb != WATER).sum())} tiles")
assert (fb != WATER).sum() == 14, f"Expected 14 ship tiles, got {(fb != WATER).sum()}"

hb = board.get_hidden_board()
print(f"  Hidden board: all HIDDEN = {all(hb.flatten() == HIDDEN)}")

# Test reveal
val, hit = board.reveal_tile(0, 0)
print(f"  Reveal (0,0): value={val}, hit={hit}")

# Test particle filter
from method.bayesian import build_particle_filter_from_revealed, ParticleFilter, MAX_EIG

pf = build_particle_filter_from_revealed(hb, [], n_particles=200, seed=42)
print(f"  Particle filter: {len(pf.particles)} particles")
print(f"  Epsilon: {pf.epsilon}")

# Test EIG computation
def row_question_fn(b, row=0):
    return int((b[row, :] != WATER).any())

eig = pf.compute_eig(row_question_fn)
print(f"  EIG for 'row A' question: {eig:.4f} bits (max: {MAX_EIG:.4f})")

# Test best move
best = pf.best_move()
print(f"  Best move: row={best[0]}, col={best[1]}")
prob = pf.compute_hit_probability(*best)
print(f"  Hit prob at best move: {prob:.4f}")

# Test game with Random captain
from method.captain import RandomCaptain, GreedyCaptain
from method.spotter import oracle_spotter
from method.game import Game

captain = RandomCaptain()
game = Game(board, captain, None, use_oracle_spotter=True)
result = game.play_full_game()
print(f"  Random game: F1={result['metrics']['f1']:.3f}, moves={result['metrics']['moves']}")

# Test Greedy
captain = GreedyCaptain()
game = Game(board, captain, None, use_oracle_spotter=True)
result = game.play_full_game()
print(f"  Greedy game: F1={result['metrics']['f1']:.3f}, moves={result['metrics']['moves']}")

# Test Bayes-QM
from method.captain import BayesQMCaptain
captain = BayesQMCaptain(n_particles=200, n_candidates=5)
game = Game(board, captain, None, use_oracle_spotter=True)
result = game.play_full_game()
print(f"  Bayes-QM game: F1={result['metrics']['f1']:.3f}, moves={result['metrics']['moves']}, won={result['won']}")

print("\nAll smoke tests passed!")
