"""Deprecated compatibility shim.

The active reproduction uses the vendored official paper code in
`method/official_repo/` plus `method/run_official_captain.py`.
This module only preserves older imports and is not part of the active method.
"""

from eval.captain import CaptainAgent, parse_sunk_ships
from method.captains import (
    RandomCaptain,
    GreedyCaptain,
    LMCaptain,
    BayesQCaptain,
    BayesMCaptain,
    BayesQMCaptain,
    BayesQMDCaptain,
    build_captain_board_prompt,
    build_decision_prompt,
    build_move_prompt,
    build_question_prompt,
    build_eig_question_prompt,
    GAME_SETUP_PROMPT,
)
