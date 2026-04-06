# Captain Agent implementations
# Re-exports from eval/ for backward compatibility
from eval.captain import CaptainAgent, parse_sunk_ships
from eval.captains import (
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
