from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from statistics import mean
from typing import Dict, List


PROJECT_ROOT = Path("/home/user")
LOCAL_MODEL_ROOT = PROJECT_ROOT / "data" / "downloads" / "models"
OFFICIAL_REPO_ROOT = PROJECT_ROOT / "method" / "official_repo"
if str(OFFICIAL_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_REPO_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from battleship.board import Board
from battleship.captains import create_captain
from battleship.game import BattleshipGame
from battleship.spotters import create_spotter


CAPTAIN_TYPES = {
    "random": "RandomCaptain",
    "greedy": "MAPCaptain",
    "lm": "LLMDecisionCaptain_cot",
    "bayes_q": "EIGCaptain_cot",
    "bayes_m": "BayesMCaptain_cot",
    "bayes_qm": "MAPEIGCaptain_cot",
    "bayes_qmd": "PlannerCaptain_cot",
}


def default_local_model() -> str:
    candidates = (
        LOCAL_MODEL_ROOT / "Qwen2.5-1.5B-Instruct",
        LOCAL_MODEL_ROOT / "Qwen3-1.7B",
    )
    for candidate in candidates:
        if Path(candidate).exists():
            return str(candidate)
    return str(candidates[-1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run offline CaptainQA benchmarks.")
    parser.add_argument(
        "--captain-model",
        default=default_local_model(),
        help="Local model path or alias for the captain LM.",
    )
    parser.add_argument(
        "--spotter-model",
        default=None,
        help="Optional local model path or alias for the fixed Spotter LM. Defaults to captain model.",
    )
    parser.add_argument(
        "--captains",
        nargs="+",
        default=["random", "greedy", "lm", "bayes_qm", "bayes_qmd"],
        choices=sorted(CAPTAIN_TYPES),
    )
    parser.add_argument(
        "--boards",
        nargs="+",
        default=[f"B{i:02d}" for i in range(1, 19)],
        help="Board ids like B01 B02 ...",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2],
    )
    parser.add_argument("--map-samples", type=int, default=500)
    parser.add_argument("--eig-samples", type=int, default=500)
    parser.add_argument("--eig-k", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument(
        "--output",
        default="/home/user/checkpoints/captainqa_results.json",
    )
    return parser.parse_args()


def _load_action_log(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with path.open() as handle:
        return json.load(handle)


def _question_metrics(actions: List[dict]) -> Dict[str, float]:
    question_actions = [
        action
        for action in actions
        if action.get("action") == "question" and action.get("eig") is not None
    ]
    eigs = [float(action["eig"]) for action in question_actions]
    if not eigs:
        return {"eig": 0.0, "redundant_qs": 0.0}
    redundant = sum(1 for eig in eigs if abs(eig) <= 1e-9) / len(eigs)
    return {"eig": mean(eigs), "redundant_qs": redundant}


def run_single_game(
    captain_name: str,
    board_id: str,
    seed: int,
    captain_model_name: str,
    spotter_model_name: str,
    map_samples: int,
    eig_samples: int,
    eig_k: int,
    gamma: float,
) -> dict:
    board = Board.from_trial_id(board_id)
    with tempfile.TemporaryDirectory(prefix="battleship_") as tmpdir:
        tmpdir_path = Path(tmpdir)
        captain_log = tmpdir_path / "captain.json"
        spotter_log = tmpdir_path / "spotter.json"

        captain = create_captain(
            captain_type=CAPTAIN_TYPES[captain_name],
            seed=seed,
            llm=captain_model_name,
            board_id=board_id,
            map_samples=map_samples,
            eig_samples=eig_samples,
            eig_k=eig_k,
            gamma=gamma,
            json_path=str(captain_log),
        )
        spotter = create_spotter(
            spotter_type="CodeSpotterModel",
            board_id=board_id,
            board_experiment="collaborative",
            llm=spotter_model_name,
            temperature=None,
            use_cot=True,
            json_path=str(spotter_log),
        )
        game = BattleshipGame(
            board_target=board,
            captain=captain,
            spotter=spotter,
            max_questions=BattleshipGame.MAX_QUESTIONS,
            max_moves=BattleshipGame.MAX_MOVES,
        )
        game.play()
        score = game.score()
        captain_actions = _load_action_log(captain_log)
        question_stats = _question_metrics(captain_actions)
        return {
            "captain": captain_name,
            "board_id": board_id,
            "seed": seed,
            "captain_model": captain_model_name,
            "spotter_model": spotter_model_name,
            "metrics": {
                "f1": score["f1_score"],
                "precision": score["precision"],
                "recall": score["recall"],
                "moves": game.move_count,
                "questions": game.question_count,
                "eig": question_stats["eig"],
                "redundant_qs": question_stats["redundant_qs"],
                "solved": float(score["is_won"]),
            },
        }


def main() -> None:
    args = parse_args()
    os.environ.setdefault("BATTLESHIP_LLM_BACKEND", "local")
    spotter_model = args.spotter_model or args.captain_model

    results = []
    total = len(args.captains) * len(args.boards) * len(args.seeds)
    index = 0
    for captain_name in args.captains:
        for board_id in args.boards:
            for seed in args.seeds:
                index += 1
                print(
                    f"[{index}/{total}] captain={captain_name} board={board_id} seed={seed}",
                    flush=True,
                )
                results.append(
                    run_single_game(
                        captain_name=captain_name,
                        board_id=board_id,
                        seed=seed,
                        captain_model_name=args.captain_model,
                        spotter_model_name=spotter_model,
                        map_samples=args.map_samples,
                        eig_samples=args.eig_samples,
                        eig_k=args.eig_k,
                        gamma=args.gamma,
                    )
                )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        json.dump(
            {
                "captain_model": args.captain_model,
                "spotter_model": spotter_model,
                "games": results,
            },
            handle,
            indent=2,
        )
    print(f"Wrote raw results to {output_path}")


if __name__ == "__main__":
    main()
