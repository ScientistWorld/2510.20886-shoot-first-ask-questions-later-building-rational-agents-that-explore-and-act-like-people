from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Callable


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "guesswho_entities.json"
DEFAULT_EPSILON = 0.1


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


@dataclass(frozen=True)
class Question:
    text: str
    fn: Callable[[dict], bool]


def load_roster(path: Path = DATA_PATH) -> tuple[list[dict], dict[str, list[str]]]:
    with path.open() as handle:
        payload = json.load(handle)
    return payload["entities"], payload["attributes"]


def build_question_bank(attributes: dict[str, list[str]]) -> list[Question]:
    questions: list[Question] = []
    for attr, values in attributes.items():
        for value in values:
            text = f"Does the person have {attr.replace('_', ' ')} = {value}?"
            questions.append(Question(text, lambda entity, a=attr, v=value: entity[a] == v))
    return questions


class BeliefState:
    """Bayesian belief over Guess Who? entities with BSC-noisy answers."""

    def __init__(self, entities: list[dict], epsilon: float = DEFAULT_EPSILON):
        self.entities = entities
        self.epsilon = epsilon
        self.weights = [1.0 / len(entities)] * len(entities)

    def p_yes(self, question: Question) -> float:
        return sum(w for w, entity in zip(self.weights, self.entities) if question.fn(entity))

    def eig(self, question: Question) -> float:
        p = self.p_yes(question)
        noisy_p = self.epsilon + (1.0 - 2.0 * self.epsilon) * p
        return binary_entropy(noisy_p) - binary_entropy(self.epsilon)

    def update(self, question: Question, observed_answer: bool) -> None:
        new_weights = []
        for weight, entity in zip(self.weights, self.entities):
            predicted = question.fn(entity)
            likelihood = (1.0 - self.epsilon) if predicted == observed_answer else self.epsilon
            new_weights.append(weight * likelihood)
        total = sum(new_weights)
        self.weights = [w / total for w in new_weights] if total else [1.0 / len(self.entities)] * len(self.entities)

    def map_guess(self) -> str:
        best_idx = max(range(len(self.entities)), key=lambda i: self.weights[i])
        return self.entities[best_idx]["name"]


def answer_question(target: dict, question: Question) -> bool:
    return bool(question.fn(target))


def lm_question_order(question_bank: list[Question], rng: random.Random) -> list[Question]:
    """Fixed non-Bayesian baseline: common broad attributes first, then shuffled remainder."""
    preferred = ["hat", "glasses", "hair", "shirt", "age", "facial hair"]
    scored = []
    for q in question_bank:
        rank = len(preferred)
        for i, key in enumerate(preferred):
            if key in q.text:
                rank = i
                break
        scored.append((rank, rng.random(), q))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [q for _, _, q in scored]


def play_game(strategy: str, target: dict, entities: list[dict], question_bank: list[Question], seed: int, max_questions: int = 6) -> dict:
    rng = random.Random(seed)
    belief = BeliefState(entities)
    asked: set[str] = set()
    eigs: list[float] = []

    lm_order = lm_question_order(question_bank, rng)
    lm_index = 0
    for _ in range(max_questions):
        if strategy in {"llama4scout_bayes_qm", "gpt4o_bayes_qm"}:
            candidates = [q for q in question_bank if q.text not in asked]
            question = max(candidates, key=belief.eig)
        elif strategy in {"llama4scout_lm", "gpt4o_lm"}:
            while lm_index < len(lm_order) and lm_order[lm_index].text in asked:
                lm_index += 1
            question = lm_order[lm_index]
            lm_index += 1
        else:
            raise ValueError(f"Unknown Guess Who? strategy: {strategy}")

        asked.add(question.text)
        eigs.append(belief.eig(question))
        belief.update(question, answer_question(target, question))

    guess = belief.map_guess()
    return {
        "strategy": strategy,
        "target": target["name"],
        "guess": guess,
        "success": float(guess == target["name"]),
        "eig": mean(eigs) if eigs else 0.0,
        "redundant_qs": sum(1 for eig in eigs if eig <= 1e-9) / len(eigs) if eigs else 0.0,
        "questions": float(len(eigs)),
    }


def run_guesswho(strategies: list[str], seeds: list[int], output_path: str) -> dict:
    entities, attributes = load_roster()
    question_bank = build_question_bank(attributes)
    games = []
    for seed in seeds:
        for target_idx, target in enumerate(entities):
            for strategy in strategies:
                games.append(
                    {
                        "seed": seed,
                        "target_idx": target_idx,
                **play_game(strategy, target, entities, question_bank, seed + target_idx * 1009, max_questions=4),
                    }
                )

    payload = {"games": games}
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)
    return payload


def aggregate_guesswho(games: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for game in games:
        grouped.setdefault(game["strategy"], []).append(game)
    return {
        strategy: {
            "success_rate": mean(g["success"] for g in items),
            "eig": mean(g["eig"] for g in items),
        }
        for strategy, items in grouped.items()
    }
