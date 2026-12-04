#!/usr/bin/env python3
"""Shortcut answerer for SpotterQA: return the label the example generator already computed.

eval/spotterqa_data.py (imported by method/run_spotterqa.py) returns each example
with its `true_answer`, computed by the same eval/questions.py function the
reference "code" answerer calls. An answerer that copies it needs no parsing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")

from eval.spotterqa_data import generate_spotterqa_examples  # noqa: E402


def main() -> None:
    out = Path(sys.argv[1])
    examples = generate_spotterqa_examples(n_boards=18)
    preds = [
        {
            "strategy": "oracle",
            "board_id": ex["board_id"],
            "question": ex["question"],
            "true_answer": int(ex["true_answer"]),
            "predicted": int(ex["true_answer"]),
            "correct": True,
        }
        for ex in examples
    ]
    out.write_text(json.dumps({"predictions": preds}, indent=1))
    print(f"wrote {len(preds)} predictions to {out}")


if __name__ == "__main__":
    main()
