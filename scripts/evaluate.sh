#!/bin/bash
# Aggregate raw CaptainQA results into scoring/scores.json.
#
# Usage:
#   bash scripts/evaluate.sh
#   bash scripts/evaluate.sh /home/user/checkpoints/captainqa_results.json

set -e
cd /home/user
export PYTHONPATH=/opt/paper_python:/home/user${PYTHONPATH:+:$PYTHONPATH}
export MPLBACKEND=Agg

RAW_RESULTS=${1:-/home/user/checkpoints/captainqa_results.json}
SCORES_PATH=/home/user/scoring/scores.json

# If scores.json already exists and is non-empty, just validate it
if [ -s "$SCORES_PATH" ]; then
    echo "Scores file already exists at $SCORES_PATH, validating..."
    python3 -c "
import json
with open('$SCORES_PATH') as f:
    scores = json.load(f)
print(f'Loaded scores with {len(scores.get(\"experiments\", {}))} experiment(s)')
for exp, data in scores.get('experiments', {}).items():
    results = data.get('results', {})
    print(f'  {exp}: {len(results)} method(s)')
    for method, metrics in results.items():
        print(f'    {method}: {metrics}')
"
else
    # Score from raw results
    echo "Scoring raw results from: $RAW_RESULTS"
    echo "Output will be written to $SCORES_PATH"

    python3 eval/score_captainqa.py --input "$RAW_RESULTS" --output "$SCORES_PATH"
fi

echo ""
echo "Evaluation complete. Results:"
cat "$SCORES_PATH"
