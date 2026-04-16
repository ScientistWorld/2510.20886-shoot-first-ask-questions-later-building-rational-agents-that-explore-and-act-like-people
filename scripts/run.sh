#!/bin/bash
# Scheduler entrypoint for the paper-scale offline reproduction.
# Keep the detailed command sequence in scripts/reproduce.sh so local and
# scheduler verification exercise the same path.
set -euo pipefail
cd /home/user

bash scripts/reproduce.sh
