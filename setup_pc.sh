#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install pyinstrument line_profiler pytest

mkdir -p cpp/build cpp/include cpp/src/view cpp/src/rad cpp/src/thermal cpp/src/common cpp/tests \
         .oracle_snapshots .agents/logs .agents/prompts .agents/skills \
         docs/memoria benchmarks/results .gemini
ln -sfn ../.agents/skills .gemini/skills
echo "Entorno listo. Actívalo con: source .venv/bin/activate"
