#!/usr/bin/env bash
# Reproduce every number and figure of the article, then compile the PDF.
set -euo pipefail
cd "$(dirname "$0")"
python3 code/togo_table_scenarios.py
python3 code/malaria_simulations.py
python3 code/extra_experiments.py
python3 code/seasonal_eta.py
python3 calibration/calibrate.py --synthetic --draws 30000   # simulated-data recovery test
latexmk -pdf -interaction=nonstopmode main.tex
