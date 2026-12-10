#!/bin/sh
# Sequential VLM jobs (CPU). Each is resumable.
cd "$(dirname "$0")/.."
PY=${PY:-python}; D=${QC_DATA:-data}
while pgrep -f "05_vlm_judge.py $D/droidv2_pilot400.csv pilotv2" >/dev/null; do sleep 30; done
$PY scripts/05_vlm_judge.py $D/droidv2_pilot400.csv pilotv2_grid8 --n_frames 8 --grid --prompt failmode
$PY scripts/07_vlm_ucsd.py ucsd300 --n 300
$PY scripts/05_vlm_judge.py $D/offinstr_set.csv offinstr --instr_col instruction
