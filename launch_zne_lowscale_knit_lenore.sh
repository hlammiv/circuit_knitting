#!/bin/bash
# QUEUED, NOT YET RUN (2026-11-23): lenore is busy.  Knitted low-noise ZNE scan, the
# counterpart of the un-knitted scales 0.25/0.5/0.75 in data/zne_direct_exact/ (run locally).
# Two-step slots only (1296 terms each, ~30 s per term); one scale at a time, NW workers.
# Run in the lenore checkout (see reference_lenore_runs); then copy data/zne_knitted/s0.25 etc. back.
#   ./launch_zne_lowscale_knit_lenore.sh 20
cd "$(dirname "$0")"
NW=${1:-20}
for scale in 0.25 0.5 0.75; do
  for w in $(seq 0 $((NW - 1))); do
    setsid nohup nice -n 19 python3 -u scripts/zne_knitted.py --scale $scale --steps 2 --worker $w --nworkers $NW \
      >> logs/zne_knit_s${scale}_w$w.log 2>&1 &
  done
  wait
done
