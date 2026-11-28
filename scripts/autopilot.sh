#!/bin/bash
# Starts the stop-at-target controller in the background.   bash autopilot.sh [target] [margin]
#   bash autopilot.sh 2500 1.10      Watch with:  tail -3 ~/autopilot.log      (finished when it says AUTOPILOT_FINISHED)
source ~/miniforge3/bin/activate /home/puppala/lipguard_env
T=${1:-2500}
M=${2:-1.10}
cd ~
nohup python autopilot.py --target $T --margin $M > ~/autopilot.log 2>&1 &
sleep 2
echo "started: stops each language at $T clips x $M. Watch with:  tail -3 ~/autopilot.log"
