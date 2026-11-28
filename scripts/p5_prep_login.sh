#!/bin/bash
# Lip crops for every clip, on the login node, in the background, at low priority.  Usage: bash p5_prep_login.sh [workers]
# Watch with:  tail -3 ~/p5_prep.log     (finished when it says ALL_DONE)
W=${1:-16}
source ~/miniforge3/bin/activate /home/puppala/lipguard_env
cd ~
nohup nice -n 19 bash -c "export OMP_NUM_THREADS=1 GLOG_minloglevel=2; python p5_prep.py --workers $W 2>/dev/null | grep -E '^finished|FAIL|/'; echo ALL_DONE" > ~/p5_prep.log 2>&1 &
sleep 1
echo "started with $W workers. Watch with:  tail -3 ~/p5_prep.log"
