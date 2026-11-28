#!/bin/bash
# SyncNet baseline on the FULL dataset (dataset_full) (lip features -> scores -> report), in the background, at reduced priority.
#   bash p6_login.sh [workers]        Watch with:  tail -4 ~/p6_full.log      (finished when it says ALL_DONE)
# Errors are kept in ~/p6_full_err.log
W=${1:-6}
source ~/miniforge3/bin/activate /home/puppala/lipguard_env
cd ~
export IDD2_TAG=full
nohup nice -n 10 bash -c "
export OMP_NUM_THREADS=1 GLOG_minloglevel=2
python p6_syncnet.py feats --workers $W 2>> ~/p6_full_err.log | grep -E 'finished|FAIL|NOTE|/'
python p6_syncnet.py score --workers $W 2>> ~/p6_full_err.log | grep -E 'finished|ERROR|/'
python p6_syncnet.py report 2>> ~/p6_full_err.log
echo ALL_DONE
" > ~/p6_full.log 2>&1 &
sleep 1
echo "started with $W workers. Watch with:  tail -4 ~/p6_full.log     Errors: ~/p6_full_err.log"
