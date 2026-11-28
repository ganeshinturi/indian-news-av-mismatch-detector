#!/bin/bash
# Select -> cut -> fakes -> qa on the login node, in the background, at low priority.
# Usage: bash p4_login.sh [workers] ["extra select options"]     Watch with:  tail -5 ~/p4_login.log     (finished when it says ALL_DONE)
# Example (pilot, lips-in-step check switched off):  bash p4_login.sh 16 "--r-min=-1 --lag-tol 999"
W=${1:-16}
SELARGS=${2:-}
source ~/miniforge3/bin/activate /home/puppala/lipguard_env
cd ~
nohup nice -n 19 bash -c "
echo '== select';  python p4_dataset.py select --target 2500 $SELARGS
echo '== cut';     python p4_dataset.py cut --workers $W
echo '== fakes';   python p4_dataset.py fakes
echo '== qa';      python p4_dataset.py qa
echo ALL_DONE
" > ~/p4_login.log 2>&1 &
sleep 1
echo "started with $W workers. Watch with:  tail -5 ~/p4_login.log"
