#!/bin/bash
# Mining + language check on the login node, in the background, at low priority. Skips files already done.
# Usage: bash p3_login.sh [workers]      Watch with:  tail -3 ~/p3_login.log     (finished when it says ALL_DONE)
W=${1:-16}
source ~/miniforge3/bin/activate /home/puppala/lipguard_env
cd ~
nohup nice -n 19 bash -c "
export OMP_NUM_THREADS=1 GLOG_minloglevel=2 HF_HUB_OFFLINE=1
for l in telugu hindi tamil malayalam; do echo \"== mining \$l\"; python p3_mine.py --lang \$l --workers $W --clip-sec 10 --pad-sec 1 --min-face-h 0.12 2>/dev/null | grep -E '^finished|raw files'; done
for l in telugu hindi tamil malayalam; do echo \"== language check \$l\"; python p3b_lid.py --lang \$l --workers $W --model small 2>/dev/null | grep -E '^finished|mined files'; done
echo ALL_DONE
" > ~/p3_login.log 2>&1 &
sleep 1
echo "started with $W workers. Watch with:  tail -3 ~/p3_login.log"
