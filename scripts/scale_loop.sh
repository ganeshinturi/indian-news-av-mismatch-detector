#!/bin/bash
# Mines and language-checks NEW downloads again and again, in the background, at low priority, until you create the file ~/idd2/STOP.
#   bash scale_loop.sh [workers]        Watch with:  tail -5 ~/scale_loop.log
# Stop it with:   touch ~/idd2/STOP      (to start it again later:  mv ~/idd2/STOP ~/idd2/STOP.old )
W=${1:-12}
source ~/miniforge3/bin/activate /home/puppala/lipguard_env
cd ~
nohup nice -n 19 bash -c "
export OMP_NUM_THREADS=1 GLOG_minloglevel=2 HF_HUB_OFFLINE=1
while [ ! -f /home/puppala/idd2/STOP ]; do
  for l in telugu hindi tamil malayalam; do
    if [ -f /home/puppala/idd2/DONE_\$l ]; then continue; fi
    python p3_mine.py --lang \$l --workers $W --clip-sec 10 --pad-sec 1 --min-face-h 0.12 2>/dev/null | grep -E '^finished'
    python p3b_lid.py --lang \$l --workers $W --model small 2>/dev/null | grep -E '^finished'
  done
  echo \"round finished at \$(date +%H:%M)\"
  sleep 300
done
echo LOOP_STOPPED
" > ~/scale_loop.log 2>&1 &
sleep 1
echo "started with $W workers. Watch with:  tail -5 ~/scale_loop.log     Stop with:  touch ~/idd2/STOP"
