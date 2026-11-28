#!/bin/bash
# One pass of mining + language check for the languages you name, in the background, at low priority.
#   bash mine_langs.sh 8 "hindi tamil malayalam"        Watch with:  tail -4 ~/mine_langs.log     (finished when it says ALL_DONE)
# Files that are already mined are skipped.
W=${1:-8}
LANGS=${2:-"hindi tamil malayalam"}
source ~/miniforge3/bin/activate /home/puppala/lipguard_env
cd ~
nohup nice -n 19 bash -c "
export OMP_NUM_THREADS=1 GLOG_minloglevel=2 HF_HUB_OFFLINE=1
for l in $LANGS; do
  echo \"== mining \$l\"
  python p3_mine.py --lang \$l --workers $W --clip-sec 10 --pad-sec 1 --min-face-h 0.12 2>/dev/null | grep -E '^finished|raw files'
  echo \"== language check \$l\"
  python p3b_lid.py --lang \$l --workers $W --model small 2>/dev/null | grep -E '^finished|mined files'
done
echo ALL_DONE
" > ~/mine_langs.log 2>&1 &
sleep 1
echo "started for: $LANGS with $W workers. Watch with:  tail -4 ~/mine_langs.log"
