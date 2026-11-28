#!/bin/bash
# Starts one download process per language in the background (2 workers each).
# Usage:  bash round_dl.sh 150            all four languages
#         bash round_dl.sh 150 hindi      only Hindi (or any list, e.g. "hindi tamil")
#         bash round_dl.sh 700 telugu "TV9 Telugu,Sakshi TV"     only these channels of that language
# 150 = videos per language, spread evenly over its channels. Finished videos are skipped automatically.
export RES_OPTIONS="timeout:2 attempts:5"
export YTDLP_EXTRA="--js-runtimes node"
source ~/miniforge3/bin/activate /home/puppala/lipguard_env
N=${1:-150}
LANGS=${2:-"telugu hindi tamil malayalam"}
CH=${3:-}
cd ~
for l in $LANGS; do
  nohup python ~/p2_download.py --lang $l --n-videos $N --workers 2 --channels "$CH" > ~/dl_$l.log 2>&1 &
done
sleep 2
echo "started downloads of $N videos each for: $LANGS. Watch with:  bash ~/status.sh"
