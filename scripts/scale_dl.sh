#!/bin/bash
# Big download in the background.   Usage: bash scale_dl.sh [videos per language] [workers per language] ["languages"]
#   bash scale_dl.sh 3000 3                 all four languages
#   bash scale_dl.sh 3000 3 "tamil"         only Tamil (or any list, e.g. "hindi tamil")
# Videos shorter than 4 minutes are skipped (they give few clips); videos up to 30 minutes are downloaded whole.
# If a file ~/idd2/meta/channels_<language>.txt exists (one channel name per line), only those channels are used.
# Stop everything with:   pkill -u puppala -f p2_download.py        Finished videos are never repeated.
export RES_OPTIONS="timeout:2 attempts:5"
export YTDLP_EXTRA="--js-runtimes node"
source ~/miniforge3/bin/activate /home/puppala/lipguard_env
N=${1:-3000}
WK=${2:-3}
LANGS=${3:-"telugu hindi tamil malayalam"}
cd ~
for l in $LANGS; do
  if [ -f ~/idd2/DONE_$l ] || [ -f ~/idd2/DLSTOP_$l ]; then echo "skipping $l (already has enough)"; continue; fi
  CH=""
  if [ -f ~/idd2/meta/channels_$l.txt ]; then CH=$(paste -sd, ~/idd2/meta/channels_$l.txt); fi
  nohup python ~/p2_download.py --lang $l --n-videos $N --workers $WK --min-dur 240 --full-max 1800 --channels "$CH" > ~/dl_$l.log 2>&1 &
done
sleep 2
echo "started: $LANGS, up to $N videos each, $WK workers each. Watch with:  bash ~/status.sh"
