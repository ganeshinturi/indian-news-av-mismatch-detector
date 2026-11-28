#!/bin/bash
# Builds the FINAL dataset (2,500 real clips per language, each with its audio fakes) from everything we mined, then prepares the Kaggle package.
# Run it in the background:   nohup bash finish_dataset.sh 20 > ~/finish.log 2>&1 &
# Watch with:   tail -5 ~/finish.log        It is finished when it says FINISH_DONE.   Errors: ~/finish_err.log
# Optional:     KAGGLE_USER=yourname nohup bash finish_dataset.sh 20 > ~/finish.log 2>&1 &     also builds the Kaggle upload folder
# Every step is safe to repeat: finished work is skipped. Nothing is deleted.
W=${1:-20}
source ~/miniforge3/bin/activate /home/puppala/lipguard_env
cd ~
set -o pipefail                  # a failing program inside a pipe counts as a failed step
export OMP_NUM_THREADS=1 GLOG_minloglevel=2 HF_HUB_OFFLINE=1 IDD2_TAG=full
R=/home/puppala/idd2
step() { echo "== $(date +%H:%M) $1"; }
fail() { echo "FAILED at: $1"; echo "Show me this log and ~/finish_err.log, then run this script again: finished steps are skipped."; exit 1; }

step "0 waiting until downloads, mining and language checks are finished (checks every 5 minutes, at most 24 hours)"
for i in $(seq 1 288); do
  r=$(python audit.py --ready) && break
  if [ $((i % 12)) -eq 1 ]; then echo "   waiting: $r"; fi
  sleep 300
done
python audit.py --ready > /dev/null || fail "0 waiting for the mining to finish"

step "1 choose the candidate clips (about 3,300 per language, so that the sync filter still leaves 2,500)"
if [ -f $R/meta/selected_full_candidates.csv ]; then
  echo "   candidate list exists already: skipped (rename $R/meta/selected_full_candidates.csv to redo)"
else
  nice -n 10 python p4_dataset.py select --target 3300 --max-share 0.5 --r-min=-1 --lag-tol 999 > ~/finish_select.log 2>&1 || fail "1 select (~/finish_select.log)"
  cp $R/meta/selected_full.csv $R/meta/selected_full_candidates.csv
  tail -n 1 ~/finish_select.log
fi

step "2 cut the candidate clips (silent 10 s picture + loudness-matched source audio)"
nice -n 10 python p4_dataset.py cut --workers $W 2>> ~/finish_err.log | tail -n 2 || fail "2 cut"

step "3 SyncNet on the real candidate clips (the slow step: 1 to 3 hours)"
nice -n 10 python p6_syncnet.py real --workers $W --sec 5 2>> ~/finish_err.log | grep -E "candidate|finished|FAIL" | tail -n 8
nice -n 10 python p6_syncnet.py real --workers $W --sec 5 2>> ~/finish_err.log | grep -E "finished|FAIL" | tail -n 3   # second pass redoes any clip that failed
python - <<'PY' || fail "3 SyncNet scoring is incomplete"
import csv, os
R = "/home/puppala/idd2"
c = len(list(csv.DictReader(open(R + "/meta/selected_full_candidates.csv", newline="", encoding="utf-8"))))
s = len(list(csv.DictReader(open(R + "/dataset_full/syncnet/real_scores.csv", newline=""))))
print("   scored %d of %d candidate clips" % (s, c))
raise SystemExit(0 if s >= 0.97 * c else 1)
PY

step "4 final choice: keep well-synced real clips, 2,500 per language, balanced channels, splits"
python p7_final.py --target 2500 2>> ~/finish_err.log | tee ~/finish_final.log | tail -n 20 || fail "4 final choice"

step "5 make the audio fakes (A1, A2, A3) for the chosen clips"
python p4_dataset.py fakes 2>> ~/finish_err.log | tail -n 2 || fail "5 fakes"

step "6 cut the lip crops used for training"
nice -n 10 python p5_prep.py --workers $W 2>> ~/finish_err.log | grep -E "finished|FAIL" | tail -n 3 || fail "6 lip crops"

step "7 quality check"
python p4_dataset.py qa 2>> ~/finish_err.log | grep -E "^===|rms|partner|clips:" | sed -n "1,40p" || fail "7 qa"

step "8 summary"
python audit.py | sed -n '/=== 2. disk/,/=== 3/p' | head -n 4
if [ -n "$KAGGLE_USER" ]; then
  step "9 Kaggle package"
  bash package_kaggle.sh $KAGGLE_USER lipsync-full full 2>&1 | tail -n 4 || fail "9 package"
else
  echo "   (Kaggle package not built: run  bash package_kaggle.sh YOURUSER lipsync-full full  when you are ready)"
fi
echo FINISH_DONE
