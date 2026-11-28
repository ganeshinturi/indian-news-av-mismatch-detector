#!/bin/bash
# Copies the RESULTS of the FULL dataset work to Google Drive (rclone COPY only: nothing is deleted anywhere). Safe to run again later.
#   bash share_full.sh
export RES_OPTIONS="timeout:2 attempts:5"
D=gdrive:Lipsync_results_2026-11/full
O="--log-file $HOME/share_full.log -v"
F=~/idd2/dataset_full
rclone copy $F/syncnet   $D/results/syncnet --include "metrics_*.json" --include "scores.csv" --include "real_scores.csv" --include "profiles.npz" $O
rclone copy $F           $D/dataset         --include "manifest.csv" --max-depth 1 $O
rclone copy ~/idd2/meta  $D/dataset_lists   --include "selected_full*.csv" $O
rclone copy ~/idd2/runs  $D/results/training_runs --include "metrics.json" --include "preds.csv" $O
rclone copy ~            $D/logs            --max-depth 1 --include "finish.log" --include "p6_full.log" --include "p8_profiles.log" --include "train_full_*.log" $O
rclone copy ~            $D/code            --max-depth 1 --include "*.py" --include "*.pbs" --include "*.sh" $O
echo "sizes on Drive:"; rclone size $D 2>/dev/null
echo SHARE_DONE
