#!/bin/bash
# Copy only. Nothing is deleted or moved, locally or on Drive.
source ~/miniforge3/bin/activate /home/puppala/lipguard_env
D=gdrive:Lipsync_FINAL
R=$HOME/idd2/dataset_full
OPT="--transfers 16 --checkers 16 --tpslimit 10 --drive-chunk-size 64M --log-level NOTICE"
echo "start $(date)"

echo "== manifest and readme"
python - <<'PY'
import csv
R = '/home/puppala/idd2/dataset_full/'
rows = list(csv.DictReader(open(R + 'manifest.csv')))
out = open('/home/puppala/manifest_drive.csv', 'w', newline='')
w = csv.DictWriter(out, fieldnames=list(rows[0].keys()))
w.writeheader()
for r in rows:
    fam = r['family']
    v = r['video_path'].split('dataset_full/')[1]
    a = r['audio_path'].split('dataset_full/')[1]
    r['video_path'] = 'real/' + v
    r['audio_path'] = ('real/' if fam == 'real' else 'fake_' + fam.upper() + '/') + a
    w.writerow(r)
out.close()
print(len(rows), 'manifest rows')
PY

echo "== 1 code"
rclone copy $HOME $D/1_code --include "/*.py" --include "/*.sh" --include "/*.pbs" $OPT

echo "== 2 results"
rclone copy $R/syncnet $D/2_results/syncnet --exclude "lip/**" $OPT
rclone copy $HOME/idd2/runs $D/2_results/training_runs --include "metrics.json" --include "preds.csv" $OPT
rclone copy $HOME $D/2_results/logs --include "/*.log" $OPT

echo "== 3 dataset: real"
rclone copy $R/video $D/3_dataset/real/video $OPT
rclone copy $R/audio $D/3_dataset/real/audio --include "*_real.flac" $OPT

echo "== 3 dataset: fakes"
for f in a1 a2 a3; do
  F=$(echo $f | tr a-z A-Z)
  rclone copy $R/audio $D/3_dataset/fake_$F/audio --include "*_$f.flac" $OPT
done

echo "== 3 dataset: manifest"
rclone copy $HOME/manifest_drive.csv $D/3_dataset $OPT
rclone copy $R/manifest.csv $D/3_dataset/original_cluster_manifest $OPT
echo "finished $(date)"
