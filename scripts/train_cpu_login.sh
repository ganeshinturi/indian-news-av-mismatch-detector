#!/bin/bash
# Trains models on CPUs of the login node, in the background, at reduced priority.
#   bash train_cpu_login.sh [threads] ["extra options"] [tag] ["modes"]
# Examples:
#   bash train_cpu_login.sh 6                                              the three pilot models, fixed fakes (as before)
#   bash train_cpu_login.sh 8 "--online --epochs 30 --patience 10" online av      audio+picture only, fakes made on the fly
# Results go to ~/idd2/runs/cpu_<mode>_pool[_<tag>] ; logs to ~/train_cpu_<mode>[_<tag>].log
T=${1:-6}
EXTRA=${2:-"--epochs 15 --passes 2"}
TAG=${3:-}
MODES=${4:-"av video audio"}
S=""
if [ -n "$TAG" ]; then S="_$TAG"; fi
source ~/miniforge3/bin/activate /home/puppala/lipguard_env
cd ~
for mode in $MODES; do
  nohup nice -n 10 env OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T python p5_train.py --mode $mode --protocol pool $EXTRA --workers 2 --name cpu_${mode}_pool$S > ~/train_cpu_$mode$S.log 2>&1 &
done
sleep 2
echo "started: $MODES ($T threads each, options: $EXTRA). Watch with:  tail -2 ~/train_cpu_${MODES%% *}$S.log"
