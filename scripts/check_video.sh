#!/bin/bash
# Real/fake verdict for one or more videos. No environment setup needed.
#   bash ~/check_video.sh ~/myvideo.mp4 [more.mp4 ...]
if [ $# -eq 0 ]; then echo "usage: bash ~/check_video.sh VIDEO [VIDEO ...]"; exit 1; fi
source ~/miniforge3/bin/activate /home/puppala/lipguard_env
cd ~
export IDD2_TAG=full OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GLOG_minloglevel=2
python p11_check.py check "$@" 2>&1 | grep -v -i -E "warn|glog|gl_|absl|INFO|feedback"
