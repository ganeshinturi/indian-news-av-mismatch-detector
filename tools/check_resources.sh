#!/bin/bash
# Read-only resource and tool check. It changes nothing and deletes nothing.
echo "=== DATE / HOST"; date; hostname; whoami
echo; echo "=== LOGIN NODE CPU AND MEMORY"
nproc; free -g | head -2; lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core" 
echo; echo "=== DISK"
df -h /home /tmp /dev/shm 2>/dev/null
quota -s 2>/dev/null | head -5
echo; echo "=== QUEUES AND LIMITS"
qstat -Q 2>/dev/null
for q in workq gpu long short; do echo "-- $q"; qstat -Qf $q 2>/dev/null | grep -E "resources_(max|default)|max_(queued|run)|max_run_res|started|enabled"; done
echo; echo "=== COMPUTE NODES (name, cpus, memory, state)"
pbsnodes -a 2>/dev/null | awk '/^[A-Za-z0-9._-]+$/ {n=$1} /state =/ {s=$3} /resources_available.ncpus/ {c=$3} /resources_available.mem/ {m=$3} /resources_available.ngpus/ {g=$3} /^$/ {if(n!="") print n, "cpus="c, "mem="m, "gpus="g, "state="s; n="";c="";m="";g="";s=""}' | head -40
echo; echo "=== TOOLS"
for t in ffmpeg ffprobe yt-dlp curl aria2c; do printf "%-10s" $t; which $t 2>/dev/null || echo "MISSING"; done
source ~/miniforge3/bin/activate /home/puppala/lipguard_env 2>/dev/null
python --version
for m in yt_dlp mediapipe cv2 torch torchaudio numpy pandas sklearn soundfile scenedetect; do python -c "import $m; print('$m', getattr($m,'__version__','ok'))" 2>/dev/null || echo "$m MISSING"; done
echo; echo "=== INTERNET FROM THIS NODE"
timeout 20 curl -sI https://www.youtube.com | head -1 || echo "youtube: no answer"
echo -n "download speed (bytes/s, 50 MB test): "
timeout 60 curl -s -o /dev/null -w "%{speed_download}\n" "https://speed.cloudflare.com/__down?bytes=50000000" || echo "speed test failed"
echo; echo "=== YOUTUBE METADATA TEST (no download)"
timeout 90 yt-dlp --skip-download --no-warnings --print "%(title)s | %(duration)s s" "https://www.youtube.com/watch?v=jNQXAC9IVRw" 2>&1 | tail -3
echo; echo "=== YOUTUBE DOWNLOAD TEST (first 8 seconds of a short public video, small file)"
T=/tmp/idd2_dltest_$USER; mkdir -p $T
timeout 240 python -m yt_dlp -q --no-warnings --no-playlist -f "bv*[height<=360]+ba/b[height<=360]" --merge-output-format mp4 --download-sections "*0-8" -o "$T/t.%(ext)s" "https://www.youtube.com/watch?v=jNQXAC9IVRw" 2>&1 | tail -4
ls -la $T
echo; echo "=== DONE"
