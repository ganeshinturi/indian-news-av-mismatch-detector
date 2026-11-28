#!/bin/bash
# Progress of the whole pipeline. Reads only; changes nothing.
source ~/miniforge3/bin/activate /home/puppala/lipguard_env 2>/dev/null
python - <<'PY'
import csv, glob, os, json, collections as c
R = os.environ.get("IDD2_ROOT", "/home/puppala/idd2")
st = c.defaultdict(c.Counter)
p = R + "/meta/download_state.csv"
if os.path.exists(p):
    for r in csv.DictReader(open(p, encoding="utf-8")):
        st[r["lang"]][r["status"]] += 1
print("%-10s %6s %6s %6s %8s | %9s %7s %9s" % ("language", "ok", "fail", "gone", "raw MB", "raw files", "mined", "windows"))
for l in ["telugu", "hindi", "tamil", "malayalam"]:
    import re
    raws = [f for f in glob.glob("%s/raw/%s/*.mp4" % (R, l)) if re.match(r"^[A-Za-z0-9_-]{11}_\d+\.mp4$", os.path.basename(f))]
    mb = sum(os.path.getsize(f) for f in raws) / 1e6
    mined = glob.glob("%s/mine/%s/*.json" % (R, l))
    nw = 0
    for f in mined:
        try:
            nw += len(json.load(open(f)).get("windows", []))
        except Exception:
            pass
    s = st[l]
    print("%-10s %6d %6d %6d %8.0f | %9d %7d %9d" % (l, s["ok"], s["fail"], s["gone"], mb, len(raws), len(mined), nw))
PY
echo "running now: downloads=$(ps -u $(whoami) -o cmd | grep -c '[p]2_download.py --lang')  mining=$(ps -u $(whoami) -o cmd | grep -c '[p]3_mine.py --lang')"
echo "last line of each download log:"; for l in telugu hindi tamil malayalam; do [ -f ~/dl_$l.log ] && echo "  $l: $(tail -n 1 ~/dl_$l.log | cut -c1-110)"; done
