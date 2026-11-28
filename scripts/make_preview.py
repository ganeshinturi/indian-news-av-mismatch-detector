#!/usr/bin/env python
"""Makes preview videos WITH SOUND so that a person can judge the sync of real clips.   python make_preview.py
For the channels with the highest share of weak-sync real clips: the weakest and the strongest clips by SyncNet confidence,
plus a few from the best channels as comparison. Output: ~/idd2/preview/*.mp4 and preview_list.csv. Reads the dataset, writes only there."""
import os, csv, subprocess, argparse, collections
import numpy as np
import idd2_config as C

OUT = C.ROOT + "/dataset" + (("_" + os.environ["IDD2_TAG"]) if os.environ.get("IDD2_TAG") else "")
ap = argparse.ArgumentParser()
ap.add_argument("--min-clips", type=int, default=9)
ap.add_argument("--bad-channels", type=int, default=6)
ap.add_argument("--good-channels", type=int, default=2)
a = ap.parse_args()
man = {(r["clip_id"], r["family"]): r for r in csv.DictReader(open(OUT + "/manifest.csv", newline="", encoding="utf-8"))}
rows = []
for s in csv.DictReader(open(OUT + "/syncnet/scores.csv", newline="")):
    m = man.get((s["clip_id"], s["family"]))
    if m and s["family"] == "real":
        rows.append({"clip": s["clip_id"], "lang": m["lang"], "channel": m["channel"], "offset": int(s["offset"]), "conf": float(s["conf"]),
                     "video": m["video_path"], "audio": m["audio_path"]})
base = float(np.median([r["offset"] for r in rows]))
by = collections.defaultdict(list)
for r in rows:
    r["weak"] = r["conf"] < 3 or abs(r["offset"] - base) > 3
    by[(r["lang"], r["channel"])].append(r)
chans = [(k, np.mean([x["weak"] for x in v]), len(v)) for k, v in by.items() if len(v) >= a.min_clips and k[1] != "?"]
chans.sort(key=lambda x: -x[1])
pick = [(k, 4, 3) for k, _, _ in chans[:a.bad_channels]] + [(k, 3, 3) for k, _, n in chans[::-1][:a.good_channels]]
pdir = C.ROOT + "/preview"; os.makedirs(pdir, exist_ok=True)
lst = []
for k, nweak, nstrong in pick:
    v = sorted(by[k], key=lambda x: x["conf"])
    for grp, items in (("WEAK", v[:nweak]), ("STRONG", v[::-1][:nstrong])):
        for r in items:
            name = "%s_%s_%s_%s.mp4" % (k[0], k[1].replace(" ", ""), grp, r["clip"])
            p = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", r["video"], "-i", r["audio"], "-c:v", "copy", "-c:a", "aac", "-b:a", "96k", "-shortest", pdir + "/" + name])
            lst.append([name, k[0], k[1], grp, r["conf"], r["offset"], ""])
with open(pdir + "/preview_list.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["file", "language", "channel", "group", "syncnet_confidence", "syncnet_offset", "your_verdict (ok / out-of-sync / voice-over)"]); w.writerows(lst)
print("made %d preview videos in %s" % (len(lst), pdir))
print("channels checked:", [(k[0], k[1], "%.0f%% weak" % (100 * w)) for k, w, n in chans[:a.bad_channels]], "| comparison:", [(k[1]) for k, w, n in chans[::-1][:a.good_channels]])
