#!/usr/bin/env python
"""How well in sync are the REAL clips?   python sync_quality.py
Per language: SyncNet confidence and offset of the real clips (from dataset/syncnet/scores.csv). Reads only.
A real clip is 'well in sync' when its confidence is high and its offset is close to the typical offset of the model.
Use it to choose the quality filter for the final dataset."""
import os, csv, collections
import numpy as np
import idd2_config as C

OUT = C.ROOT + "/dataset" + (("_" + os.environ["IDD2_TAG"]) if os.environ.get("IDD2_TAG") else "")
man = {(r["clip_id"], r["family"]): r for r in csv.DictReader(open(OUT + "/manifest.csv", newline="", encoding="utf-8"))}
rows = []
for s in csv.DictReader(open(OUT + "/syncnet/scores.csv", newline="")):
    m = man.get((s["clip_id"], s["family"]))
    if m and s["family"] == "real":
        rows.append((m["lang"], m["channel"], int(s["offset"]), float(s["conf"])))
base = float(np.median([r[2] for r in rows]))
print("typical offset of all real clips: %+.0f frames   (real clips scored: %d)" % (base, len(rows)))
print("\n%-10s %6s | %10s %10s | %12s %12s %12s" % ("language", "clips", "conf p25", "conf median", "conf < 3", "conf < 2", "|off-typ| > 3"))
for lang in ["telugu", "hindi", "tamil", "malayalam"]:
    r = [x for x in rows if x[0] == lang]
    if not r:
        continue
    conf = np.array([x[3] for x in r]); off = np.abs(np.array([x[2] for x in r]) - base)
    print("%-10s %6d | %10.2f %10.2f | %11.0f%% %11.0f%% %11.0f%%" % (lang, len(r), np.percentile(conf, 25), np.median(conf), 100 * (conf < 3).mean(), 100 * (conf < 2).mean(), 100 * (off > 3).mean()))
print("\nper channel (real clips with conf < 3 or offset more than 3 frames from typical = 'weak sync'):")
by = collections.defaultdict(list)
for l, c, o, cf in rows:
    by[(l, c)].append(cf < 3 or abs(o - base) > 3)
for (l, c), v in sorted(by.items(), key=lambda kv: -np.mean(kv[1])):
    if len(v) >= 5:
        print("  %-10s %-22s %4d clips   weak sync: %3.0f%%" % (l, c, len(v), 100 * np.mean(v)))
