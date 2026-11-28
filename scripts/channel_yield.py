#!/usr/bin/env python
"""Which channels give clips right now?   python channel_yield.py
Per language and channel: downloaded sections, files already mined AND language-checked, clips passing the quality checks
(at most 6 per video), clips per checked file. Reads only. Use it to decide which channels to keep downloading from."""
import os, csv, json, glob, collections
import idd2_config as C

MIN_FACE_H, MAX_YAW, MIN_SPEECH, MIN_FACE25, MIN_MOUTH, MIN_LID, CAP = 0.14, 0.35, 0.70, 0.90, 0.003, 0.50, C.MAX_CLIPS_PER_VIDEO
chan = {}
p = C.META + "/candidates.csv"
if os.path.exists(p):
    for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
        chan[r["video_id"]] = r["channel"]
dl = collections.Counter()
p = C.META + "/download_state.csv"
if os.path.exists(p):
    for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
        if r["status"] == "ok":
            dl[(r["lang"], r["channel"])] += 1
for lang in ["telugu", "hindi", "tamil", "malayalam"]:
    code = C.LANG_CODE[lang]
    mined = collections.Counter(); windowed = collections.Counter(); done = collections.Counter(); pv = collections.defaultdict(int)
    for f in glob.glob("%s/mine/%s/*.json" % (C.ROOT, lang)):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if d.get("status") != "ok":
            continue
        wins = d.get("windows", [])
        vid = os.path.basename(f)[:-5].rsplit("_", 1)[0]
        ch = chan.get(vid, "?")
        mined[ch] += 1
        if not any(w.get("speech", 0) >= 0.5 for w in wins):
            continue
        windowed[ch] += 1
        if not all(("lid" in w) or w.get("speech", 0) < 0.5 for w in wins):
            continue
        done[ch] += 1
        for w in wins:
            if ("lid" in w and "r_best" in w and w["face_h"] >= MIN_FACE_H and w["yaw_max"] <= MAX_YAW and w["speech"] >= MIN_SPEECH
                    and w.get("face25_frac", 0) >= MIN_FACE25 and w.get("mouth_std", 0) >= MIN_MOUTH
                    and w["lid"]["top"] == code and w["lid"]["p"] >= MIN_LID):
                pv[(ch, vid)] += 1
    clips = collections.Counter()
    for (ch, vid), n in pv.items():
        clips[ch] += min(n, CAP)
    def est(c):
        return (clips[c] / done[c]) * (windowed[c] / mined[c]) * dl[(lang, c)] if (done[c] and mined[c]) else 0
    chans = sorted(set(mined) | {c for (l, c) in dl if l == lang}, key=lambda c: -est(c) / max(1, dl[(lang, c)]))
    print("\n=== %s   (estimate = clips per language-checked file x share of files with windows x downloaded)" % lang.upper())
    print("  %-22s %10s %7s %9s %8s %12s %12s" % ("channel", "downloaded", "mined", "lang-chk", "clips", "est. clips", "clips/file"))
    for c in chans:
        print("  %-22s %10d %7d %9d %8d %12d %12.2f" % (c, dl[(lang, c)], mined[c], done[c], clips[c], est(c), est(c) / max(1, dl[(lang, c)])))
    print("  %-22s %10d %7d %9d %8d %12d" % ("ALL", sum(dl[(lang, c)] for c in chans), sum(mined.values()), sum(done.values()), sum(clips.values()), sum(est(c) for c in chans)))
