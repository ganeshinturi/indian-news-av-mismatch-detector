#!/usr/bin/env python
"""How many clips can we get? Reads the mining results (mine/*/*.json) and counts the non-overlapping stretches
with one clear face and no camera cut. No video is read, it takes seconds.
   python p3_yield.py --pad 1.0 --min-face-h 0.15 --clip 10
Prints: (1) yield for several clip lengths, (2) yield for several face-size rules, (3) yield per channel,
(4) yield per video length."""
import os, sys, json, glob, csv, argparse
from collections import defaultdict
import idd2_config as C

def valid_arrays(sc, minh, maxyaw):
    if "h" in sc:
        valid = [h >= 100 * minh and nf == 1 and abs(y) <= 100 * maxyaw and 15 < cx < 85
                 for h, y, cx, nf in zip(sc["h"], sc["yaw"], sc["cx"], sc["nf"])]
    else:
        valid = [c == "1" for c in sc["valid_bits"]]
    return valid

def count_windows(valid, cut, win_s, fps, min_valid=0.95):
    n = int(round(win_s * fps)); step = fps; N = len(valid); s = 0; k = 0
    cs = [0]
    for c in cut: cs.append(cs[-1] + (1 if c else 0))
    vs = [0]
    for v in valid: vs.append(vs[-1] + (1 if v else 0))
    while s + n <= N:
        if cs[s + n] - cs[s + 1] == 0 and vs[s + n] - vs[s] >= min_valid * n:
            k += 1; s += n + step
        else:
            s += step
    return k

def per_video(data, L, pad, minh, maxyaw, cap):
    out = defaultdict(int)
    for d in data:
        sc = d["scan"]; fps = sc["fps"]
        cut = [c == "1" for c in sc["cut_bits"]]
        vid = os.path.basename(d["file"]).rsplit("_", 1)[0]
        out[vid] += count_windows(valid_arrays(sc, minh, maxyaw), cut, L + 2 * pad, fps)
    return {v: min(k, cap) for v, k in out.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pad", type=float, default=1.0)
    ap.add_argument("--cap", type=int, default=C.MAX_CLIPS_PER_VIDEO)
    ap.add_argument("--target", type=int, default=C.TARGET_PER_LANG)
    ap.add_argument("--min-face-h", type=float, default=0.15)
    ap.add_argument("--max-yaw", type=float, default=0.35)
    ap.add_argument("--clip", type=float, default=10.0)
    a = ap.parse_args()
    info = {}
    p = C.META + "/candidates.csv"
    if os.path.exists(p):
        for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
            info[r["video_id"]] = (r["channel"], int(r["duration"]))
    for lang in ["telugu", "hindi", "tamil", "malayalam"]:
        data = []
        for f in sorted(glob.glob("%s/mine/%s/*.json" % (C.ROOT, lang))):
            d = json.load(open(f))
            if d.get("status") == "ok" and "scan" in d and "cut_bits" in d["scan"]:
                data.append(d)
        if not data:
            continue
        nvid = len({os.path.basename(d["file"]).rsplit("_", 1)[0] for d in data})
        print("\n=== %s: %d raw files from %d videos | min face height %.0f%%, audio margin %.1f s" % (lang.upper(), len(data), nvid, 100 * a.min_face_h, a.pad))
        print("(1) clip length | videos with a clip | clips per video (cap %d) | videos needed for %d clips" % (a.cap, a.target))
        for L in [6, 8, 10, 12, 16, 20]:
            ks = list(per_video(data, L, a.pad, a.min_face_h, a.max_yaw, a.cap).values())
            wc = sum(1 for k in ks if k > 0); per = sum(ks) / len(ks)
            print("     %2d s       | %3d of %3d (%2.0f%%)   | %5.2f                   | %s" % (L, wc, nvid, 100 * wc / nvid, per, ("%d" % (a.target / per)) if per > 0 else "-"))
        print("(2) face-size rule, %.0f s clips:" % a.clip, end=" ")
        for mh in [0.10, 0.12, 0.14, 0.16, 0.18, 0.20]:
            ks = list(per_video(data, a.clip, a.pad, mh, a.max_yaw, a.cap).values())
            print("min %.0f%% -> %.2f clips/video;" % (100 * mh, sum(ks) / len(ks)), end=" ")
        print()
        ks = per_video(data, a.clip, a.pad, a.min_face_h, a.max_yaw, a.cap)
        by_ch, by_dur = defaultdict(list), defaultdict(list)
        for v, k in ks.items():
            ch, du = info.get(v, ("?", 0))
            by_ch[ch].append(k)
            by_dur["<=180 s" if du <= 180 else "181-600 s" if du <= 600 else "601-900 s" if du <= 900 else ">900 s"].append(k)
        print("(3) per channel (%.0f s clips):" % a.clip)
        for ch, v in sorted(by_ch.items(), key=lambda x: -sum(x[1]) / len(x[1])):
            print("     %-22s %3d videos | %3.0f%% give a clip | %.2f clips/video" % (ch, len(v), 100 * sum(1 for k in v if k) / len(v), sum(v) / len(v)))
        print("(4) per video length:")
        for du in ["<=180 s", "181-600 s", "601-900 s", ">900 s"]:
            v = by_dur.get(du, [])
            if v:
                print("     %-10s %3d videos | %3.0f%% give a clip | %.2f clips/video" % (du, len(v), 100 * sum(1 for k in v if k) / len(v), sum(v) / len(v)))

if __name__ == "__main__":
    main()
