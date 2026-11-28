#!/usr/bin/env python
"""P11: give a video, get a verdict.  Gate + detector.
   python p11_check.py check VIDEO [VIDEO ...]       REAL / FAKE / CANNOT JUDGE, with a reason for every 10 s window
   python p11_check.py validate --per-lang 15        random windows of RAW news videos: how many pass the gate, how many of those are flagged
IDD2_TAG=full. Needs p9 'fit' done (detector.joblib) and the mining tools (silero VAD, mediapipe).
GATE (the same rules the dataset clips had to pass): one clear frontal face (height >= 0.14, side view <= 0.35, centred), no camera cut,
speech in >= 70% of the window, mouth visible in >= 90% of frames and actually moving. A window that fails the gate is NOT judged:
the detector only measures whether lips and sound match, which means nothing when nobody is speaking on screen.
It detects mismatched AUDIO (swapped, shifted, dubbed). It does not detect face swaps or lip-synced fakes."""
import os, sys, json, glob, random, argparse, collections
import numpy as np
import idd2_config as C
import p3_mine as M
import p6_syncnet as P
import p8_head as H
import p9_detector as D

MIN_FACE_H, MAX_YAW, MIN_VALID, MIN_SPEECH, MIN_FACE25, MIN_MOUTH = 0.14, 0.35, 0.95, 0.70, 0.90, 0.003

def gate(frames, audio_f32):
    """frames: RGB list at 25 fps (10 s); audio_f32: float 16 kHz. Returns (passed, reason)"""
    T = M.tools("silero"); cv2 = T["cv2"]; M.detectors()
    if len(frames) < 200:
        return False, "window too short"
    feats, cuts, ph, pcx = [], [], None, None
    for fr in frames[::5]:                                   # 5 samples per second, like the mining step
        fl = M.detect_faces(fr); f = None
        if fl:
            f = dict(fl[0]); f["n"] = 1 + sum(1 for o in fl[1:] if o["score"] >= 0.6 and o["h"] >= 0.5 * fl[0]["h"])
        hist = cv2.calcHist([cv2.cvtColor(cv2.resize(fr, (80, 45)), cv2.COLOR_RGB2HSV)], [0, 1], None, [8, 8], [0, 180, 0, 256]); cv2.normalize(hist, hist)
        c = ph is not None and cv2.compareHist(ph, hist, cv2.HISTCMP_CORREL) < 0.55
        if f and pcx is not None and abs(f["cx"] - pcx) > 0.15:
            c = True
        ph = hist; pcx = f["cx"] if f else pcx
        feats.append(f); cuts.append(c)
    def why(f):
        if f is None: return "no face"
        if f["n"] != 1: return "more than one face"
        if f["h"] < MIN_FACE_H: return "face too small"
        if abs(f["yaw"]) > MAX_YAW: return "face turned away"
        if not 0.15 < f["cx"] < 0.85: return "face off centre"
        return "ok"
    r = [why(f) for f in feats]; valid = np.mean([x == "ok" for x in r])
    if any(cuts[1:]):
        return False, "camera cut inside the window"
    if valid < MIN_VALID:
        bad = collections.Counter(x for x in r if x != "ok").most_common(1)[0][0]
        return False, "no clear speaking face (%s in %.0f%% of the window)" % (bad, 100 * (1 - valid))
    sp = M.speech_ratio(audio_f32[:int(WIN * M.SR)], "silero")
    if sp < MIN_SPEECH:
        return False, "not enough speech (%.0f%% of the window)" % (100 * sp)
    ap, ok, last = [], 0, None
    for fr in frames[::2]:
        fl = M.detect_faces(fr)
        if fl:
            last = fl[0]
        m = M.mouth_opening(fr, last) if last else None
        ap.append(np.nan if m is None else m); ok += m is not None
    if ok < MIN_FACE25 * len(ap):
        return False, "mouth not visible in enough frames"
    ap = np.array(ap); idx = np.arange(len(ap)); good = ~np.isnan(ap)
    sd = float(np.interp(idx, idx[good], ap[good]).std())
    if sd < MIN_MOUTH:
        return False, "mouth not moving"
    return True, "ok"

WIN = D.WIN

def judge_window(path, t0, model):
    fr = D.read_window(path, t0, WIN); a16 = D.read_audio(path, t0, WIN)
    if len(a16) < M.SR * 2:
        return {"t": float(t0), "note": "no audio in this window"}
    ok, why = gate(fr, a16.astype(np.float32) / 32768.0)
    if not ok:
        return {"t": float(t0), "note": "not judged: " + why}
    prof, info = D.window_profile(fr, a16)
    if prof is None:
        return {"t": float(t0), "note": "not judged: " + str(info)}
    s = float(model["clf"].decision_function(prof[None])[0])
    return {"t": float(t0), "score": s, "flag": bool(s > model["thr"])}

def judge(path, model, max_windows=12):
    dur = D.media_len(path)
    starts = list(np.arange(0, max(dur - WIN * 0.6, 0.1), WIN))[:max_windows]
    res = [judge_window(path, float(t), model) for t in starts]
    ok = [r for r in res if "score" in r]
    if not ok:
        reasons = collections.Counter(r["note"].replace("not judged: ", "") for r in res).most_common(2)
        return {"verdict": "CANNOT JUDGE: no window passed the gate (%s)" % "; ".join("%s x%d" % kv for kv in reasons), "windows": res}
    frac = float(np.mean([r["flag"] for r in ok]))
    v = ("FAKE: the audio does not match the lips" if frac >= 0.5 else "REAL: the audio matches the lips")
    conf = "" if len(ok) >= 2 else " (only 1 window could be judged, low confidence)"
    return {"verdict": v + conf, "judged": "%d of %d windows" % (len(ok), len(res)), "flagged": "%d of %d judged windows" % (sum(r["flag"] for r in ok), len(ok)),
            "mean_score": round(float(np.mean([r["score"] for r in ok])), 3), "threshold": round(model["thr"], 3), "windows": res}

def cmd_check(a):
    import joblib
    model = joblib.load(D.MODEL)
    for v in a.videos:
        r = judge(v, model, a.max_windows)
        print("\n%s\n  VERDICT: %s" % (v, r["verdict"]))
        if "mean_score" in r:
            print("  judged %s | flagged %s | mean score %.3f (threshold %.3f; higher = more likely fake)" % (r["judged"], r["flagged"], r["mean_score"], r["threshold"]))
        for w in r["windows"]:
            print("   t=%5.1fs  %s" % (w["t"], ("score %.3f %s" % (w["score"], "FLAG" if w["flag"] else "ok")) if "score" in w else w["note"]))

def val_one(args):
    path, lang, seed, nwin = args
    try:
        import joblib
        model = joblib.load(D.MODEL); dur = D.media_len(path)
        if dur < 40:
            return lang, []
        rng = random.Random(seed)
        return lang, [judge_window(path, t, model) for t in sorted(rng.uniform(15, dur - 15) for _ in range(nwin))]
    except Exception as e:
        return lang, [{"t": 0, "note": "error: %s" % str(e)[:80]}]

def cmd_validate(a):
    rng = random.Random(a.seed); jobs = []
    for L in sorted(C.LANG_CODE):
        fs = sorted(f for f in glob.glob("%s/raw/%s/**/*.mp4" % (C.ROOT, L), recursive=True) if ".part" not in f)
        rng.shuffle(fs); jobs += [(f, L, a.seed + i, a.windows) for i, f in enumerate(fs[:a.per_lang])]
    from multiprocessing import Pool
    st = collections.defaultdict(lambda: {"w": 0, "gated": 0, "flag": 0, "why": collections.Counter()})
    with Pool(a.workers) as p:
        for L, res in p.imap_unordered(val_one, jobs):
            for r in res:
                s = st[L]; s["w"] += 1
                if "score" in r:
                    s["gated"] += 1; s["flag"] += int(r["flag"])
                else:
                    s["why"][r["note"].replace("not judged: ", "")[:40]] += 1
    print("=== RAW NEWS VIDEOS WITH THE GATE: random 10 s windows (assumed real). Flag rate is counted over windows that PASS the gate.")
    T = [0, 0, 0]; allwhy = collections.Counter()
    for L in sorted(st):
        s = st[L]; T = [T[0] + s["w"], T[1] + s["gated"], T[2] + s["flag"]]; allwhy.update(s["why"])
        print("  %-9s windows %3d | passed the gate %3d | flagged as fake %3d (%.0f%% of those)" % (L, s["w"], s["gated"], s["flag"], 100.0 * s["flag"] / max(s["gated"], 1)))
    print("  ALL       windows %3d | passed the gate %3d | flagged as fake %3d (%.0f%% of those)" % (T[0], T[1], T[2], 100.0 * T[2] / max(T[1], 1)))
    print("  main reasons for not judging:", allwhy.most_common(4))

def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("check"); p.add_argument("videos", nargs="+"); p.add_argument("--max-windows", type=int, default=12)
    p = sp.add_parser("validate"); p.add_argument("--per-lang", type=int, default=15); p.add_argument("--windows", type=int, default=4)
    p.add_argument("--workers", type=int, default=16); p.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    {"check": cmd_check, "validate": cmd_validate}[a.cmd](a)

if __name__ == "__main__":
    main()
