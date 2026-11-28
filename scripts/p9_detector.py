#!/usr/bin/env python
"""P9: tell whether a video is real or audio-manipulated, with the detector from p8 (frozen SyncNet + classifier).
   python p9_detector.py fit                       train the classifier on the TRAIN split and save it (+ the decision threshold)
   python p9_detector.py detect VIDEO [VIDEO ...]  verdict for each video, window by window (10 s windows)
IDD2_TAG=full selects dataset_full. Needs the same files as p8: ~/syncnet, the lip features and ~/idd2/dataset_full/syncnet/profiles.npz.
It detects AUDIO that does not match the speaker's lips (swapped, shifted, dubbed speech). It does NOT detect face swaps or
lip-synced fakes whose audio matches the lips."""
import os, sys, csv, json, argparse, subprocess
import numpy as np
import idd2_config as C
import p6_syncnet as P
import p8_head as H

MODEL = H.OUT + "/syncnet/detector.joblib"
WIN = 10.0

def cmd_fit(a):
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    man = {(r["clip_id"], r["family"]): r for r in csv.DictReader(open(H.OUT + "/manifest.csv", newline="", encoding="utf-8"))}
    z = np.load(H.PROF)
    rows, X = [], []
    for cid, fam, x in zip(z["ids"], z["fams"], z["X"]):
        m = man.get((str(cid), str(fam)))
        if m:
            rows.append(m); X.append(x)
    X = np.stack(X); y = np.array([int(r["label"]) for r in rows])
    sel = lambda s, fams: np.array([r["split_pool"] == s and r["family"] in fams for r in rows])
    tr, va = sel("train", ("real", "a1", "a2")), sel("val", ("real", "a1", "a2"))
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(X[tr], y[tr])
    sc = clf.decision_function(X)
    vr = np.array([r["split_pool"] == "val" and r["family"] == "real" for r in rows])
    thr = float(np.percentile(sc[vr], 95))                   # 5 % of REAL validation clips are flagged at this threshold
    joblib.dump({"clf": clf, "thr": thr}, MODEL)
    print("val AUC real vs A1+A2: %.3f | threshold (5%% false alarms on real validation clips): %.3f" % (H.auc(y[va], sc[va]), thr))
    te = lambda fams: np.array([r["split_pool"] == "test" and r["family"] in fams for r in rows])
    print("on the TEST split at this threshold:  real flagged (false alarms) %.3f" % (sc[te(("real",))] > thr).mean(), end="")
    for fam in ("a1", "a2", "a3"):
        m = te((fam,))
        if m.any():
            print(" | %s detected %.3f" % (fam.upper(), (sc[m] > thr).mean()), end="")
    print("\nsaved", MODEL)

def media_len(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], stdout=subprocess.PIPE, universal_newlines=True)
    return float(r.stdout.strip() or 0)

def read_window(path, t0, sec):
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.2f" % t0, "-t", "%.2f" % (sec + 0.3), "-i", path, "-an", "-vf", "fps=%d,scale=%d:%d" % (C.FPS, C.W, C.H),
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    n = C.W * C.H * 3
    fr = [np.frombuffer(p[i:i + n], dtype=np.uint8).reshape(C.H, C.W, 3) for i in range(0, len(p) - n + 1, n)]
    return fr[:int(sec * C.FPS)]

def read_audio(path, t0, sec):
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.2f" % t0, "-t", "%.2f" % sec, "-i", path, "-vn", "-ac", "1", "-ar", str(P.SR), "-f", "s16le", "-"],
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    return np.frombuffer(p, dtype=np.int16)

def window_profile(frames, audio16):
    """frames: list of RGB frames (25 fps); audio16: int16 mono 16 kHz. Returns (profile, face_rate) or (None, reason)"""
    if len(frames) < 50 or len(audio16) < P.SR * 2:
        return None, "too short"
    P.detector()                                              # face finder first, then PyTorch (the order that works on the cluster)
    m, torch = P.net()
    crops, rate = P.face_crops(frames)
    if crops is None or len(crops) < 30 or rate < 0.5:
        return None, "no face in %.0f%% of the frames" % (100 * rate)
    import python_speech_features
    im = torch.from_numpy(np.transpose(crops, (3, 0, 1, 2))[None].astype(np.float32))
    nl = im.shape[2] - 5; lo = []
    with torch.no_grad():
        for i in range(0, nl, 16):
            lo.append(m.forward_lip(torch.cat([im[:, :, j:j + 5] for j in range(i, min(nl, i + 16))], 0)))
    lf = torch.cat(lo)
    mf = python_speech_features.mfcc(audio16, P.SR)
    n = min(len(lf), int(len(audio16) // 640) - 5)
    cc = torch.from_numpy(mf.T[None, None].astype(np.float32)); ao = []
    with torch.no_grad():
        for i in range(0, n, 16):
            ao.append(m.forward_aud(torch.cat([cc[:, :, :, j * 4:j * 4 + 20] for j in range(i, min(n, i + 16))], 0)))
    return H.prof_from(lf, torch.cat(ao)), rate

def judge(path, model, max_windows=12):
    dur = media_len(path)
    starts = [t for t in np.arange(0, max(dur - WIN * 0.6, 0.1), WIN)][:max_windows]
    res = []
    for t0 in starts:
        prof, info = window_profile(read_window(path, t0, WIN), read_audio(path, t0, WIN))
        if prof is None:
            res.append({"t": float(t0), "note": info}); continue
        s = float(model["clf"].decision_function(prof[None])[0])
        res.append({"t": float(t0), "score": s, "flag": bool(s > model["thr"]), "face": round(info, 2)})
    ok = [r for r in res if "score" in r]
    if not ok:
        return {"video": path, "verdict": "CANNOT JUDGE (no usable speaking face / audio)", "windows": res}
    frac = float(np.mean([r["flag"] for r in ok]))
    v = "LIKELY FAKE: audio does not match the lips" if frac >= 0.5 else "LIKELY REAL: audio matches the lips"
    return {"video": path, "verdict": v, "windows_flagged": "%d of %d" % (sum(r["flag"] for r in ok), len(ok)),
            "mean_score": round(float(np.mean([r["score"] for r in ok])), 3), "threshold": round(model["thr"], 3), "windows": res}

def cmd_detect(a):
    import joblib
    model = joblib.load(MODEL)
    for v in a.videos:
        r = judge(v, model, a.max_windows)
        print("\n%s\n  VERDICT: %s" % (v, r["verdict"]))
        if "mean_score" in r:
            print("  windows flagged: %s | mean score %.3f (threshold %.3f; higher = more likely fake)" % (r["windows_flagged"], r["mean_score"], r["threshold"]))
        for w in r["windows"]:
            print("   t=%5.1fs  %s" % (w["t"], ("score %.3f %s" % (w["score"], "FLAG" if w["flag"] else "ok")) if "score" in w else "skipped: " + w["note"]))

def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("fit")
    p = sp.add_parser("detect"); p.add_argument("videos", nargs="+"); p.add_argument("--max-windows", type=int, default=12)
    a = ap.parse_args()
    {"fit": cmd_fit, "detect": cmd_detect}[a.cmd](a)

if __name__ == "__main__":
    main()
