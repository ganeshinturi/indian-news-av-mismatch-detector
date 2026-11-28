#!/usr/bin/env python
"""P6: pretrained SyncNet (Chung & Zisserman, Oxford; MIT-licensed code) as a ZERO-TRAINING lip-sync detector and as a check
that the real clips are in sync.   python p6_syncnet.py feats|score|report
  feats   one face-crop video per clip -> SyncNet lip features        dataset/syncnet/lip/<lang>/<clip>.npy  (fp16)
  score   for every clip and audio version: audio features, then the sync OFFSET (frames, 25 fps) and CONFIDENCE  -> dataset/syncnet/scores.csv
  report  detection results on the TEST split, with the combiner fitted on the VALIDATION split only
Real in-sync speech gives offset near the typical value with HIGH confidence; shifted audio (A2) moves the offset; wrong speech (A1, A3) lowers the confidence.
Needs ~/syncnet/SyncNetModel.py and ~/syncnet/syncnet_v2.model (see setup_syncnet.sh) and python_speech_features."""
import os, sys, csv, json, time, argparse, subprocess, collections
import numpy as np
import idd2_config as C

OUT = C.ROOT + "/dataset" + (("_" + os.environ["IDD2_TAG"]) if os.environ.get("IDD2_TAG") else "")
SN_DIR = os.environ.get("SYNCNET_DIR", "/home/puppala/syncnet")
SR = 16000
S_ = {}

def net():
    if "net" not in S_:
        import torch
        torch.set_num_threads(1)
        sys.path.insert(0, SN_DIR)
        from SyncNetModel import S
        m = S(num_layers_in_fc_layers=1024)
        sd = torch.load(SN_DIR + "/syncnet_v2.model", map_location="cpu", weights_only=True)
        own = m.state_dict()
        for k, v in sd.items():
            own[k].copy_(v)
        S_["net"] = m.eval(); S_["torch"] = torch
    return S_["net"], S_["torch"]

def detector():
    if "det" not in S_:
        import cv2, mediapipe as mp
        cv2.setNumThreads(1)
        S_["cv2"] = cv2
        S_["det"] = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
    return S_["det"], S_["cv2"]

def read_frames(path, clip):
    for attempt in range(4):
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-t", "%g" % (clip + 0.5), "-i", path, "-an", "-vf", "fps=%d,scale=%d:%d" % (C.FPS, C.W, C.H),
                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        n = C.W * C.H * 3; out = []
        while True:
            b = p.stdout.read(n)
            if len(b) < n:
                break
            out.append(np.frombuffer(b, dtype=np.uint8).reshape(C.H, C.W, 3))
        p.stdout.close(); p.wait()
        if len(out) >= 10:
            break
        time.sleep(3 * (attempt + 1))              # ffmpeg sometimes fails to start when the machine is busy: wait and try again
    return out[:int(clip * C.FPS)]

def smooth(x, k=5):
    x = np.asarray(x, dtype=np.float64); idx = np.arange(len(x)); g = ~np.isnan(x)
    if g.sum() == 0:
        return None
    x = np.interp(idx, idx[g], x[g]); ker = np.ones(k) / k
    return np.convolve(np.pad(x, (k // 2, k - 1 - k // 2), mode="edge"), ker, mode="valid")

def face_crops(frames):
    """224x224 BGR face crops by the SyncNet recipe (crop scale 0.4)"""
    det, cv2 = detector()
    cx, cy, bs = [], [], []
    for im in frames:
        d = det.process(im).detections
        if d:
            d = max(d, key=lambda z: z.location_data.relative_bounding_box.height * z.location_data.relative_bounding_box.width)
            b = d.location_data.relative_bounding_box
            cx.append((b.xmin + b.width / 2) * C.W); cy.append((b.ymin + b.height / 2) * C.H); bs.append(max(b.width * C.W, b.height * C.H) / 2)
        else:
            cx.append(np.nan); cy.append(np.nan); bs.append(np.nan)
    rate = float(np.mean(~np.isnan(cx)))
    cx, cy, bs = smooth(cx), smooth(cy), smooth(bs)
    if cx is None:
        return None, 0.0
    cs = 0.4; out = []
    for im, x, y, s in zip(frames, cx, cy, bs):
        bsi = int(s * (1 + 2 * cs))
        fr = np.pad(im, ((bsi, bsi), (bsi, bsi), (0, 0)), "constant", constant_values=110)
        my, mx = y + bsi, x + bsi
        face = fr[int(my - s):int(my + s * (1 + 2 * cs)), int(mx - s * (1 + cs)):int(mx + s * (1 + cs))]
        out.append(cv2.cvtColor(cv2.resize(face, (224, 224)), cv2.COLOR_RGB2BGR))
    return np.stack(out), rate

def lip_one(args):
    try:
        return lip_one_(args)
    except Exception as e:
        return args[1], "error: %s" % str(e)[:100], 0.0

def lip_one_(args):
    lang, cid, clip = args
    path = "%s/video/%s/%s.mp4" % (OUT, lang, cid); op = "%s/syncnet/lip/%s/%s.npy" % (OUT, lang, cid)
    if os.path.exists(op):
        return cid, "skip", 1.0
    detector()                      # face finder first, then PyTorch: this order is the one that works on the cluster
    m, torch = net()
    frames = read_frames(path, clip)
    crops, rate = face_crops(frames)
    if crops is None or len(crops) < 10:
        return cid, "no face (frames read: %d)" % len(frames), 0.0
    im = torch.from_numpy(np.transpose(crops, (3, 0, 1, 2))[None].astype(np.float32))
    n = im.shape[2] - 5; out = []
    with torch.no_grad():
        for i in range(0, n, 16):
            out.append(m.forward_lip(torch.cat([im[:, :, j:j + 5] for j in range(i, min(n, i + 16))], 0)))
    os.makedirs(os.path.dirname(op), exist_ok=True)
    np.save(op + ".tmp.npy", torch.cat(out).numpy().astype(np.float16)); os.replace(op + ".tmp.npy", op)
    return cid, "ok", rate

def offset_conf(lf, af, vshift):
    torch = S_["torch"]
    n = min(len(lf), len(af)); lf, af = lf[:n], af[:n]
    p = torch.nn.functional.pad(af, (0, 0, vshift, vshift)); w = 2 * vshift + 1
    d = torch.stack([torch.nn.functional.pairwise_distance(lf[[i]].repeat(w, 1), p[i:i + w]) for i in range(n)], 1)
    md = d.mean(1); mn, idx = md.min(0)
    return int(vshift - idx), float(md.median() - mn), float(mn)

def score_one(args):
    try:
        return score_one_(args)
    except Exception as e:
        return {"error": "%s %s: %s" % (args[0]["clip_id"], args[0]["family"], str(e)[:80])}

def score_one_(args):
    r, vshift = args
    m, torch = net()
    lp = "%s/syncnet/lip/%s/%s.npy" % (OUT, r["lang"], r["clip_id"])
    if not os.path.exists(lp):
        return None
    import soundfile as sf, python_speech_features
    a, _ = sf.read(r["audio_path"], dtype="float32")
    mf = python_speech_features.mfcc((np.clip(a, -1, 1) * 32767).astype(np.int16), SR)
    lf = torch.from_numpy(np.load(lp).astype(np.float32))
    n = min(len(lf), int(len(a) // 640) - 5)
    cc = torch.from_numpy(mf.T[None, None].astype(np.float32)); out = []
    with torch.no_grad():
        for i in range(0, n, 16):
            out.append(m.forward_aud(torch.cat([cc[:, :, :, j * 4:j * 4 + 20] for j in range(i, min(n, i + 16))], 0)))
    off, conf, mind = offset_conf(lf, torch.cat(out), vshift)
    return {"clip_id": r["clip_id"], "family": r["family"], "offset": off, "conf": round(conf, 4), "mindist": round(mind, 4)}

def cmd_feats(a):
    seen, jobs = set(), []
    for r in csv.DictReader(open(OUT + "/manifest.csv", newline="", encoding="utf-8")):
        k = (r["lang"], r["clip_id"])
        if k not in seen:
            seen.add(k); jobs.append((r["lang"], r["clip_id"], a.clip_sec))
    if a.limit:
        jobs = jobs[:a.limit]
    from multiprocessing import Pool
    bad = 0
    with Pool(a.workers) as p:
        for i, (cid, st, rate) in enumerate(p.imap_unordered(lip_one, jobs, chunksize=2), 1):
            if st not in ("ok", "skip"):
                bad += 1; print("FAIL", cid, st, flush=True)
            if i % 100 == 0:
                print("  %d/%d" % (i, len(jobs)), flush=True)
    print("finished lip features: %d clips, failed %d" % (len(jobs), bad))
    if bad:
        print("NOTE: run the same command again, it only redoes the failed clips")

def cmd_score(a):
    rows = list(csv.DictReader(open(OUT + "/manifest.csv", newline="", encoding="utf-8")))
    if a.limit:
        rows = rows[:a.limit]
    from multiprocessing import Pool
    res = []
    with Pool(a.workers) as p:
        for i, x in enumerate(p.imap(score_one, [(r, a.vshift) for r in rows], chunksize=8), 1):
            if x and "error" in x:
                print("SCORE ERROR", x["error"], flush=True)
            elif x:
                res.append(x)
            if i % 400 == 0:
                print("  %d/%d" % (i, len(rows)), flush=True)
    os.makedirs(OUT + "/syncnet", exist_ok=True)
    with open(OUT + "/syncnet/scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "family", "offset", "conf", "mindist"]); w.writeheader(); w.writerows(res)
    print("finished scoring: %d files -> %s" % (len(res), OUT + "/syncnet/scores.csv"))


SELP = C.META + "/selected" + (("_" + os.environ["IDD2_TAG"]) if os.environ.get("IDD2_TAG") else "") + ".csv"

def real_one(args):
    try:
        return real_one_(args)
    except Exception as e:
        return {"clip_id": args[0]["clip_id"], "error": "error: %s" % str(e)[:80]}

def real_one_(args):
    r, sec, pad, vshift = args
    detector()                     # face finder first, then PyTorch (the order that works on the cluster)
    m, torch = net()
    cid, lang = r["clip_id"], r["lang"]
    frames = read_frames("%s/video/%s/%s.mp4" % (OUT, lang, cid), sec)
    crops, rate = face_crops(frames)
    if crops is None or len(crops) < 10:
        return {"clip_id": cid, "error": "no face (frames read: %d)" % len(frames)}
    im = torch.from_numpy(np.transpose(crops, (3, 0, 1, 2))[None].astype(np.float32))
    n = im.shape[2] - 5; lo = []
    with torch.no_grad():
        for i in range(0, n, 16):
            lo.append(m.forward_lip(torch.cat([im[:, :, j:j + 5] for j in range(i, min(n, i + 16))], 0)))
        lf = torch.cat(lo)
        import soundfile as sf, python_speech_features
        a, _ = sf.read("%s/audio_src/%s/%s.wav" % (OUT, lang, cid), start=int(pad * SR), frames=int(sec * SR), dtype="float32")
        mf = python_speech_features.mfcc((np.clip(a, -1, 1) * 32767).astype(np.int16), SR)
        na = min(len(lf), int(len(a) // 640) - 5)
        cc = torch.from_numpy(mf.T[None, None].astype(np.float32)); ao = []
        for i in range(0, na, 16):
            ao.append(m.forward_aud(torch.cat([cc[:, :, :, j * 4:j * 4 + 20] for j in range(i, min(na, i + 16))], 0)))
    off, conf, mind = offset_conf(lf, torch.cat(ao), vshift)
    return {"clip_id": cid, "offset": off, "conf": round(conf, 4), "mindist": round(mind, 4)}

def cmd_real(a):
    sel = list(csv.DictReader(open(SELP, newline="", encoding="utf-8")))
    out = OUT + "/syncnet/real_scores.csv"
    os.makedirs(OUT + "/syncnet", exist_ok=True)
    done = set()
    if os.path.exists(out):
        done = {r["clip_id"] for r in csv.DictReader(open(out, newline=""))}
    todo = [r for r in sel if r["clip_id"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    print("candidate clips: %d | already scored: %d | to do: %d" % (len(sel), len(done), len(todo)), flush=True)
    from multiprocessing import Pool
    new = not os.path.exists(out); bad = 0
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "offset", "conf", "mindist"])
        if new:
            w.writeheader()
        with Pool(a.workers) as p:
            for i, x in enumerate(p.imap_unordered(real_one, [(r, a.sec, a.pad_sec, a.vshift) for r in todo], chunksize=2), 1):
                if "error" in x:
                    bad += 1; print("FAIL", x["clip_id"], x["error"], flush=True)
                else:
                    w.writerow(x)
                if i % 100 == 0:
                    f.flush(); print("  %d/%d" % (i, len(todo)), flush=True)
    print("finished real-clip scoring: %d scored, failed %d%s" % (len(todo) - bad, bad, "  (run the same command again to redo the failed ones)" if bad else ""))

def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    if len(set(y.tolist())) < 2:
        return float("nan")
    order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    n1 = (y == 1).sum(); n0 = (y == 0).sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def cmd_report(a):
    man = {(r["clip_id"], r["family"]): r for r in csv.DictReader(open(OUT + "/manifest.csv", newline="", encoding="utf-8"))}
    sc = list(csv.DictReader(open(OUT + "/syncnet/scores.csv", newline="")))
    col = "split_pool" if a.protocol == "pool" else "split_chan"
    rows = []
    for s in sc:
        m = man.get((s["clip_id"], s["family"]))
        if m:
            rows.append({**m, "offset": int(s["offset"]), "conf": float(s["conf"])})
    tr = [r for r in rows if r[col] == "train" and r["family"] == "real"]
    base = float(np.median([r["offset"] for r in tr])) if tr else 0.0
    print("typical offset of real training clips: %+.0f frames (this is the sync baseline of the model)" % base)
    def feat(r):
        return [r["conf"], abs(r["offset"] - base)]
    va = [r for r in rows if r[col] == "val" and r["family"] in ("real", "a1", "a2")]
    te = [r for r in rows if r[col] == "test"]
    from sklearn.linear_model import LogisticRegression
    X = np.array([feat(r) for r in va]); y = np.array([int(r["label"]) for r in va])
    clf = LogisticRegression(class_weight="balanced").fit(X, y) if len(set(y.tolist())) > 1 else None
    f = lambda r: float(clf.decision_function([feat(r)])[0]) if clf else -r["conf"]
    real = [r for r in te if r["family"] == "real"]
    def pair(fams):
        fk = [r for r in te if r["family"] in fams]
        return auc([0] * len(real) + [1] * len(fk), [f(r) for r in real] + [f(r) for r in fk]), len(fk)
    m = {"n_real": len(real)}
    m["auc_a1_a2"], m["n_a1_a2"] = pair(("a1", "a2"))
    for fam in ("a1", "a2", "a3"):
        m["auc_" + fam], m["n_" + fam] = pair((fam,))
    rs = np.array([f(r) for r in real]); thr = float(np.percentile(rs, 95)) if len(rs) else 0.0
    for fam in ("a1", "a2", "a3"):
        fs = np.array([f(r) for r in te if r["family"] == fam])
        m["detect_" + fam + "_at_5pct_FA"] = float((fs > thr).mean()) if len(fs) else float("nan")
    sh = collections.defaultdict(list)
    for r in te:
        if r["family"] == "a2":
            sh[abs(float(r["shift_s"]))].append(f(r) > thr)
    m["a2_detect_by_shift"] = {str(k): round(float(np.mean(v)), 3) for k, v in sorted(sh.items())}
    m["real_conf_median"] = float(np.median([r["conf"] for r in real])) if real else None
    m["per_language_auc_a1_a2"] = {}
    for lang in sorted({r["lang"] for r in te}):
        rl = [f(r) for r in te if r["lang"] == lang and r["family"] == "real"]; fl = [f(r) for r in te if r["lang"] == lang and r["family"] in ("a1", "a2")]
        m["per_language_auc_a1_a2"][lang] = auc([0] * len(rl) + [1] * len(fl), rl + fl)
    json.dump(m, open(OUT + "/syncnet/metrics_%s.json" % a.protocol, "w"), indent=1)
    print("\n=== PRETRAINED SYNCNET, zero training (%s split, combiner fitted on validation only) ===" % a.protocol)
    print("AUC real vs A1+A2: %.3f | vs A1: %.3f | vs A2: %.3f | vs A3 (diagnostic): %.3f   (test clips: %d real)" % (m["auc_a1_a2"], m["auc_a1"], m["auc_a2"], m["auc_a3"], m["n_real"]))
    print("detected at 5%% false alarms: A1 %.2f, A2 %.2f, A3 %.2f | A2 by shift: %s" % (m["detect_a1_at_5pct_FA"], m["detect_a2_at_5pct_FA"], m["detect_a3_at_5pct_FA"], m["a2_detect_by_shift"]))
    print("per language AUC:", {k: round(v, 3) for k, v in m["per_language_auc_a1_a2"].items()})

def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("feats", "score"):
        p = sp.add_parser(n); p.add_argument("--workers", type=int, default=8); p.add_argument("--limit", type=int, default=0)
        p.add_argument("--clip-sec", type=float, default=C.CLIP_SEC); p.add_argument("--vshift", type=int, default=15)
    p = sp.add_parser("report"); p.add_argument("--protocol", default="pool", choices=["pool", "chan"])
    p = sp.add_parser("real"); p.add_argument("--workers", type=int, default=8); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--sec", type=float, default=5.0, help="use the first N seconds of each clip"); p.add_argument("--pad-sec", type=float, default=C.PAD_SEC)
    p.add_argument("--vshift", type=int, default=15)
    a = ap.parse_args()
    {"feats": cmd_feats, "score": cmd_score, "report": cmd_report, "real": cmd_real}[a.cmd](a)

if __name__ == "__main__":
    main()
