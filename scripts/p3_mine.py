#!/usr/bin/env python
"""P3: find clip-worthy stretches in the downloaded raw files and measure them. Nothing is deleted or cut here.
  python p3_mine.py --lang telugu --workers 46 [--shard 0 --nshards 1] [--limit 20]
Per raw file it writes mine/<lang>/<name>.json with every candidate window and its measurements:
  face (count, size, side view, centre), no camera cut, speech ratio, mouth movement,
  and the lip/audio timing (mouth opening against the audio loudness curve).
Thresholds are applied later (p4_select.py), so they can be tuned without repeating this work."""
import os, sys, json, time, argparse, subprocess, glob, hashlib
import numpy as np
import idd2_config as C

SR = 16000
SCAN_FPS = 5
MINE = C.ROOT + "/mine"
# MediaPipe FaceMesh landmark numbers
NOSE, EYE_L, EYE_R, LIP_U, LIP_D, MOUTH_L, MOUTH_R, FOREHEAD, CHIN = 1, 33, 263, 13, 14, 61, 291, 10, 152

def run(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)

def probe(path):
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate,codec_name",
             "-show_entries", "format=duration", "-of", "json", path])
    try:
        d = json.loads(r.stdout.decode())
        s = d["streams"][0]
        n, m = s["r_frame_rate"].split("/")
        return {"w": int(s["width"]), "h": int(s["height"]), "fps": float(n) / float(m), "codec": s["codec_name"],
                "dur": float(d["format"]["duration"])}
    except Exception:
        return None

def read_audio(path):
    r = run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"])
    if r.returncode != 0 or not r.stdout:
        return None
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0

def frames(path, t0, dur, fps, w, h):
    """decoded RGB frames at a fixed rate, straight from ffmpeg"""
    cmd = ["ffmpeg", "-v", "error", "-ss", "%.3f" % t0, "-t", "%.3f" % dur, "-i", path, "-an",
           "-vf", "fps=%g,scale=%d:%d" % (fps, w, h), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = w * h * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close(); p.kill(); p.wait()

_state = {}
def tools(vad_mode):
    if "mp" not in _state:
        import cv2, mediapipe as mp
        cv2.setNumThreads(1)
        _state["cv2"], _state["mp"] = cv2, mp
        if vad_mode == "silero":
            import torch
            torch.set_num_threads(1)
            model, utils = torch.hub.load(repo_or_dir=os.environ.get("SILERO_PATH", "/home/puppala/lip_sync_detector/offline_models/silero-vad-master"),
                                          model="silero_vad", source="local", force_reload=False)
            _state["vad"] = (torch, model, utils[0])
    return _state

def detectors():
    if "det" not in _state:
        mp = _state["mp"]
        # full-range face detector: finds faces down to about 10% of the frame height (FaceMesh alone misses them)
        _state["det"] = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
        _state["mesh"] = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=False,
                                                         min_detection_confidence=0.4)
    return _state["det"], _state["mesh"]

def detect_faces(frame):
    """all faces, largest first: height, centre, side-view proxy, score, and the box in pixels"""
    det, _ = detectors()
    H, W = frame.shape[:2]
    out = []
    for d in (det.process(frame).detections or []):
        bb = d.location_data.relative_bounding_box
        kp = d.location_data.relative_keypoints          # right eye, left eye, nose tip, mouth, right ear, left ear
        eye = abs(kp[0].x - kp[1].x) + 1e-6
        yaw = (kp[2].x - (kp[0].x + kp[1].x) / 2) / eye
        out.append({"h": float(bb.height), "w": float(bb.width), "cx": float(bb.xmin + bb.width / 2),
                    "cy": float(bb.ymin + bb.height / 2), "yaw": float(yaw), "score": float(d.score[0])})
    out.sort(key=lambda f: -f["h"] * f["w"])
    return out

def mouth_opening(frame, f):
    """mouth opening / face height, measured on a crop around the detected face"""
    _, fmesh = detectors()
    H, W = frame.shape[:2]
    side = int(1.5 * f["h"] * H)
    cx, cy = int(f["cx"] * W), int(f["cy"] * H)
    x1, y1 = max(0, cx - side // 2), max(0, cy - side // 2)
    x2, y2 = min(W, cx + side // 2), min(H, cy + side // 2)
    if x2 - x1 < 24 or y2 - y1 < 24:
        return None
    crop = _state["cv2"].resize(frame[y1:y2, x1:x2], (192, 192))
    res = fmesh.process(crop)
    if not res.multi_face_landmarks:
        return None
    L = res.multi_face_landmarks[0].landmark
    ys = np.array([p.y for p in L])
    return float(abs(L[LIP_D].y - L[LIP_U].y) / (ys.max() - ys.min() + 1e-6))

def speech_ratio(seg, vad_mode):
    if len(seg) < SR // 2:
        return 0.0
    if vad_mode == "silero":
        torch, model, get_ts = _state["vad"]
        ts = get_ts(torch.from_numpy(seg), model, sampling_rate=SR)
        return float(sum(t["end"] - t["start"] for t in ts) / len(seg))
    w = SR // 10; n = len(seg) // w
    rms = np.sqrt((seg[:n * w].reshape(n, w) ** 2).mean(axis=1))
    ref = np.percentile(rms, 90)
    return float(((rms > 0.25 * ref) & (rms > 0.005)).mean())

def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-8)

def detrend(x, k=25):
    ker = np.ones(k) / k
    return x - np.convolve(np.pad(x, (k // 2, k - 1 - k // 2), mode="edge"), ker, mode="valid")

def timing(ap, audio, fps=25, max_lag=10):
    """correlation between mouth opening and audio loudness, for audio shifted by -10..+10 frames"""
    hop = SR // fps
    n = min(len(ap), len(audio) // hop)
    if n < fps * 2:
        return None
    env = np.sqrt((audio[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    e = zscore(detrend(np.log(env + 1e-4)))
    m = zscore(detrend(np.asarray(ap[:n], dtype=np.float64)))
    best = (0, -2.0); r0 = 0.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = m[:n - lag], e[lag:]
        else:
            a, b = m[-lag:], e[:n + lag]
        r = float(np.corrcoef(a, b)[0, 1]) if len(a) > 10 else 0.0
        if lag == 0:
            r0 = r
        if r > best[1]:
            best = (lag, r)
    return {"lag": best[0], "r_best": round(best[1], 3), "r0": round(r0, 3)}

def mine_file(args):
    path, lang, a = args
    stem = os.path.splitext(os.path.basename(path))[0]
    outdir = "%s/%s" % (MINE, lang); os.makedirs(outdir, exist_ok=True)
    out = "%s/%s.json" % (outdir, stem)
    if os.path.exists(out) and not a.redo:
        return stem, "skip", 0
    res = {"file": path, "lang": lang, "windows": []}
    t0 = time.time()
    try:
        info = probe(path)
        if not info:
            res["status"] = "no probe"
        elif abs(info["w"] / info["h"] - 16 / 9) > 0.03 or info["h"] < 340:
            res["status"], res["probe"] = "not 16:9 360p", info
        else:
            res["probe"] = info
            res["status"] = "ok"
            _mine(path, info, res, a)
    except Exception as e:
        res["status"] = "error: %s" % str(e)[:150]
    res["seconds"] = round(time.time() - t0, 1)
    tmp = out + ".tmp"
    json.dump(res, open(tmp, "w")); os.replace(tmp, out)
    return stem, res["status"], len(res["windows"])

def _mine(path, info, res, a):
    T = tools(a.vad)
    cv2 = T["cv2"]
    W, H = C.W, C.H
    audio = read_audio(path)
    if audio is None:
        res["status"] = "no audio"; return
    clip, pad = a.clip_sec, a.pad_sec
    win = clip + 2 * pad
    dt = 1.0 / SCAN_FPS
    # 1) coarse scan at 5 frames per second, full-range face detector
    detectors()
    feats, cut, prev_hist, prev_cx = [], [], None, None
    for fr in frames(path, 0, info["dur"], SCAN_FPS, W, H):
        fl = detect_faces(fr)
        f = None
        if fl:
            f = dict(fl[0])
            f["n"] = 1 + sum(1 for o in fl[1:] if o["score"] >= 0.6 and o["h"] >= 0.5 * fl[0]["h"])   # a second, comparable face
        hist = cv2.calcHist([cv2.cvtColor(cv2.resize(fr, (80, 45)), cv2.COLOR_RGB2HSV)], [0, 1], None, [8, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        c = prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) < 0.55
        if f and prev_cx is not None and abs(f["cx"] - prev_cx) > 0.15:
            c = True
        prev_hist = hist; prev_cx = f["cx"] if f else prev_cx
        feats.append(f); cut.append(c)
    N = len(feats)
    def ok(f):
        return bool(f and f["n"] == 1 and f["h"] >= a.min_face_h and abs(f["yaw"]) <= a.max_yaw and 0.15 < f["cx"] < 0.85)
    def why(f):
        if f is None: return "no_face"
        if f["n"] != 1: return "multi_face"
        if f["h"] < a.min_face_h: return "small_face"
        if abs(f["yaw"]) > a.max_yaw: return "side_view"
        if not (0.15 < f["cx"] < 0.85): return "off_centre"
        return "ok"
    valid = np.array([ok(f) for f in feats]); cuts = np.array(cut)
    reasons = {}
    for f in feats:
        k = why(f); reasons[k] = reasons.get(k, 0) + 1
    n = int(round((clip + 2 * pad) / (1.0 / SCAN_FPS))); step = SCAN_FPS; dt = 1.0 / SCAN_FPS
    res["scan"] = {"samples": N, "valid_frac": round(float(valid.mean()), 3) if N else 0, "cuts": int(cuts.sum()),
                   "reasons": reasons, "fps": SCAN_FPS, "detector": "full-range",
                   "valid_bits": "".join("1" if v else "0" for v in valid), "cut_bits": "".join("1" if c else "0" for c in cuts),
                   # per sample, for tuning thresholds later: face height %, side-view x100, centre %, faces, (-1 = no face)
                   "h": [int(round(100 * f["h"])) if f else -1 for f in feats],
                   "yaw": [int(round(100 * f["yaw"])) if f else 0 for f in feats],
                   "cx": [int(round(100 * f["cx"])) if f else -1 for f in feats],
                   "nf": [f["n"] if f else 0 for f in feats]}
    # 2) candidate windows: no camera cut, face valid in >= 95% of samples
    cands, s = [], 0
    while s + n <= N:
        if not cuts[s + 1:s + n].any() and valid[s:s + n].mean() >= a.min_valid_frac:
            cands.append(s); s += n + step
        else:
            s += step
    # 3) measure each candidate window
    for s in cands[:a.max_windows]:
        t_win = s * dt
        cs = t_win + pad
        w = {"t_win": round(t_win, 2), "t_clip": round(cs, 2)}
        fs = [f for f in feats[s:s + n] if f]
        w["face_h"] = round(float(np.mean([f["h"] for f in fs])), 3)
        w["yaw_max"] = round(float(max(abs(f["yaw"]) for f in fs)), 3)
        seg_a = audio[int(cs * SR):int((cs + clip) * SR)]
        w["speech"] = round(speech_ratio(seg_a, a.vad), 3)
        if w["speech"] >= a.pre_speech:
            ap, okn, last = [], 0, None
            for fr in frames(path, cs, clip, 25, W, H):
                fl = detect_faces(fr)
                if fl:
                    last = fl[0]
                m = mouth_opening(fr, last) if last else None
                if m is None:
                    ap.append(np.nan)
                else:
                    ap.append(m); okn += 1
            ap = np.array(ap)
            w["face25_frac"] = round(okn / max(1, len(ap)), 3)
            if okn >= 0.8 * len(ap):
                idx = np.arange(len(ap)); good = ~np.isnan(ap)
                ap = np.interp(idx, idx[good], ap[good])
                w["mouth_std"] = round(float(ap.std()), 4)
                t = timing(ap, seg_a)
                if t:
                    w.update(t)
        res["windows"].append(w)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--vad", default="silero", choices=["silero", "energy"])
    ap.add_argument("--clip-sec", type=float, default=C.CLIP_SEC)
    ap.add_argument("--pad-sec", type=float, default=C.PAD_SEC)
    ap.add_argument("--min-face-h", type=float, default=0.12)
    ap.add_argument("--max-yaw", type=float, default=0.35)
    ap.add_argument("--min-valid-frac", type=float, default=0.95)
    ap.add_argument("--pre-speech", type=float, default=0.5)
    ap.add_argument("--max-windows", type=int, default=12)
    ap.add_argument("--redo", action="store_true", help="measure again even if a result file exists (it is overwritten)")
    a = ap.parse_args()
    import re
    done_name = re.compile(r"^[A-Za-z0-9_-]{11}_\d+\.mp4$")      # <video id>_<section>.mp4 ; skips half-finished download files
    files = sorted(f for f in glob.glob("%s/%s/*.mp4" % (C.RAW, a.lang)) if done_name.match(os.path.basename(f)))
    files = [f for f in files if int(hashlib.md5(f.encode()).hexdigest(), 16) % a.nshards == a.shard]
    if a.limit:
        files = files[:a.limit]
    print("raw files for this shard:", len(files), flush=True)
    from multiprocessing import Pool
    cnt, nw, t0 = {}, 0, time.time()
    with Pool(a.workers) as p:
        for i, (stem, st, k) in enumerate(p.imap_unordered(mine_file, [(f, a.lang, a) for f in files], chunksize=1), 1):
            cnt[st[:20]] = cnt.get(st[:20], 0) + 1; nw += k
            if i % 20 == 0 or i == len(files):
                print("  %d/%d files, %d windows, %.0f s" % (i, len(files), nw, time.time() - t0), flush=True)
    print("finished:", cnt, "| windows found:", nw)

if __name__ == "__main__":
    main()
