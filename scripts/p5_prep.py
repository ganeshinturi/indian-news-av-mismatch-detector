#!/usr/bin/env python
"""P5a: cut a small lip crop (96x96 grey, 25 fps) from every clip ONCE, so training reads it fast.
  python p5_prep.py --workers 16
Writes dataset/lips/<lang>/<clip_id>.npy  (frames x 96 x 96, uint8). Resumable. Nothing is deleted.
Uses the full-range MediaPipe face detector: the mouth point and the face width give the crop; the crop centre and size
are smoothed over time so the crop does not jitter."""
import os, sys, csv, argparse, subprocess
import numpy as np
import idd2_config as C

OUT = C.ROOT + "/dataset" + (("_" + os.environ["IDD2_TAG"]) if os.environ.get("IDD2_TAG") else "")
S = {}

def tools():
    if "det" not in S:
        import cv2, mediapipe as mp
        cv2.setNumThreads(1)
        S["cv2"] = cv2
        S["det"] = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

def frames(path, fps, w, h, dur):
    cmd = ["ffmpeg", "-v", "error", "-t", "%g" % dur, "-i", path, "-an", "-vf", "fps=%d,scale=%d:%d" % (fps, w, h),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = w * h * 3
    out = []
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        out.append(np.frombuffer(b, dtype=np.uint8).reshape(h, w, 3))
    p.stdout.close(); p.wait()
    return out

def smooth(x, k=5):
    x = np.asarray(x, dtype=np.float64)
    idx = np.arange(len(x)); good = ~np.isnan(x)
    if good.sum() == 0:
        return None
    x = np.interp(idx, idx[good], x[good])
    ker = np.ones(k) / k
    return np.convolve(np.pad(x, (k // 2, k - 1 - k // 2), mode="edge"), ker, mode="valid")

def prep_one(args):
    lang, cid, clip, frac, every = args
    vpath = "%s/video/%s/%s.mp4" % (OUT, lang, cid)
    opath = "%s/lips/%s/%s.npy" % (OUT, lang, cid)
    if os.path.exists(opath):
        return cid, "skip", 1.0
    tools(); cv2 = S["cv2"]
    fr = frames(vpath, C.FPS, C.W, C.H, clip + 0.5)
    if len(fr) < int(clip * C.FPS) - 2:
        return cid, "too few frames", 0.0
    fr = fr[:int(clip * C.FPS)]
    mx, my, fw = [], [], []
    for i0, im in enumerate(fr):
        d = S["det"].process(im).detections if i0 % every == 0 else None      # detect every few frames, interpolate between
        if d:
            d = max(d, key=lambda z: z.location_data.relative_bounding_box.height * z.location_data.relative_bounding_box.width)
            bb = d.location_data.relative_bounding_box; kp = d.location_data.relative_keypoints
            mx.append(kp[3].x * C.W); my.append(kp[3].y * C.H); fw.append(bb.width * C.W)
        else:
            mx.append(np.nan); my.append(np.nan); fw.append(np.nan)
    rate = float(np.sum(~np.isnan(mx)) / max(1, len(range(0, len(fr), every))))
    smx, smy, sfw = smooth(mx), smooth(my), smooth(fw)
    if smx is None:
        return cid, "no face", 0.0
    out = np.zeros((len(fr), 96, 96), dtype=np.uint8)
    for i, im in enumerate(fr):
        side = max(32, int(frac * sfw[i]))
        x1, y1 = int(smx[i] - side / 2), int(smy[i] - side / 2)
        pad = side
        big = cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        crop = big[y1 + pad:y1 + pad + side, x1 + pad:x1 + pad + side]
        out[i] = cv2.cvtColor(cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA if side > 96 else cv2.INTER_CUBIC), cv2.COLOR_RGB2GRAY)
    os.makedirs(os.path.dirname(opath), exist_ok=True)
    np.save(opath + ".tmp.npy", out); os.replace(opath + ".tmp.npy", opath)
    return cid, "ok", rate

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--clip-sec", type=float, default=C.CLIP_SEC)
    ap.add_argument("--crop-frac", type=float, default=0.85, help="crop side as a share of the face width")
    ap.add_argument("--det-every", type=int, default=3, help="run the face detector on every n-th frame")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    seen, jobs = set(), []
    for r in csv.DictReader(open(OUT + "/manifest.csv", newline="", encoding="utf-8")):
        k = (r["lang"], r["clip_id"])
        if k not in seen:
            seen.add(k); jobs.append((r["lang"], r["clip_id"], a.clip_sec, a.crop_frac, a.det_every))
    if a.limit:
        jobs = jobs[:a.limit]
    from multiprocessing import Pool
    bad = 0; low = 0
    with Pool(a.workers) as p:
        for i, (cid, st, rate) in enumerate(p.imap_unordered(prep_one, jobs, chunksize=4), 1):
            if st not in ("ok", "skip"):
                bad += 1; print("FAIL", cid, st, flush=True)
            elif rate < 0.9:
                low += 1
            if i % 200 == 0:
                print("  %d/%d" % (i, len(jobs)), flush=True)
    print("finished lip crops: %d clips, failed %d, face found in <90%% of frames for %d" % (len(jobs), bad, low))

if __name__ == "__main__":
    main()
