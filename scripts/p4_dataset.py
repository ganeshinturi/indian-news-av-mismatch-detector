#!/usr/bin/env python
"""P4 select -> cut -> fakes -> qa. Builds the dataset from the mining results. The PICTURE is never changed: every
fake family shares the very same video file as its real clip; only the audio file differs.
  python p4_dataset.py select --target 2500      choose clips (all gates), balance channels, assign splits
  python p4_dataset.py cut    --workers 46       cut the silent 10 s videos and the 12 s loudness-matched source audio
  python p4_dataset.py fakes                     real / A1 / A2 / A3 audio files (FLAC) and dataset/manifest.csv
  python p4_dataset.py qa                        counts, audio-level and silence checks, a clip list for manual review
Fake families:  A1 = speech of another clip (same video if possible, else same channel)
                A2 = the clip's own audio shifted by 0.1..1.0 s (cut from the source, no padding)
                A3 = speech of another channel (diagnostic, never for training)
Nothing is deleted by this script."""
import os, sys, csv, json, glob, random, argparse, subprocess, wave, collections
from multiprocessing import Pool
import numpy as np
import idd2_config as C

SR = 16000
MINE = C.ROOT + "/mine"
SUF = ("_" + os.environ["IDD2_TAG"]) if os.environ.get("IDD2_TAG") else ""     # IDD2_TAG=full -> dataset_full/ , selected_full.csv
OUT = C.ROOT + "/dataset" + SUF
SEL = C.META + "/selected" + SUF + ".csv"
SHIFTS = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
LANGS = ["telugu", "hindi", "tamil", "malayalam"]

def run(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

def info_map():
    m = {}
    p = C.META + "/candidates.csv"
    if os.path.exists(p):
        for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
            m[r["video_id"]] = r["channel"]
    return m

# ------------------------------------------------------------------ select
def cmd_select(a):
    chan = info_map()
    rng = random.Random(2026)
    rows_out, funnel_all = [], {}
    for lang in LANGS:
        code = C.LANG_CODE[lang]
        wins = []
        for f in sorted(glob.glob("%s/%s/*.json" % (MINE, lang))):
            d = json.load(open(f))
            if d.get("status") != "ok":
                continue
            vid = os.path.basename(d["file"]).rsplit("_", 1)[0]
            for w in d["windows"]:
                w = dict(w); w.update(lang=lang, file=d["file"], video_id=vid, channel=chan.get(vid, "?"))
                wins.append(w)
        if not wins:
            continue
        fun = collections.OrderedDict()
        fun["windows measured"] = len(wins)
        ok = [w for w in wins if "r_best" in w and "lid" in w];            fun["have timing and language results"] = len(ok)
        ok = [w for w in ok if w["face_h"] >= a.min_face_h];               fun["face large enough (>= %.0f%%)" % (100 * a.min_face_h)] = len(ok)
        ok = [w for w in ok if w["yaw_max"] <= a.max_yaw];                 fun["not a side view"] = len(ok)
        ok = [w for w in ok if w["speech"] >= a.min_speech];               fun["speech >= %.0f%% of the clip" % (100 * a.min_speech)] = len(ok)
        ok = [w for w in ok if w.get("face25_frac", 0) >= a.min_face25];   fun["face in >= %.0f%% of frames" % (100 * a.min_face25)] = len(ok)
        ok = [w for w in ok if w.get("mouth_std", 0) >= a.min_mouth];      fun["mouth moves (std >= %.4f)" % a.min_mouth] = len(ok)
        ok = [w for w in ok if w["lid"]["top"] == code and w["lid"]["p"] >= a.min_lid]; fun["language heard = %s (p >= %.2f)" % (code, a.min_lid)] = len(ok)
        lags = [w["lag"] for w in ok if w["r_best"] >= a.r_min]
        med = float(np.median(lags)) if lags else 0.0
        ok = [w for w in ok if w["r_best"] >= a.r_min and abs(w["lag"] - med) <= a.lag_tol]
        fun["lips in step with audio (r >= %.2f, lag within %d of typical %+.0f)" % (a.r_min, a.lag_tol, med)] = len(ok)
        funnel_all[lang] = fun
        # keep the best windows per video, then balance channels
        byv = collections.defaultdict(list)
        for w in ok:
            byv[w["video_id"]].append(w)
        cand = []
        for v, ws in byv.items():
            ws.sort(key=lambda w: -w["r_best"])
            for rank, w in enumerate(ws[:a.cap]):
                w["rank"] = rank; cand.append(w)
        fun["after cap of %d per video" % a.cap] = len(cand)
        bych = collections.defaultdict(list)
        for w in cand:
            bych[w["channel"]].append(w)
        chans = sorted(bych, key=lambda c: len(bych[c]))
        remaining, quota = a.target, {}
        maxc = int(a.max_share * a.target)
        for i, c in enumerate(chans):
            q = min(len(bych[c]), maxc, int(round(remaining / (len(chans) - i))))
            quota[c] = q; remaining -= q
        chosen = []
        for c in chans:
            ws = sorted(bych[c], key=lambda w: (w["rank"], -w["r_best"]))
            chosen += ws[:quota[c]]
        fun["selected (target %d)" % a.target] = len(chosen)
        # splits by SOURCE VIDEO: pooled 70/10/20; held-out channel is test in the second protocol
        vids = sorted({w["video_id"] for w in chosen}); rng.shuffle(vids)
        pool = {}
        for i, v in enumerate(vids):
            x = i / max(1, len(vids))
            pool[v] = "train" if x < 0.7 else "val" if x < 0.8 else "test"
        cnt = collections.Counter(w["channel"] for w in chosen)
        big = [c for c in cnt if cnt[c] >= 0.10 * len(chosen)] or list(cnt)
        held = sorted(big)[rng.randrange(len(big))]
        cvid = {}
        for i, v in enumerate(vids):
            cvid[v] = "train" if (i % 8) else "val"
        for w in sorted(chosen, key=lambda w: (w["channel"], w["video_id"], w["t_clip"])):
            # permanent id: language, source video, start time (0.1 s). It never changes when the selection changes.
            rows_out.append({"clip_id": "%s_%s_%05d" % (lang[:3], w["video_id"], int(round(w["t_clip"] * 10))), "lang": lang, "channel": w["channel"], "video_id": w["video_id"],
                             "raw_file": w["file"], "t_clip": w["t_clip"], "split_pool": pool[w["video_id"]],
                             "split_chan": "test" if w["channel"] == held else cvid[w["video_id"]], "heldout_channel": int(w["channel"] == held),
                             "face_h": w["face_h"], "speech": w["speech"], "r_best": w["r_best"], "lag": w["lag"],
                             "mouth_std": w["mouth_std"], "lid_p": w["lid"]["p"]})
    cols = ["clip_id", "lang", "channel", "video_id", "raw_file", "t_clip", "split_pool", "split_chan", "heldout_channel",
            "face_h", "speech", "r_best", "lag", "mouth_std", "lid_p"]
    os.makedirs(C.META, exist_ok=True)
    with open(SEL, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows_out)
    for lang, fun in funnel_all.items():
        print("\n=== %s: how many windows survive each check" % lang.upper())
        for k, v in fun.items():
            print("  %-70s %6d" % (k, v))
        sub = [r for r in rows_out if r["lang"] == lang]
        print("  channels:", dict(collections.Counter(r["channel"] for r in sub)))
        print("  split_pool:", dict(collections.Counter(r["split_pool"] for r in sub)), "| split_chan:", dict(collections.Counter(r["split_chan"] for r in sub)))
    print("\nselected clips:", len(rows_out), "->", SEL)

# ------------------------------------------------------------------ cut
def norm_audio(x):
    hop = SR // 40
    n = len(x) // hop
    if n < 4:
        return x
    rms = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    speech = rms > 0.25 * np.percentile(rms, 90)
    level = float(np.sqrt((rms[speech] ** 2).mean())) if speech.any() else float(rms.mean())
    gain = min(10.0, 0.06 / (level + 1e-6))          # same speech level for every clip, at most +20 dB
    return np.clip(x * gain, -0.99, 0.99).astype(np.float32)

def write_wav(path, x):
    w = wave.open(path, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((x * 32767).astype(np.int16).tobytes()); w.close()

def cut_one(args):
    r, clip, pad = args
    lang, cid = r["lang"], r["clip_id"]
    vdir, adir = "%s/video/%s" % (OUT, lang), "%s/audio_src/%s" % (OUT, lang)
    os.makedirs(vdir, exist_ok=True); os.makedirs(adir, exist_ok=True)
    vpath, apath = "%s/%s.mp4" % (vdir, cid), "%s/%s.wav" % (adir, cid)
    if os.path.exists(vpath) and os.path.exists(apath):
        return cid, "skip"
    t = float(r["t_clip"])
    tmp = vpath + ".part.mp4"
    p = run(["ffmpeg", "-y", "-v", "error", "-ss", "%.3f" % t, "-i", r["raw_file"], "-t", "%g" % clip, "-an",
             "-vf", "fps=%d,scale=%d:%d" % (C.FPS, C.W, C.H), "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
             "-pix_fmt", "yuv420p", tmp])
    if p.returncode != 0:
        return cid, "video failed: " + p.stderr.decode()[-120:]
    os.replace(tmp, vpath)
    p = run(["ffmpeg", "-v", "error", "-ss", "%.3f" % max(0.0, t - pad), "-t", "%g" % (clip + 2 * pad), "-i", r["raw_file"],
             "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"])
    x = np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if len(x) < SR * (clip + 2 * pad) - 200:
        return cid, "audio too short"
    write_wav(apath, norm_audio(x[:int(SR * (clip + 2 * pad))]))
    return cid, "ok"

def cmd_cut(a):
    rows = list(csv.DictReader(open(SEL, newline="", encoding="utf-8")))
    if a.limit:
        rows = rows[:a.limit]
    bad = 0
    with Pool(a.workers) as p:
        for i, (cid, st) in enumerate(p.imap_unordered(cut_one, [(r, a.clip_sec, a.pad_sec) for r in rows], chunksize=4), 1):
            if st not in ("ok", "skip"):
                bad += 1; print("FAIL", cid, st, flush=True)
            if i % 500 == 0:
                print("  cut %d/%d" % (i, len(rows)), flush=True)
    print("finished cutting: %d clips, failed %d" % (len(rows), bad))

# ------------------------------------------------------------------ fakes
def read_wav(path):
    w = wave.open(path); x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0; w.close()
    return x

def save_audio(path, x):
    try:
        import soundfile as sf
        sf.write(path, x, SR, format="FLAC", subtype="PCM_16")
    except ImportError:
        write_wav(path.replace(".flac", ".wav"), x)

def cmd_fakes(a):
    rng = random.Random(2027)
    rows = [r for r in csv.DictReader(open(SEL, newline="", encoding="utf-8"))
            if os.path.exists("%s/audio_src/%s/%s.wav" % (OUT, r["lang"], r["clip_id"]))]
    by_id = {r["clip_id"]: r for r in rows}
    clip, pad = a.clip_sec, a.pad_sec
    n, pn = int(SR * clip), int(SR * pad)
    man = []
    for r in rows:
        lang, cid = r["lang"], r["clip_id"]
        same_split = [q for q in rows if q["lang"] == lang and q["clip_id"] != cid and q["split_pool"] == r["split_pool"] and q["split_chan"] == r["split_chan"]]
        a1 = [q for q in same_split if q["video_id"] == r["video_id"]] or [q for q in same_split if q["channel"] == r["channel"] and q["video_id"] != r["video_id"]]
        a3 = [q for q in same_split if q["channel"] != r["channel"]]
        src = read_wav("%s/audio_src/%s/%s.wav" % (OUT, lang, cid))
        shift = rng.choice(SHIFTS) * rng.choice([-1, 1])
        fams = {"real": (src[pn:pn + n], cid, 0.0)}
        s0 = int(round(shift * SR))
        fams["a2"] = (src[pn - s0:pn - s0 + n], cid, shift)          # shift > 0: audio heard later than the lips
        if a1:
            q = rng.choice(a1); fams["a1"] = (read_wav("%s/audio_src/%s/%s.wav" % (OUT, lang, q["clip_id"]))[pn:pn + n], q["clip_id"], 0.0)
        if a3:
            q = rng.choice(a3); fams["a3"] = (read_wav("%s/audio_src/%s/%s.wav" % (OUT, lang, q["clip_id"]))[pn:pn + n], q["clip_id"], 0.0)
        os.makedirs("%s/audio/%s" % (OUT, lang), exist_ok=True)
        for fam, (x, partner, sh) in fams.items():
            if len(x) != n:
                continue
            ext = "flac"
            path = "%s/audio/%s/%s_%s.%s" % (OUT, lang, cid, fam, ext)
            save_audio(path, x)
            if not os.path.exists(path):
                path = path.replace(".flac", ".wav")
            man.append({"clip_id": cid, "family": fam, "label": 0 if fam == "real" else 1, "diagnostic": int(fam == "a3"),
                        "lang": lang, "channel": r["channel"], "video_id": r["video_id"],
                        "video_path": "%s/video/%s/%s.mp4" % (OUT, lang, cid), "audio_path": path,
                        "audio_from_clip": partner, "audio_from_same_video": int(by_id[partner]["video_id"] == r["video_id"]),
                        "audio_from_same_channel": int(by_id[partner]["channel"] == r["channel"]), "shift_s": round(sh, 3),
                        "split_pool": r["split_pool"], "split_chan": r["split_chan"], "heldout_channel": r["heldout_channel"]})
    cols = list(man[0].keys())
    with open(OUT + "/manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(man)
    print("manifest rows:", len(man), "->", OUT + "/manifest.csv")
    print(dict(collections.Counter((m["lang"], m["family"]) for m in man)))

# ------------------------------------------------------------------ qa
def cmd_qa(a):
    man = list(csv.DictReader(open(OUT + "/manifest.csv", newline="", encoding="utf-8")))
    print("clips:", len({(m["lang"], m["clip_id"]) for m in man}), "| files:", len(man))
    for lang in LANGS:
        sub = [m for m in man if m["lang"] == lang]
        if not sub:
            continue
        print("\n=== %s" % lang.upper())
        print("  real clips per channel:", dict(collections.Counter(m["channel"] for m in sub if m["family"] == "real")))
        print("  real clips per split_pool:", dict(collections.Counter(m["split_pool"] for m in sub if m["family"] == "real")),
              "| per split_chan:", dict(collections.Counter(m["split_chan"] for m in sub if m["family"] == "real")))
        print("  audio shortcut check (family: speech level, first-0.5 s energy, n)")
        for fam in ["real", "a1", "a2", "a3"]:
            fs = [m for m in sub if m["family"] == fam][:300]
            lv, lead = [], []
            for m in fs:
                try:
                    import soundfile as sf
                    x, _ = sf.read(m["audio_path"], dtype="float32")
                except Exception:
                    continue
                lv.append(float(np.sqrt((x ** 2).mean()))); lead.append(float(np.sqrt((x[:SR // 2] ** 2).mean())))
            if lv:
                print("    %-5s rms %.4f +- %.4f | lead %.4f +- %.4f | n %d" % (fam, np.mean(lv), np.std(lv), np.mean(lead), np.std(lead), len(lv)))
        for fam in ["a1", "a3"]:
            fs = [m for m in sub if m["family"] == fam]
            if fs:
                print("    %s partner is the same video for %.0f%%, same channel for %.0f%%" % (fam, 100 * np.mean([int(m["audio_from_same_video"]) for m in fs]), 100 * np.mean([int(m["audio_from_same_channel"]) for m in fs])))
    rng = random.Random(5)
    with open(C.META + "/manual_review" + SUF + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["lang", "clip_id", "channel", "video_path", "speaker_on_screen_speaking_this_language_live (yes/no)"])
        for lang in LANGS:
            real = [m for m in man if m["lang"] == lang and m["family"] == "real"]
            for m in rng.sample(real, min(50, len(real))):
                w.writerow([lang, m["clip_id"], m["channel"], m["video_path"], ""])
    print("\nmanual review list (50 per language) ->", C.META + "/manual_review" + SUF + ".csv")

def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("select")
    s.add_argument("--target", type=int, default=C.TARGET_PER_LANG); s.add_argument("--cap", type=int, default=C.MAX_CLIPS_PER_VIDEO)
    s.add_argument("--max-share", type=float, default=0.40); s.add_argument("--min-face-h", type=float, default=0.14)
    s.add_argument("--max-yaw", type=float, default=0.35); s.add_argument("--min-speech", type=float, default=0.70)
    s.add_argument("--min-face25", type=float, default=0.90); s.add_argument("--min-mouth", type=float, default=0.003)
    s.add_argument("--min-lid", type=float, default=0.50); s.add_argument("--r-min", type=float, default=0.25)
    s.add_argument("--lag-tol", type=int, default=4)
    c = sp.add_parser("cut"); c.add_argument("--workers", type=int, default=8); c.add_argument("--limit", type=int, default=0)
    c.add_argument("--clip-sec", type=float, default=C.CLIP_SEC); c.add_argument("--pad-sec", type=float, default=C.PAD_SEC)
    f = sp.add_parser("fakes"); f.add_argument("--clip-sec", type=float, default=C.CLIP_SEC); f.add_argument("--pad-sec", type=float, default=C.PAD_SEC)
    sp.add_parser("qa")
    a = ap.parse_args()
    {"select": cmd_select, "cut": cmd_cut, "fakes": cmd_fakes, "qa": cmd_qa}[a.cmd](a)

if __name__ == "__main__":
    main()
