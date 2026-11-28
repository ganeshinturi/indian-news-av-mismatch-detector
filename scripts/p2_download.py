#!/usr/bin/env python
"""P2: download the first minutes of selected videos (low resolution), in parallel and resumable.
   python p2_download.py --lang telugu --n-videos 60 --workers 4
- picks videos round-robin across channels, so no channel dominates
- retries temporary network errors with waits; failed videos are retried on the next run (3 tries in total)
- if YouTube starts asking 'confirm you are not a bot' it pauses, and stops after a few such answers
- add a cookies file with:  export YTDLP_EXTRA="--cookies /home/puppala/cookies.txt"
Nothing is ever deleted here."""
import os, sys, csv, time, random, argparse, subprocess, threading, shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import idd2_config as C

SCALE = float(os.environ.get("IDD2_SLEEP_SCALE", "1"))      # only used for testing
STATE = C.META + "/download_state.csv"
COLS = ["lang", "channel", "video_id", "section", "status", "bytes", "seconds", "detail"]
MAX_TRIES = 3
lock = threading.Lock()
pause_until = [0.0]
bot_hits = [0]
fmt_hits = [0]
ok_hits = [0]
stop = threading.Event()
MIN_FREE_GB = [300.0]
disk_stop = [False]

def read_state():
    ok, tries = set(), defaultdict(int)
    if os.path.exists(STATE):
        with open(STATE, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["video_id"], r["section"])
                if r["status"] == "ok":
                    ok.add(key)
                elif r["status"] == "gone":
                    if "requested format" not in r.get("detail", "").lower():   # old wrong records are ignored
                        tries[key] += 99
                elif r["status"] == "fail":
                    tries[key] += 1
    return ok, tries

def sections_for(dur, vid, dl, full_max=None):
    """short videos: one whole-file job; long bulletins: two time sections"""
    if dur <= (C.FULL_MAX if full_max is None else full_max):
        return [(0, int(dur))]
    secs = [(0, dl)]
    rng = random.Random(vid)
    start = rng.randint(dl + 60, int(dur - dl - 10))
    secs.append((start, start + dl))
    return secs

def classify(err):
    e = err.lower()
    if "confirm your age" in e or "age-restricted" in e or "inappropriate for some" in e:
        return "gone"            # age-restricted video: needs a login, so we skip it (this is not a bot block)
    if "not a bot" in e or "sign in to confirm" in e:
        return "bot"
    if "requested format is not available" in e:
        return "format"          # YouTube gave no usable stream (client or sign-in problem), not a missing video
    if any(w in e for w in ["video unavailable", "private video", "members-only", "has been removed", "blocked it",
                            "copyright", "account associated"]):
        return "gone"
    return "retry"

def record(rec):
    with lock:
        new = not os.path.exists(STATE)
        with open(STATE, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            if new:
                w.writeheader()
            w.writerow(rec)

def download(job):
    row, k, a, b, dl_dir = job
    vid = row["video_id"]
    out = "%s/%s_%d" % (dl_dir, vid, k)
    t0 = time.time()
    st, det = "fail", ""
    if stop.is_set():
        return None
    if shutil.disk_usage(C.RAW).free < MIN_FREE_GB[0] * 1e9:      # never fill the shared disk
        disk_stop[0] = True; stop.set()
        return None
    time.sleep(random.uniform(0, 2.0) * SCALE)
    whole = (a == 0 and b >= int(row["duration"]))
    cmd = C.ytdlp_cmd() + ["-q", "--no-warnings", "--no-playlist", "--sleep-requests", "1", "-f", C.dl_format(row["lang"]),
                           "--merge-output-format", "mp4"]
    if not whole:
        cmd += ["--download-sections", "*%d-%d" % (a, b)]
    cmd += ["--retries", "3", "--fragment-retries", "3", "--socket-timeout", "30", "--concurrent-fragments", "4",
            "-o", out + ".%(ext)s", "https://www.youtube.com/watch?v=" + vid]
    for attempt in range(3):
        wait = pause_until[0] - time.time()
        if wait > 0:
            time.sleep(wait)
        if stop.is_set():
            return None
        try:
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1200)
            err = r.stderr.decode("utf-8", "replace").strip()
            good = r.returncode == 0 and os.path.exists(out + ".mp4") and os.path.getsize(out + ".mp4") > 100000
            if good:
                st, det = "ok", ""
                with lock:
                    ok_hits[0] += 1
                break
            kind = classify(err)
            det = (err.splitlines()[-1][:150] if err else "no file")
        except subprocess.TimeoutExpired:
            kind, det = "retry", "timeout"
        if kind == "gone":
            st = "gone"
            break
        if kind == "format":
            st = "fail"
            with lock:
                fmt_hits[0] += 1
                if fmt_hits[0] >= 8 and ok_hits[0] == 0:
                    stop.set()
            break
        if kind == "bot":
            st = "bot"
            with lock:
                bot_hits[0] += 1
                pause_until[0] = time.time() + 600 * SCALE      # everybody waits 10 minutes
                if bot_hits[0] >= 3:
                    stop.set()
            break
        time.sleep(8 * (attempt + 1) * SCALE)                    # temporary error: wait, then try again
    size = os.path.getsize(out + ".mp4") if os.path.exists(out + ".mp4") else 0
    rec = {"lang": row["lang"], "channel": row["channel"], "video_id": vid, "section": k, "status": st,
           "bytes": size, "seconds": round(time.time() - t0, 1), "detail": det}
    if st != "bot":                      # a bot answer says nothing about the video: do not count it as a failure
        record(rec)
    return rec

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--n-videos", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dl-seconds", type=int, default=C.DL_SECONDS)
    ap.add_argument("--min-free-gb", type=float, default=300.0, help="stop downloading when the disk has less free space than this")
    ap.add_argument("--min-dur", type=int, default=0, help="skip videos shorter than this many seconds")
    ap.add_argument("--full-max", type=int, default=C.FULL_MAX, help="videos up to this length are downloaded whole")
    ap.add_argument("--channels", default="", help='only these channels, comma separated, e.g. "TV9 Telugu,Sakshi TV"')
    a = ap.parse_args()
    dl_dir = "%s/%s" % (C.RAW, a.lang)
    os.makedirs(dl_dir, exist_ok=True)
    MIN_FREE_GB[0] = a.min_free_gb
    ok, tries = read_state()
    only = [c.strip() for c in a.channels.split(",") if c.strip()]
    by_ch = defaultdict(list)
    with open(C.META + "/candidates.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["lang"] != a.lang or (only and r["channel"] not in only):
                continue
            if int(r["duration"]) < a.min_dur:
                continue
            secs = sections_for(int(r["duration"]), r["video_id"], a.dl_seconds, a.full_max)
            todo = [(k, s, e) for k, (s, e) in enumerate(secs)
                    if (r["video_id"], str(k)) not in ok and tries[(r["video_id"], str(k))] < MAX_TRIES]
            if todo:
                by_ch[r["channel"]].append((r, todo))
    for ch in by_ch:
        random.Random(1).shuffle(by_ch[ch])
    picked = []
    while len(picked) < a.n_videos and any(by_ch.values()):
        for ch in list(by_ch):
            if by_ch[ch] and len(picked) < a.n_videos:
                picked.append(by_ch[ch].pop())
    jobs = [(r, k, s, e, dl_dir) for r, todo in picked for k, s, e in todo]
    print("videos picked:", len(picked), "| sections to fetch:", len(jobs), "| workers:", a.workers, flush=True)
    cnt = defaultdict(int); nbytes = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for i, rec in enumerate(ex.map(download, jobs), 1):
            if rec is None:
                cnt["skipped"] += 1
                continue
            cnt[rec["status"]] += 1
            if rec["status"] == "ok":
                nbytes += rec["bytes"]
            else:
                print(rec["status"].upper(), rec["channel"], rec["video_id"], rec["detail"], flush=True)
            if i % 20 == 0:
                print("  %d/%d done, %.1f MB" % (i, len(jobs), nbytes / 1e6), flush=True)
    print("finished:", dict(cnt), "| %.1f MB" % (nbytes / 1e6))
    if disk_stop[0]:
        print("STOPPED: free disk space fell below %.0f GB. Free some space (purge_raw.py) and run again; finished videos are skipped." % MIN_FREE_GB[0])
    elif stop.is_set() and fmt_hits[0] >= 8 and ok_hits[0] == 0:
        print("STOPPED EARLY: YouTube returned no usable video stream for 8 videos in a row. See the notes in the chat (JavaScript runtime or cookies).")
    elif stop.is_set():
        print("STOPPED EARLY: YouTube asked for a sign-in 3 times. Add a cookies file (see the top of this script) and run again; finished videos are skipped.")

if __name__ == "__main__":
    main()
