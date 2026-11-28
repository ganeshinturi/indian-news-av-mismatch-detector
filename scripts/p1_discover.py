#!/usr/bin/env python
"""P1: list recent uploads of every channel, check the handles, filter, write meta/candidates.csv.
Metadata only, nothing is downloaded.   python p1_discover.py --per-channel 300 --workers 8"""
import os, sys, csv, argparse, subprocess, re
from concurrent.futures import ThreadPoolExecutor
import idd2_config as C

def list_channel(job):
    import time
    lang, handle, label, depth = job
    cmd = C.ytdlp_cmd() + ["--skip-download", "--no-warnings", "--flat-playlist", "--playlist-end", str(depth),
                           "--print", "%(id)s|||%(duration)s|||%(title)s", "https://www.youtube.com/%s/videos" % handle]
    rows, st = [], "no output"
    for attempt in range(4):                       # retry: connection errors are usually temporary
        try:
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900)
        except subprocess.TimeoutExpired:
            rows, st = [], "timeout"
            time.sleep(10 * (attempt + 1))
            continue
        rows = []
        for line in r.stdout.decode("utf-8", "replace").splitlines():
            p = line.split("|||", 2)
            if len(p) == 3:
                rows.append(p)
        if rows:
            return job, rows, "ok"
        err = r.stderr.decode("utf-8", "replace").strip().splitlines()
        st = err[-1][:120] if err else "no output"
        time.sleep(10 * (attempt + 1))
    return job, rows, st

def norm(t):
    return re.sub(r"\W+", " ", t.lower()).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-channel", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lang", default="")
    ap.add_argument("--handles", default="", help="only these handles, comma separated, e.g. @News18India,@ThanthiTV")
    a = ap.parse_args()
    only = [h.strip().lower() for h in a.handles.split(",") if h.strip()]
    os.makedirs(C.META, exist_ok=True)
    jobs = [(l, h, n, a.per_channel * 3) for l, chs in C.CHANNELS.items() if (not a.lang or l == a.lang) for h, n in chs
            if (not only or h.lower() in only)]
    cand, status = [], []
    with ThreadPoolExecutor(a.workers) as ex:
        for job, rows, st in ex.map(list_channel, jobs):
            lang, handle, label, _ = job
            seen, kept, skipped = set(), 0, 0
            for vid, dur, title in rows:
                try:
                    d = float(dur)
                except ValueError:
                    skipped += 1          # live, premiere or unknown length
                    continue
                tl = title.lower()
                key = norm(title)
                if vid in seen or key in seen or not (C.MIN_DUR <= d <= C.MAX_DUR) or any(w in tl for w in C.BAD_WORDS):
                    skipped += 1
                    continue
                seen.add(vid); seen.add(key)
                if kept < a.per_channel:
                    cand.append({"lang": lang, "channel": label, "handle": handle, "video_id": vid, "duration": int(d), "title": title})
                    kept += 1
            status.append({"lang": lang, "channel": label, "handle": handle, "status": st, "listed": len(rows), "kept": kept})
            print("%-9s %-22s %-8s listed %4d kept %4d" % (lang, label, st[:8], len(rows), kept), flush=True)
    cand_cols = ["lang", "channel", "handle", "video_id", "duration", "title"]
    stat_cols = ["lang", "channel", "handle", "status", "listed", "kept"]
    done = {(j[0], j[1].lower()) for j in jobs}
    def merged(path, new_rows, cols):
        old = []
        if os.path.exists(path):
            with open(path, newline="", encoding="utf-8") as f:
                old = [r for r in csv.DictReader(f) if (r["lang"], r["handle"].lower()) not in done]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader(); w.writerows(old + new_rows)
        return len(old) + len(new_rows)
    n = merged(C.META + "/candidates.csv", cand, cand_cols)
    merged(C.META + "/channel_status.csv", status, stat_cols)
    print("candidates in file now:", n, "->", C.META + "/candidates.csv")
    bad = [s for s in status if s["status"] != "ok" or s["kept"] < 50]
    if bad:
        print("CHECK THESE CHANNELS:", [(s["lang"], s["handle"], s["status"], s["kept"]) for s in bad])

if __name__ == "__main__":
    main()
