#!/usr/bin/env python
"""Checks that everything we started has ended properly, and whether the dataset can be built now.  python audit.py
Reads only, changes nothing.  'python audit.py --ready' prints nothing but the reason and exits 0 only when the build can start."""
import os, re, sys, csv, glob, json, hashlib, subprocess, collections
import idd2_config as C

PAT = re.compile(r"^[A-Za-z0-9_-]{11}_\d+\.mp4$")
LANGS = ["telugu", "hindi", "tamil", "malayalam"]
HOME = os.path.expanduser("~")
def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()

def procs():
    out = sh("ps -u $(whoami) -o cmd").splitlines()
    kinds = collections.OrderedDict([("downloader", "p2_download.py"), ("mining", "p3_mine.py"), ("language check", "p3b_lid.py"),
                                     ("SyncNet", "p6_syncnet.py"), ("dataset build", "p4_dataset.py|p5_prep.py|p7_final.py|finish_dataset"),
                                     ("rclone upload", "rclone"), ("controller", "autopilot.py"), ("training", "p5_train.py")])
    cnt = {k: sum(1 for l in out if re.search(v, l) and "grep" not in l and "audit.py" not in l) for k, v in kinds.items()}
    return cnt, out

def pending(lang):
    raw = [os.path.splitext(os.path.basename(f))[0] for f in glob.glob("%s/%s/*.mp4" % (C.RAW, lang)) if PAT.match(os.path.basename(f))]
    unmined = sum(1 for s in raw if not os.path.exists("%s/mine/%s/%s.json" % (C.ROOT, lang, s)))
    lid_pending = status_bad = mined = windowed = 0
    for f in glob.glob("%s/mine/%s/*.json" % (C.ROOT, lang)):
        try:
            d = json.load(open(f))
        except Exception:
            status_bad += 1; continue
        if d.get("status") != "ok":
            continue
        mined += 1
        wins = d.get("windows", [])
        if any(w.get("speech", 0) >= 0.5 for w in wins):
            windowed += 1
            if not all(("lid" in w) or w.get("speech", 0) < 0.5 for w in wins):
                lid_pending += 1
    return {"raw": len(raw), "unmined": unmined, "lid_pending": lid_pending, "mined_ok": mined, "windowed": windowed, "bad_json": status_bad}

def ready(tol=5):
    why = []
    cnt, _ = procs()
    if cnt["downloader"]:
        why.append("downloads still running (%d)" % cnt["downloader"])
    for l in LANGS:
        if os.path.exists("%s/DONE_%s" % (C.ROOT, l)):
            continue
        p = pending(l)
        if p["unmined"] > tol:
            why.append("%s: %d raw files not mined yet" % (l, p["unmined"]))
        if p["lid_pending"] > tol:
            why.append("%s: %d files waiting for the language check" % (l, p["lid_pending"]))
    return why

def main():
    if "--ready" in sys.argv:
        w = ready()
        print("; ".join(w) if w else "READY")
        sys.exit(1 if w else 0)
    print("=== 1. settings in use: clip %.0f s, audio margin %.0f s, source videos from %d s, whole-file download up to %d s" % (C.CLIP_SEC, C.PAD_SEC, C.MIN_DUR, C.FULL_MAX))
    print("\n=== 2. disk"); print(sh("df -h /home | tail -1"))
    print("   our folders:", sh("du -sh %s/raw %s/dataset %s/mine 2>/dev/null | tr '\\n' ' '" % (C.ROOT, C.ROOT, C.ROOT)))
    cnt, out = procs()
    print("\n=== 3. programs still running (anything that should have ended is a warning)")
    for k, v in cnt.items():
        print("   %-15s %d%s" % (k, v, "   <-- still working" if v else ""))
    print("\n=== 4. downloads")
    st = collections.defaultdict(collections.Counter)
    p = C.META + "/download_state.csv"
    if os.path.exists(p):
        for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
            st[r["lang"]][r["status"]] += 1
    for l in LANGS:
        flags = [n for n in ("DONE_" + l, "DLSTOP_" + l) if os.path.exists("%s/%s" % (C.ROOT, n))]
        last = sh("tail -n 1 %s/dl_%s.log 2>/dev/null | cut -c1-90" % (HOME, l))
        print("   %-10s ok %5d | fail %2d | gone %2d | flags: %-22s | last log line: %s" % (l, st[l]["ok"], st[l]["fail"], st[l]["gone"], ",".join(flags) or "none", last))
    print("\n=== 5. mining and language check (what is left to do)")
    print("   %-10s %9s %9s %12s %11s %9s" % ("language", "raw files", "unmined", "lang-pending", "mined ok", "bad json"))
    for l in LANGS:
        p = pending(l)
        note = "   (marked DONE: left over is ignored)" if os.path.exists("%s/DONE_%s" % (C.ROOT, l)) else ""
        print("   %-10s %9d %9d %12d %11d %9d%s" % (l, p["raw"], p["unmined"], p["lid_pending"], p["mined_ok"], p["bad_json"], note))
    print("\n=== 6. pilot dataset and its results")
    man = C.ROOT + "/dataset/manifest.csv"
    if os.path.exists(man):
        n = collections.Counter(r["family"] for r in csv.DictReader(open(man, newline="", encoding="utf-8")))
        print("   manifest files:", dict(n), "| lip crops:", sh("find %s/dataset/lips -name '*.npy' | wc -l" % C.ROOT))
    for f in ("dataset/syncnet/scores.csv", "dataset/syncnet/metrics_pool.json"):
        print("   %-40s %s" % (f, "present" if os.path.exists("%s/%s" % (C.ROOT, f)) else "MISSING"))
    print("   training runs:", sh("ls %s/runs 2>/dev/null | tr '\\n' ' '" % C.ROOT))
    print("\n=== 7. uploads and logs")
    for name, mark in (("backup_proof.out", "BACKUP_DONE"), ("share_results.out", "SHARE_DONE"), ("p6.log", "ALL_DONE"), ("p6b.log", "ALL_DONE")):
        f = "%s/%s" % (HOME, name)
        ok = os.path.exists(f) and mark in open(f, errors="ignore").read()
        print("   %-20s %s" % (name, "finished (%s)" % mark if ok else ("not finished" if os.path.exists(f) else "not found")))
    print("   chunk cache still on disk:", "YES" if os.path.exists(HOME + "/lip_sync_detector/processed_chunks_cache") else "no (deleted)")
    print("\n=== 8. script versions (checksum of the files the build will use)")
    for f in ("p4_dataset.py", "p5_prep.py", "p5_train.py", "p6_syncnet.py", "p7_final.py", "idd2_config.py"):
        pth = "%s/%s" % (HOME, f)
        print("   %-16s %s" % (f, hashlib.md5(open(pth, "rb").read()).hexdigest() if os.path.exists(pth) else "MISSING"))
    why = ready()
    print("\n=== 9. verdict:", "READY to build the final dataset" if not why else "NOT READY yet: " + "; ".join(why))

if __name__ == "__main__":
    main()
