#!/usr/bin/env python
"""Frees disk space: deletes raw downloads that mining found useless (no candidate window, or not a usable video).
   python purge_raw.py           dry run: only reports how much it would free
   python purge_raw.py --do-it   deletes those files
Safety rules: only files inside <root>/raw/<language>/ whose mining result exists and says 'ok with zero windows' or
'not 16:9 360p'; never a file listed in any meta/selected*.csv; never a file changed in the last 15 minutes."""
import os, re, sys, csv, json, glob, time, argparse
import idd2_config as C

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--do-it", action="store_true")
    ap.add_argument("--unmined", action="store_true", help="instead: raw files of a language marked DONE that were never mined (surplus)")
    ap.add_argument("--lang", default="", help="only this language")
    a = ap.parse_args()
    keep = set()
    for p in glob.glob(C.META + "/selected*.csv"):
        for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
            keep.add(os.path.realpath(r["raw_file"]))
    pat = re.compile(r"^[A-Za-z0-9_-]{11}_\d+\.mp4$")
    raw_root = os.path.realpath(C.RAW)
    tot = n = 0
    per = {}
    if a.unmined:
        if not a.lang or not os.path.exists("%s/DONE_%s" % (C.ROOT, a.lang)):
            sys.exit("--unmined needs --lang <language> and that language must be marked DONE by autopilot.py (file ~/idd2/DONE_<language>)")
        for path in glob.glob("%s/%s/*.mp4" % (C.RAW, a.lang)):
            path = os.path.realpath(path)
            stem = os.path.splitext(os.path.basename(path))[0]
            if not (path.startswith(raw_root + os.sep) and pat.match(os.path.basename(path))) or path in keep:
                continue
            if os.path.exists("%s/mine/%s/%s.json" % (C.ROOT, a.lang, stem)) or time.time() - os.path.getmtime(path) < 900:
                continue
            sz = os.path.getsize(path)
            if a.do_it:
                os.remove(path)
            tot += sz; n += 1
        print("%s %d never-mined raw files of %s, %.1f GB" % ("DELETED" if a.do_it else "would delete", n, a.lang, tot / 1e9))
        if not a.do_it:
            print("Nothing was deleted. To delete these files run the same command with --do-it")
        return
    for lang in ["telugu", "hindi", "tamil", "malayalam"]:
        if a.lang and lang != a.lang:
            continue
        for jf in glob.glob("%s/mine/%s/*.json" % (C.ROOT, lang)):
            stem = os.path.splitext(os.path.basename(jf))[0]
            path = os.path.realpath("%s/%s/%s.mp4" % (C.RAW, lang, stem))
            if not (path.startswith(raw_root + os.sep) and pat.match(os.path.basename(path)) and os.path.isfile(path)):
                continue
            if path in keep or time.time() - os.path.getmtime(path) < 900:
                continue
            try:
                d = json.load(open(jf))
            except Exception:
                continue
            useless = (d.get("status") == "ok" and not d.get("windows")) or d.get("status") == "not 16:9 360p"
            if not useless:
                continue
            sz = os.path.getsize(path)
            if a.do_it:
                os.remove(path)
            tot += sz; n += 1; per[lang] = per.get(lang, 0) + sz
    print("%s %d raw files, %.1f GB (%s)" % ("DELETED" if a.do_it else "would delete", n, tot / 1e9,
          ", ".join("%s %.1f GB" % (k, v / 1e9) for k, v in per.items())))
    if not a.do_it:
        print("Nothing was deleted. To delete these files run:  python purge_raw.py --do-it")

if __name__ == "__main__":
    main()
