#!/usr/bin/env python
"""Stops the work for each language once it has enough clips. Run it in the background (see autopilot.sh).
For every language, every few minutes it counts the clips that pass the quality checks (same checks as the selection step,
at most 6 per video) and then:
  - projected clips (clips x downloaded files / mined files) >= target x margin x 1.15  ->  stops the DOWNLOADER of that language
  - clips available now                         >= target x margin                      ->  writes ~/idd2/DONE_<language>
                                                    (the mining loop skips that language from then on)
margin 1.10 keeps 10% spare for the stricter lips-in-step check that is applied at the end.
It never deletes anything; use  purge_raw.py  afterwards."""
import os, re, sys, csv, json, glob, time, argparse, subprocess, collections
import idd2_config as C

LANGS = ["telugu", "hindi", "tamil", "malayalam"]
PAT = re.compile(r"^[A-Za-z0-9_-]{11}_\d+\.mp4$")

def downloaded_ok():
    n = collections.Counter()
    p = C.META + "/download_state.csv"
    if os.path.exists(p):
        for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
            if r["status"] == "ok":
                n[r["lang"]] += 1
    return n

def count(lang, a, dl_ok):
    """returns (clips available now, estimated clips when every downloaded file is processed, mined files, language-checked windowed files)
    The estimate uses only files whose language check is finished, so that files still waiting for it cannot bias it."""
    code = C.LANG_CODE[lang]
    per_video = collections.defaultdict(int)
    mined = windowed = done = 0
    for f in glob.glob("%s/mine/%s/*.json" % (C.ROOT, lang)):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if d.get("status") != "ok":
            continue
        mined += 1
        wins = d.get("windows", [])
        if not any(w.get("speech", 0) >= 0.5 for w in wins):
            continue                       # no window that needs a language check
        windowed += 1
        if not all(("lid" in w) or w.get("speech", 0) < 0.5 for w in wins):
            continue                       # language check still pending for this file
        done += 1
        vid = os.path.basename(f)[:-5].rsplit("_", 1)[0]
        for w in wins:
            if "lid" not in w or "r_best" not in w:
                continue
            if (w["face_h"] >= a.min_face_h and w["yaw_max"] <= a.max_yaw and w["speech"] >= a.min_speech
                    and w.get("face25_frac", 0) >= a.min_face25 and w.get("mouth_std", 0) >= a.min_mouth
                    and w["lid"]["top"] == code and w["lid"]["p"] >= a.min_lid):
                per_video[vid] += 1
    clips = sum(min(v, a.cap) for v in per_video.values())
    est = (clips / done) * (windowed / mined) * dl_ok[lang] if (done and mined) else 0
    return clips, est, mined, done

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=C.TARGET_PER_LANG)
    ap.add_argument("--margin", type=float, default=1.10)
    ap.add_argument("--every", type=int, default=300, help="seconds between checks")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--min-face-h", type=float, default=0.14); ap.add_argument("--max-yaw", type=float, default=0.35)
    ap.add_argument("--min-speech", type=float, default=0.70); ap.add_argument("--min-face25", type=float, default=0.90)
    ap.add_argument("--min-mouth", type=float, default=0.003); ap.add_argument("--min-lid", type=float, default=0.50)
    ap.add_argument("--cap", type=int, default=C.MAX_CLIPS_PER_VIDEO)
    a = ap.parse_args()
    goal = a.target * a.margin
    while True:
        line = []
        dl = downloaded_ok()
        for lang in LANGS:
            done, dls = "%s/DONE_%s" % (C.ROOT, lang), "%s/DLSTOP_%s" % (C.ROOT, lang)
            clips, proj, mined, ldone = count(lang, a, dl)
            raw = dl[lang]
            state = "DONE" if os.path.exists(done) else ""
            if not state and clips >= goal:
                open(done, "w").write("%d clips at %s\n" % (clips, time.strftime("%H:%M")))
                state = "DONE (enough clips)"
            if not os.path.exists(dls) and (state or (mined >= 0.3 * raw and ldone >= 100 and proj >= goal * 1.15)):
                subprocess.run(["pkill", "-u", os.environ.get("USER", "puppala"), "-f", "p2_download.py --lang %s" % lang])
                open(dls, "w").write("downloader stopped at %s\n" % time.strftime("%H:%M"))
                state = (state + " ") + "downloads stopped"
            elif os.path.exists(dls) and not state:
                state = "downloads stopped"
            line.append("%s: %d/%d clips | %d mined, %d lang-checked, of %d downloaded -> est. %d %s" % (lang, clips, int(goal), mined, ldone, raw, proj, state))
        print(time.strftime("%H:%M"), " | ".join(line), flush=True)
        if a.once or all(os.path.exists("%s/DONE_%s" % (C.ROOT, l)) for l in LANGS):
            break
        time.sleep(a.every)
    print("AUTOPILOT_FINISHED")

if __name__ == "__main__":
    main()
