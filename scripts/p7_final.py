#!/usr/bin/env python
"""P7: final choice of the clips. Keeps the real clips that SyncNet finds well in sync, then picks the target number per language
with balanced channels, and assigns the train / validation / test splits.   python p7_final.py [--target 2500]
Reads  meta/selected_full.csv (candidates)  and  dataset_full/syncnet/real_scores.csv ;  writes the final list to meta/selected_full.csv
(the candidate list is kept as meta/selected_full_candidates.csv).  Nothing else is touched."""
import os, sys, csv, random, shutil, argparse, collections
import numpy as np
import idd2_config as C

SUF = ("_" + os.environ["IDD2_TAG"]) if os.environ.get("IDD2_TAG") else ""
SEL = C.META + "/selected" + SUF + ".csv"
CAND = C.META + "/selected" + SUF + "_candidates.csv"
SCORES = C.ROOT + "/dataset" + SUF + "/syncnet/real_scores.csv"
LANGS = ["telugu", "hindi", "tamil", "malayalam"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=C.TARGET_PER_LANG)
    ap.add_argument("--conf-min", type=float, default=3.0, help="SyncNet confidence a real clip must reach")
    ap.add_argument("--off-max", type=int, default=6, help="largest offset (frames) from the typical offset")
    ap.add_argument("--max-share", type=float, default=0.40, help="largest share of one channel in a language")
    a = ap.parse_args()
    if not os.path.exists(CAND):
        shutil.copy(SEL, CAND)                          # first run: keep the candidate list
    cand = list(csv.DictReader(open(CAND, newline="", encoding="utf-8")))
    sc = {r["clip_id"]: r for r in csv.DictReader(open(SCORES, newline=""))}
    rng = random.Random(2026)
    base = float(np.median([int(sc[c["clip_id"]]["offset"]) for c in cand if c["clip_id"] in sc and float(sc[c["clip_id"]]["conf"]) >= a.conf_min] or [0]))
    print("typical SyncNet offset of well-synced real clips: %+.0f frames | rule: confidence >= %.1f and offset within %d frames of that" % (base, a.conf_min, a.off_max))
    out, summary = [], []
    for lang in LANGS:
        rows = [c for c in cand if c["lang"] == lang]
        scored = [c for c in rows if c["clip_id"] in sc]
        good = [c for c in scored if float(sc[c["clip_id"]]["conf"]) >= a.conf_min and abs(int(sc[c["clip_id"]]["offset"]) - base) <= a.off_max]
        bych = collections.defaultdict(list)
        for c in good:
            c = dict(c); c["sync_conf"] = sc[c["clip_id"]]["conf"]; c["sync_offset"] = sc[c["clip_id"]]["offset"]
            bych[c["channel"]].append(c)
        weak_by = collections.Counter(c["channel"] for c in scored) 
        chans = sorted(bych, key=lambda k: len(bych[k]))
        remaining, quota, maxc = a.target, {}, int(a.max_share * a.target)
        for i, ch in enumerate(chans):
            q = min(len(bych[ch]), maxc, int(round(remaining / (len(chans) - i))))
            quota[ch] = q; remaining -= q
        # a second pass hands out what the capped channels could not take
        for ch in chans:
            if remaining <= 0:
                break
            extra = min(len(bych[ch]) - quota[ch], maxc - quota[ch], remaining)
            if extra > 0:
                quota[ch] += extra; remaining -= extra
        chosen = []
        for ch in chans:
            ws = sorted(bych[ch], key=lambda c: (int(c.get("rank", 0)) if str(c.get("rank", "")).isdigit() else 0, -float(c["sync_conf"])))
            chosen += ws[:quota[ch]]
        # splits by SOURCE VIDEO: pooled 70/10/20 by clip count; one channel held out for the channel test
        vids = sorted({c["video_id"] for c in chosen}); rng.shuffle(vids)
        per = collections.Counter(c["video_id"] for c in chosen)
        pool, run, total = {}, 0, len(chosen)
        for v in vids:
            x = run / max(1, total); pool[v] = "train" if x < 0.7 else "val" if x < 0.8 else "test"; run += per[v]
        cnt = collections.Counter(c["channel"] for c in chosen)
        big = [k for k in cnt if cnt[k] >= 0.10 * len(chosen)] or list(cnt)
        held = sorted(big)[rng.randrange(len(big))] if big else ""
        cvid = {v: ("train" if i % 8 else "val") for i, v in enumerate(vids)}
        for c in sorted(chosen, key=lambda c: (c["channel"], c["video_id"], float(c["t_clip"]))):
            c["split_pool"] = pool[c["video_id"]]
            c["split_chan"] = "test" if c["channel"] == held else cvid[c["video_id"]]
            c["heldout_channel"] = int(c["channel"] == held)
            out.append(c)
        summary.append((lang, len(rows), len(scored), len(good), len(chosen), held, dict(cnt)))
    cols = list(out[0].keys()) if out else []
    for c in out:
        for k in c:
            if k not in cols:
                cols.append(k)
    with open(SEL, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(out)
    print("\n%-10s %10s %8s %12s %8s   held-out channel" % ("language", "candidates", "scored", "in sync", "chosen"))
    for lang, nc, ns, ng, nch, held, cnt in summary:
        print("%-10s %10d %8d %12d %8d   %s%s" % (lang, nc, ns, ng, nch, held, "" if nch >= a.target else "   <-- SHORT of %d: needs more clips from this language" % a.target))
        print("           channels:", cnt)
        sub = [c for c in out if c["lang"] == lang]
        print("           splits: pool %s | channel %s" % (dict(collections.Counter(c["split_pool"] for c in sub)), dict(collections.Counter(c["split_chan"] for c in sub))))
    print("\nfinal clips: %d -> %s" % (len(out), SEL))

if __name__ == "__main__":
    main()
