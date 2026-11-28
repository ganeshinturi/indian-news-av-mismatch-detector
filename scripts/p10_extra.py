#!/usr/bin/env python
"""P10: extra checks for the paper (CPU, minutes). Nothing is deleted.   IDD2_TAG=full python p10_extra.py <command>
  extra       (1) leave-one-language-out: train on 3 languages, test on the 4th
              (2) 95% confidence intervals (bootstrap over source videos) for the pooled test AUC and for each language
              (3) detection of A2 fakes by shift size, at the 5%-false-alarm threshold
  unfiltered  --per-lang 10 --workers 16   random 10 s windows from RAW (unfiltered) news videos of each language: how often are they flagged?
Needs p8 'profiles' and p9 'fit' done (detector.joblib)."""
import os, sys, csv, json, glob, random, argparse, collections
import numpy as np
import idd2_config as C
import p6_syncnet as P
import p8_head as H
import p9_detector as D

def load():
    man = {(r["clip_id"], r["family"]): r for r in csv.DictReader(open(H.OUT + "/manifest.csv", newline="", encoding="utf-8"))}
    z = np.load(H.PROF); rows, X = [], []
    for cid, fam, x in zip(z["ids"], z["fams"], z["X"]):
        m = man.get((str(cid), str(fam)))
        if m:
            rows.append(m); X.append(x)
    return rows, np.stack(X)

def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(np.asarray(y).tolist())) > 1 else float("nan")

def cmd_extra(a):
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    rows, X = load()
    y = np.array([int(r["label"]) for r in rows]); lang = np.array([r["lang"] for r in rows]); fam = np.array([r["family"] for r in rows])
    sp = np.array([r["split_pool"] for r in rows]); vid = np.array([r["video_id"] for r in rows])
    out = {}
    # (1) leave-one-language-out
    print("=== (1) LEAVE-ONE-LANGUAGE-OUT: trained on the other three languages (train split), tested on ALL clips of the held-out language")
    out["leave_one_language_out"] = {}
    for L in sorted(set(lang.tolist())):
        tr = (lang != L) & (sp == "train") & np.isin(fam, ["real", "a1", "a2"])
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(X[tr], y[tr])
        te = lang == L; s = clf.decision_function(X[te]); f = fam[te]; yy = y[te]
        m = np.isin(f, ["real", "a1", "a2"])
        res = {"auc_real_vs_a1a2": auc(yy[m], s[m]), "n_real": int((f == "real").sum())}
        for k in ("a1", "a2", "a3"):
            mk = np.isin(f, ["real", k])
            if (f == k).any():
                res["auc_real_vs_" + k] = auc(yy[mk], s[mk])
        out["leave_one_language_out"][L] = res
        print("  held-out %-9s AUC real vs A1+A2 %.3f | A1 %.3f | A2 %.3f | A3 %.3f  (%d real clips)" % (
            L, res["auc_real_vs_a1a2"], res.get("auc_real_vs_a1", float("nan")), res.get("auc_real_vs_a2", float("nan")), res.get("auc_real_vs_a3", float("nan")), res["n_real"]))
    # (2) bootstrap over source videos, with the saved detector
    model = joblib.load(D.MODEL); sc = model["clf"].decision_function(X); thr = model["thr"]
    print("\n=== (2) 95%% CONFIDENCE INTERVALS (%d bootstrap rounds over source videos, pooled test split, saved detector)" % a.boot)
    te = np.where((sp == "test") & np.isin(fam, ["real", "a1", "a2"]))[0]
    byv = collections.defaultdict(list)
    for i in te:
        byv[vid[i]].append(i)
    vids = list(byv); rng = np.random.default_rng(0); langs = sorted(set(lang.tolist()))
    boots = {"pooled": []}; boots.update({L: [] for L in langs})
    for _ in range(a.boot):
        idx = np.concatenate([byv[vids[k]] for k in rng.integers(0, len(vids), len(vids))])
        boots["pooled"].append(auc(y[idx], sc[idx]))
        for L in langs:
            j = idx[lang[idx] == L]
            if len(j):
                boots[L].append(auc(y[j], sc[j]))
    out["bootstrap_ci_auc_real_vs_a1a2"] = {}
    for k, v in boots.items():
        v = np.array([x for x in v if x == x])
        lo, hi = np.percentile(v, [2.5, 97.5]); pt = auc(y[te][lang[te] == k], sc[te][lang[te] == k]) if k != "pooled" else auc(y[te], sc[te])
        out["bootstrap_ci_auc_real_vs_a1a2"][k] = [round(pt, 3), round(float(lo), 3), round(float(hi), 3)]
        print("  %-9s AUC %.3f  (95%% CI %.3f - %.3f)" % (k, pt, lo, hi))
    # (3) A2 by shift
    print("\n=== (3) A2 FAKES DETECTED BY SHIFT SIZE (test split, threshold = 5%% false alarms on real validation clips, thr %.3f)" % thr)
    realte = (sp == "test") & (fam == "real")
    out["false_alarm_real_test"] = float((sc[realte] > thr).mean())
    print("  real test clips flagged (false alarms): %.3f" % out["false_alarm_real_test"])
    by = collections.defaultdict(list)
    for i in np.where((sp == "test") & (fam == "a2"))[0]:
        by[round(abs(float(rows[i]["shift_s"])), 2)].append(sc[i] > thr)
    out["a2_detected_by_shift"] = {str(k): round(float(np.mean(v)), 3) for k, v in sorted(by.items())}
    print("  detected:", {k: "%.2f (n=%d)" % (np.mean(v), len(v)) for k, v in sorted(by.items())})
    json.dump(out, open(H.OUT + "/syncnet/metrics_extra.json", "w"), indent=1)
    print("\nsaved", H.OUT + "/syncnet/metrics_extra.json")

def unf_one(args):
    path, lang, seed, nwin = args
    try:
        import joblib
        model = joblib.load(D.MODEL)
        dur = D.media_len(path)
        if dur < 40:
            return lang, path, []
        rng = random.Random(seed); res = []
        for t0 in sorted(rng.uniform(15, dur - 15) for _ in range(nwin)):
            prof, info = D.window_profile(D.read_window(path, t0, D.WIN), D.read_audio(path, t0, D.WIN))
            if prof is None:
                res.append((t0, None, info)); continue
            res.append((t0, float(model["clf"].decision_function(prof[None])[0]), info))
        return lang, path, res
    except Exception as e:
        return lang, path, [(0, None, "error: %s" % str(e)[:80])]

def cmd_unfiltered(a):
    import joblib
    thr = joblib.load(D.MODEL)["thr"]
    rng = random.Random(a.seed); jobs = []
    for L in sorted(C.LANG_CODE):
        fs = sorted(f for f in glob.glob("%s/raw/%s/**/*.mp4" % (C.ROOT, L), recursive=True) if ".part" not in f)
        rng.shuffle(fs)
        jobs += [(f, L, a.seed + i, a.windows) for i, f in enumerate(fs[:a.per_lang])]
    from multiprocessing import Pool
    stat = collections.defaultdict(lambda: [0, 0, 0, []])      # lang -> windows, with face, flagged, scores
    with Pool(a.workers) as p:
        for L, path, res in p.imap_unordered(unf_one, jobs):
            for t0, s, info in res:
                st = stat[L]; st[0] += 1
                if s is not None:
                    st[1] += 1; st[2] += int(s > thr); st[3].append(s)
    print("=== RAW (unfiltered) NEWS VIDEOS: random 10 s windows, threshold %.3f. They are assumed REAL (same channels as the dataset, no sync filter)." % thr)
    tot = [0, 0, 0]
    for L in sorted(stat):
        w, f, g, s = stat[L]; tot = [tot[0] + w, tot[1] + f, tot[2] + g]
        print("  %-9s windows %3d | with a usable face %3d | flagged as fake %3d (%.0f%%) | median score %s" % (
            L, w, f, g, 100.0 * g / max(f, 1), ("%.2f" % np.median(s)) if s else "-"))
    print("  ALL       windows %3d | with a usable face %3d | flagged as fake %3d (%.0f%%)" % (tot[0], tot[1], tot[2], 100.0 * tot[2] / max(tot[1], 1)))

def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("extra"); p.add_argument("--boot", type=int, default=500)
    p = sp.add_parser("unfiltered"); p.add_argument("--per-lang", type=int, default=10); p.add_argument("--windows", type=int, default=4)
    p.add_argument("--workers", type=int, default=16); p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"extra": cmd_extra, "unfiltered": cmd_unfiltered}[a.cmd](a)

if __name__ == "__main__":
    main()
