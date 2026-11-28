#!/usr/bin/env python
"""P8: detector trained on top of the FROZEN pretrained SyncNet.
   python p8_head.py profiles --workers 40     one 'sync profile' per clip and audio version (needs p6 'feats' finished)
   python p8_head.py train                     trains the detector on the TRAIN split, reports on VAL and TEST (pool and chan splits)
Profile = SyncNet lip-to-audio distance for every audio shift of -15..+15 frames, averaged over the whole clip and over each
quarter of it (5 x 31 numbers). Real speech has a sharp dip at the clip's usual shift; swapped or shifted audio does not.
IDD2_TAG=full selects dataset_full. Nothing is deleted."""
import os, sys, csv, json, argparse, collections
import numpy as np
import idd2_config as C
import p6_syncnet as P

OUT = P.OUT
PROF = OUT + "/syncnet/profiles.npz"
V = 15

def prof_from(lf, af, vshift=V, parts=4):
    torch = P.S_["torch"]
    n = min(len(lf), len(af)); lf, af = lf[:n], af[:n]
    p = torch.nn.functional.pad(af, (0, 0, vshift, vshift)); w = 2 * vshift + 1
    d = torch.stack([torch.nn.functional.pairwise_distance(lf[[i]].repeat(w, 1), p[i:i + w]) for i in range(n)], 0)   # (n, w)
    rows = [d.mean(0)] + [q.mean(0) for q in torch.chunk(d, parts, 0)]
    return torch.cat(rows).numpy().astype(np.float32)

def prof_one(args):
    try:
        r = args
        m, torch = P.net()
        lp = "%s/syncnet/lip/%s/%s.npy" % (OUT, r["lang"], r["clip_id"])
        if not os.path.exists(lp):
            return None
        import soundfile as sf, python_speech_features
        a, _ = sf.read(r["audio_path"], dtype="float32")
        mf = python_speech_features.mfcc((np.clip(a, -1, 1) * 32767).astype(np.int16), P.SR)
        lf = torch.from_numpy(np.load(lp).astype(np.float32))
        n = min(len(lf), int(len(a) // 640) - 5)
        cc = torch.from_numpy(mf.T[None, None].astype(np.float32)); out = []
        with torch.no_grad():
            for i in range(0, n, 16):
                out.append(m.forward_aud(torch.cat([cc[:, :, :, j * 4:j * 4 + 20] for j in range(i, min(n, i + 16))], 0)))
        return r["clip_id"], r["family"], prof_from(lf, torch.cat(out))
    except Exception as e:
        return "error", "%s %s" % (args["clip_id"], args["family"]), str(e)[:80]

def cmd_profiles(a):
    rows = list(csv.DictReader(open(OUT + "/manifest.csv", newline="", encoding="utf-8")))
    if a.limit:
        rows = rows[:a.limit]
    from multiprocessing import Pool
    ids, fams, X, bad = [], [], [], 0
    with Pool(a.workers) as p:
        for i, x in enumerate(p.imap(prof_one, rows, chunksize=8), 1):
            if x and x[0] == "error":
                bad += 1; print("PROFILE ERROR", x[1], x[2], flush=True)
            elif x:
                ids.append(x[0]); fams.append(x[1]); X.append(x[2])
            if i % 500 == 0:
                print("  %d/%d" % (i, len(rows)), flush=True)
    os.makedirs(os.path.dirname(PROF), exist_ok=True)
    np.savez(PROF, ids=np.array(ids), fams=np.array(fams), X=np.stack(X))
    print("finished profiles: %d files (%d errors) -> %s" % (len(ids), bad, PROF))

def auc(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=np.float64)
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                                   # average ranks of ties
        m = s == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)) if n0 and n1 else float("nan")

def cmd_train(a):
    man = {(r["clip_id"], r["family"]): r for r in csv.DictReader(open(OUT + "/manifest.csv", newline="", encoding="utf-8"))}
    z = np.load(PROF)
    rows, X = [], []
    for cid, fam, x in zip(z["ids"], z["fams"], z["X"]):
        m = man.get((str(cid), str(fam)))
        if m:
            rows.append(m); X.append(x)
    X = np.stack(X)
    # sync baseline = typical position of the dip in real training clips; the detector sees the profile as it is, no hand-made rule
    from sklearn.ensemble import HistGradientBoostingClassifier
    out = {}
    for proto in ("pool", "chan"):
        col = "split_" + proto
        sp = lambda s, fams: np.array([r[col] == s and r["family"] in fams for r in rows])
        tr, va = sp("train", ("real", "a1", "a2")), sp("val", ("real", "a1", "a2"))
        y = np.array([int(r["label"]) for r in rows])
        clf = HistGradientBoostingClassifier(max_iter=a.iters, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
        clf.fit(X[tr], y[tr])
        sc = clf.decision_function(X)
        res = {"val_auc_real_vs_a1a2": auc(y[va], sc[va])}
        te = lambda fams: np.array([r[col] == "test" and r["family"] in fams for r in rows])
        real = te(("real",))
        for name, fams in (("a1a2", ("a1", "a2")), ("a1", ("a1",)), ("a2", ("a2",)), ("a3", ("a3",))):
            f = te(fams)
            res["test_auc_real_vs_" + name] = auc(np.r_[np.zeros(real.sum()), np.ones(f.sum())], np.r_[sc[real], sc[f]])
            res["n_" + name] = int(f.sum())
        res["n_real"] = int(real.sum())
        res["per_language_auc_a1a2"] = {}
        for lang in sorted({r["lang"] for r in rows}):
            lr = np.array([r[col] == "test" and r["lang"] == lang and r["family"] == "real" for r in rows])
            lf = np.array([r[col] == "test" and r["lang"] == lang and r["family"] in ("a1", "a2") for r in rows])
            res["per_language_auc_a1a2"][lang] = auc(np.r_[np.zeros(lr.sum()), np.ones(lf.sum())], np.r_[sc[lr], sc[lf]])
        out[proto] = res
        print("\n=== DETECTOR ON FROZEN SYNCNET FEATURES (%s split) ===" % proto)
        print("val AUC real vs A1+A2: %.3f" % res["val_auc_real_vs_a1a2"])
        print("TEST AUC real vs A1+A2: %.3f | A1: %.3f | A2: %.3f | A3 (diagnostic): %.3f | test clips: %d real" % (
            res["test_auc_real_vs_a1a2"], res["test_auc_real_vs_a1"], res["test_auc_real_vs_a2"], res["test_auc_real_vs_a3"], res["n_real"]))
        print("per language:", {k: round(v, 3) for k, v in res["per_language_auc_a1a2"].items()})
    json.dump(out, open(OUT + "/syncnet/metrics_head.json", "w"), indent=1)
    print("\nsaved", OUT + "/syncnet/metrics_head.json")

def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("profiles"); p.add_argument("--workers", type=int, default=8); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("train"); p.add_argument("--iters", type=int, default=300)
    a = ap.parse_args()
    {"profiles": cmd_profiles, "train": cmd_train}[a.cmd](a)

if __name__ == "__main__":
    main()
