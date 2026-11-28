#!/usr/bin/env python
"""P5b: train and test one detector on the audio-swap dataset.
   python p5_train.py --mode video|audio|av --protocol pool|chan --name run1
 video : lip crops only      audio : sound only      av : both, compared through a time-by-time similarity matrix
All three use the same encoders, data, optimiser and schedule, so a difference between them comes only from what the model may see.
Training uses real (label 0) and fake families A1, A2 (label 1). A3 (other-channel speech) is never trained on: test only.
Writes runs/<name>/ : best.pt, metrics.json, preds.csv (one row per test clip and family)."""
import os, re, sys, csv, json, time, math, random, argparse, collections
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import soundfile as sf
import idd2_config as C

OUT = C.ROOT + "/dataset" + (("_" + os.environ["IDD2_TAG"]) if os.environ.get("IDD2_TAG") else "")
SR, FPS = 16000, 25

# ---------------------------------------------------------------- data
class Items(torch.utils.data.Dataset):
    def __init__(self, items, win, train, clip_sec):
        self.items, self.win, self.train, self.clip = items, win, train, clip_sec
        self.cache = {}
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        r, start = self.items[i]
        key = (r["lang"], r["clip_id"])
        lips = np.load("%s/lips/%s/%s.npy" % (OUT, r["lang"], r["clip_id"]), mmap_mode="r")
        T = lips.shape[0]; wf = int(round(self.win * FPS))
        if start is None:
            start = random.uniform(0, max(0.0, T / FPS - self.win))
        sf_ = min(int(round(start * FPS)), T - wf)
        v = np.array(lips[sf_:sf_ + wf], dtype=np.float32) / 255.0
        if self.train:
            dy, dx = random.randint(0, 8), random.randint(0, 8)
            v = v[:, dy:dy + 88, dx:dx + 88]
            if random.random() < 0.5:
                v = v[:, :, ::-1]
            v = (v - 0.5) * random.uniform(0.8, 1.2) + 0.5 + random.uniform(-0.1, 0.1)
        else:
            v = v[:, 4:92, 4:92]
        v = (v - 0.5) / 0.25
        a, _ = sf.read(r["audio_path"], start=int(round(sf_ / FPS * SR)), frames=int(self.win * SR), dtype="float32")
        if len(a) < int(self.win * SR):
            a = np.pad(a, (0, int(self.win * SR) - len(a)))
        if self.train:
            a = a * (10 ** (random.uniform(-3, 3) / 20))
            if random.random() < 0.5:
                snr = random.uniform(25, 45)
                a = a + np.random.randn(len(a)).astype(np.float32) * np.sqrt((a ** 2).mean() + 1e-9) * 10 ** (-snr / 20)
        return (torch.from_numpy(np.ascontiguousarray(v))[None], torch.from_numpy(a.astype(np.float32)),
                torch.tensor(float(r["label"])), i)

class Online(torch.utils.data.Dataset):
    """Training only. Every item is made on the fly from REAL clips: half real, half fake. Fakes are, with equal chance,
    (a) the clip's own audio shifted by 0.1..1.0 s (either direction) or (b) speech of another clip of the same split
    (80% same video when possible). Same fake types as the dataset's A1 and A2, but fresh every time."""
    SHIFTS = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
    def __init__(self, real_rows, win, clip_sec, pad, n, col):
        self.rows, self.win, self.clip, self.pad, self.n = real_rows, win, clip_sec, pad, n
        self.by_split = collections.defaultdict(list)
        for r in real_rows:
            self.by_split[(r["lang"], r["split_pool"], r["split_chan"])].append(r)
        self.maxshift = min(1.0, pad)
    def __len__(self):
        return self.n
    def _src(self, r, start_s):
        a, _ = sf.read("%s/audio_src/%s/%s.wav" % (OUT, r["lang"], r["clip_id"]), start=int(round(max(0.0, start_s) * SR)),
                       frames=int(self.win * SR), dtype="float32")
        if len(a) < int(self.win * SR):
            a = np.pad(a, (0, int(self.win * SR) - len(a)))
        return a
    def __getitem__(self, i):
        r = random.choice(self.rows)
        lips = np.load("%s/lips/%s/%s.npy" % (OUT, r["lang"], r["clip_id"]), mmap_mode="r")
        T = lips.shape[0]; wf = int(round(self.win * FPS))
        t0 = random.uniform(0, max(0.0, T / FPS - self.win)); f0 = min(int(round(t0 * FPS)), T - wf)
        t0 = f0 / FPS
        label = float(random.random() < 0.5)
        if label == 0:
            a = self._src(r, self.pad + t0)
        elif random.random() < 0.5:
            sh = random.choice([x for x in self.SHIFTS if x <= self.maxshift]) * random.choice([-1, 1])
            a = self._src(r, self.pad + t0 - sh)
        else:
            pool = [q for q in self.by_split[(r["lang"], r["split_pool"], r["split_chan"])] if q["clip_id"] != r["clip_id"]]
            same = [q for q in pool if q["video_id"] == r["video_id"]]
            q = random.choice(same) if (same and random.random() < 0.8) else random.choice(pool or [r])
            a = self._src(q, self.pad + random.uniform(0, max(0.0, self.clip - self.win)))
        v = np.array(lips[f0:f0 + wf], dtype=np.float32) / 255.0
        dy, dx = random.randint(0, 8), random.randint(0, 8)
        v = v[:, dy:dy + 88, dx:dx + 88]
        if random.random() < 0.5:
            v = v[:, :, ::-1]
        v = (v - 0.5) * random.uniform(0.8, 1.2) + 0.5 + random.uniform(-0.1, 0.1)
        v = (v - 0.5) / 0.25
        a = a * (10 ** (random.uniform(-3, 3) / 20))
        if random.random() < 0.5:
            snr = random.uniform(25, 45)
            a = a + np.random.randn(len(a)).astype(np.float32) * np.sqrt((a ** 2).mean() + 1e-9) * 10 ** (-snr / 20)
        return (torch.from_numpy(np.ascontiguousarray(v))[None], torch.from_numpy(a.astype(np.float32)), torch.tensor(label), i)

# ---------------------------------------------------------------- model
def mel_fb(n_mels=80, n_fft=400, sr=SR):
    mel = lambda f: 2595 * np.log10(1 + f / 700.0)
    inv = lambda m: 700 * (10 ** (m / 2595.0) - 1)
    pts = inv(np.linspace(mel(0), mel(sr / 2), n_mels + 2)); fr = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(fr)), dtype=np.float32)
    for m in range(1, n_mels + 1):
        l, c, r = pts[m - 1], pts[m], pts[m + 1]
        fb[m - 1] = np.maximum(0, np.minimum((fr - l) / (c - l), (r - fr) / (r - c)))
    return torch.from_numpy(fb)

class Block(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(o)
        self.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(o)
        self.sk = None if (i == o and stride == 1) else nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
    def forward(self, x):
        y = self.b2(self.c2(F.relu(self.b1(self.c1(x)))))
        return F.relu(y + (x if self.sk is None else self.sk(x)))

class VisualEnc(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(1, 32, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False), nn.BatchNorm3d(32), nn.ReLU(),
                                  nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))
        self.body = nn.Sequential(Block(32, 64, 2), Block(64, 128, 2), Block(128, 256, 2), nn.AdaptiveAvgPool2d(1))
        self.tc = nn.Sequential(nn.Conv1d(256, d, 5, 1, 2), nn.BatchNorm1d(d), nn.ReLU(), nn.Conv1d(d, d, 5, 1, 2))
    def forward(self, x):                       # (B,1,T,88,88) -> (B,T,d)
        x = self.stem(x); B, C_, T, H, W = x.shape
        x = self.body(x.transpose(1, 2).reshape(B * T, C_, H, W)).reshape(B, T, -1)
        return self.tc(x.transpose(1, 2)).transpose(1, 2)

class AudioEnc(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.register_buffer("fb", mel_fb()); self.register_buffer("win", torch.hann_window(400))
        def blk(i, o, p):
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(p))
        self.cnn = nn.Sequential(blk(1, 32, (2, 1)), blk(32, 64, (2, 2)), blk(64, 128, (2, 2)), blk(128, 256, (2, 1)))
        self.tc = nn.Sequential(nn.Conv1d(256, d, 5, 1, 2), nn.BatchNorm1d(d), nn.ReLU(), nn.Conv1d(d, d, 5, 1, 2))
    def forward(self, w, T):                    # (B,S) -> (B,T,d), T video frames
        sp = torch.stft(w.float(), 400, 160, 400, self.win, center=True, return_complex=True).abs() ** 2
        m = torch.log(torch.matmul(self.fb, sp) + 1e-6)                     # (B,80,F)
        m = (m - m.mean(dim=(1, 2), keepdim=True)) / (m.std(dim=(1, 2), keepdim=True) + 1e-5)
        x = self.cnn(m[:, None]).mean(dim=2)                                # (B,256,F/4)
        x = self.tc(x).transpose(1, 2)
        return F.interpolate(x.transpose(1, 2), size=T, mode="linear", align_corners=False).transpose(1, 2)

class Detector(nn.Module):
    def __init__(self, mode, d=128):
        super().__init__()
        self.mode = mode
        if mode in ("video", "av"):
            self.v = VisualEnc(d)
        if mode in ("audio", "av"):
            self.a = AudioEnc(d)
        if mode == "av":
            self.sync = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(16, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))
        else:
            self.head = nn.Sequential(nn.Linear(2 * d, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))
    def forward(self, v, a):
        T = v.shape[2]
        if self.mode == "video":
            h = self.v(v); z = torch.cat([h.mean(1), h.amax(1)], 1)
        elif self.mode == "audio":
            h = self.a(a, T); z = torch.cat([h.mean(1), h.amax(1)], 1)
        else:
            hv, ha = F.normalize(self.v(v), dim=-1), F.normalize(self.a(a, T), dim=-1)
            z = self.sync(torch.bmm(hv, ha.transpose(1, 2))[:, None])      # similarity of every picture step with every sound step
        return self.head(z).squeeze(-1)

# ---------------------------------------------------------------- evaluation
def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    if len(set(y.tolist())) < 2:
        return float("nan")
    order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                                   # average ranks for ties
        m = s == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    n1 = (y == 1).sum(); n0 = (y == 0).sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

@torch.no_grad()
def predict(model, rows, win, clip, dev, bs, workers):
    n_win = int(clip // win)
    items = [(r, w * win) for r in rows for w in range(n_win)]
    dl = torch.utils.data.DataLoader(Items(items, win, False, clip), batch_size=bs, shuffle=False, num_workers=workers)
    model.eval(); sc = collections.defaultdict(list)
    for v, a, y, idx in dl:
        with torch.autocast(device_type=dev.type, dtype=amp_dtype(dev) or torch.bfloat16, enabled=(dev.type == "cuda")):
            p = torch.sigmoid(model(v.to(dev), a.to(dev)).float()).cpu().numpy()
        for k, pi in zip(idx.tolist(), p):
            r = items[k][0]; sc[(r["lang"], r["clip_id"], r["family"])].append(float(pi))
    return {k: float(np.mean(v)) for k, v in sc.items()}

def amp_dtype(dev):
    if dev.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

def evaluate(model, rows, win, clip, dev, bs, workers):
    sc = predict(model, rows, win, clip, dev, bs, workers)
    byk = {(r["lang"], r["clip_id"], r["family"]): r for r in rows}
    real = [(k, s) for k, s in sc.items() if k[2] == "real"]
    m = {}
    def pair(fams):
        fk = [(k, s) for k, s in sc.items() if k[2] in fams]
        y = [0] * len(real) + [1] * len(fk); s = [x[1] for x in real] + [x[1] for x in fk]
        return auc(y, s), len(fk)
    m["n_real"] = len(real)
    m["auc_a1_a2"], m["n_a1_a2"] = pair(("a1", "a2"))
    for f in ("a1", "a2", "a3"):
        m["auc_" + f], m["n_" + f] = pair((f,))
    rs = np.array([x[1] for x in real]); thr = float(np.percentile(rs, 95)) if len(rs) else 0.5
    m["thr_at_5pct_false_alarms"] = thr
    for f in ("a1", "a2", "a3"):
        fs = np.array([s for k, s in sc.items() if k[2] == f])
        m["detect_" + f + "_at_5pct_FA"] = float((fs > thr).mean()) if len(fs) else float("nan")
    sh = collections.defaultdict(list)
    for k, s in sc.items():
        if k[2] == "a2":
            sh[abs(float(byk[k]["shift_s"]))].append(s > thr)
    m["a2_detect_by_shift"] = {str(k): round(float(np.mean(v)), 3) for k, v in sorted(sh.items())}
    m["acc_at_0.5"] = float(np.mean([(s >= 0.5) == (k[2] != "real") for k, s in sc.items() if k[2] != "a3"])) if sc else float("nan")
    return m, sc, byk

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["video", "audio", "av"])
    ap.add_argument("--protocol", default="pool", choices=["pool", "chan"])
    ap.add_argument("--name", default="")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--win-sec", type=float, default=2.0)
    ap.add_argument("--clip-sec", type=float, default=C.CLIP_SEC)
    ap.add_argument("--passes", type=int, default=4, help="random windows drawn per training clip per epoch")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--online", action="store_true", help="train on fakes made on the fly from the real clips (fresh shift / partner every time)")
    ap.add_argument("--pad-sec", type=float, default=C.PAD_SEC)
    ap.add_argument("--runs-dir", default=C.ROOT + "/runs", help="where results are written (on Kaggle: /kaggle/working/runs)")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = a.name or "%s_%s_s%d" % (a.mode, a.protocol, a.seed)
    rdir = "%s/%s" % (a.runs_dir, name); os.makedirs(rdir, exist_ok=True)
    col = "split_pool" if a.protocol == "pool" else "split_chan"
    rows = [r for r in csv.DictReader(open(OUT + "/manifest.csv", newline="", encoding="utf-8"))
            if os.path.exists("%s/lips/%s/%s.npy" % (OUT, r["lang"], r["clip_id"]))]
    for r in rows:      # the manifest stores the cluster's absolute paths: point them at the data wherever it is now
        r["audio_path"] = re.sub(r"^.*?/dataset[^/]*/", OUT + "/", r["audio_path"])
    if a.limit:
        rows = rows[:a.limit]
    tr = [r for r in rows if r[col] == "train" and r["family"] in ("real", "a1", "a2")]
    va = [r for r in rows if r[col] == "val" and r["family"] in ("real", "a1", "a2")]
    te = [r for r in rows if r[col] == "test"]
    print("device %s | mode %s | protocol %s | train %d val %d test %d files (clips: %d / %d / %d)" % (
        dev, a.mode, a.protocol, len(tr), len(va), len(te), len({r["clip_id"] for r in tr}), len({r["clip_id"] for r in va}), len({r["clip_id"] for r in te})), flush=True)
    model = Detector(a.mode).to(dev)
    print("parameters: %.2f M" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    steps_per = max(1, int(len(tr) * a.passes / a.bs)); total = steps_per * a.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.1)
    w = np.array([1.0 / sum(1 for r in tr if r["label"] == x["label"]) for x in tr])      # 50 / 50 real and fake in every batch
    scaler = torch.cuda.amp.GradScaler() if amp_dtype(dev) == torch.float16 else None
    best, bad = -1.0, 0
    for ep in range(1, a.epochs + 1):
        if a.online:
            real_tr = [r for r in tr if r["family"] == "real"]
            dl = torch.utils.data.DataLoader(Online(real_tr, a.win_sec, a.clip_sec, a.pad_sec, steps_per * a.bs, col), batch_size=a.bs,
                                             num_workers=a.workers, drop_last=True)
        else:
            sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=steps_per * a.bs, replacement=True)
            dl = torch.utils.data.DataLoader(Items([(r, None) for r in tr], a.win_sec, True, a.clip_sec), batch_size=a.bs,
                                             sampler=sampler, num_workers=a.workers, drop_last=True)
        model.train(); tl, n, t0 = 0.0, 0, time.time()
        for v, au, y, _ in dl:
            v, au, y = v.to(dev), au.to(dev), y.to(dev)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype(dev) or torch.bfloat16, enabled=(dev.type == "cuda")):
                loss = F.binary_cross_entropy_with_logits(model(v, au).float(), y)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
            else:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step()
            tl += loss.item() * len(y); n += len(y)
        m, _, _ = evaluate(model, va, a.win_sec, a.clip_sec, dev, a.bs, a.workers)
        val = m["auc_a1_a2"] if not math.isnan(m["auc_a1_a2"]) else 0.5
        print("epoch %2d | train loss %.4f | val AUC (real vs A1+A2) %.4f | A1 %.3f A2 %.3f | %.0f s" % (
            ep, tl / max(1, n), val, m["auc_a1"], m["auc_a2"], time.time() - t0), flush=True)
        if val > best:
            best, bad = val, 0; torch.save(model.state_dict(), rdir + "/best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop"); break
    model.load_state_dict(torch.load(rdir + "/best.pt", map_location=dev))
    m, sc, byk = evaluate(model, te, a.win_sec, a.clip_sec, dev, a.bs, a.workers)
    m["mode"], m["protocol"], m["best_val_auc"] = a.mode, a.protocol, best
    m["per_language_auc_a1_a2"] = {}
    for lang in sorted({k[0] for k in sc}):
        rl = [s for k, s in sc.items() if k[0] == lang and k[2] == "real"]; fl = [s for k, s in sc.items() if k[0] == lang and k[2] in ("a1", "a2")]
        m["per_language_auc_a1_a2"][lang] = auc([0] * len(rl) + [1] * len(fl), rl + fl)
    json.dump(m, open(rdir + "/metrics.json", "w"), indent=1)
    with open(rdir + "/preds.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["lang", "clip_id", "family", "shift_s", "channel", "video_id", "score"])
        for k, s in sc.items():
            r = byk[k]; wr.writerow([k[0], k[1], k[2], r["shift_s"], r["channel"], r["video_id"], round(s, 5)])
    print("\n=== TEST (%s, %s) ===" % (a.mode, a.protocol))
    print("AUC real vs A1+A2: %.3f | vs A1: %.3f | vs A2: %.3f | vs A3 (diagnostic): %.3f" % (m["auc_a1_a2"], m["auc_a1"], m["auc_a2"], m["auc_a3"]))
    print("detected at 5%% false alarms: A1 %.2f, A2 %.2f, A3 %.2f | A2 by shift: %s" % (m["detect_a1_at_5pct_FA"], m["detect_a2_at_5pct_FA"], m["detect_a3_at_5pct_FA"], m["a2_detect_by_shift"]))
    print("saved", rdir)

if __name__ == "__main__":
    main()
