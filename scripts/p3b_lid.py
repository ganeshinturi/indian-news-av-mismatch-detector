#!/usr/bin/env python
"""P3b: language check. For every measured window, Whisper listens to the 10 s clip audio and says which language it hears.
A clip whose language differs from the channel's (an English or Hindi speaker on a Tamil channel, for example) is rejected later.
Uses the Whisper that comes with 'transformers' (already in your main environment, no extra install).
   python p3b_lid.py --lang telugu --workers 40
Adds a 'lid' entry to each window in mine/<lang>/*.json. Resumable. Nothing is deleted."""
import os, sys, json, glob, time, argparse, subprocess
import numpy as np
import idd2_config as C

SR = 16000
MINE = C.ROOT + "/mine"
_m = {}
CODES = ("en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro da hu ta no th ur hr bg lt la mi ml cy sk te fa "
         "lv bn sr az sl kn et mk br eu is hy ne mn bs kk sq sw gl mr pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo ht ps tk nn mt sa "
         "lb my bo tl mg as tt haw ln ha ba jw su yue").split()

def model(name):
    if "m" not in _m:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")        # compute nodes have no internet: use the copy downloaded earlier
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor, WhisperTokenizer
        torch.set_num_threads(1)
        hub = "openai/" + ("whisper-" + name if not name.startswith("whisper") else name)
        fe = WhisperFeatureExtractor.from_pretrained(hub)
        tok = WhisperTokenizer.from_pretrained(hub)
        m = WhisperForConditionalGeneration.from_pretrained(hub).eval()
        unk = tok.convert_tokens_to_ids(tok.unk_token) if tok.unk_token else -1
        pairs = [(c, tok.convert_tokens_to_ids("<|%s|>" % c)) for c in CODES]
        pairs = [(c, i) for c, i in pairs if i is not None and i != unk]
        _m.update(m=m, fe=fe, torch=torch, codes=[c for c, _ in pairs], ids=[i for _, i in pairs],
                  start=m.config.decoder_start_token_id)
    return _m

def detect(a):
    """probabilities over Whisper's language tokens for one audio clip (16 kHz float)"""
    T = model(None)
    torch = T["torch"]
    f = T["fe"](a, sampling_rate=SR, return_tensors="pt").input_features
    with torch.no_grad():
        lg = T["m"](input_features=f, decoder_input_ids=torch.tensor([[T["start"]]])).logits[0, -1]
    p = torch.softmax(lg[T["ids"]], dim=-1).tolist()
    return dict(zip(T["codes"], p))

def clip_audio(path, t0, dur):
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.3f" % t0, "-t", "%.3f" % dur, "-i", path, "-vn", "-ac", "1",
                        "-ar", str(SR), "-f", "s16le", "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0 or not r.stdout:
        return None
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0

def do_file(args):
    jpath, name, clip = args
    d = json.load(open(jpath))
    if d.get("status") != "ok":
        return 0
    code = C.LANG_CODE[d["lang"]]
    todo = [w for w in d["windows"] if "lid" not in w and "speech" in w and w["speech"] >= 0.5]
    if not todo:
        return 0
    model(name)
    for w in todo:
        a = clip_audio(d["file"], w["t_clip"], clip)
        if a is None or len(a) < SR * 2:
            w["lid"] = {"top": "?", "p": 0.0, "top3": ""}
            continue
        probs = detect(a)
        top = sorted(probs.items(), key=lambda kv: -kv[1])[:3]
        w["lid"] = {"top": top[0][0], "p": round(float(probs.get(code, 0.0)), 3),
                    "top3": " ".join("%s:%.2f" % kv for kv in top)}
    tmp = jpath + ".tmp"
    json.dump(d, open(tmp, "w")); os.replace(tmp, jpath)
    return len(todo)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="small")
    ap.add_argument("--clip-sec", type=float, default=C.CLIP_SEC)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    files = sorted(glob.glob("%s/%s/*.json" % (MINE, a.lang)))
    if a.limit:
        files = files[:a.limit]
    print("mined files:", len(files), flush=True)
    from multiprocessing import Pool
    n, t0 = 0, time.time()
    with Pool(a.workers) as p:
        for i, k in enumerate(p.imap_unordered(do_file, [(f, a.model, a.clip_sec) for f in files], chunksize=1), 1):
            n += k
            if i % 50 == 0 or i == len(files):
                print("  %d/%d files, %d windows checked, %.0f s" % (i, len(files), n, time.time() - t0), flush=True)
    print("finished: windows checked:", n)

if __name__ == "__main__":
    main()
