# Detecting mismatched and shifted speech in Indian regional-language news video

Code for the paper **"Detecting Mismatched and Shifted Speech in Indian Regional-Language News Video: A Four-Language Dataset and a SyncNet-Based Detector"**
(P. Saiparameswararao, I. Chandra Mouli Ganesh, B. Shanmukha Sri Sai Praneeth, R. Beg, SRM University AP).

The task is the cheapest kind of audio-visual fake: the **picture is untouched** and only the **sound** is replaced or slid out of place.
This repository holds everything needed to rebuild the dataset, train and test the detector, and check a single video.
The video data itself is **not** in this repository (see [Data](#data)).

## What is in the project

| Part | What it is |
|---|---|
| Dataset | 9,443 distinct real 10 s clips of Telugu, Hindi, Tamil and Malayalam news (23 YouTube channels), 35,858 distinct audio-video files, 99.6 h |
| Zero-training baseline | Pretrained Oxford SyncNet (frozen) plus a 3-number combiner |
| Detector | Frozen SyncNet distance profile (155 numbers per clip) plus a gradient-boosted classifier (`HistGradientBoostingClassifier`) |
| Controls | Audio-only, video-only and audio-visual networks trained from scratch (CPU) |
| Video checker | `check_video.sh`: verdict REAL / FAKE / CANNOT JUDGE for every 10 s window of a video |

### Fake families

Every fake keeps the picture of its real clip; only the audio file differs.

| Family | Audio of the fake | Used for |
|---|---|---|
| A1 | Speech of another clip of the same language (87.5% from the same source video) | train and test |
| A2 | The clip's own speech shifted by 0.1, 0.2, 0.3, 0.5, 0.75 or 1.0 s | train and test |
| A3 | Speech from a clip of a different channel | test only, never trained on |

Splits are made by source video (no clip of a test video appears in training). Three protocols are used: pooled, held-out channel and leave-one-language-out.

## Main results (from the paper)

| Result | Value |
|---|---|
| Zero-training SyncNet baseline, real vs A1+A2 (pooled test) | AUC 0.962 |
| Classifier on SyncNet profiles (pooled test) | AUC 0.972 (95% interval 0.968 to 0.977) |
| Unseen channels / unseen languages | AUC 0.970 / 0.965 to 0.977 |
| Classifier, per family | A1 1.000, A2 0.944, A3 1.000 |
| Fixed threshold θ = 0.338 (95th percentile of real validation scores) | 9.3% of real test clips flagged; 92.3% of fakes detected |
| Shifts of 0.1 s | only 27.7% detected (100% from 0.5 s) |
| Audio-only and video-only networks trained from scratch | AUC 0.500 (no sign of a single-stream shortcut) |
| Raw, unfiltered news (small test) | 53% of 116 random windows with a usable face flagged (61 of 116; 160 windows sampled). With the gate, only 7.0% of 1,280 windows pass and 14.4% of those are flagged |

Raw result files are in [`results/`](results/): `metrics_pool.json` (baseline), `metrics_head.json` (detector), `metrics_extra.json` (leave-one-language-out, intervals, shift analysis) and `controls_*.json` (networks trained from scratch).

**Limits.** The detector finds only speech that does not belong to the picture. It does not detect face swaps, lip-sync generators such as Wav2Lip, or synthetic speech. All fakes were made by us from genuine speech. See Section VI-E of the paper.

## Setup

Tested on Linux with Python 3.10 and FFmpeg.

```bash
pip install -r requirements.txt
bash scripts/setup_syncnet.sh          # downloads the pretrained Oxford SyncNet into ~/syncnet
git clone https://github.com/snakers4/silero-vad ~/silero-vad
export SILERO_PATH=~/silero-vad        # speech detection (Silero VAD)
```

Notes before running anything:

* The scripts import each other (`import idd2_config as C`), so **keep the files of `scripts/` together and run them from that folder** (or copy them to your home folder, as we did).
* Paths are set in `scripts/idd2_config.py`. The data root is `IDD2_ROOT` (default `/home/puppala/idd2`); `IDD2_TAG=full` selects the final dataset folder `dataset_full`. The `.sh` files contain the paths of our cluster (for example the environment `/home/puppala/lipguard_env`); edit their first lines for your machine.
* The first run of the language check downloads Whisper through `transformers`; later runs can use `HF_HUB_OFFLINE=1`.

## Pipeline, in order

All commands are run from `scripts/`. Every step can be repeated: finished work is skipped, and no script deletes data unless it says so (only `purge_raw.py --do-it` does).

| Stage | Scripts | What it does |
|---|---|---|
| 1. Discover and download | `p1_discover.py`, `p2_download.py`, `round_dl.sh`, `scale_dl.sh` | List channel uploads, download the first minutes of selected videos (low resolution), one process per language |
| 2. Mine and filter | `p3_mine.py`, `p3b_lid.py`, `mine_langs.sh`, `scale_loop.sh`, `p3_yield.py`, `channel_yield.py`, `autopilot.py` | Find 10 s windows with one clear face, no camera cut, enough speech and a moving mouth (MediaPipe, Silero VAD); check the language with Whisper; count the yield per channel and stop at the target |
| 3. Build the dataset | `finish_dataset.sh` (calls `p4_dataset.py select / cut / fakes / qa`, `p6_syncnet.py real`, `p7_final.py`, `p5_prep.py`), `audit.py`, `sync_quality.py` | Choose clips, cut silent 10 s video and loudness-matched audio, keep real clips that SyncNet finds in sync, make the A1, A2 and A3 audio files, assign splits, run quality checks |
| 4. Baseline | `setup_syncnet.sh`, `p6_full.sh` (`p6_syncnet.py feats / score / report`) | Frozen SyncNet features, offset and confidence; zero-training detector |
| 5. Detector | `p8_head.py profiles`, `p8_head.py train`, `p9_detector.py fit`, `p10_extra.py extra`, `p10_extra.py unfiltered` | 155-number profile per clip; classifier; save detector and threshold; confidence intervals, leave-one-language-out, shift analysis, raw-news test |
| 6. Controls from scratch | `p5_prep.py`, `p5_train.py`, `train_cpu_login.sh` | Audio-only, video-only and audio-visual networks (`--mode audio|video|av`, `--protocol pool|chan`) |
| 7. Check a video | `check_video.sh`, `p11_check.py` | Verdict per 10 s window; `p11_check.py validate` runs the gated raw-news test |

Examples (from `scripts/`):

```bash
export IDD2_TAG=full

# baseline and detector
python p6_syncnet.py feats --workers 6 && python p6_syncnet.py score --workers 6 && python p6_syncnet.py report
python p8_head.py profiles --workers 30
python p8_head.py train
python p9_detector.py fit
python p10_extra.py extra

# control network trained from scratch
python p5_train.py --mode audio --protocol pool --online --epochs 15 --patience 5 --passes 1 --bs 64 --workers 8 --name cpu_full_audio

# check one video
bash check_video.sh yourvideo.mp4
```

Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` when you start many worker processes.

## Repository layout

```
scripts/    pipeline code (run from this folder)
tools/      helper scripts for our cluster: progress and resource checks, backup to Google Drive
results/    metrics of the runs reported in the paper (JSON)
```

## Data

The dataset is built from public news broadcasts and is for research use only; it must not be redistributed. It is **not** part of this repository.
It is hosted on Kaggle: https://www.kaggle.com/datasets/ichandramouliganesh/indian-news-av-mismatch (access is given to researchers on request).
The paper's clip list has 35,870 entries (9,446 real); three Hindi clips are listed twice, so the files hold 9,443 distinct real clips and 35,858 distinct audio-video files, and the released manifest has one row per file.
Its layout is:

```
real/video/<language>/<clip_id>.mp4        silent 10 s picture, 640x360, 25 fps (shared by the real clip and its fakes)
real/audio/<language>/<clip_id>_real.flac  genuine sound
fake_A1/, fake_A2/, fake_A3/               audio files of the fakes (<clip_id>_a1.flac, ...)
manifest_drive.csv                         one row per audio file: language, channel, source video, splits, family, label, shift, paths
```

A fake sample is the real clip's video plus the fake audio file. A playable file can be made with FFmpeg:

```bash
ffmpeg -i real/video/telugu/CLIP_ID.mp4 -i fake_A1/audio/telugu/CLIP_ID_a1.flac -map 0:v -map 1:a -c:v copy -c:a aac -shortest out.mp4
```

## Citation

Please cite the paper above. A BibTeX entry will be added when the paper is published.
