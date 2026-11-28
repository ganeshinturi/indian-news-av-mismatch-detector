"""Shared settings for the new dataset (idd2). Edit here, nothing else needs changing."""
import os

ROOT = os.environ.get("IDD2_ROOT", "/home/puppala/idd2")
META, RAW, LOGS = ROOT + "/meta", ROOT + "/raw", ROOT + "/logs"

TARGET_PER_LANG = 2500       # real clips per language
MAX_CLIPS_PER_VIDEO = 6      # diversity cap
CLIP_SEC, PAD_SEC = 10.0, 1.0  # picture length; spare audio on each side (the 1.0 s shifts of fake type A2 need it)
W, H, FPS = 640, 360, 25

MIN_DUR, MAX_DUR = 180, 3600  # source video length filter (seconds); shorter videos give very few clips
DL_SECONDS = 240             # seconds fetched per section of a LONG video
FULL_MAX = 900               # videos up to this length (s) are downloaded whole with the fast downloader
LANG_CODE = {"telugu": "te", "hindi": "hi", "tamil": "ta", "malayalam": "ml"}

def dl_format(lang):
    """360p video (H.264 first, it decodes fastest) plus the audio track in the channel's own language first.
    Some channels publish auto-dubbed tracks (English, Bengali ...); this avoids picking them."""
    code = LANG_CODE[lang]
    parts = []
    for v in ("bv*[height<=360][vcodec^=avc1]", "bv*[height<=360]"):
        parts += ["%s+ba[language^=%s]" % (v, code), "%s+ba" % v]
    parts.append("b[height<=360]")
    return "/".join(parts)
# Channels whose handles were checked to exist. Verify again with p1_discover.py.
CHANNELS = {
    "telugu": [("@NTVTelugu", "NTV Telugu"), ("@ETVAndhraPradesh", "ETV Andhra Pradesh"), ("@SakshiTV", "Sakshi TV"),
               ("@10TVNewsTelugu", "10TV Telugu"), ("@abntelugutv", "ABN Andhra Jyothy"), ("@TV9TeluguLive", "TV9 Telugu")],
    "hindi": [("@aajtak", "Aaj Tak"), ("@NDTVIndia", "NDTV India"), ("@ABPNews", "ABP News"),
              ("@News18India", "News18 India"), ("@ZeeNews", "Zee News"), ("@indiatv", "India TV")],
    "tamil": [("@sunnewstamil", "Sun News"), ("@polimernews", "Polimer News"), ("@ThanthiTV", "Thanthi TV"),
              ("@News7Tamil", "News7 Tamil"), ("@News18TamilNadu", "News18 Tamil Nadu")],
    "malayalam": [("@asianetnews", "Asianet News"), ("@ManoramaNews", "Manorama News"), ("@reporterlive", "Reporter TV"),
                  ("@kairalinews", "Kairali News"), ("@KaumudyTV", "Kaumudy TV"), ("@News18Kerala", "News18 Kerala")],
}

# Titles containing these (lower case) are skipped: not news talking-head material.
BAD_WORDS = ["song", "trailer", "teaser", "movie", "cinema", "full episode", "serial", "bigg boss", "promo",
             "live:", "live now", "livestream", "live stream", "music", "shorts", "#shorts", "podcast", "ipl", "highlights"]

def ytdlp_cmd():
    """yt-dlp through the same python, plus optional extra flags (for example --cookies cookies.txt)."""
    import sys, shlex
    return [sys.executable, "-m", "yt_dlp"] + shlex.split(os.environ.get("YTDLP_EXTRA", ""))
