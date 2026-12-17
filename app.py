# ═══════════════════════════════════════════════════════════════════════
#  VIZVA — PRE-ONBOARDING MOCK SESSION ANALYTICS  (standalone app.py)
# ───────────────────────────────────────────────────────────────────────
#  A dedicated Streamlit app for ONE support type: "Pre-Onboarding
#  Mock Session". Sibling to vizva_dashboard_v28_8.py — same API source,
#  same secrets, but scoped entirely to this support type.
#
#  What it gives you:
#    • Total Pre-Onboarding Mock Session count (+ status breakdown)
#    • Month-wise and date-wise session counts
#    • Accurate sentiment analysis of expert feedback (completed only)
#         - DistilBERT (distilbert-base-uncased-finetuned-sst-2-english)
#           with automatic VADER fallback if transformers/torch are absent
#         - "x/10" ratings inside the feedback text are parsed and BLENDED
#           with the model score (a "6/10" is signal, not just words)
#    • Expert & candidate RANKINGS by sentiment score
#    • Candidate listings where the feedback is shown INLINE (completed)
#    • Extra insights: MoM growth, weekday pattern, rating distribution,
#      negative-keyword extraction, CSV export
#
#  Run:
#      streamlit run app.py
#
#  Required (same as the main dashboard):
#      .streamlit/secrets.toml  ->  API_KEY = "..."   BASE_URL = "..."
#
#  requirements.txt additions (recommended, for DistilBERT):
#      transformers>=4.40
#      torch            # or torch-cpu
#      nltk
#      pandas, plotly, requests
#
#  If transformers/torch are not installed the app still runs — it
#  degrades to VADER sentiment automatically.
# ═══════════════════════════════════════════════════════════════════════

import io
import json
import os
import re
import random
import time
from datetime import datetime, date

import pandas as pd
import requests
import streamlit as st
from streamlit.components.v1 import html as components_html

# ── NLTK bootstrap (VADER fallback — same approach as the main dashboard) ──
import nltk


@st.cache_resource
def _download_nltk():
    for pkg in ("vader_lexicon", "punkt", "stopwords"):
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass


_download_nltk()

try:
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
except Exception:  # pragma: no cover
    SentimentIntensityAnalyzer = None

import plotly.graph_objects as go
import plotly.express as px

# ── Page config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Vizva Pre-Onboarding Mock Sessions",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Config (env-var fallback keeps local runs painless) ───────────────
try:
    API_KEY = st.secrets["API_KEY"]
    BASE_URL = str(st.secrets["BASE_URL"]).rstrip("/")
except Exception:
    API_KEY = os.environ.get("API_KEY", "")
    BASE_URL = os.environ.get("BASE_URL", "").rstrip("/")

SUPPORT_TARGET = "Pre-Onboarding Mock Session"

CACHE_TTL = 600          # seconds — matches the main dashboard refresh window
API_ATTEMPTS = 4
API_BACKOFF = 1.6
API_CONNECT_TIMEOUT = 10
API_READ_TIMEOUT = 40

TASK_ORDER = ["completed", "cancelled", "pending"]   # rescheduled excluded from this app
TASK_LABEL = {"completed": "Completed", "rescheduled": "Rescheduled",
              "cancelled": "Cancelled", "pending": "Pending"}
TASK_CLR = {"completed": "#2ecc71", "rescheduled": "#f39c12",
            "cancelled": "#e74c3c", "pending": "#3498db"}
SENT_CLR = {"Positive": "#2ecc71", "Neutral": "#f39c12", "Negative": "#e74c3c"}

# DistilBERT SST-2 — the standard, lightweight, high-accuracy binary
# sentiment model (≈268 MB). Accurate on short expert feedback; runs fine
# on Streamlit Community Cloud's CPU.  Neutral band comes from the blend
# with the numeric rating, not from the model itself.
DISTILBERT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
BERT_BATCH = 16
BERT_MAXLEN = 160

POS_THRESHOLD = 20.0     # same cut-offs as the main dashboard's -100..+100 scale
NEG_THRESHOLD = -20.0

RATING_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:/\s*10|out\s*of\s*10|\bof\s*10\b)", re.I)
SOLO_RE = re.compile(r"\brating\s*[:=\-]?\s*(\d+(?:\.\d+)?)\s*(?:/|out of)?\s*(?:10)?\b", re.I)

STATUS_FILTER = {  # sidebar label -> task_status value (rescheduled excluded)
    "Completed": "completed",
    "Pending": "pending",
    "Cancelled": "cancelled",
}


# ═══════════════════════════════════════════════════════════════════════
#  AUTHENTICATION LAYER  (identical to the main dashboard's contract)
#  Secrets needed:  VIZVA_USERNAME / VIZVA_PASSWORD   (plus API_KEY / BASE_URL)
#  Session times out after 8 hours of inactivity.
# ═══════════════════════════════════════════════════════════════════════

_SESSION_TIMEOUT = 8 * 3600


def login():
    st.title("Vizva Secure Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        try:
            valid_user = st.secrets["VIZVA_USERNAME"]
            valid_pass = st.secrets["VIZVA_PASSWORD"]
        except KeyError:
            st.error("Login secrets (VIZVA_USERNAME / VIZVA_PASSWORD) not configured. "
                     "Please add them to your Streamlit secrets.")
            return

        if username.strip() == valid_user.strip() and password == valid_pass:
            st.session_state["authenticated"] = True
            st.session_state["last_activity"] = datetime.now()
            st.rerun()
        else:
            st.error("Invalid credentials")


def _check_session():
    """Return True if user is authenticated and session is still valid."""
    if not st.session_state.get("authenticated", False):
        return False

    last = st.session_state.get("last_activity")
    if last is None:
        st.session_state["last_activity"] = datetime.now()
        return True

    elapsed = (datetime.now() - last).total_seconds()
    if elapsed > _SESSION_TIMEOUT:
        st.session_state["authenticated"] = False
        st.session_state.pop("last_activity", None)
        return False

    st.session_state["last_activity"] = datetime.now()
    return True


# ═══════════════════════════════════════════════════════════════════════
#  DATA — fetch & normalize (mirrors the main dashboard's pipeline)
# ═══════════════════════════════════════════════════════════════════════

class VizvaAPIError(Exception):
    pass


@st.cache_resource(show_spinner=False)
def _api_session():
    s = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=8, max_retries=0)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def _api_get(url, headers, params):
    last_exc = None
    for i in range(API_ATTEMPTS):
        try:
            resp = _api_session().get(url, headers=headers, params=params,
                                      timeout=(API_CONNECT_TIMEOUT, API_READ_TIMEOUT))
            resp.raise_for_status()
            return resp
        except requests.exceptions.HTTPError as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            last_exc = e
            if status is not None and 400 <= status < 500 and status != 429:
                raise VizvaAPIError("API returned HTTP " + str(status)) from e
        except (requests.exceptions.RequestException,) as e:
            last_exc = e
        if i < API_ATTEMPTS - 1:
            time.sleep((API_BACKOFF ** i) + random.uniform(0, 0.4))
    raise VizvaAPIError("API unreachable after " + str(API_ATTEMPTS) +
                        " attempts: " + type(last_exc).__name__)


@st.cache_data(ttl=CACHE_TTL, show_spinner="Fetching Pre-Onboarding data from the API...")
def fetch_all_data():
    """Page through /api/app-case (identical paging contract to the main dashboard)."""
    if not API_KEY or not BASE_URL:
        st.error("API_KEY / BASE_URL missing. Add them to `.streamlit/secrets.toml` "
                 "or set them as environment variables.")
        st.stop()
    headers = {"x-api-key": API_KEY}
    all_records, offset, limit, warning = [], 0, 500, None
    while True:
        try:
            resp = _api_get(BASE_URL + "/api/app-case", headers, {"limit": limit, "offset": offset})
            batch = resp.json()["data"]
        except VizvaAPIError as e:
            if all_records:
                warning = "Partial data: " + str(e)[:160]
                break
            st.error("Could not reach the Vizva API: " + str(e))
            st.stop()
        except (ValueError, KeyError) as e:
            if all_records:
                warning = "Malformed response: " + str(e)[:120]
                break
            st.error("Unexpected API payload: " + str(e))
            st.stop()
        if not batch:
            break
        all_records.extend(batch)
        if len(batch) < limit:
            break
        offset += limit
    df = pd.DataFrame(all_records)
    if warning:
        df.attrs["api_warning"] = warning
    return df


def normalize(df):
    """Light normalization — only what this app needs (keep source columns)."""
    df = df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "task_status" in df.columns:
        df["task_status"] = (df["task_status"].fillna("pending").astype(str)
                             .str.strip().str.lower().replace("not done", "pending"))
        df.loc[~df["task_status"].isin(("completed", "rescheduled", "cancelled", "pending")),
               "task_status"] = "pending"
    if "support_name" in df.columns:
        df["support_name"] = df["support_name"].astype(str).str.strip()
    return df


def canon(s):
    """Lowercase + collapse separators -> case-insensitive support matching.
    'Pre-Onboarding  Mock Session', 'PRE ONBOARDING MOCK SESSION',
    'pre onboarding mock session' all collapse to the same key."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(s).lower())).strip()


def pick_col(df, names):
    for n in names:
        if n in df.columns:
            return n
    return None


@st.cache_data(ttl=CACHE_TTL, show_spinner="Filtering Pre-Onboarding Mock Sessions...")
def get_target_df():
    raw = fetch_all_data()
    if raw.empty:
        return pd.DataFrame()
    df = normalize(raw)
    if "support_name" not in df.columns:
        st.error("The API payload has no `support_name` column — cannot filter by support type.")
        st.stop()
    mask = df["support_name"].map(canon) == canon(SUPPORT_TARGET)
    out = df[mask].copy()
    out.attrs["api_warning"] = raw.attrs.get("api_warning")
    return out


# ═══════════════════════════════════════════════════════════════════════
#  SENTIMENT ENGINE
#  score: -100 .. +100   (same scale as the main dashboard, so the two
#  apps stay comparable).  Composition:
#     • rating  x/10 found in text  -> (x/10)*200 - 100
#     • DistilBERT SST-2 p(positive) -> (2p - 1) * 100   [fallback: VADER]
#     • both present -> 50/50 blend
#  label: >= +20 Positive, <= -20 Negative, else Neutral
# ═══════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_sentiment_engine():
    """Prefer DistilBERT; fall back to VADER when torch/transformers are absent."""
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tok = AutoTokenizer.from_pretrained(DISTILBERT_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_MODEL)
        model.eval()
        return {"kind": "bert", "tokenizer": tok, "model": model}
    except Exception:
        if SentimentIntensityAnalyzer is not None:
            return {"kind": "vader", "sia": SentimentIntensityAnalyzer()}
        return {"kind": "none"}


_ENGINE_MEMO = {}

# ── Persistent sentiment cache (run DistilBERT on each text ONCE) ─────
# Scores are stored in a JSON file next to the app. On every run, cached
# feedbacks are served from disk instantly — only NEW/changed feedback
# texts go through the model. Override the location with the
# SENTIMENT_CACHE_PATH env var (e.g. a mounted volume).
SENTIMENT_CACHE_PATH = os.environ.get("SENTIMENT_CACHE_PATH", "sentiment_cache.json")


def load_sentiment_cache():
    if "cache" not in _ENGINE_MEMO:
        cache = {}
        try:
            if os.path.exists(SENTIMENT_CACHE_PATH):
                with open(SENTIMENT_CACHE_PATH, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                # tolerate legacy values; scores are stored as floats
                cache = {k: float(v) for k, v in raw.items() if isinstance(v, (int, float))}
        except Exception:
            cache = {}
        _ENGINE_MEMO["cache"] = cache
    return _ENGINE_MEMO["cache"]


def save_sentiment_cache(new_entries):
    """Persist newly computed scores. Merges into the JSON atomically-ish."""
    if not new_entries:
        return
    cache = load_sentiment_cache()
    cache.update(new_entries)
    try:
        tmp = SENTIMENT_CACHE_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
        os.replace(tmp, SENTIMENT_CACHE_PATH)
    except Exception:
        pass  # cache persistence is best-effort — never break the app on it


def _bert_scores(texts):
    """Batched DistilBERT inference for a list of unique texts -> {-100..+100}."""
    eng = load_sentiment_engine()
    tok, model = eng["tokenizer"], eng["model"]
    import torch
    out = {}
    with torch.no_grad():
        for i in range(0, len(texts), BERT_BATCH):
            chunk = texts[i:i + BERT_BATCH]
            enc = tok(chunk, truncation=True, max_length=BERT_MAXLEN,
                      padding=True, return_tensors="pt")
            probs = torch.softmax(model(**enc).logits, dim=-1)[:, 1].tolist()  # P(positive)
            for t, p in zip(chunk, probs):
                out[t] = round((2.0 * p - 1.0) * 100, 1)
    return out


def _vader_score(sia, text):
    return round(sia.polarity_scores(text)["compound"] * 100, 1)


def rating_out_of_10(text):
    """Parse the FIRST x/10-style rating in the feedback ('5/10', 'rated 7 out of 10')."""
    if not isinstance(text, str):
        return None
    m = RATING_RE.search(text) or SOLO_RE.search(text)
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    return val if 0 <= val <= 10 else None


def sentiment_label(score):
    if score is None or pd.isna(score):
        return None
    if score >= POS_THRESHOLD:
        return "Positive"
    if score <= NEG_THRESHOLD:
        return "Negative"
    return "Neutral"


def sentiment_color(score):
    lbl = sentiment_label(score)
    return SENT_CLR.get(lbl, "#95a5a6")


def analyze_sentiment(df, feedback_col):
    """Vectorised driver: rating extraction + batched BERT/VADER + blend.
    Sentiment is computed ONLY for completed rows (expert feedback exists
    only when the task was completed)."""
    df = df.copy()
    df["sentiment_score"] = None
    df["sentiment_label"] = None
    df["rating_out_of_10"] = None
    if df.empty or feedback_col is None:
        return df

    fb = df[feedback_col]
    has_fb = fb.notna() & (fb.astype(str).str.strip() != "") & \
             (~fb.astype(str).str.strip().str.lower().isin(["nan", "none"]))

    # 1) ratings out of 10 -> 0..10, then mapped to -100..+100
    ratings = fb.where(has_fb).apply(rating_out_of_10)
    df["rating_out_of_10"] = ratings
    rating_score = (ratings / 10.0 * 200.0 - 100.0).where(ratings.notna())

    # 2) model score on unique texts — served from the JSON cache when the
    #    text was seen before; only NEW texts go through the model
    texts = sorted(set(fb[has_fb & ratings.isna()].astype(str).str.strip()))
    text_score = pd.Series(dtype=float)
    eng = load_sentiment_engine()
    cache = load_sentiment_cache()
    cached_hits = {t: cache[t] for t in texts if t in cache}
    new_texts = [t for t in texts if t not in cache]
    newly_computed = {}
    try:
        if eng["kind"] == "bert" and new_texts:
            newly_computed = _bert_scores(new_texts)
        elif eng["kind"] == "vader" and new_texts:
            sia = eng["sia"]
            newly_computed = {t: _vader_score(sia, t) for t in new_texts}
        scores = dict(cached_hits)
        scores.update(newly_computed)
        if newly_computed:
            save_sentiment_cache(newly_computed)
        if scores:
            text_score = pd.Series(scores)
    except Exception as e:
        st.warning(f"Sentiment model failed ({type(e).__name__}: {str(e)[:120]}) — "
                   "falling back to ratings only for this run.")

    model_score = fb.where(has_fb & ratings.isna()).astype(str).str.strip().map(text_score)

    # 3) blend — rating carries the expert's explicit verdict, model reads tone
    combined = rating_score.fillna(model_score)
    both = rating_score.notna() & model_score.notna()
    combined.loc[both] = ((rating_score.loc[both] + model_score.loc[both]) / 2.0).round(1)

    df.loc[has_fb, "sentiment_score"] = combined
    df["sentiment_label"] = df["sentiment_score"].apply(sentiment_label)
    # coerce to numeric — the column starts as object (None) and pandas keeps
    # that dtype, which breaks nlargest/sorting downstream
    df["sentiment_score"] = pd.to_numeric(df["sentiment_score"], errors="coerce")
    df["rating_out_of_10"] = pd.to_numeric(df["rating_out_of_10"], errors="coerce")
    return df


# ═══════════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════════

def month_key(s):
    return s.dt.to_period("M").astype(str)


def negative_keywords(texts, top_n=15):
    """Frequency of meaningful words in negative feedback — quick 'what goes wrong' view."""
    try:
        from nltk.corpus import stopwords as sw
        stop = set(sw.words("english"))
    except Exception:
        stop = set()
    stop |= {"candidate", "session", "mock", "pre", "onboarding", "get", "got",
             "also", "need", "needs", "given", "give", "ok", "okay", "okok"}
    freq = {}
    for t in texts:
        for w in re.findall(r"[a-z']{3,}", str(t).lower()):
            if w not in stop:
                freq[w] = freq.get(w, 0) + 1
    return sorted(freq.items(), key=lambda kv: -kv[1])[:top_n]


def style_label_pill(lbl):
    """Markdown-safe sentiment badge (Streamlit labels don't render raw HTML)."""
    icon = {"Positive": "🟢", "Negative": "🔴", "Neutral": "🟡"}.get(lbl, "⚪")
    return f"{icon} **{lbl}**"


# ═══════════════════════════════════════════════════════════════════════
#  CANDIDATE TIER LIST (OLAP-style: incremental rollup, cached in JSON)
# ═══════════════════════════════════════════════════════════════════════

TIER_CACHE_PATH = os.environ.get("TIER_CACHE_PATH", "candidate_tier_cache.json")
TIER_DEFS = [  # (tier, min_score_inclusive, color)
    ("S", 80,  "#ff7f7f"), ("A", 40, "#ffbf7f"), ("B", 0, "#ffdf7f"),
    ("C", -40, "#ffff7f"), ("D", -101, "#bfff7f"),
]

# Fullscreen CSS lives in the PARENT document (via st.markdown), so it is
# guaranteed to apply — the page renders ONLY the tier board, rows sized
# to exactly 1/5th of the viewport, all fonts bright for dark bg.
TIER_FS_CSS = """
<style>
  [data-testid='stHeader']{display:none!important}
  [data-testid='stSidebar'],[data-testid='stSidebarCollapsed']{display:none!important}
  .vz-jumpbar{display:none!important}
  [data-testid='stMainBlockContainer'],section.main .block-container{
    padding:0.5rem 1rem!important;max-width:100vw!important}
  h1,h2,h3,h4,p,span,div,li,button{color:#e9edf5!important}
  .vz-tier-row{display:flex;height:calc((100vh - 84px)/5);margin-bottom:8px;
    box-sizing:border-box;overflow:hidden}
  .vz-tier-letter{flex:0 0 110px;display:flex;align-items:center;justify-content:center;
    font-weight:800;font-size:3rem;border-radius:8px 0 0 8px;color:#1a1a1a}
  .vz-tier-slot{flex:1;padding:8px 16px;overflow-y:auto;background:rgba(255,255,255,0.04);
    border:1px solid rgba(255,255,255,0.10);border-radius:0 8px 8px 0}
  .vz-chip{display:inline-block;margin:4px;padding:6px 14px;border-radius:8px;
    background:rgba(255,255,255,0.10);border:1px solid rgba(255,255,255,0.22);
    font-size:1.15rem;color:#f4f7fc!important}
  .vz-chip b{color:#ffffff!important}
  .vz-tier-empty{color:#cbd5e1;font-size:1rem}
</style>
"""


def tier_of(avg_score):
    for t, lo, _ in TIER_DEFS:
        if avg_score >= lo:
            return t
    return "D"


@st.cache_data(ttl=CACHE_TTL, show_spinner="Updating candidate tier cache...")
def update_tier_cache(feed_df, cand_col):
    """OLAP-style incremental rollup: only candidates missing from the JSON
    cache get computed; everything else is served as-is. No model calls —
    sentiment scores are already computed/cached upstream."""
    df = feed_df
    tier_cache = {}
    try:
        if os.path.exists(TIER_CACHE_PATH):
            with open(TIER_CACHE_PATH, "r", encoding="utf-8") as f:
                tier_cache = json.load(f)
    except Exception:
        tier_cache = {}

    known = set(tier_cache.keys())
    added = 0
    if cand_col and not df.empty:
        for cand, g in df.groupby(cand_col):
            name = str(cand)
            if name in known:
                continue  # already in OLAP data — skip
            scores = pd.to_numeric(g["sentiment_score"], errors="coerce").dropna()
            if scores.empty:
                continue
            avg = round(float(scores.mean()), 1)
            tier_cache[name] = {
                "avg_sentiment": avg,
                "sessions": int(len(scores)),
                "label": sentiment_label(avg),
                "tier": tier_of(avg),
            }
            added += 1
        try:
            tmp = TIER_CACHE_PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(tier_cache, f, ensure_ascii=False)
            os.replace(tmp, TIER_CACHE_PATH)
        except Exception:
            pass
    return tier_cache, added


def render_tier_section(sdf, cand_col, fullscreen=False):
    """Render the tier board. fullscreen=True -> the WHOLE page is the board
    (bright fonts, rows exactly filling the monitor)."""
    if fullscreen:
        st.markdown(TIER_FS_CSS, unsafe_allow_html=True)
        # best-effort: hide browser chrome too (needs a gesture; F11 always works)
        components_html(
            "<script>try{var D=window.parent.document;"
            "var el=D.documentElement;"
            "var fn=el.requestFullscreen||el.webkitRequestFullscreen;"
            "if(fn&&!D.fullscreenElement){var r=fn.call(el);"
            "if(r&&r.catch)r.catch(function(){})}}catch(e){}</script>",
            height=0)
        ec1, ec2 = st.columns([5, 1])
        with ec2:
            if st.button("✖ Exit Fullscreen", use_container_width=True):
                st.session_state.tier_fs = False
                st.rerun()
    else:
        st.markdown('<a id="sec-tier"></a>', unsafe_allow_html=True)
        st.markdown("## 9 · Candidate Tier List")
        st.markdown(
            "<p style='color:#cbd5e1;font-size:0.92rem;margin:0'>"
            "S-tier = best feedback sentiment (S ≥ 80 · A ≥ 40 · B ≥ 0 · C ≥ −40 · D < −40). "
            "Built OLAP-style: each candidate is scored once and stored in "
            "<code>candidate_tier_cache.json</code> — returning candidates are never "
            "re-analyzed, only new ones get added.</p>",
            unsafe_allow_html=True)
        b1, b2 = st.columns([5, 1])
        with b2:
            if st.button("⛶ Monitor Fullscreen", use_container_width=True):
                st.session_state.tier_fs = True
                st.rerun()

    if sdf is None or sdf.empty or not cand_col:
        st.info("Tier list needs analysed feedback — none in this selection.")
        return

    tier_cache, tier_added = update_tier_cache(
        sdf[[cand_col, "sentiment_score"]].copy(), cand_col)
    if tier_added and not fullscreen:
        st.caption(f"🆕 {tier_added} new candidate(s) added to the tier cache this run.")

    buckets = {t: [] for t, _, _ in TIER_DEFS}
    for name, info in tier_cache.items():
        buckets.setdefault(info.get("tier", "D"), []).append(
            (name, info.get("avg_sentiment", 0)))

    tier_style = (
        "<style>"
        ".vz-tier-row{display:flex;margin-bottom:6px}"
        ".vz-tier-letter{flex:0 0 64px;display:flex;align-items:center;justify-content:center;"
        "font-weight:800;font-size:1.6rem;border-radius:8px 0 0 8px;color:#1a1a1a}"
        ".vz-tier-slot{flex:1;min-height:56px;padding:6px 10px;overflow-y:auto;"
        "background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.10);"
        "border-radius:0 8px 8px 0}"
        ".vz-chip{display:inline-block;margin:3px;padding:4px 10px;border-radius:8px;"
        "background:rgba(255,255,255,0.08);border:1px solid rgba(255,255,255,0.18);"
        "font-size:0.85rem;color:#f0f3fa}"
        "</style>"
    )
    rows_html = ""
    for t, _, color in TIER_DEFS:
        members = sorted(buckets.get(t, []), key=lambda x: -x[1])
        chips = "".join(
            f"<span class='vz-chip' title='score {s:+.0f}'>"
            f"{name}&nbsp;<b style='opacity:0.7;color:#ffffff'>{s:+.0f}</b></span>"
            for name, s in members)
        slot_html = chips if chips else \
            "<span class='vz-tier-empty' style='opacity:0.75;color:#cbd5e1;font-size:0.85rem'>— no candidates yet —</span>"
        rows_html += (
            f"<div class='vz-tier-row'>"
            f"<div class='vz-tier-letter' style='background:{color}'>{t}</div>"
            f"<div class='vz-tier-slot'>{slot_html}</div></div>")
    st.markdown(tier_style + rows_html, unsafe_allow_html=True)

    if fullscreen:
        return  # presentation mode — board only

    tier_tbl = pd.DataFrame(
        [{"Candidate": n, "Tier": i.get("tier"), "Avg Sentiment": i.get("avg_sentiment"),
          "Sessions": i.get("sessions"), "Label": i.get("label")}
         for n, i in sorted(tier_cache.items(), key=lambda kv: -kv[1].get("avg_sentiment", -999))])
    if not tier_tbl.empty:
        st.dataframe(tier_tbl, use_container_width=True, height=300, hide_index=True)
        tcsv = tier_tbl.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download tier list (CSV)", tcsv,
                           file_name="candidate_tier_list.csv", mime="text/csv")


# ═══════════════════════════════════════════════════════════════════════
#  APP
# ═══════════════════════════════════════════════════════════════════════

st.markdown(
    f"""
    <div style='padding:0.2rem 0 0.4rem 0'>
      <h2 style='margin:0'>🚀 Pre-Onboarding Mock Session — Analytics</h2>
      <p style='color:gray;margin:0.2rem 0 0 0'>
        Dedicated deep-dive for support type <b>“{SUPPORT_TARGET}”</b> ·
        case-insensitive matching · sentiment via DistilBERT + x/10 rating blend
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

target_df = get_target_df()

if target_df.empty:
    st.warning("No rows found for support type “" + SUPPORT_TARGET + "”. "
               "Check the exact name in the source system — matching is case/format "
               "insensitive, so this likely means the type genuinely has no rows.")
    st.stop()

warn = target_df.attrs.get("api_warning")
if warn:
    st.warning(warn)

# ── Sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Filters")
    if "date" in target_df.columns and target_df["date"].notna().any():
        dmin = target_df["date"].min().date()
        dmax = target_df["date"].max().date()
        drange = st.date_input("Date range", value=(dmin, dmax),
                               min_value=dmin, max_value=dmax)
        if isinstance(drange, tuple) and len(drange) == 2:
            d_from, d_to = pd.Timestamp(drange[0]), pd.Timestamp(drange[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        else:
            d_from, d_to = pd.Timestamp(dmin), pd.Timestamp(dmax) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    else:
        d_from, d_to = None, None

    statuses = st.multiselect("Task status", list(STATUS_FILTER.keys()),
                              default=list(STATUS_FILTER.keys()))
    st.caption("ℹ️ Rescheduled sessions are excluded from this dashboard.")

    engine = load_sentiment_engine()
    engine_badge = {"bert": "🤖 DistilBERT (SST-2)", "vader": "📦 VADER fallback",
                    "none": "⚠️ none available"}[engine["kind"]]
    st.caption("Sentiment engine: " + engine_badge)

# apply filters
fdf = target_df.copy()
if d_from is not None and "date" in fdf.columns:
    fdf = fdf[(fdf["date"] >= d_from) & (fdf["date"] <= d_to)]
if statuses:
    keep = {STATUS_FILTER[s] for s in statuses}
    fdf = fdf[fdf["task_status"].isin(keep)]

# exclude rescheduled sessions entirely (per product decision)
_rescheduled_ct = int((fdf["task_status"] == "rescheduled").sum())
fdf = fdf[fdf["task_status"] != "rescheduled"].copy()

FEEDBACK_COL = pick_col(fdf, ["feedback", "Feedback", "feedback_text", "case_feedback",
                              "expert_feedback", "comments", "remark", "remarks"])
CAND_COL = pick_col(fdf, ["candidate_name", "case_candidate_name", "candidate_first_name", "candidate"])
EXPERT_COL = pick_col(fdf, ["expert_name", "expert_first_name", "expert"])
TECH_COL = pick_col(fdf, ["candidate_technology", "technology", "tech_canon"])

fdf = analyze_sentiment(fdf, FEEDBACK_COL)

# ── Login gate — everything below runs only when authenticated ────────
if not _check_session():
    login()
    st.stop()

# ── Jump bar — buttons that scroll straight to each insight ──────────
st.markdown(
    """
    <style>
      .vz-jumpbar { position: -webkit-sticky; position: sticky; top: 3.2rem; z-index: 1000;
        display: flex; flex-wrap: wrap; gap: 6px; padding: 8px 10px; border-radius: 12px;
        background: rgba(20, 22, 29, 0.92); border: 1px solid rgba(255, 255, 255, 0.12);
        margin: 0.4rem 0 1rem 0; }
      .vz-jumpbar a { text-decoration: none; font-size: 0.82rem; padding: 4px 12px;
        border-radius: 999px; background: rgba(255, 255, 255, 0.07); color: #e7eaf3;
        border: 1px solid rgba(255, 255, 255, 0.14); white-space: nowrap; }
      .vz-jumpbar a:hover { background: rgba(255, 255, 255, 0.18); }
    </style>
    <div class="vz-jumpbar">
      <a href="#sec-totals">1 · Totals</a>
      <a href="#sec-counts">2 · Counts</a>
      <a href="#sec-sentiment">3 · Sentiment</a>
      <a href="#sec-rankings">4 · Rankings</a>
      <a href="#sec-feedback">💬 All Feedback</a>
      <a href="#sec-completed">5 · Completed</a>
      <a href="#sec-pending">6 · Pending</a>
      <a href="#sec-cancelled">7 · Cancelled</a>
      <a href="#sec-insights">8 · Insights</a>
      <a href="#sec-tier">🏆 Candidate Tier</a>
      <a href="#sec-export">10 · Export</a>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Section 1: headline KPIs ──────────────────────────────────────────
st.markdown('<a id="sec-totals"></a>', unsafe_allow_html=True)
st.markdown("## 1 · Totals")
k = st.columns(6)
total = len(fdf)
completed = fdf[fdf["task_status"] == "completed"]
comp_rate = (len(completed) / total * 100) if total else 0
avg_sent = fdf["sentiment_score"].dropna().mean()
rated = fdf["rating_out_of_10"].dropna()

k[0].metric("Total Sessions", f"{total:,}")
k[1].metric("Completed", f"{len(completed):,}", delta=f"{comp_rate:.0f}% rate",
            delta_color="off")
k[2].metric("Cancelled", int((fdf["task_status"] == "cancelled").sum()))
k[3].metric("Pending", int((fdf["task_status"] == "pending").sum()))
k[4].metric("Feedbacks Analysed", f"{len(fdf['sentiment_score'].dropna()):,}")
k[5].metric("Avg Sentiment", f"{avg_sent:+.1f}" if pd.notna(avg_sent) else "—",
            delta="DistilBERT + /10 blend" if engine["kind"] == "bert" else
                  ("VADER + /10 blend" if engine["kind"] == "vader" else ""),
            delta_color="off")

st.caption(f"📝 {len(fdf['sentiment_score'].dropna()):,} feedbacks analysed · "
           f"⭐ {len(rated):,} carry an explicit x/10 rating"
           + (f" · avg rating {rated.mean():.1f}/10" if len(rated) else ""))

# ── Section 2: month-wise & date-wise counts ──────────────────────────
st.markdown('<a id="sec-counts"></a>', unsafe_allow_html=True)
st.markdown("## 2 · Session counts — month-wise & date-wise")

if "date" not in fdf.columns or fdf["date"].notna().sum() == 0:
    st.info("No `date` values available for this support type.")
else:
    tw = fdf.copy()
    tw["month"] = month_key(tw["date"])
    monthly = (tw.groupby(["month", "task_status"]).size().unstack(fill_value=0)
               .reindex(columns=TASK_ORDER, fill_value=0))
    monthly["Total"] = monthly.sum(axis=1)

    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure()
        for s in TASK_ORDER:
            if s in monthly.columns:
                fig.add_bar(name=TASK_LABEL[s], x=monthly.index, y=monthly[s],
                            marker_color=TASK_CLR[s])
        fig.add_scatter(name="Total", x=monthly.index, y=monthly["Total"],
                        mode="lines+markers+text", text=monthly["Total"],
                        textposition="top center", line=dict(color="#5b6ee1", width=2))
        fig.update_layout(barmode="stack", template="plotly_white", height=380,
                          title="Sessions per month (stacked by status)",
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        disp = monthly.reset_index()
        disp.columns = ["Month"] + [TASK_LABEL.get(c, c) for c in monthly.columns[:-1]] + ["Total"]
        st.dataframe(disp, use_container_width=True, height=380, hide_index=True)

    # date-wise (daily)
    daily = fdf.groupby(fdf["date"].dt.date).size().reset_index(name="Sessions")
    daily.columns = ["Date", "Sessions"]
    daily_c = completed.groupby(completed["date"].dt.date).size().reset_index(name="Completed")
    daily_c.columns = ["Date", "Completed"]   # groupby key comes back as lowercase 'date'
    daily = daily.merge(daily_c, on="Date", how="left").fillna(0)
    daily["Completed"] = daily["Completed"].astype(int)
    c3, c4 = st.columns([3, 2])
    with c3:
        fig2 = go.Figure()
        fig2.add_bar(name="All sessions", x=daily["Date"], y=daily["Sessions"],
                     marker_color="#8896e3")
        fig2.add_bar(name="Completed", x=daily["Date"], y=daily["Completed"],
                     marker_color=TASK_CLR["completed"])
        fig2.update_layout(barmode="overlay", template="plotly_white", height=360,
                           title="Sessions per day (all vs completed)")
        st.plotly_chart(fig2, use_container_width=True)
    with c4:
        recent = daily.sort_values("Date", ascending=False).head(15)
        st.markdown("**Last 15 active days**")
        st.dataframe(recent, use_container_width=True, height=300, hide_index=True)

# ── Section 3: sentiment analysis ─────────────────────────────────────
st.markdown('<a id="sec-sentiment"></a>', unsafe_allow_html=True)
st.markdown("## 3 · Feedback sentiment (completed sessions)")

sdf = fdf.copy()
sdf["sentiment_score"] = pd.to_numeric(sdf["sentiment_score"], errors="coerce")
sdf = sdf[sdf["sentiment_score"].notna()].copy()

# ── Monitor-fullscreen mode: the page becomes ONLY the tier board ─────
if st.session_state.get("tier_fs", False):
    render_tier_section(sdf, CAND_COL, fullscreen=True)
    st.stop()
if sdf.empty:
    st.info("No feedback available for sentiment analysis in this selection.")
else:
    pos = int((sdf["sentiment_score"] >= POS_THRESHOLD).sum())
    neu = int(((sdf["sentiment_score"] > NEG_THRESHOLD) &
               (sdf["sentiment_score"] < POS_THRESHOLD)).sum())
    neg = int((sdf["sentiment_score"] <= NEG_THRESHOLD).sum())

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Avg Sentiment Score", f"{sdf['sentiment_score'].mean():+.1f}")
    s2.metric("Positive (≥ +20)", pos)
    s3.metric("Neutral (−20..+20)", neu)
    s4.metric("Negative (≤ −20)", neg)

    e1, e2, e3 = st.columns(3)
    with e1:
        fig = go.Figure(go.Pie(labels=["Positive", "Neutral", "Negative"],
                               values=[pos, neu, neg], hole=0.55,
                               marker=dict(colors=[SENT_CLR[l] for l in
                                                   ["Positive", "Neutral", "Negative"]])))
        fig.update_layout(title="Sentiment split", template="plotly_white", height=300)
        st.plotly_chart(fig, use_container_width=True)
    with e2:
        fig = px.histogram(sdf, x="sentiment_score", nbins=20,
                           title="Score distribution (−100..+100)")
        fig.update_layout(template="plotly_white", height=300)
        st.plotly_chart(fig, use_container_width=True)
    with e3:
        tr = (sdf.assign(month=month_key(sdf["date"]))
                .groupby("month")["sentiment_score"].mean().reset_index())
        fig = go.Figure(go.Scatter(x=tr["month"], y=tr["sentiment_score"],
                                   mode="lines+markers", line=dict(color="#5b6ee1")))
        fig.add_hline(y=POS_THRESHOLD, line_dash="dot", line_color=SENT_CLR["Positive"])
        fig.add_hline(y=NEG_THRESHOLD, line_dash="dot", line_color=SENT_CLR["Negative"])
        fig.update_layout(title="Avg sentiment by month", template="plotly_white",
                          height=300, yaxis_range=[-105, 105])
        st.plotly_chart(fig, use_container_width=True)

    # rating vs model-score consistency — flags feedback whose words and
    # number disagree (e.g. "great session… 5/10")
    both = sdf[sdf["rating_out_of_10"].notna()].copy()
    if not both.empty:
        st.markdown("**⭐ Explicit x/10 ratings found in feedback** — these are blended "
                    "50/50 with the model tone score.")
        rb = both.groupby("rating_out_of_10").agg(
            Sessions=("sentiment_score", "size"),
            Avg_Sentiment=("sentiment_score", "mean")).reset_index()
        rb.columns = ["Rating (/10)", "Sessions", "Avg Blended Sentiment"]
        rb["Avg Blended Sentiment"] = rb["Avg Blended Sentiment"].round(1)
        st.bar_chart(rb.set_index("Rating (/10)")["Sessions"], height=220)

# ── Section 4: rankings ───────────────────────────────────────────────
st.markdown('<a id="sec-rankings"></a>', unsafe_allow_html=True)
st.markdown("## 4 · Rankings by sentiment score")

if sdf.empty:
    st.info("Rankings need analysed feedback — none in this selection.")
else:
    r1, r2 = st.columns(2)
    if EXPERT_COL:
        with r1:
            st.markdown("#### 👩‍🏫 Expert ranking")
            er = (sdf.groupby(EXPERT_COL)
                    .agg(Sessions=("sentiment_score", "size"),
                         Avg_Sentiment=("sentiment_score", "mean"),
                         Positive=("sentiment_label", lambda s: (s == "Positive").sum()),
                         Negative=("sentiment_label", lambda s: (s == "Negative").sum()))
                    .sort_values(["Avg_Sentiment", "Sessions"], ascending=False)
                    .reset_index())
            er.columns = ["Expert", "Feedbacks", "Avg Sentiment", "Positive", "Negative"]
            er["Avg Sentiment"] = er["Avg Sentiment"].round(1)
            st.dataframe(er, use_container_width=True, hide_index=True)
    if CAND_COL:
        with r2:
            st.markdown("#### 🏆 Top candidates (best feedback)")
            cr = (sdf.groupby(CAND_COL)
                    .agg(Feedbacks=("sentiment_score", "size"),
                         Avg_Sentiment=("sentiment_score", "mean"))
                    .query("Feedbacks >= 1")
                    .sort_values(["Avg_Sentiment", "Feedbacks"], ascending=False)
                    .head(10).reset_index())
            cr.columns = ["Candidate", "Feedbacks", "Avg Sentiment"]
            cr["Avg Sentiment"] = cr["Avg Sentiment"].round(1)
            st.dataframe(cr, use_container_width=True, hide_index=True)

    # ── Scrollable feed of ALL candidate feedbacks, latest on top ──
    st.markdown('<a id="sec-feedback"></a>', unsafe_allow_html=True)
    st.markdown("#### 💬 All candidate feedback — scrollable, latest on top")
    order = st.radio("Sort by", ["Date (newest first)",
                                 "Sentiment score (high → low)",
                                 "Sentiment score (low → high)"],
                     horizontal=True)
    feed = sdf.copy()
    feed["_dt"] = feed["date"] if "date" in feed.columns else pd.NaT
    if order.startswith("Date"):
        feed = feed.sort_values("_dt", ascending=False, na_position="last")
    elif order.startswith("Sentiment score (high"):
        feed = feed.sort_values(["sentiment_score"], ascending=False)
    else:
        feed = feed.sort_values(["sentiment_score"], ascending=True)

    feed_search = st.text_input("🔍 Filter by candidate / feedback keyword",
                                placeholder="e.g. python, communication…")
    if feed_search:
        m = feed.astype(str).apply(
            lambda row: row.str.contains(feed_search, case=False, regex=False).any(), axis=1)
        feed = feed[m]

    # automatic pagination — stays usable as completed sessions grow
    PER_PAGE = 25
    total_feed = len(feed)
    feed_pages = max(1, -(-total_feed // PER_PAGE))
    if "feed_page" not in st.session_state:
        st.session_state.feed_page = 1
    feed_page = min(st.session_state.feed_page, feed_pages)

    f_prev, f_mid, f_next = st.columns([1, 2, 1])
    with f_prev:
        if st.button("⬅️ Prev", disabled=feed_page <= 1, use_container_width=True):
            st.session_state.feed_page -= 1
    with f_mid:
        st.markdown(f"<p style='text-align:center;margin:0.45rem 0'>"
                    f"Page <b>{feed_page}</b> / {feed_pages} · {total_feed} feedbacks</p>",
                    unsafe_allow_html=True)
    with f_next:
        if st.button("Next ➡️", disabled=feed_page >= feed_pages, use_container_width=True):
            st.session_state.feed_page += 1

    chunk = feed.iloc[(feed_page - 1) * PER_PAGE: feed_page * PER_PAGE]
    with st.container(height=620, border=True):
        for _, r in chunk.iterrows():
            who = str(r.get(CAND_COL, "—")) if CAND_COL else "—"
            exp = str(r.get(EXPERT_COL, "")) if EXPERT_COL else ""
            dt = r["_dt"].strftime("%d %b %Y") if pd.notna(r.get("_dt")) else "—"
            score = r["sentiment_score"]
            rating = (f" · ⭐ {r['rating_out_of_10']:.0f}/10"
                      if pd.notna(r.get("rating_out_of_10")) else "")
            fb_text = str(r.get(FEEDBACK_COL, "")) if FEEDBACK_COL else ""
            st.markdown(
                f"**{who}** · {dt} · Expert: {exp or '—'} · "
                f"score `{score:+.0f}` {style_label_pill(r['sentiment_label'])}{rating}"
            )
            st.caption((fb_text[:400] + "…") if len(fb_text) > 400
                       else (fb_text or "_No feedback text recorded._"))
            st.divider()

# ── Section 5: status listings — completed & pending ──────────────────
st.markdown('<a id="sec-completed"></a>', unsafe_allow_html=True)
st.markdown("## 5 · Completed sessions — overview table")

comp = fdf[fdf["task_status"] == "completed"].copy()
if comp.empty:
    st.info("No completed sessions in this selection.")
else:
    list_cols = [c for c in [CAND_COL, EXPERT_COL, TECH_COL, "date",
                             "sentiment_score", "sentiment_label",
                             "rating_out_of_10"] if c and c in comp.columns]
    table = comp[list_cols].sort_values("date", ascending=False) if "date" in comp.columns \
        else comp[list_cols]
    table = table.rename(columns={c: c.replace("_", " ").title() for c in table.columns})
    st.dataframe(table, use_container_width=True, height=420, hide_index=True)
    st.caption(f"{len(comp)} completed sessions — scroll the table for all rows; "
               f"individual feedbacks are in 💬 All candidate feedback above.")

# ── Pending sessions — who is still waiting ───────────────────────────
st.markdown('<a id="sec-pending"></a>', unsafe_allow_html=True)
st.markdown("## 6 · Pending sessions — awaiting scheduling / completion")

pend = fdf[fdf["task_status"] == "pending"].copy()
if pend.empty:
    st.success("No pending sessions in this selection 🎉")
else:
    p_list_cols = [c for c in [CAND_COL, EXPERT_COL, TECH_COL, "date"] if c and c in pend.columns]
    ptable = pend[p_list_cols]
    if "date" in ptable.columns:
        ptable = ptable.sort_values("date", ascending=False)
        ptable["_days_waiting"] = (pd.Timestamp.now().normalize() -
                                   ptable["date"].dt.normalize()).dt.days
    ptable = ptable.rename(columns={c: c.replace("_", " ").title()
                                    for c in ptable.columns})
    st.dataframe(ptable, use_container_width=True, height=360, hide_index=True)
    if "_days_waiting" in ptable.columns:
        oldest = ptable["Days Waiting"].max()
        overdue = int((ptable["Days Waiting"] >= 7).sum())
        p1, p2, p3 = st.columns(3)
        p1.metric("Pending Sessions", len(ptable))
        p2.metric("Oldest Waiting", f"{int(oldest)} days" if pd.notna(oldest) else "—")
        p3.metric("Waiting ≥ 7 Days", overdue)
        st.caption("Older pending sessions bubble up by date — chase the ≥ 7 days ones first.")

# ── Cancelled sessions — for the record ───────────────────────────────
st.markdown('<a id="sec-cancelled"></a>', unsafe_allow_html=True)
st.markdown("## 7 · Cancelled sessions")

canc = fdf[fdf["task_status"] == "cancelled"].copy()
if canc.empty:
    st.success("No cancelled sessions in this selection 🎉")
else:
    c_list_cols = [c for c in [CAND_COL, EXPERT_COL, TECH_COL, "date"] if c and c in canc.columns]
    ctable = canc[c_list_cols]
    if "date" in ctable.columns:
        ctable = ctable.sort_values("date", ascending=False)
    ctable = ctable.rename(columns={c: c.replace("_", " ").title() for c in ctable.columns})
    st.dataframe(ctable, use_container_width=True, height=300, hide_index=True)
    st.caption(f"{len(ctable)} cancelled sessions in this selection.")

# ── Section 6: extra insights ─────────────────────────────────────────
st.markdown('<a id="sec-insights"></a>', unsafe_allow_html=True)
st.markdown("## 8 · Additional insights")

i1, i2, i3 = st.columns(3)

with i1:
    st.markdown("#### 📅 Weekday pattern")
    if "date" in fdf.columns and fdf["date"].notna().any():
        wd = fdf.assign(dow=fdf["date"].dt.day_name())
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        cnt = wd["dow"].value_counts().reindex(order, fill_value=0)
        fig = go.Figure(go.Bar(x=cnt.index, y=cnt.values, marker_color="#8896e3"))
        fig.update_layout(template="plotly_white", height=280, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)

with i2:
    st.markdown("#### 📈 Month-over-month growth")
    if "date" in fdf.columns and fdf["date"].notna().any():
        mcnt = month_key(fdf["date"]).value_counts().sort_index()
        growth = mcnt.pct_change() * 100
        last_m, last_g = mcnt.index[-1], growth.iloc[-1]
        if pd.notna(last_g):
            st.metric(f"Sessions in {last_m}", f"{mcnt.iloc[-1]:,}",
                      delta=f"{last_g:+.0f}% vs prev month",
                      delta_color="normal" if last_g >= 0 else "inverse")
        st.bar_chart(mcnt, height=220)

with i3:
    st.markdown("#### 🚩 What drags sentiment down")
    neg_texts = sdf.loc[sdf["sentiment_score"] <= NEG_THRESHOLD, FEEDBACK_COL] \
        if FEEDBACK_COL and not sdf.empty else pd.Series(dtype=str)
    kw = negative_keywords(neg_texts.tolist()) if len(neg_texts) else []
    if kw:
        kw_df = pd.DataFrame(kw, columns=["Word", "Mentions"]).set_index("Word")
        st.bar_chart(kw_df["Mentions"], height=220)
        st.caption("Most frequent words in negative feedback — fix these first.")
    else:
        st.success("No negative feedback in this selection 🎉")

# ── Normal (inline) tier section — same renderer as fullscreen mode ──
render_tier_section(sdf, CAND_COL, fullscreen=False)


# ═══════════════════════════════════════════════════════════════════════
#  APP
# ═══════════════════════════════════════════════════════════════════════

st.markdown(
    f"""
    <div style='padding:0.2rem 0 0.4rem 0'>
      <h2 style='margin:0'>🚀 Pre-Onboarding Mock Session — Analytics</h2>
      <p style='color:gray;margin:0.2rem 0 0 0'>
        Dedicated deep-dive for support type <b>“{SUPPORT_TARGET}”</b> ·
        case-insensitive matching · sentiment via DistilBERT + x/10 rating blend
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

target_df = get_target_df()

if target_df.empty:
    st.warning("No rows found for support type “" + SUPPORT_TARGET + "”. "
               "Check the exact name in the source system — matching is case/format "
               "insensitive, so this likely means the type genuinely has no rows.")
    st.stop()

warn = target_df.attrs.get("api_warning")
if warn:
    st.warning(warn)

# ── Sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Filters")
    if "date" in target_df.columns and target_df["date"].notna().any():
        dmin = target_df["date"].min().date()
        dmax = target_df["date"].max().date()
        drange = st.date_input("Date range", value=(dmin, dmax),
                               min_value=dmin, max_value=dmax)
        if isinstance(drange, tuple) and len(drange) == 2:
            d_from, d_to = pd.Timestamp(drange[0]), pd.Timestamp(drange[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        else:
            d_from, d_to = pd.Timestamp(dmin), pd.Timestamp(dmax) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    else:
        d_from, d_to = None, None

    statuses = st.multiselect("Task status", list(STATUS_FILTER.keys()),
                              default=list(STATUS_FILTER.keys()))
    st.caption("ℹ️ Rescheduled sessions are excluded from this dashboard.")

    engine = load_sentiment_engine()
    engine_badge = {"bert": "🤖 DistilBERT (SST-2)", "vader": "📦 VADER fallback",
                    "none": "⚠️ none available"}[engine["kind"]]
    st.caption("Sentiment engine: " + engine_badge)

# apply filters
fdf = target_df.copy()
if d_from is not None and "date" in fdf.columns:
    fdf = fdf[(fdf["date"] >= d_from) & (fdf["date"] <= d_to)]
if statuses:
    keep = {STATUS_FILTER[s] for s in statuses}
    fdf = fdf[fdf["task_status"].isin(keep)]

# exclude rescheduled sessions entirely (per product decision)
_rescheduled_ct = int((fdf["task_status"] == "rescheduled").sum())
fdf = fdf[fdf["task_status"] != "rescheduled"].copy()

FEEDBACK_COL = pick_col(fdf, ["feedback", "Feedback", "feedback_text", "case_feedback",
                              "expert_feedback", "comments", "remark", "remarks"])
CAND_COL = pick_col(fdf, ["candidate_name", "case_candidate_name", "candidate_first_name", "candidate"])
EXPERT_COL = pick_col(fdf, ["expert_name", "expert_first_name", "expert"])
TECH_COL = pick_col(fdf, ["candidate_technology", "technology", "tech_canon"])

fdf = analyze_sentiment(fdf, FEEDBACK_COL)

# ── Login gate — everything below runs only when authenticated ────────
if not _check_session():
    login()
    st.stop()

# ── Jump bar — buttons that scroll straight to each insight ──────────
st.markdown(
    """
    <style>
      .vz-jumpbar { position: -webkit-sticky; position: sticky; top: 3.2rem; z-index: 1000;
        display: flex; flex-wrap: wrap; gap: 6px; padding: 8px 10px; border-radius: 12px;
        background: rgba(20, 22, 29, 0.92); border: 1px solid rgba(255, 255, 255, 0.12);
        margin: 0.4rem 0 1rem 0; }
      .vz-jumpbar a { text-decoration: none; font-size: 0.82rem; padding: 4px 12px;
        border-radius: 999px; background: rgba(255, 255, 255, 0.07); color: #e7eaf3;
        border: 1px solid rgba(255, 255, 255, 0.14); white-space: nowrap; }
      .vz-jumpbar a:hover { background: rgba(255, 255, 255, 0.18); }
    </style>
    <div class="vz-jumpbar">
      <a href="#sec-totals">1 · Totals</a>
      <a href="#sec-counts">2 · Counts</a>
      <a href="#sec-sentiment">3 · Sentiment</a>
      <a href="#sec-rankings">4 · Rankings</a>
      <a href="#sec-feedback">💬 All Feedback</a>
      <a href="#sec-completed">5 · Completed</a>
      <a href="#sec-pending">6 · Pending</a>
      <a href="#sec-cancelled">7 · Cancelled</a>
      <a href="#sec-insights">8 · Insights</a>
      <a href="#sec-tier">🏆 Candidate Tier</a>
      <a href="#sec-export">10 · Export</a>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Section 1: headline KPIs ──────────────────────────────────────────
st.markdown('<a id="sec-totals"></a>', unsafe_allow_html=True)
st.markdown("## 1 · Totals")
k = st.columns(6)
total = len(fdf)
completed = fdf[fdf["task_status"] == "completed"]
comp_rate = (len(completed) / total * 100) if total else 0
avg_sent = fdf["sentiment_score"].dropna().mean()
rated = fdf["rating_out_of_10"].dropna()

k[0].metric("Total Sessions", f"{total:,}")
k[1].metric("Completed", f"{len(completed):,}", delta=f"{comp_rate:.0f}% rate",
            delta_color="off")
k[2].metric("Cancelled", int((fdf["task_status"] == "cancelled").sum()))
k[3].metric("Pending", int((fdf["task_status"] == "pending").sum()))
k[4].metric("Feedbacks Analysed", f"{len(fdf['sentiment_score'].dropna()):,}")
k[5].metric("Avg Sentiment", f"{avg_sent:+.1f}" if pd.notna(avg_sent) else "—",
            delta="DistilBERT + /10 blend" if engine["kind"] == "bert" else
                  ("VADER + /10 blend" if engine["kind"] == "vader" else ""),
            delta_color="off")

st.caption(f"📝 {len(fdf['sentiment_score'].dropna()):,} feedbacks analysed · "
           f"⭐ {len(rated):,} carry an explicit x/10 rating"
           + (f" · avg rating {rated.mean():.1f}/10" if len(rated) else ""))

# ── Section 2: month-wise & date-wise counts ──────────────────────────
st.markdown('<a id="sec-counts"></a>', unsafe_allow_html=True)
st.markdown("## 2 · Session counts — month-wise & date-wise")

if "date" not in fdf.columns or fdf["date"].notna().sum() == 0:
    st.info("No `date` values available for this support type.")
else:
    tw = fdf.copy()
    tw["month"] = month_key(tw["date"])
    monthly = (tw.groupby(["month", "task_status"]).size().unstack(fill_value=0)
               .reindex(columns=TASK_ORDER, fill_value=0))
    monthly["Total"] = monthly.sum(axis=1)

    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure()
        for s in TASK_ORDER:
            if s in monthly.columns:
                fig.add_bar(name=TASK_LABEL[s], x=monthly.index, y=monthly[s],
                            marker_color=TASK_CLR[s])
        fig.add_scatter(name="Total", x=monthly.index, y=monthly["Total"],
                        mode="lines+markers+text", text=monthly["Total"],
                        textposition="top center", line=dict(color="#5b6ee1", width=2))
        fig.update_layout(barmode="stack", template="plotly_white", height=380,
                          title="Sessions per month (stacked by status)",
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        disp = monthly.reset_index()
        disp.columns = ["Month"] + [TASK_LABEL.get(c, c) for c in monthly.columns[:-1]] + ["Total"]
        st.dataframe(disp, use_container_width=True, height=380, hide_index=True)

    # date-wise (daily)
    daily = fdf.groupby(fdf["date"].dt.date).size().reset_index(name="Sessions")
    daily.columns = ["Date", "Sessions"]
    daily_c = completed.groupby(completed["date"].dt.date).size().reset_index(name="Completed")
    daily_c.columns = ["Date", "Completed"]   # groupby key comes back as lowercase 'date'
    daily = daily.merge(daily_c, on="Date", how="left").fillna(0)
    daily["Completed"] = daily["Completed"].astype(int)
    c3, c4 = st.columns([3, 2])
    with c3:
        fig2 = go.Figure()
        fig2.add_bar(name="All sessions", x=daily["Date"], y=daily["Sessions"],
                     marker_color="#8896e3")
        fig2.add_bar(name="Completed", x=daily["Date"], y=daily["Completed"],
                     marker_color=TASK_CLR["completed"])
        fig2.update_layout(barmode="overlay", template="plotly_white", height=360,
                           title="Sessions per day (all vs completed)")
        st.plotly_chart(fig2, use_container_width=True)
    with c4:
        recent = daily.sort_values("Date", ascending=False).head(15)
        st.markdown("**Last 15 active days**")
        st.dataframe(recent, use_container_width=True, height=300, hide_index=True)

# ── Section 3: sentiment analysis ─────────────────────────────────────
st.markdown('<a id="sec-sentiment"></a>', unsafe_allow_html=True)
st.markdown("## 3 · Feedback sentiment (completed sessions)")

sdf = fdf.copy()
sdf["sentiment_score"] = pd.to_numeric(sdf["sentiment_score"], errors="coerce")
sdf = sdf[sdf["sentiment_score"].notna()].copy()
if sdf.empty:
    st.info("No feedback available for sentiment analysis in this selection.")
else:
    pos = int((sdf["sentiment_score"] >= POS_THRESHOLD).sum())
    neu = int(((sdf["sentiment_score"] > NEG_THRESHOLD) &
               (sdf["sentiment_score"] < POS_THRESHOLD)).sum())
    neg = int((sdf["sentiment_score"] <= NEG_THRESHOLD).sum())

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Avg Sentiment Score", f"{sdf['sentiment_score'].mean():+.1f}")
    s2.metric("Positive (≥ +20)", pos)
    s3.metric("Neutral (−20..+20)", neu)
    s4.metric("Negative (≤ −20)", neg)

    e1, e2, e3 = st.columns(3)
    with e1:
        fig = go.Figure(go.Pie(labels=["Positive", "Neutral", "Negative"],
                               values=[pos, neu, neg], hole=0.55,
                               marker=dict(colors=[SENT_CLR[l] for l in
                                                   ["Positive", "Neutral", "Negative"]])))
        fig.update_layout(title="Sentiment split", template="plotly_white", height=300)
        st.plotly_chart(fig, use_container_width=True)
    with e2:
        fig = px.histogram(sdf, x="sentiment_score", nbins=20,
                           title="Score distribution (−100..+100)")
        fig.update_layout(template="plotly_white", height=300)
        st.plotly_chart(fig, use_container_width=True)
    with e3:
        tr = (sdf.assign(month=month_key(sdf["date"]))
                .groupby("month")["sentiment_score"].mean().reset_index())
        fig = go.Figure(go.Scatter(x=tr["month"], y=tr["sentiment_score"],
                                   mode="lines+markers", line=dict(color="#5b6ee1")))
        fig.add_hline(y=POS_THRESHOLD, line_dash="dot", line_color=SENT_CLR["Positive"])
        fig.add_hline(y=NEG_THRESHOLD, line_dash="dot", line_color=SENT_CLR["Negative"])
        fig.update_layout(title="Avg sentiment by month", template="plotly_white",
                          height=300, yaxis_range=[-105, 105])
        st.plotly_chart(fig, use_container_width=True)

    # rating vs model-score consistency — flags feedback whose words and
    # number disagree (e.g. "great session… 5/10")
    both = sdf[sdf["rating_out_of_10"].notna()].copy()
    if not both.empty:
        st.markdown("**⭐ Explicit x/10 ratings found in feedback** — these are blended "
                    "50/50 with the model tone score.")
        rb = both.groupby("rating_out_of_10").agg(
            Sessions=("sentiment_score", "size"),
            Avg_Sentiment=("sentiment_score", "mean")).reset_index()
        rb.columns = ["Rating (/10)", "Sessions", "Avg Blended Sentiment"]
        rb["Avg Blended Sentiment"] = rb["Avg Blended Sentiment"].round(1)
        st.bar_chart(rb.set_index("Rating (/10)")["Sessions"], height=220)

# ── Section 4: rankings ───────────────────────────────────────────────
st.markdown('<a id="sec-rankings"></a>', unsafe_allow_html=True)
st.markdown("## 4 · Rankings by sentiment score")

if sdf.empty:
    st.info("Rankings need analysed feedback — none in this selection.")
else:
    r1, r2 = st.columns(2)
    if EXPERT_COL:
        with r1:
            st.markdown("#### 👩‍🏫 Expert ranking")
            er = (sdf.groupby(EXPERT_COL)
                    .agg(Sessions=("sentiment_score", "size"),
                         Avg_Sentiment=("sentiment_score", "mean"),
                         Positive=("sentiment_label", lambda s: (s == "Positive").sum()),
                         Negative=("sentiment_label", lambda s: (s == "Negative").sum()))
                    .sort_values(["Avg_Sentiment", "Sessions"], ascending=False)
                    .reset_index())
            er.columns = ["Expert", "Feedbacks", "Avg Sentiment", "Positive", "Negative"]
            er["Avg Sentiment"] = er["Avg Sentiment"].round(1)
            st.dataframe(er, use_container_width=True, hide_index=True)
    if CAND_COL:
        with r2:
            st.markdown("#### 🏆 Top candidates (best feedback)")
            cr = (sdf.groupby(CAND_COL)
                    .agg(Feedbacks=("sentiment_score", "size"),
                         Avg_Sentiment=("sentiment_score", "mean"))
                    .query("Feedbacks >= 1")
                    .sort_values(["Avg_Sentiment", "Feedbacks"], ascending=False)
                    .head(10).reset_index())
            cr.columns = ["Candidate", "Feedbacks", "Avg Sentiment"]
            cr["Avg Sentiment"] = cr["Avg Sentiment"].round(1)
            st.dataframe(cr, use_container_width=True, hide_index=True)

    # ── Scrollable feed of ALL candidate feedbacks, latest on top ──
    st.markdown('<a id="sec-feedback"></a>', unsafe_allow_html=True)
    st.markdown("#### 💬 All candidate feedback — scrollable, latest on top")
    order = st.radio("Sort by", ["Date (newest first)",
                                 "Sentiment score (high → low)",
                                 "Sentiment score (low → high)"],
                     horizontal=True)
    feed = sdf.copy()
    feed["_dt"] = feed["date"] if "date" in feed.columns else pd.NaT
    if order.startswith("Date"):
        feed = feed.sort_values("_dt", ascending=False, na_position="last")
    elif order.startswith("Sentiment score (high"):
        feed = feed.sort_values(["sentiment_score"], ascending=False)
    else:
        feed = feed.sort_values(["sentiment_score"], ascending=True)

    feed_search = st.text_input("🔍 Filter by candidate / feedback keyword",
                                placeholder="e.g. python, communication…")
    if feed_search:
        m = feed.astype(str).apply(
            lambda row: row.str.contains(feed_search, case=False, regex=False).any(), axis=1)
        feed = feed[m]

    # automatic pagination — stays usable as completed sessions grow
    PER_PAGE = 25
    total_feed = len(feed)
    feed_pages = max(1, -(-total_feed // PER_PAGE))
    if "feed_page" not in st.session_state:
        st.session_state.feed_page = 1
    feed_page = min(st.session_state.feed_page, feed_pages)

    f_prev, f_mid, f_next = st.columns([1, 2, 1])
    with f_prev:
        if st.button("⬅️ Prev", disabled=feed_page <= 1, use_container_width=True):
            st.session_state.feed_page -= 1
    with f_mid:
        st.markdown(f"<p style='text-align:center;margin:0.45rem 0'>"
                    f"Page <b>{feed_page}</b> / {feed_pages} · {total_feed} feedbacks</p>",
                    unsafe_allow_html=True)
    with f_next:
        if st.button("Next ➡️", disabled=feed_page >= feed_pages, use_container_width=True):
            st.session_state.feed_page += 1

    chunk = feed.iloc[(feed_page - 1) * PER_PAGE: feed_page * PER_PAGE]
    with st.container(height=620, border=True):
        for _, r in chunk.iterrows():
            who = str(r.get(CAND_COL, "—")) if CAND_COL else "—"
            exp = str(r.get(EXPERT_COL, "")) if EXPERT_COL else ""
            dt = r["_dt"].strftime("%d %b %Y") if pd.notna(r.get("_dt")) else "—"
            score = r["sentiment_score"]
            rating = (f" · ⭐ {r['rating_out_of_10']:.0f}/10"
                      if pd.notna(r.get("rating_out_of_10")) else "")
            fb_text = str(r.get(FEEDBACK_COL, "")) if FEEDBACK_COL else ""
            st.markdown(
                f"**{who}** · {dt} · Expert: {exp or '—'} · "
                f"score `{score:+.0f}` {style_label_pill(r['sentiment_label'])}{rating}"
            )
            st.caption((fb_text[:400] + "…") if len(fb_text) > 400
                       else (fb_text or "_No feedback text recorded._"))
            st.divider()

# ── Section 5: status listings — completed & pending ──────────────────
st.markdown('<a id="sec-completed"></a>', unsafe_allow_html=True)
st.markdown("## 5 · Completed sessions — overview table")

comp = fdf[fdf["task_status"] == "completed"].copy()
if comp.empty:
    st.info("No completed sessions in this selection.")
else:
    list_cols = [c for c in [CAND_COL, EXPERT_COL, TECH_COL, "date",
                             "sentiment_score", "sentiment_label",
                             "rating_out_of_10"] if c and c in comp.columns]
    table = comp[list_cols].sort_values("date", ascending=False) if "date" in comp.columns \
        else comp[list_cols]
    table = table.rename(columns={c: c.replace("_", " ").title() for c in table.columns})
    st.dataframe(table, use_container_width=True, height=420, hide_index=True)
    st.caption(f"{len(comp)} completed sessions — scroll the table for all rows; "
               f"individual feedbacks are in 💬 All candidate feedback above.")

# ── Pending sessions — who is still waiting ───────────────────────────
st.markdown('<a id="sec-pending"></a>', unsafe_allow_html=True)
st.markdown("## 6 · Pending sessions — awaiting scheduling / completion")

pend = fdf[fdf["task_status"] == "pending"].copy()
if pend.empty:
    st.success("No pending sessions in this selection 🎉")
else:
    p_list_cols = [c for c in [CAND_COL, EXPERT_COL, TECH_COL, "date"] if c and c in pend.columns]
    ptable = pend[p_list_cols]
    if "date" in ptable.columns:
        ptable = ptable.sort_values("date", ascending=False)
        ptable["_days_waiting"] = (pd.Timestamp.now().normalize() -
                                   ptable["date"].dt.normalize()).dt.days
    ptable = ptable.rename(columns={c: c.replace("_", " ").title()
                                    for c in ptable.columns})
    st.dataframe(ptable, use_container_width=True, height=360, hide_index=True)
    if "_days_waiting" in ptable.columns:
        oldest = ptable["Days Waiting"].max()
        overdue = int((ptable["Days Waiting"] >= 7).sum())
        p1, p2, p3 = st.columns(3)
        p1.metric("Pending Sessions", len(ptable))
        p2.metric("Oldest Waiting", f"{int(oldest)} days" if pd.notna(oldest) else "—")
        p3.metric("Waiting ≥ 7 Days", overdue)
        st.caption("Older pending sessions bubble up by date — chase the ≥ 7 days ones first.")

# ── Cancelled sessions — for the record ───────────────────────────────
st.markdown('<a id="sec-cancelled"></a>', unsafe_allow_html=True)
st.markdown("## 7 · Cancelled sessions")

canc = fdf[fdf["task_status"] == "cancelled"].copy()
if canc.empty:
    st.success("No cancelled sessions in this selection 🎉")
else:
    c_list_cols = [c for c in [CAND_COL, EXPERT_COL, TECH_COL, "date"] if c and c in canc.columns]
    ctable = canc[c_list_cols]
    if "date" in ctable.columns:
        ctable = ctable.sort_values("date", ascending=False)
    ctable = ctable.rename(columns={c: c.replace("_", " ").title() for c in ctable.columns})
    st.dataframe(ctable, use_container_width=True, height=300, hide_index=True)
    st.caption(f"{len(ctable)} cancelled sessions in this selection.")

# ── Section 6: extra insights ─────────────────────────────────────────
st.markdown('<a id="sec-insights"></a>', unsafe_allow_html=True)
st.markdown("## 8 · Additional insights")

i1, i2, i3 = st.columns(3)

with i1:
    st.markdown("#### 📅 Weekday pattern")
    if "date" in fdf.columns and fdf["date"].notna().any():
        wd = fdf.assign(dow=fdf["date"].dt.day_name())
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        cnt = wd["dow"].value_counts().reindex(order, fill_value=0)
        fig = go.Figure(go.Bar(x=cnt.index, y=cnt.values, marker_color="#8896e3"))
        fig.update_layout(template="plotly_white", height=280, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)

with i2:
    st.markdown("#### 📈 Month-over-month growth")
    if "date" in fdf.columns and fdf["date"].notna().any():
        mcnt = month_key(fdf["date"]).value_counts().sort_index()
        growth = mcnt.pct_change() * 100
        last_m, last_g = mcnt.index[-1], growth.iloc[-1]
        if pd.notna(last_g):
            st.metric(f"Sessions in {last_m}", f"{mcnt.iloc[-1]:,}",
                      delta=f"{last_g:+.0f}% vs prev month",
                      delta_color="normal" if last_g >= 0 else "inverse")
        st.bar_chart(mcnt, height=220)

with i3:
    st.markdown("#### 🚩 What drags sentiment down")
    neg_texts = sdf.loc[sdf["sentiment_score"] <= NEG_THRESHOLD, FEEDBACK_COL] \
        if FEEDBACK_COL and not sdf.empty else pd.Series(dtype=str)
    kw = negative_keywords(neg_texts.tolist()) if len(neg_texts) else []
    if kw:
        kw_df = pd.DataFrame(kw, columns=["Word", "Mentions"]).set_index("Word")
        st.bar_chart(kw_df["Mentions"], height=220)
        st.caption("Most frequent words in negative feedback — fix these first.")
    else:
        st.success("No negative feedback in this selection 🎉")



# ── Export ────────────────────────────────────────────────────────────
st.markdown('<a id="sec-export"></a>', unsafe_allow_html=True)
st.markdown("## 10 · Export")
csv = fdf.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download full analyzed data (CSV)", csv,
                   file_name="pre_onboarding_mock_sessions_analyzed.csv",
                   mime="text/csv")

st.caption(f"Data refreshes every {CACHE_TTL // 60} min · engine: "
           f"{DISTILBERT_MODEL if engine['kind'] == 'bert' else 'VADER (fallback)'} · "
           "scores blend model tone with explicit x/10 ratings (50/50).")
