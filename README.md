# 🚀 Pre-Onboarding Mock Session — Analytics Dashboard

A standalone Streamlit app dedicated to the **"Pre-Onboarding Mock Session"**
support type. Sibling to the main `vizva_dashboard_v28_8.py` — same Vizva API
source and secrets, but scoped entirely to this one support type.

## What it shows

1. **Totals** — total sessions, Completed / Rescheduled / Cancelled / Pending, completion rate, average sentiment
2. **Counts** — month-wise stacked bars + table, date-wise daily chart (all vs completed), last-15-active-days
3. **Feedback sentiment** (completed sessions) — split donut, score histogram, monthly trend, explicit x/10 rating distribution
4. **Rankings** — expert leaderboard and Top-10 candidates by average sentiment, plus Best-5 / Lowest-5 feedbacks shown verbatim
5. **Candidate listing** — every completed session with the **expert feedback shown inline** (search by keyword, filter by sentiment, paginated)
6. **Additional insights** — weekday pattern, month-over-month growth, negative-keyword extraction ("what drags sentiment down"), full CSV export

## Sentiment engine

| Layer | Detail |
|---|---|
| Model | **DistilBERT** — `distilbert-base-uncased-finetuned-sst-2-english` (~268 MB, CPU-friendly) |
| Fallback | **VADER** (pure NLTK) — automatic if `transformers`/`torch` are not installed |
| x/10 ratings | Ratings found in feedback text (`5/10`, `7 out of 10`, `rating: 8`) are parsed and **blended 50/50** with the model tone score — mapped onto the same −100…+100 scale |
| Labels | ≥ +20 Positive · ≤ −20 Negative · else Neutral (same cut-offs as the main dashboard, so scores are comparable across apps) |

Support-type matching is **case- and format-insensitive** — `"Pre-Onboarding Mock Session"`, `"PRE ONBOARDING MOCK SESSION"` and `"pre onboarding mock session"` all match.

## Run locally

```bash
pip install -r requirements.txt

# add your secrets (never committed)
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
#   then edit .streamlit/secrets.toml with the real API_KEY / BASE_URL

streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder to GitHub (this repo layout is ready as-is).
2. On [share.streamlit.io](https://share.streamlit.io) → **New app** → pick the repo/branch → main file: `app.py`.
3. In the app's **Settings → Secrets**, paste:

```toml
API_KEY = "your-vizva-api-key-here"
BASE_URL = "https://your-vizva-api-base-url"
```

## Files

```
├── app.py                          # the entire app (single file)
├── requirements.txt                # Python deps (incl. transformers + torch)
├── .streamlit/
│   └── secrets.toml.example        # template — copy to secrets.toml, don't commit
└── .gitignore                      # keeps secrets out of git
```

## Notes

- Data refreshes every **10 minutes** (cached, same window as the main dashboard).
- If `transformers`/`torch` are removed from `requirements.txt`, the app still runs on VADER — the sidebar badge shows which engine is live.
- First run after adding DistilBERT downloads the model (~268 MB) once, then it's cached.
