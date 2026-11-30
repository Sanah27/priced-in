"""
Score headline sentiment with FinBERT and aggregate it to news days.

Runs in the isolated environment .venv-sentiment (torch + transformers), so
the main conda environment's huggingface_hub / datasets stay untouched:

    python -m venv .venv-sentiment
    .venv-sentiment/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv-sentiment/Scripts/python -m pip install transformers pandas pyarrow
    .venv-sentiment/Scripts/python scripts/score_sentiment.py

Model: ProsusAI/finbert, pinned to a fixed revision. Each distinct headline
is scored once; per headline:
    p_pos, p_neg, p_neu   softmax probabilities
    score = p_pos - p_neg (in [-1, 1])
    label = argmax class

Inputs (read only)
    data/processed/news_2017_2023.parquet
    data/processed/headline_returns.parquet   (headline -> event day)
Outputs (data/processed/sentiment/)
    title_scores.parquet       one row per distinct title
    headline_sentiment.parquet one row per headline, with its event day
    event_sentiment.parquet    one row per (ticker, event day):
                               mean score, counts by label, net tone
    run_info.json              model, revision, library versions, timing
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROCESSED / "sentiment"

MODEL = "ProsusAI/finbert"
REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
BATCH = 128
MAX_LEN = 64
CHECKPOINT_EVERY = 100          # batches

TITLE_SCORES = OUT_DIR / "title_scores.parquet"
PARTIAL = OUT_DIR / "title_scores.partial.parquet"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def score_titles(titles):
    torch.set_num_threads(max(1, torch.get_num_threads()))
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION).eval()
    id2label = model.config.id2label
    cols = [f"p_{id2label[i][:3]}" for i in range(len(id2label))]   # p_pos, p_neg, p_neu

    done = pd.read_parquet(PARTIAL) if PARTIAL.exists() else pd.DataFrame(columns=["Article_title"] + cols)
    todo = [t for t in titles if t not in set(done["Article_title"])]
    log(f"{len(titles):,} distinct titles | {len(done):,} already scored | {len(todo):,} to do")

    # sort by length so each batch pads to similar lengths (faster on CPU)
    todo.sort(key=len)
    parts, t0 = [done], time.time()
    with torch.inference_mode():
        for b, start in enumerate(range(0, len(todo), BATCH), start=1):
            chunk = todo[start:start + BATCH]
            enc = tok(chunk, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            p = torch.softmax(model(**enc).logits, dim=-1).numpy()
            parts.append(pd.DataFrame(p, columns=cols).assign(Article_title=chunk))
            if b % CHECKPOINT_EVERY == 0 or start + BATCH >= len(todo):
                pd.concat(parts, ignore_index=True).to_parquet(PARTIAL, index=False)
                n = min(start + BATCH, len(todo))
                rate = n / (time.time() - t0)
                log(f"{n:,}/{len(todo):,} scored | {rate:.0f} titles/s | "
                    f"ETA {(len(todo) - n) / rate / 60:.1f} min")

    scores = pd.concat(parts, ignore_index=True)
    scores["score"] = scores["p_pos"] - scores["p_neg"]
    scores["label"] = scores[["p_pos", "p_neg", "p_neu"]].idxmax(axis=1).str[2:].map(
        {"pos": "positive", "neg": "negative", "neu": "neutral"})
    return scores[["Article_title", "p_pos", "p_neg", "p_neu", "score", "label"]]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    news = pd.read_parquet(PROCESSED / "news_2017_2023.parquet")
    titles = news["Article_title"].dropna().unique().tolist()

    scores = score_titles(titles)
    scores.to_parquet(TITLE_SCORES, index=False)
    if PARTIAL.exists():
        PARTIAL.unlink()

    # headline level: each headline with its event day (from the returns step)
    hr = pd.read_parquet(PROCESSED / "headline_returns.parquet",
                         columns=["Date", "Stock_symbol", "Article_title", "Url",
                                  "Publisher", "Source", "event_date", "in_sample"])
    headlines = hr.merge(scores, on="Article_title", how="left")
    headlines.to_parquet(OUT_DIR / "headline_sentiment.parquet", index=False)

    # news-day level
    g = headlines.groupby(["Stock_symbol", "event_date"])
    events = g.agg(
        n_headlines=("score", "size"),
        mean_score=("score", "mean"),
        max_pos=("p_pos", "max"),
        max_neg=("p_neg", "max"),
        n_positive=("label", lambda s: (s == "positive").sum()),
        n_negative=("label", lambda s: (s == "negative").sum()),
        n_neutral=("label", lambda s: (s == "neutral").sum()),
        in_sample=("in_sample", "first"),
    ).reset_index().rename(columns={"Stock_symbol": "ticker"})
    events["net_tone"] = (events["n_positive"] - events["n_negative"]) / events["n_headlines"]
    events.to_parquet(OUT_DIR / "event_sentiment.parquet", index=False)

    info = {
        "model": MODEL, "revision": REVISION, "max_length": MAX_LEN, "batch": BATCH,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "pandas": pd.__version__, "threads": torch.get_num_threads(),
        "distinct_titles": len(scores), "headlines": len(headlines),
        "news_days": len(events), "minutes": round((time.time() - t_start) / 60, 1),
        "label_shares": scores["label"].value_counts(normalize=True).round(4).to_dict(),
    }
    (OUT_DIR / "run_info.json").write_text(json.dumps(info, indent=2))
    log("DONE")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    sys.exit(main())
