"""
Score headline sentiment with FinBERT and aggregate it to news days.

Runs in the isolated environment .venv-sentiment (torch + transformers), so
the main conda environment's huggingface_hub / datasets stay untouched:

    python -m venv .venv-sentiment
    .venv-sentiment/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv-sentiment/Scripts/python -m pip install transformers pandas pyarrow
    .venv-sentiment/Scripts/python scripts/score_sentiment.py                      # title only
    .venv-sentiment/Scripts/python scripts/score_sentiment.py --text title_snippet # title + snippet
    .venv-sentiment/Scripts/python scripts/score_sentiment.py --text title_snippet --test 1000

Two versions, each with its own output folder (neither overwrites the other):
    title           the headline alone, max_length 64
                    -> data/processed/sentiment/
    title_snippet   headline + ". " + Text_snippet (first 500 characters of the
                    article), max_length 256; the title alone where there is
                    no snippet
                    -> data/processed/sentiment_title_snippet/

--test N scores a random sample of N distinct texts, reports the speed and
the estimated full run time, and writes nothing.

Model: ProsusAI/finbert, pinned to a fixed revision. Each distinct text is
scored once; per text:
    p_pos, p_neg, p_neu   softmax probabilities
    score = p_pos - p_neg (in [-1, 1])
    label = argmax class

Inputs (read only)
    data/processed/news_2017_2023.parquet
    data/processed/headline_returns.parquet   (headline -> event day)
Outputs (in the version's folder)
    title_scores.parquet / text_scores.parquet   one row per distinct text
    headline_sentiment.parquet one row per headline, with its event day
    event_sentiment.parquet    one row per (ticker, event day):
                               mean score, counts by label, net tone
    run_info.json              model, revision, library versions, timing
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"

MODEL = "ProsusAI/finbert"
REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
CHECKPOINT_EVERY = 100          # batches
HEADLINE_KEY = ["Date", "Stock_symbol", "Article_title", "Url"]

VERSIONS = {
    #               output folder                      key column        scores file             max_len batch
    "title":         (PROCESSED / "sentiment",              "Article_title", "title_scores.parquet", 64,  128),
    "title_snippet": (PROCESSED / "sentiment_title_snippet", "text",          "text_scores.parquet",  256, 32),
}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION).eval()
    id2label = model.config.id2label
    cols = [f"p_{id2label[i][:3]}" for i in range(len(id2label))]   # p_pos, p_neg, p_neu
    return tok, model, cols


def score_texts(texts, key, max_len, batch, partial=None):
    """Score texts; checkpoints to `partial` (if given) so a run can resume."""
    tok, model, cols = load_model()
    if partial is not None and partial.exists():
        done = pd.read_parquet(partial)
    else:
        done = pd.DataFrame(columns=[key] + cols)
    seen = set(done[key])
    todo = [t for t in texts if t not in seen]
    log(f"{len(texts):,} distinct texts | {len(done):,} already scored | {len(todo):,} to do")

    # sort by length so each batch pads to similar lengths (faster on CPU)
    todo.sort(key=len)
    parts, t0 = [done], time.time()
    with torch.inference_mode():
        for b, start in enumerate(range(0, len(todo), batch), start=1):
            chunk = todo[start:start + batch]
            enc = tok(chunk, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            p = torch.softmax(model(**enc).logits, dim=-1).numpy()
            parts.append(pd.DataFrame(p, columns=cols).assign(**{key: chunk}))
            if b % CHECKPOINT_EVERY == 0 or start + batch >= len(todo):
                if partial is not None:
                    pd.concat(parts, ignore_index=True).to_parquet(partial, index=False)
                n = min(start + batch, len(todo))
                rate = n / (time.time() - t0)
                log(f"{n:,}/{len(todo):,} scored | {rate:.1f} texts/s | "
                    f"ETA {(len(todo) - n) / rate / 60:.1f} min")

    scores = pd.concat(parts, ignore_index=True)
    scores["score"] = scores["p_pos"] - scores["p_neg"]
    scores["label"] = scores[["p_pos", "p_neg", "p_neu"]].idxmax(axis=1).str[2:].map(
        {"pos": "positive", "neg": "negative", "neu": "neutral"})
    return scores[[key, "p_pos", "p_neg", "p_neu", "score", "label"]], time.time() - t0


def headline_texts(version):
    """One row per headline (HEADLINE_KEY) with the text to score."""
    news = pd.read_parquet(PROCESSED / "news_2017_2023.parquet",
                           columns=HEADLINE_KEY + ["Text_snippet"])
    news = news[news["Article_title"].notna()]
    if version == "title":
        return news.drop(columns="Text_snippet")
    snip = news["Text_snippet"].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
    title = news["Article_title"].str.strip()
    news["text"] = (title + ". " + snip).where(snip != "", title)
    news["has_snippet"] = snip != ""
    return news.drop(columns="Text_snippet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", choices=list(VERSIONS), default="title")
    ap.add_argument("--test", type=int, metavar="N",
                    help="score N random distinct texts, report speed, write nothing")
    args = ap.parse_args()
    out_dir, key, scores_name, max_len, batch = VERSIONS[args.text]
    t_start = time.time()

    news = headline_texts(args.text)
    texts = news[key].unique().tolist()

    if args.test:
        sample = random.Random(0).sample(texts, args.test)
        _, secs = score_texts(sample, key, max_len, batch)
        per = secs / len(sample)
        log(f"TEST {args.text}: {len(sample):,} texts in {secs:.0f}s ({1 / per:.1f}/s) | "
            f"full run of {len(texts):,} distinct texts about {per * len(texts) / 60:.0f} min "
            f"(threads {torch.get_num_threads()})")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / scores_name.replace(".parquet", ".partial.parquet")
    scores, _ = score_texts(texts, key, max_len, batch, partial)
    scores.to_parquet(out_dir / scores_name, index=False)
    if partial.exists():
        partial.unlink()

    # headline level: each headline with its event day (from the returns step)
    hr = pd.read_parquet(PROCESSED / "headline_returns.parquet",
                         columns=HEADLINE_KEY + ["Publisher", "Source", "event_date", "in_sample"])
    if key != "Article_title":
        hr = hr.merge(news, on=HEADLINE_KEY, how="left", validate="1:1")
    headlines = hr.merge(scores, on=key, how="left")
    headlines.to_parquet(out_dir / "headline_sentiment.parquet", index=False)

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
    events.to_parquet(out_dir / "event_sentiment.parquet", index=False)

    info = {
        "version": args.text, "model": MODEL, "revision": REVISION,
        "max_length": max_len, "batch": batch,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "pandas": pd.__version__, "threads": torch.get_num_threads(),
        "distinct_texts": len(scores), "headlines": len(headlines),
        "news_days": len(events), "minutes": round((time.time() - t_start) / 60, 1),
        "label_shares": scores["label"].value_counts(normalize=True).round(4).to_dict(),
    }
    if "has_snippet" in headlines:
        info["headlines_with_snippet_share"] = round(float(headlines["has_snippet"].mean()), 4)
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))
    log("DONE")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    sys.exit(main())
