"""
Stream the full FNSPID Nasdaq news CSV (~23 GB) from Hugging Face and keep
only the headlines needed for the event study. Nothing large touches disk:
the CSV is read over HTTP in blocks and filtered chunk by chunk.

Output: data/processed/news_2018_2023.parquet
    columns: Date (UTC), Article_title, Stock_symbol, Url, Publisher

Usage:
    python scripts/build_news_dataset.py
"""

import io
import sys
import time
from pathlib import Path

import pandas as pd
from huggingface_hub import HfFileSystem

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT_PATH = PROCESSED_DIR / "news_2018_2023.parquet"
PARTIAL_PATH = PROCESSED_DIR / "news_2018_2023.partial.parquet"

HF_PATH = "datasets/Zihan1004/FNSPID/Stock_news/nasdaq_exteral_data.csv"

TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "META", "TSLA", "AMD", "INTC", "CSCO",
    "JPM", "BAC", "GS",
    "XOM", "CVX",
    "JNJ", "PFE",
    "WMT", "COST",
    "BA",
]
# Alternate symbols some news is filed under (Alphabet class C, Meta's old
# ticker). Collected so we don't need a second 23 GB pass; reported in the
# log but NOT written to the main output.
ALIASES = ["GOOG", "FB"]

START_DATE = pd.Timestamp("2018-01-01", tz="UTC")
END_DATE = pd.Timestamp("2023-12-31 23:59:59", tz="UTC")

KEEP_COLUMNS = ["Date", "Article_title", "Stock_symbol", "Url", "Publisher"]
CHUNKSIZE = 200_000
BLOCK_SIZE = 64 * 2**20          # HTTP read size
CHECKPOINT_EVERY = 25            # chunks


class ResumableHFReader(io.RawIOBase):
    """Read-only stream over an HF file that reopens at the current byte
    offset if the connection drops, so the CSV parser never notices."""

    def __init__(self, fs, path, max_retries=20):
        self.fs, self.path, self.max_retries = fs, path, max_retries
        self.size = fs.info(path)["size"]
        self.pos = 0
        self._f = None
        self._open()

    def _open(self):
        if self._f is not None:
            try:
                self._f.close()
            except Exception:
                pass
        self._f = self.fs.open(self.path, "rb", block_size=BLOCK_SIZE)
        self._f.seek(self.pos)

    def readable(self):
        return True

    def readinto(self, b):
        for attempt in range(self.max_retries + 1):
            try:
                data = self._f.read(len(b))
                break
            except Exception as e:  # network errors surface as many types
                if attempt == self.max_retries:
                    raise
                wait = min(60, 2 ** attempt)
                log(f"read error at byte {self.pos:,}: {e!r}; retry in {wait}s")
                time.sleep(wait)
                self.fs = HfFileSystem()
                self._open()
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def clean(df):
    """Same cleaning as notebook cell 52."""
    df = df.copy()
    df["Article_title"] = df["Article_title"].astype(str).str.strip()
    df = df[df["Article_title"].str.len() >= 15]
    return (
        df.drop_duplicates(subset=["Date", "Stock_symbol", "Article_title"])
          .sort_values(["Date", "Stock_symbol"])
          .reset_index(drop=True)
    )


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    wanted = set(TICKERS) | set(ALIASES)

    raw = ResumableHFReader(HfFileSystem(), HF_PATH)
    total = raw.size
    log(f"streaming {HF_PATH} ({total / 1e9:.2f} GB)")
    stream = io.BufferedReader(raw, buffer_size=8 * 2**20)

    reader = pd.read_csv(
        stream,
        usecols=KEEP_COLUMNS,
        dtype=str,
        chunksize=CHUNKSIZE,
        on_bad_lines="skip",
    )

    kept, rows_seen, t0 = [], 0, time.time()
    for i, chunk in enumerate(reader, start=1):
        rows_seen += len(chunk)

        # Cheap ticker filter first; parse dates only on survivors.
        chunk = chunk[chunk["Stock_symbol"].isin(wanted)]
        if len(chunk):
            chunk = chunk.assign(
                Date=pd.to_datetime(chunk["Date"], utc=True, errors="coerce")
            )
            chunk = chunk[
                chunk["Date"].between(START_DATE, END_DATE)
                & chunk["Article_title"].notna()
            ]
            if len(chunk):
                kept.append(chunk)

        n_kept = sum(len(k) for k in kept)
        frac = raw.pos / total
        elapsed = time.time() - t0
        eta = elapsed / frac - elapsed if frac > 0 else float("nan")
        log(
            f"chunk {i} | {raw.pos / 1e9:6.2f}/{total / 1e9:.2f} GB "
            f"({frac:6.1%}) | rows {rows_seen:,} | kept {n_kept:,} | "
            f"{raw.pos / 1e6 / max(elapsed, 1e-9):.1f} MB/s | "
            f"ETA {eta / 60:.0f} min"
        )

        if i % CHECKPOINT_EVERY == 0 and kept:
            pd.concat(kept, ignore_index=True).to_parquet(PARTIAL_PATH, index=False)

    news = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(columns=KEEP_COLUMNS)

    alias_rows = news[news["Stock_symbol"].isin(ALIASES)]
    main_news = clean(news[news["Stock_symbol"].isin(TICKERS)])
    main_news.to_parquet(OUT_PATH, index=False)
    if PARTIAL_PATH.exists():
        PARTIAL_PATH.unlink()

    log(f"DONE in {(time.time() - t0) / 60:.1f} min | rows scanned {rows_seen:,}")
    log(f"wrote {OUT_PATH} | shape {main_news.shape} | "
        f"{OUT_PATH.stat().st_size / 1e6:.1f} MB")
    print("\nArticles per ticker:")
    print(main_news["Stock_symbol"].value_counts().reindex(TICKERS, fill_value=0).to_string())
    print("\nArticles per year:")
    print(main_news.groupby(main_news["Date"].dt.year).size().to_string())
    print("\nAlias tickers found (not in output):")
    print(alias_rows["Stock_symbol"].value_counts().reindex(ALIASES, fill_value=0).to_string())


if __name__ == "__main__":
    sys.exit(main())
