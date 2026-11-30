"""
Audit: are the news-coverage gaps ours or FNSPID's?

Streams the full nasdaq_exteral_data.csv from Hugging Face and parses it with
Python's csv module (no pandas), so the counts are independent of the pandas
parser used in build_news_dataset.py.

For AAPL, MSFT, AMZN, JPM and PFE it counts rows per year
    raw    every row with that Stock_symbol
    clean  same filters as build_news_dataset.py (title present and >= 15
           chars after stripping, de-duplicated on date + ticker + title)
and compares them with news_nasdaq_2017_2023.parquet.

Malformed rows: pandas' C parser with on_bad_lines="skip" drops rows with
MORE fields than the header; rows with FEWER fields are kept and padded with
NaN. Both kinds are counted here, and each is checked for the audit tickers
(in the Stock_symbol field and anywhere in the row text).

Outputs (data/processed/audit/; existing results are not touched):
    coverage_by_year.csv   ticker, year, csv_raw, csv_clean, parquet
    bad_rows.csv           every malformed row: line number, field count,
                           tickers mentioned, first 300 characters
    summary.json

Usage:
    python scripts/audit_news_coverage.py
"""

import csv
import io
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
from huggingface_hub import HfFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_news_dataset import HF_PATHS, ResumableHFReader, log  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
AUDIT_DIR = PROCESSED_DIR / "audit"
PARQUET = PROCESSED_DIR / "news_nasdaq_2017_2023.parquet"

TARGETS = ["AAPL", "MSFT", "AMZN", "JPM", "PFE"]
TARGET_RE = re.compile(r"\b(" + "|".join(TARGETS) + r")\b")
MIN_TITLE = 15
LOG_EVERY = 1_000_000


def main():
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(2**31 - 1)

    raw_stream = ResumableHFReader(HfFileSystem(), HF_PATHS["nasdaq"])
    total = raw_stream.size
    text = io.TextIOWrapper(
        io.BufferedReader(raw_stream, buffer_size=8 * 2**20),
        encoding="utf-8", errors="replace", newline="",
    )
    reader = csv.reader(text)
    header = next(reader)
    n_fields = len(header)
    i_date = header.index("Date")
    i_title = header.index("Article_title")
    i_sym = header.index("Stock_symbol")
    log(f"header has {n_fields} fields; streaming {total / 1e9:.2f} GB")

    raw = defaultdict(int)
    clean = defaultdict(int)
    seen = set()
    rows = too_many = too_few = 0
    bad_rows = []
    t0 = time.time()

    for row in reader:
        rows += 1
        if len(row) != n_fields:
            if len(row) > n_fields:
                too_many += 1
            else:
                too_few += 1
            joined = ",".join(row)
            sym_field = row[i_sym] if len(row) > i_sym else ""
            bad_rows.append({
                "line": reader.line_num,
                "fields": len(row),
                "kind": "too_many (pandas skips)" if len(row) > n_fields
                        else "too_few (pandas keeps)",
                "symbol_field": sym_field,
                "symbol_field_is_target": sym_field in TARGETS,
                "targets_mentioned": ";".join(sorted(set(TARGET_RE.findall(joined)))),
                "head": joined[:300],
            })
            continue

        sym = row[i_sym]
        if sym in TARGETS:
            date = row[i_date]
            year = date[:4]
            raw[(sym, year)] += 1
            title = row[i_title].strip()
            if len(title) >= MIN_TITLE:
                key = (date, sym, title)
                if key not in seen:
                    seen.add(key)
                    clean[(sym, year)] += 1

        if rows % LOG_EVERY == 0:
            frac = raw_stream.pos / total
            el = time.time() - t0
            log(f"rows {rows:,} | {raw_stream.pos / 1e9:.2f}/{total / 1e9:.2f} GB "
                f"({frac:.1%}) | bad {too_many + too_few} | "
                f"ETA {(el / frac - el) / 60 if frac else float('nan'):.0f} min")

    log(f"DONE in {(time.time() - t0) / 60:.1f} min | data rows {rows:,}")

    # --- compare with our parquet -----------------------------------------
    pq = pd.read_parquet(PARQUET)
    pq = pq[pq["Original_symbol"].isin(TARGETS)]
    pq_counts = pq.groupby(["Original_symbol", pq["Date"].dt.year.astype(str)]).size()

    keys = sorted(set(raw) | set(clean) | set(pq_counts.index))
    cov = pd.DataFrame(
        [{"ticker": s, "year": y,
          "csv_raw": raw.get((s, y), 0),
          "csv_clean": clean.get((s, y), 0),
          "parquet": int(pq_counts.get((s, y), 0))} for s, y in keys]
    )
    cov["in_parquet_range"] = cov["year"].between("2017", "2023")
    cov["clean_minus_parquet"] = cov["csv_clean"] - cov["parquet"]
    cov.to_csv(AUDIT_DIR / "coverage_by_year.csv", index=False)

    bad = pd.DataFrame(bad_rows, columns=[
        "line", "fields", "kind", "symbol_field", "symbol_field_is_target",
        "targets_mentioned", "head"])
    bad.to_csv(AUDIT_DIR / "bad_rows.csv", index=False)

    summary = {
        "data_rows_csv_module": rows,
        "data_rows_pandas_build": 15_549_299,
        "header_fields": n_fields,
        "rows_too_many_fields_pandas_skips": too_many,
        "rows_too_few_fields_pandas_keeps": too_few,
        "bad_rows_with_target_in_symbol_field": int(bad["symbol_field_is_target"].sum()),
        "bad_rows_mentioning_target_anywhere": int((bad["targets_mentioned"] != "").sum()),
        "in_range_mismatch_rows": int(
            cov.loc[cov["in_parquet_range"], "clean_minus_parquet"].abs().sum()),
    }
    (AUDIT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 200)
    print(json.dumps(summary, indent=2))
    print(cov.pivot_table(index="year", columns="ticker",
                          values=["csv_raw", "parquet"], fill_value=0).to_string())


if __name__ == "__main__":
    sys.exit(main())
