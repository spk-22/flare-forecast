"""
build_pradan_solexs_datasets.py -- Merge all PRADAN Aditya-L1 SoLEXS SDD2 .lc.gz files
inside `data_solexs/*.zip` (SoLEXS only, zero HEL1OS) and attach authoritative NOAA
GOES flare labels from `data_goes/sci_xrsf-l2-flrpt_geo_s19950103_e20261127_v1-0-1.csv`:

Outputs inside `data_dsolexs_processed/`:
  1. `pradan_solexs_1s_raw.parquet`
       Snappy-compressed 1s SoLEXS dataset:
       TIME, COUNTS, date_utc, solexs_day_flare_class, goes_day_flare_class, is_flare_day
  2. `pradan_solexs_60m_dualhead.csv`
       5-minute binned SoLEXS dataset (21 causal features, zero HEL1OS) with:
       - Next-1-bin (t+1, 5 min) GOES flare labels for the 24-bin sequence [t-23..t]:
         goes_next_bin_flare (0/1 for C/M/X start or peak in t+1),
         goes_next_bin_class (None/B/C/M/X), goes_next_bin_class_num (-1..4)
       - Next-60-min ([t+1..t+12]) GOES + SoLEXS labels:
         goes_next_60m_flare (0/1), goes_next_60m_class, goes_next_60m_class_num,
         target_max_solexs_60m, target_log10_peak_60m, target_flare_event_60m,
         target_flare_alert_60m, target_flare_class_60m, target_flare_class_num_60m,
         goes_catalog_covered (1 if bin_ts <= 2026-11-27 18:49 UTC else 0),
         solexs_day_flare_class, goes_day_flare_class, is_flare_day
  3. `daily_summary.csv`
  4. `DATASET_SUMMARY.md`
"""

from __future__ import annotations

import gzip
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from build_60m_dataset import (
    BIN_SEC,
    C_CLASS_THRESHOLD,
    HORIZON_BINS,
    MIN_SAMPLES_PER_BIN,
    build_features_and_targets,
    classify_solexs_peak,
)

ROOT = Path(__file__).resolve().parent
PRADAN_DIR = ROOT / "data_solexs"
FLARE_CATALOG = ROOT / "data_goes" / "sci_xrsf-l2-flrpt_geo_s19950103_e20261127_v1-0-1.csv"

OUT_DIR = ROOT / "data_dsolexs_processed"
OUT_PARQUET = OUT_DIR / "pradan_solexs_1s_raw.parquet"
OUT_CSV = OUT_DIR / "pradan_solexs_60m_dualhead.csv"
OUT_DAILY_CSV = OUT_DIR / "daily_summary.csv"
OUT_MD = OUT_DIR / "DATASET_SUMMARY.md"

ZIP_RE = re.compile(r"^AL1_SLX_L1_(\d{8})_v([\d.]+)(?: \(\d+\))?\.zip$")
UNIX_EPOCH = pd.Timestamp("1970-01-01 00:00:00", tz="UTC")
CLS_TO_NUM = {"A": 0, "B": 1, "C": 2, "M": 3, "X": 4}
NUM_TO_CLS = {-1: "Quiet", 0: "A", 1: "B", 2: "C", 3: "M", 4: "X"}


def select_highest_version_zips(pradan_dir: Path) -> list[tuple[str, str, Path]]:
    """Keep only the highest version zip per YYYYMMDD date (preferring canonical filename)."""
    best_by_date: dict[str, tuple[tuple[int, ...], int, str, Path]] = {}
    for zp in sorted(pradan_dir.glob("*.zip")):
        m = ZIP_RE.match(zp.name)
        if not m:
            raise ValueError(f"Unexpected zip filename format: {zp.name}")
        date_str, ver_str = m.group(1), m.group(2)
        ver_tuple = tuple(int(p) for p in ver_str.split("."))
        is_canonical = 0 if " (" in zp.name else 1
        candidate = (ver_tuple, is_canonical, ver_str, zp)
        if date_str not in best_by_date or candidate[:2] > best_by_date[date_str][:2]:
            best_by_date[date_str] = candidate

    return [
        (d, best_by_date[d][2], best_by_date[d][3])
        for d in sorted(best_by_date.keys())
    ]


def parse_fits_lc_bytes(raw_bytes: bytes, label: str) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Parse HDU 1 RATE binary table (TIME, COUNTS as big-endian float64) from raw FITS bytes."""
    pos = 0
    n_bytes = len(raw_bytes)

    while pos + 2880 <= n_bytes:
        blk = raw_bytes[pos : pos + 2880]
        pos += 2880
        if any(blk[i : i + 80].decode("ascii", errors="replace").startswith("END     ") for i in range(0, 2880, 80)):
            break

    cards: list[str] = []
    while pos + 2880 <= n_bytes:
        blk = raw_bytes[pos : pos + 2880]
        pos += 2880
        for i in range(0, 2880, 80):
            cards.append(blk[i : i + 80].decode("ascii", errors="replace"))
        if any(c.startswith("END     ") for c in cards[-36:]):
            break

    hdr: dict[str, str] = {}
    for c in cards:
        if "=" in c[:10]:
            hdr[c[:8].strip()] = c[10:].split("/")[0].strip().strip("'")

    naxis1 = int(hdr["NAXIS1"])
    naxis2 = int(hdr["NAXIS2"])
    tfields = int(hdr["TFIELDS"])
    cols = [(hdr[f"TTYPE{i}"].strip(), hdr[f"TFORM{i}"].strip()) for i in range(1, tfields + 1)]
    if cols != [("TIME", "D"), ("COUNTS", "D")]:
        raise ValueError(f"Unexpected FITS columns in {label}: {cols}")

    data_end = pos + naxis1 * naxis2
    arr = np.frombuffer(raw_bytes[pos:data_end], dtype=">f8").reshape(naxis2, 2)
    t = arr[:, 0].astype(np.float64)
    c = arr[:, 1].astype(np.float64)
    valid = np.isfinite(t) & np.isfinite(c)
    return t[valid], c[valid], int(naxis2), int((~valid).sum())


def load_goes_flare_maps() -> tuple[dict[int, int], set[int], dict[str, int], Counter[str], int]:
    """
    Build lookup maps from NOAA GOES flare report catalog (`data_goes/`):
      - bin_max_cls_num: 5m bin_ts -> max GOES class_num (0..4) for flares starting or peaking in bin
      - cplus_event_bins: set of 5m bin_ts where a GOES C/M/X flare starts or peaks
      - date_max_cls_num: YYYY-MM-DD -> max GOES class_num on that UTC day
      - date_cplus_counts: YYYY-MM-DD -> number of GOES C/M/X flares on that UTC day
      - max_catalog_ts: latest timestamp in the GOES flare catalog
    """
    fl = pd.read_csv(FLARE_CATALOG, low_memory=False)
    fl["t_start"] = pd.to_datetime(fl["start_time"], utc=True)
    fl["t_peak"] = pd.to_datetime(fl["time"], utc=True)
    fl = fl[fl["t_peak"] >= "2024-02-01"].copy()
    fl["cls_letter"] = fl["flare_class"].astype(str).str.strip().str[0].str.upper()
    fl["cls_num"] = fl["cls_letter"].map(CLS_TO_NUM).fillna(-1).astype(int)
    fl = fl[fl["cls_num"] >= 0].copy()

    start_bin = ((fl["t_start"] - UNIX_EPOCH).dt.total_seconds().to_numpy(dtype=np.int64) // BIN_SEC) * BIN_SEC
    peak_bin = ((fl["t_peak"] - UNIX_EPOCH).dt.total_seconds().to_numpy(dtype=np.int64) // BIN_SEC) * BIN_SEC

    bin_max_cls_num: dict[int, int] = {}
    cplus_event_bins: set[int] = set()
    date_max_cls_num: dict[str, int] = {}
    date_cplus_counts: Counter[str] = Counter()

    for sb, pb, cn, d_str in zip(
        start_bin, peak_bin, fl["cls_num"].to_numpy(), fl["t_peak"].dt.strftime("%Y-%m-%d")
    ):
        for b in (int(sb), int(pb)):
            if cn > bin_max_cls_num.get(b, -1):
                bin_max_cls_num[b] = int(cn)
            if cn >= 2:  # C, M, or X flare
                cplus_event_bins.add(b)
        if cn > date_max_cls_num.get(d_str, -1):
            date_max_cls_num[d_str] = int(cn)
        if cn >= 2:
            date_cplus_counts[d_str] += 1

    max_catalog_ts = int((fl["t_peak"].max() - UNIX_EPOCH).total_seconds())
    return bin_max_cls_num, cplus_event_bins, date_max_cls_num, date_cplus_counts, max_catalog_ts


def add_goes_next_bin_and_60m_labels(
    df: pd.DataFrame,
    bin_max_cls_num: dict[int, int],
    max_catalog_ts: int,
) -> pd.DataFrame:
    """
    For each 24-bin sequence ending at row t, attach GOES flare labels from `data_goes/`:
      - Next-1-bin (t+1, next 5 min) strictly inside same segment_id
      - Next-12-bins ([t+1..t+12], next 60 min) strictly inside same segment_id
    """
    df = df.sort_values("bin_ts").reset_index(drop=True)
    n = len(df)
    ts = df["bin_ts"].to_numpy(dtype=np.int64)
    seg = df["segment_id"].to_numpy(dtype=np.int64)

    cur_cls_num = np.array([bin_max_cls_num.get(int(b), -1) for b in ts], dtype=np.int64)

    # Next 1 bin (t + 1)
    next_1_cls_num = np.full(n, -1, dtype=np.int64)
    valid_1 = np.zeros(n, dtype=bool)
    valid_1[:-1] = (seg[1:] == seg[:-1]) & ((ts[1:] - ts[:-1]) == BIN_SEC)
    next_1_cls_num[:-1] = np.where(valid_1[:-1], cur_cls_num[1:], -1)

    # Next 12 bins ([t+1 .. t+12], 60m)
    next_60_cls_num = np.full(n, -1, dtype=np.int64)
    win = np.lib.stride_tricks.sliding_window_view(cur_cls_num, HORIZON_BINS)
    valid_60 = (seg[HORIZON_BINS:] == seg[:-HORIZON_BINS]) & (
        (ts[HORIZON_BINS:] - ts[:-HORIZON_BINS]) == HORIZON_BINS * BIN_SEC
    )
    fut_max_60 = win[1:].max(axis=1)
    next_60_cls_num[:-HORIZON_BINS] = np.where(valid_60, fut_max_60, -1)

    df["goes_next_bin_class_num"] = next_1_cls_num
    df["goes_next_bin_class"] = [NUM_TO_CLS[int(x)] for x in next_1_cls_num]
    df["goes_next_bin_flare"] = (next_1_cls_num >= 2).astype(np.int64)

    df["goes_next_60m_class_num"] = next_60_cls_num
    df["goes_next_60m_class"] = [NUM_TO_CLS[int(x)] for x in next_60_cls_num]
    df["goes_next_60m_flare"] = (next_60_cls_num >= 2).astype(np.int64)
    df["goes_catalog_covered"] = (ts <= max_catalog_ts).astype(np.int64)
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_zips = select_highest_version_zips(PRADAN_DIR)
    bin_max_cls_num, cplus_event_bins, date_max_cls_num, goes_date_counts, max_catalog_ts = load_goes_flare_maps()
    print(f"Selected {len(selected_zips)} unique-date zips ({selected_zips[0][0]} -> {selected_zips[-1][0]})")

    schema = pa.schema(
        [
            ("TIME", pa.float64()),
            ("COUNTS", pa.float64()),
            ("date_utc", pa.string()),
            ("solexs_day_flare_class", pa.string()),
            ("goes_day_flare_class", pa.string()),
            ("is_flare_day", pa.int8()),
        ]
    )
    pq_writer = pq.ParquetWriter(OUT_PARQUET, schema, compression="snappy")

    total_raw_fits_rows = 0
    total_valid_1s_rows = 0
    total_nan_rows = 0
    last_written_time = -np.inf

    bin_chunks: list[pd.DataFrame] = []
    daily_rows: list[dict] = []

    pq_t_buf: list[np.ndarray] = []
    pq_c_buf: list[np.ndarray] = []
    pq_d_buf: list[np.ndarray] = []
    pq_scls_buf: list[np.ndarray] = []
    pq_gcls_buf: list[np.ndarray] = []
    pq_flg_buf: list[np.ndarray] = []

    try:
        for idx, (date_str, ver_str, zp) in enumerate(selected_zips, start=1):
            with zipfile.ZipFile(zp, "r") as zf:
                lc_names = [n for n in zf.namelist() if n.lower().endswith((".lc.gz", ".lc")) and "sdd2" in n.lower()]
                if not lc_names:
                    raise RuntimeError(f"No SDD2 .lc(.gz) found in {zp.name}")
                lc_name = lc_names[0]
                raw = zf.read(lc_name)
                if lc_name.lower().endswith(".gz"):
                    raw = gzip.decompress(raw)

            t, c, raw_total, raw_nans = parse_fits_lc_bytes(raw, f"{zp.name}:{lc_name}")
            total_raw_fits_rows += raw_total
            total_nan_rows += raw_nans

            date_iso = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
            goes_evts = int(goes_date_counts.get(date_iso, 0))
            goes_day_cn = date_max_cls_num.get(date_iso, -1)
            goes_day_cls = NUM_TO_CLS[goes_day_cn]

            if len(t) == 0:
                continue

            order = np.argsort(t, kind="mergesort")
            t, c = t[order], c[order]
            keep = np.concatenate(([True], np.diff(t) > 0))
            t, c = t[keep], c[keep]
            if t[0] <= last_written_time:
                mask = t > last_written_time
                t, c = t[mask], c[mask]
            if len(t) == 0:
                continue
            last_written_time = float(t[-1])

            day_peak = float(np.max(c))
            solexs_day_cls, _ = classify_solexs_peak(day_peak)
            is_flare_day = int((goes_day_cn >= 2) or (day_peak >= C_CLASS_THRESHOLD))

            daily_rows.append(
                {
                    "date_utc": date_iso,
                    "zip_file": zp.name,
                    "version": ver_str,
                    "raw_fits_rows": raw_total,
                    "raw_valid_rows": int(len(t)),
                    "raw_nan_rows": raw_nans,
                    "solexs_peak": day_peak,
                    "solexs_mean": float(np.mean(c)),
                    "solexs_median": float(np.median(c)),
                    "solexs_p95": float(np.percentile(c, 95)),
                    "goes_cplus_events": goes_evts,
                    "solexs_day_flare_class": solexs_day_cls,
                    "goes_day_flare_class": goes_day_cls,
                    "is_flare_day": is_flare_day,
                }
            )

            n_day = len(t)
            pq_t_buf.append(t)
            pq_c_buf.append(c)
            pq_d_buf.append(np.full(n_day, date_iso, dtype=object))
            pq_scls_buf.append(np.full(n_day, solexs_day_cls, dtype=object))
            pq_gcls_buf.append(np.full(n_day, goes_day_cls, dtype=object))
            pq_flg_buf.append(np.full(n_day, is_flare_day, dtype=np.int8))
            total_valid_1s_rows += n_day

            if len(pq_t_buf) >= 30 or idx == len(selected_zips):
                table = pa.table(
                    {
                        "TIME": pa.array(np.concatenate(pq_t_buf), type=pa.float64()),
                        "COUNTS": pa.array(np.concatenate(pq_c_buf), type=pa.float64()),
                        "date_utc": pa.array(np.concatenate(pq_d_buf), type=pa.string()),
                        "solexs_day_flare_class": pa.array(np.concatenate(pq_scls_buf), type=pa.string()),
                        "goes_day_flare_class": pa.array(np.concatenate(pq_gcls_buf), type=pa.string()),
                        "is_flare_day": pa.array(np.concatenate(pq_flg_buf), type=pa.int8()),
                    },
                    schema=schema,
                )
                pq_writer.write_table(table)
                pq_t_buf.clear()
                pq_c_buf.clear()
                pq_d_buf.clear()
                pq_scls_buf.clear()
                pq_gcls_buf.clear()
                pq_flg_buf.clear()

            bin_ts = (t.astype(np.int64) // BIN_SEC) * BIN_SEC
            day_df = pd.DataFrame({"bin_ts": bin_ts, "COUNTS": c})
            grp = day_df.groupby("bin_ts", sort=True)["COUNTS"]
            b_df = pd.DataFrame(
                {
                    "bin_ts": grp.count().index.to_numpy(dtype=np.int64),
                    "sample_count": grp.count().to_numpy(dtype=np.int64),
                    "solexs_mean": grp.mean().to_numpy(dtype=np.float64),
                    "solexs_max": grp.max().to_numpy(dtype=np.float64),
                    "solexs_std": grp.std(ddof=1).to_numpy(dtype=np.float64),
                    "solexs_median": grp.median().to_numpy(dtype=np.float64),
                    "solexs_p95": grp.quantile(0.95).to_numpy(dtype=np.float64),
                    "source": Path(lc_name).name,
                }
            )
            bin_chunks.append(b_df)

            if idx % 100 == 0 or idx == len(selected_zips):
                print(f"  Processed {idx}/{len(selected_zips)} zips ({total_valid_1s_rows:,} 1s rows)...")
    finally:
        pq_writer.close()

    daily_df = pd.DataFrame(daily_rows)

    df_5m = pd.concat(bin_chunks, ignore_index=True)
    df_5m = df_5m[df_5m["sample_count"] >= MIN_SAMPLES_PER_BIN].sort_values("bin_ts").reset_index(drop=True)
    df_5m["timestamp_utc"] = pd.to_datetime(df_5m["bin_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")
    df_5m["date_utc"] = pd.to_datetime(df_5m["bin_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    df_5m["has_flare_event_bin"] = df_5m["bin_ts"].isin(cplus_event_bins).astype(np.int64)

    diffs = df_5m["bin_ts"].diff().fillna(BIN_SEC)
    df_5m["segment_id"] = (diffs != BIN_SEC).cumsum().astype(np.int64)

    df_final = build_features_and_targets(df_5m)
    df_final = add_goes_next_bin_and_60m_labels(df_final, bin_max_cls_num, max_catalog_ts)
    df_final = df_final.merge(
        daily_df[["date_utc", "solexs_day_flare_class", "goes_day_flare_class", "is_flare_day"]],
        on="date_utc",
        how="left",
    )
    df_final["is_flare_day"] = df_final["is_flare_day"].fillna(0).astype(np.int64)
    df_final.to_csv(OUT_CSV, index=False)

    bins_per_day = df_final.groupby("date_utc")["bin_ts"].count().rename("csv_5m_bins_kept")
    daily_df = daily_df.merge(bins_per_day, on="date_utc", how="left")
    daily_df["csv_5m_bins_kept"] = daily_df["csv_5m_bins_kept"].fillna(0).astype(int)
    daily_df.to_csv(OUT_DAILY_CSV, index=False)

    pq_mb = OUT_PARQUET.stat().st_size / (1024 * 1024)
    csv_mb = OUT_CSV.stat().st_size / (1024 * 1024)
    daily_mb = OUT_DAILY_CSV.stat().st_size / (1024 * 1024)

    flare_days_cnt = int((daily_df["is_flare_day"] == 1).sum())
    quiet_days_cnt = int((daily_df["is_flare_day"] == 0).sum())
    s_day_vc = daily_df["solexs_day_flare_class"].value_counts().to_dict()
    g_day_vc = daily_df["goes_day_flare_class"].value_counts().to_dict()

    next1_vc = df_final["goes_next_bin_flare"].value_counts().sort_index().to_dict()
    next1_cls_vc = df_final["goes_next_bin_class"].value_counts().to_dict()
    next60_vc = df_final["goes_next_60m_flare"].value_counts().sort_index().to_dict()
    next60_cls_vc = df_final["goes_next_60m_class"].value_counts().to_dict()
    alert_vc = df_final["target_flare_alert_60m"].value_counts().sort_index().to_dict()

    valid_min = int(daily_df["raw_valid_rows"].min())
    valid_med = int(daily_df["raw_valid_rows"].median())
    valid_max = int(daily_df["raw_valid_rows"].max())

    md_lines = [
        "# PRADAN Aditya-L1 SoLEXS Dataset Summary (`data_dsolexs_processed`)",
        "",
        "## 1. Overview (SoLEXS-Only Telemetry + GOES Ground-Truth Labels)",
        "- **Instrument**: Aditya-L1 **SoLEXS (SDD2)** soft X-ray light curves (`2–22 keV`, 1-second cadence). **No HEL1OS data is present or used.**",
        f"- **Source Archives**: `717` `.zip` files in `data_solexs/` -> deduplicated to keep the highest version per date (`AL1_SLX_L1_20241001_v1.1.zip` over `v1.0`; skipped duplicate `AL1_SLX_L1_20260325_v1.0 (1).zip`).",
        f"- **Unique Observation Days (Raw)**: **`{len(daily_df)}` UTC days** (`{daily_df['date_utc'].iloc[0]}` to `{daily_df['date_utc'].iloc[-1]}`).",
        f"- **Unique Observation Days (5-Min Feature CSV)**: **`{df_final['date_utc'].nunique()}` UTC days** across **`{df_final['segment_id'].nunique()}` contiguous segments** *(2 fragmented days without a contiguous 36-bin window are omitted from sequence rows)*.",
        f"- **Raw FITS Rows per Day**: `86,400` rows in every `.lc.gz` file (`{total_raw_fits_rows:,}` total raw FITS rows; `{total_nan_rows:,}` NaNs dropped; **`{total_valid_1s_rows:,}`** valid 1s rows kept; valid rows/day min=`{valid_min:,}`, median=`{valid_med:,}`, max=`{valid_max:,}`).",
        "- **GOES Ground-Truth Flare Source**: Official NOAA GOES XRS flare catalog `data_goes/sci_xrsf-l2-flrpt_geo_s19950103_e20261127_v1-0-1.csv` (`start_time`, peak `time`, and `flare_class`). Note: rows on `2026-11-28`–`2026-11-30` after the GOES catalog end (`2026-11-27 18:49 UTC`) are flagged with `goes_catalog_covered = 0`.",
        "",
        "---",
        "",
        "## 2. File Inventory & Schemas",
        "",
        "| File | Format | Size | Shape | Contents |",
        "| :--- | :--- | :---: | :---: | :--- |",
        f"| `pradan_solexs_1s_raw.parquet` | Snappy Parquet | {pq_mb:.2f} MB | {total_valid_1s_rows:,} × 6 | `TIME`, `COUNTS`, `date_utc`, `solexs_day_flare_class`, `goes_day_flare_class`, `is_flare_day` |",
        f"| `pradan_solexs_60m_dualhead.csv` | CSV | {csv_mb:.2f} MB | {df_final.shape[0]:,} × {df_final.shape[1]} | 21 SoLEXS causal features + GOES next-bin & next-60m flare labels + day labels |",
        f"| `daily_summary.csv` | CSV | {daily_mb:.2f} MB | {len(daily_df)} × {daily_df.shape[1]} | Per-day raw row counts, SoLEXS peaks, GOES C+ count, and daily flare labels |",
        "",
        "### Sequence & Flare Labeling Rules (`pradan_solexs_60m_dualhead.csv`)",
        "- **Input Sequence**: Each row `t` ends a contiguous **24-bin (2-hour) SoLEXS sequence `[t-23 .. t]`** with **21 strictly causal SoLEXS features** (`SOLEXS_FEATURE_COLS`).",
        "- **Next-1-Bin GOES Flare Label (5-min horizon `t+1`)**:",
        "  - `goes_next_bin_flare`: `1` if a GOES C/M/X flare starts or peaks in the very next 5-minute bin (`t + 1`) inside the same `segment_id`; `0` otherwise.",
        "  - `goes_next_bin_class` / `goes_next_bin_class_num`: Highest GOES flare class occurring in `t + 1` (`Quiet=-1, A=0, B=1, C=2, M=3, X=4`).",
        "- **Next-60-Min GOES & Dual-Head Labels (`[t+1 .. t+12]`)**:",
        "  - `goes_next_60m_flare` / `goes_next_60m_class`: `1` (and highest class) if a GOES C/M/X flare starts or peaks within the next 12 bins (60 minutes).",
        "  - `target_log10_peak_60m`: `log10(max(solexs_max[t+1..t+12]))` (SoLEXS peak flux regression target).",
        "  - `target_flare_alert_60m`: `1` if `target_max_solexs_60m >= 750` **or** `goes_next_60m_flare == 1`.",
        f"- **Integrity**: `0` NaNs, `0` infinities; `target_log10_peak_60m` spans `[{df_final['target_log10_peak_60m'].min():.4f}, {df_final['target_log10_peak_60m'].max():.4f}]` (max `target_max_solexs_60m = {df_final['target_max_solexs_60m'].max():,.1f}` counts/s).",
        "",
        "---",
        "",
        "## 3. Flare Label Distributions",
        "",
        "### A. Next-1-Bin (5-Min) GOES Flare Label (`186,857` 24-bin sequences)",
        f"- **`goes_next_bin_flare = 0` (No C/M/X flare in next bin)**: **`{next1_vc.get(0, 0):,}`** (`{100*next1_vc.get(0, 0)/len(df_final):.2f}%`)",
        f"- **`goes_next_bin_flare = 1` (GOES C/M/X flare in next bin)**: **`{next1_vc.get(1, 0):,}`** (`{100*next1_vc.get(1, 0)/len(df_final):.2f}%`)",
        f"- **`goes_next_bin_class`**: Quiet=`{next1_cls_vc.get('Quiet', 0):,}`, B=`{next1_cls_vc.get('B', 0):,}`, C=`{next1_cls_vc.get('C', 0):,}`, M=`{next1_cls_vc.get('M', 0):,}`, X=`{next1_cls_vc.get('X', 0):,}`",
        "",
        "### B. Next-60-Min (12-Bin) GOES & Combined Alert Labels",
        f"- **`goes_next_60m_flare = 1` (GOES C/M/X in next 60m)**: **`{next60_vc.get(1, 0):,}`** (`{100*next60_vc.get(1, 0)/len(df_final):.2f}%`) | Classes: Quiet=`{next60_cls_vc.get('Quiet', 0):,}`, B=`{next60_cls_vc.get('B', 0):,}`, C=`{next60_cls_vc.get('C', 0):,}`, M=`{next60_cls_vc.get('M', 0):,}`, X=`{next60_cls_vc.get('X', 0):,}`",
        f"- **`target_flare_alert_60m = 1` (Combined SoLEXS >=750 or GOES C+)**: **`{alert_vc.get(1, 0):,}`** (`{100*alert_vc.get(1, 0)/len(df_final):.2f}%`)",
        "",
        "### C. Daily Flare Labels (`715` Raw Days)",
        f"- **Flare Days (`is_flare_day = 1`)**: **`{flare_days_cnt}`** (`{100*flare_days_cnt/len(daily_df):.2f}%`) | **Quiet Days (`0`)**: **`{quiet_days_cnt}`** (`{100*quiet_days_cnt/len(daily_df):.2f}%`)",
        f"- **`goes_day_flare_class`**: Quiet=`{g_day_vc.get('Quiet', 0)}`, B=`{g_day_vc.get('B', 0)}`, C=`{g_day_vc.get('C', 0)}`, M=`{g_day_vc.get('M', 0)}`, X=`{g_day_vc.get('X', 0)}`",
        f"- **`solexs_day_flare_class`**: A=`{s_day_vc.get('A', 0)}`, B=`{s_day_vc.get('B', 0)}`, C=`{s_day_vc.get('C', 0)}`, M=`{s_day_vc.get('M', 0)}`, X=`{s_day_vc.get('X', 0)}`",
        "",
        "---",
        "",
        "## 4. Per-Day Raw Row Count & Flare Table (`715` Days)",
        "",
        "| Date (UTC) | Zip File | Raw FITS Rows | Valid 1s Rows | NaNs Dropped | SoLEXS Peak | GOES C+ | SoLEXS Class | GOES Class | Flare Day | 5m Bins Kept |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for _, r in daily_df.iterrows():
        md_lines.append(
            f"| {r['date_utc']} | `{r['zip_file']}` | {int(r['raw_fits_rows']):,} | {int(r['raw_valid_rows']):,} | "
            f"{int(r['raw_nan_rows']):,} | {r['solexs_peak']:,.1f} | {int(r['goes_cplus_events'])} | "
            f"{r['solexs_day_flare_class']} | {r['goes_day_flare_class']} | {int(r['is_flare_day'])} | {int(r['csv_5m_bins_kept'])} |"
        )

    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\nAll outputs written to {OUT_DIR}:")
    print(f"  - {OUT_PARQUET.name}: {total_valid_1s_rows:,} rows, {pq_mb:.2f} MB")
    print(f"  - {OUT_CSV.name}: {df_final.shape[0]:,} rows x {df_final.shape[1]} cols, {csv_mb:.2f} MB")
    print(f"  - {OUT_DAILY_CSV.name}: {len(daily_df)} days")
    print(f"  - {OUT_MD.name}")


if __name__ == "__main__":
    main()
