"""Dataset loading and deterministic profiling (no LLM call needed)."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd


def load_dataset(path: str) -> pd.DataFrame:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(p)
    if suffix in (".csv", ".txt", ".tsv"):
        sep = "\t" if suffix == ".tsv" else None
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(p, sep=sep, engine="python", encoding=enc)
            except UnicodeDecodeError:
                continue
    if suffix == ".parquet":
        return pd.read_parquet(p)
    raise ValueError(f"Unsupported file type: {suffix} (use .csv, .xlsx, .xls, .tsv or .parquet)")


def profile_dataframe(df: pd.DataFrame, max_cols: int = 60) -> str:
    """A compact text profile the other agents use as context."""
    lines = [f"Dataset: {len(df)} rows x {df.shape[1]} columns", "", "Columns (dtype | missing | unique | sample values):"]
    for col in list(df.columns)[:max_cols]:
        s = df[col]
        uniq = s.dropna().unique()
        if len(uniq) <= 12 and not pd.api.types.is_float_dtype(s):
            sample = "all values: " + ", ".join(map(str, uniq))
        else:
            sample = "e.g. " + ", ".join(map(str, uniq[:4]))[:80]
        lines.append(f"- {col} ({s.dtype}) | missing {s.isna().sum()} | unique {s.nunique()} | {sample}")
    if df.shape[1] > max_cols:
        lines.append(f"... and {df.shape[1] - max_cols} more columns")
    num = df.select_dtypes("number")
    if not num.empty:
        buf = io.StringIO()
        num.describe().T.round(3).to_string(buf, max_rows=max_cols)
        lines += ["", "Numeric summary:", buf.getvalue()]
    lines += ["", "First 5 rows:", df.head().to_string(max_cols=20, max_colwidth=30)]
    return "\n".join(lines)
