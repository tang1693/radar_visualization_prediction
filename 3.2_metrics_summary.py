import pandas as pd
from tqdm import tqdm

METRIC_COLS = ["IoU","Precision","Recall","F1","OA"]

def _coerce_start_time(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure start_hhmmss is sortable numeric (zero-padded), without altering original ordering elsewhere."""
    if "start_hhmmss" in df.columns:
        # Some CSVs may store it as int or str; normalize to zero-padded 6-char strings and numeric key.
        s = df["start_hhmmss"].astype(str).str.zfill(6)
        df = df.copy()
        df["_start_sort_key"] = s.astype(int)
    else:
        df = df.copy()
        df["_start_sort_key"] = range(len(df))
    return df

def _trim_warmup(group: pd.DataFrame, histN: int) -> pd.DataFrame:
    """Trim the first histN rows (warmup) after sorting by start time."""
    g = group.sort_values("_start_sort_key", kind="stable")
    # Warmup count depends on histN (e.g., histN=5 -> drop first 5 rows)
    K = max(int(histN), 0)
    if K >= len(g):
        return g.iloc[0:0]  # empty
    return g.iloc[K:]

def summarize_metrics_df(df: pd.DataFrame, by_date: bool = False) -> pd.DataFrame:
    """
    Summarize a metrics DataFrame by excluding the first 'histN' rows
    for each (date, histN, horizon) group, then averaging metrics.
    
    Args:
        df: DataFrame with columns ['date','start_hhmmss','target_hhmm','histN','horizon', METRIC_COLS...]
        by_date: if True, return averages per (date,histN,horizon); otherwise aggregated across dates.
    Returns:
        summary DataFrame with averaged metrics and 'num_samples' retained counts.
    """
    df = _coerce_start_time(df)
    req = {"histN","horizon"}.issubset(df.columns)
    if not req:
        raise ValueError("Input DataFrame must contain at least columns: histN, horizon")
    
    group_keys = ["date","histN","horizon"] if by_date and "date" in df.columns else ["histN","horizon"]
    rows = []
    # tqdm over unique groups
    for keys, g in tqdm(df.groupby(group_keys, sort=False), total=df.groupby(group_keys).ngroups, desc="Summarizing"):
        # keys can be a tuple depending on group_keys length
        if isinstance(keys, tuple):
            key_dict = dict(zip(group_keys, keys))
        else:
            key_dict = {group_keys[0]: keys}
        histN_val = int(key_dict["histN"])
        g_trim = _trim_warmup(g, histN_val)
        if g_trim.empty:
            continue
        avg = g_trim[METRIC_COLS].mean(numeric_only=True)
        row = {**key_dict, "num_samples": int(len(g_trim))}
        for m in METRIC_COLS:
            row[m] = float(avg[m])
        rows.append(row)
    return pd.DataFrame(rows)

def summarize_metrics_csv(in_csv_path: str, out_csv_path: str, by_date: bool = False) -> pd.DataFrame:
    """
    Convenience wrapper: read a metrics CSV, summarize with warmup trimming,
    and write a summary CSV.
    """
    df = pd.read_csv(in_csv_path)
    summary = summarize_metrics_df(df, by_date=by_date)
    summary.to_csv(out_csv_path, index=False)
    return summary

if __name__=="__main__":

    # Option A: CSV in → CSV out
    summary = summarize_metrics_csv(
        in_csv_path=r"output/zhuhai_RGB_prediction/summary_metrics.csv",
        out_csv_path=r"output/zhuhai_RGB_prediction/summary_metrics_summary.csv",
        by_date=True,        # True -> per (date,histN,horizon), False -> aggregated across dates
    )
    # print(summary)


    # # Option B: Already have a DataFrame
    # df = pd.read_csv("metrics.csv")
    # summary_df = summarize_metrics_df(df, by_date=False)
    # print(summary_df)
