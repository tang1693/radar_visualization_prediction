#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Radar Optical-Flow Evaluation (Function-Based, No CLI)

What this module does:
  - Loads radar RGBA GeoTIFF sequences per day (by filename containing QREF_YYYYMMDD_HHMMSS)
  - Computes optical flow between adjacent frames (Farneback)
  - Smooths flows using trailing average over the last N flows (N in hist_ns)
  - Rolls out predictions by horizons (number of steps * step_minutes)
  - Saves: predicted mask GeoTIFF (NO arrows), overlay PNG (pred semi-transparent over GT)
  - Computes metrics: IoU, Precision, Recall, F1, OA (+ TP/FP/FN/TN)
  - Writes per-config/day metrics CSV and a global summary CSV
  - Uses tqdm for progress bars

How to use (from your code):
    from radar_eval_module import run_evaluation

    params = dict(
        in_dir="/path/to/radar_tifs",
        out_dir="/path/to/save/eval",
        step_minutes=6,
        hist_ns=[2,5],
        horizons=[2,8]
    )
    run_evaluation(**params)

File requirements:
  - Input file names like: Z_RADA_C_BABJ_YYYYMMDDhhmmss_P_DOR_ACHN_QREF_YYYYMMDD_HHMMSS_dbz_color.tif
  - 'alpha>0' is used as the mask for evaluation.
"""

import os, re, datetime, csv
import numpy as np
import rasterio
from rasterio.enums import Resampling
from affine import Affine
import cv2
from tqdm import tqdm

# -------------------- I/O helpers --------------------
def read_rgba(path):
    with rasterio.open(path) as ds:
        r = ds.read(1); g = ds.read(2); b = ds.read(3); a = ds.read(4)
        rgba = np.stack([r, g, b, a], axis=-1).astype(np.uint8)
        profile, transform, crs = ds.profile, ds.transform, ds.crs
    return rgba, profile, transform, crs

def write_rgba_tif(rgba, template_profile, transform, crs, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    h, w, _ = rgba.shape
    profile = template_profile.copy()
    profile.update({
        "driver": "GTiff",
        "height": h, "width": w, "count": 4,
        "dtype": rasterio.uint8,
        "transform": transform, "crs": crs,
        "tiled": True, "blockxsize": 512, "blockysize": 512,
        "compress": "DEFLATE", "predictor": 2,
        "BIGTIFF": "IF_SAFER", "ZLEVEL": 6
    })
    with rasterio.open(out_path, "w", **profile) as dst:
        for b in range(4):
            dst.write(rgba[:, :, b], b+1)
        try:
            dst.build_overviews([2,4,8,16], Resampling.nearest)
            dst.update_tags(ns="rio_overview", resampling="nearest")
        except Exception:
            pass

def rgba_to_gray_for_flow(rgba):
    r,g,b,a = [rgba[:,:,i].astype(np.float32) for i in range(4)]
    gray = 0.299*r + 0.587*g + 0.114*b
    gray *= (a>0).astype(np.float32)
    m = gray.max()
    if m > 0: gray = gray * (255.0/m)
    return gray.astype(np.uint8)

def compute_flow(im1, im2):
    return cv2.calcOpticalFlowFarneback(im1, im2, None,
        pyr_scale=0.5, levels=3, winsize=15, iterations=3,
        poly_n=5, poly_sigma=1.2, flags=0).astype(np.float32)

# -------------------- parsing & time --------------------
def parse_series_from_dir(in_dir):
    """
    Returns dict[ymd] -> list[(hhmmss, path, fn)] sorted by time.
    """
    series = []
    pat = re.compile(r"^Z_RADA_C_[A-Z]+_(\d{14})_P_DOR_ACHN_QREF_(\d{8})_(\d{6}).*\.tif$")
    for f in os.listdir(in_dir):
        if not f.endswith(".tif"):
            continue
        m = pat.match(f)
        if not m:
            continue
        series.append((m.group(2), m.group(3), os.path.join(in_dir, f), f))
    if not series:
        raise RuntimeError("未找到匹配的雷达 GeoTIFF 序列文件")
    by_date = {}
    for ymd, hhmmss, path, fn in series:
        by_date.setdefault(ymd, []).append((hhmmss, path, fn))
    for ymd in by_date:
        by_date[ymd].sort(key=lambda x: x[0])
    return by_date

def add_minutes(ymd: str, hhmmss: str, minutes: int):
    dt = datetime.datetime.strptime(ymd+hhmmss,"%Y%m%d%H%M%S")
    return dt + datetime.timedelta(minutes=minutes)

# -------------------- prediction core --------------------
def predict_next_rgba(last_rgba, flow, hard_alpha=True, alpha_thresh=1, vel_eps=0.01):
    """One-step semi-Lagrangian advection with nearest-neighbor; returns RGBA."""
    h, w, _ = last_rgba.shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32),
                                 np.arange(h, dtype=np.float32))
    map_x = grid_x - flow[:, :, 0]
    map_y = grid_y - flow[:, :, 1]
    out = np.zeros_like(last_rgba)
    for c in range(4):
        out[:, :, c] = cv2.remap(
            last_rgba[:, :, c], map_x, map_y,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
    if vel_eps is not None:
        mag2 = flow[:, :, 0]**2 + flow[:, :, 1]**2
        out[..., 3][mag2 <= (vel_eps * vel_eps)] = 0
    if hard_alpha:
        a = out[:, :, 3]
        out[:, :, 3] = np.where(a > alpha_thresh, 255, 0).astype(np.uint8)
    return out

def smooth_flows_avg(flows, N=2):
    """Trailing average smoothing over last N flows (pixel-wise)."""
    out = []
    for i in range(len(flows)):
        a = max(0, i - (N-1))
        win = flows[a:i+1]
        F = np.stack(win, axis=0).astype(np.float32)
        out.append(F.mean(axis=0))
    return out

# -------------------- metrics --------------------
def mask_from_rgba(rgba):
    return (rgba[...,3] > 0).astype(np.uint8)

def compute_metrics(pred_mask, gt_mask):
    p = pred_mask.astype(bool).ravel()
    g = gt_mask.astype(bool).ravel()
    tp = np.logical_and(p, g).sum()
    tn = np.logical_and(~p, ~g).sum()
    fp = np.logical_and(p, ~g).sum()
    fn = np.logical_and(~p, g).sum()
    eps = 1e-9
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    oa = (tp + tn) / (tp + tn + fp + fn + eps)
    return dict(IoU=iou, Precision=precision, Recall=recall, F1=f1, OA=oa,
                TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn))

# -------------------- visualization --------------------
def save_overlay_png(gt_rgba, pred_rgba, out_path, alpha=0.5):
    """Blend predicted (semi-transparent) over ground truth and save PNG (no georeference)."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    gt_rgb = gt_rgba[..., :3].astype(np.float32)
    pred_rgb = pred_rgba[..., :3].astype(np.float32)
    pred_a = (pred_rgba[..., 3] > 0).astype(np.float32) * alpha
    out = gt_rgb * (1 - pred_a[..., None]) + pred_rgb * pred_a[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    cv2.imwrite(out_path, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))

# -------------------- evaluation core --------------------
def evaluate_day(ymd, seq, out_root, step_minutes, hist_ns, horizons):
    """
    seq: list of (hhmmss, path, fn) sorted
    hist_ns: e.g., [2,5]
    horizons: e.g., [2,8]
    Returns: list of metrics rows (dict)
    """
    # load
    rgba_list = []
    gray_list = []
    profs = []; trans = []; crs = []
    for hhmmss, path, fn in tqdm(seq, desc=f"[{ymd}] Loading", unit="frame"):
        rgba, prof, tr, cr = read_rgba(path)
        rgba_list.append(rgba)
        gray_list.append(rgba_to_gray_for_flow(rgba))
        profs.append(prof); trans.append(tr); crs.append(cr)

    # flows
    flows = []
    for i in tqdm(range(len(seq)-1), desc=f"[{ymd}] Computing flow", unit="pair"):
        flows.append(compute_flow(gray_list[i], gray_list[i+1]))

    # minute key map (ignore seconds)
    hhmm_to_index = {}
    for i, (hhmmss, _, fn) in enumerate(seq):
        key = hhmmss[:4]
        hhmm_to_index.setdefault(key, []).append(i)

    all_rows = []
    for N in hist_ns:
        smoothed = smooth_flows_avg(flows, N=N)

        for horizon in horizons:
            cfg_dir = os.path.join(out_root, f"histN{N}", f"h{horizon}")
            os.makedirs(cfg_dir, exist_ok=True)
            csv_path = os.path.join(cfg_dir, f"metrics_{ymd}.csv")
            rows = []

            for i in tqdm(range(len(seq)-1), desc=f"[{ymd}] Eval N={N}, H={horizon}", unit="t"):
                # roll out from frame i
                last_rgba = rgba_list[i].copy()
                flow = smoothed[min(i, len(smoothed)-1)]
                for _ in range(horizon):
                    last_rgba = predict_next_rgba(last_rgba, flow, hard_alpha=True, alpha_thresh=1, vel_eps=0.01)

                # find GT at target minute
                dt_start = datetime.datetime.strptime(ymd+seq[i][0], "%Y%m%d%H%M%S")
                dt_target = dt_start + datetime.timedelta(minutes=step_minutes*horizon)
                key = dt_target.strftime("%H%M")
                gt_indices = hhmm_to_index.get(key, [])
                if not gt_indices:
                    continue
                gt_idx = gt_indices[0]
                gt_rgba = rgba_list[gt_idx]

                # save predicted GeoTIFF (reuse GT georef)
                target_ymd = dt_target.strftime("%Y%m%d")
                target_hms = dt_target.strftime("%H%M99")
                pred_tif_path = os.path.join(
                    cfg_dir,
                    f"pred_{ymd}_{seq[i][0]}_to_QREF_{target_ymd}_{target_hms}.tif"
                )
                write_rgba_tif(last_rgba, profs[gt_idx], trans[gt_idx], crs[gt_idx], pred_tif_path)

                # save overlay
                overlay_png_path = os.path.join(cfg_dir, f"overlay_{ymd}_{seq[i][0]}_to_{dt_target.strftime('%H%M')}.png")
                save_overlay_png(gt_rgba, last_rgba, overlay_png_path, alpha=0.5)

                # metrics
                m = compute_metrics(mask_from_rgba(last_rgba), mask_from_rgba(gt_rgba))
                row = {
                    "date": ymd,
                    "start_hhmmss": seq[i][0],
                    "target_hhmm": key,
                    "histN": N,
                    "horizon": horizon,
                    **m
                }
                rows.append(row)

            # write per-config/day CSV
            if rows:
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(rows)
            all_rows.extend(rows)
    return all_rows

def run_evaluation(in_dir, out_dir, step_minutes=6, hist_ns=(2,5), horizons=(2,8)):
    """
    High-level entry. Processes all dates under in_dir and writes outputs.
    Returns path to the global summary CSV and a list of rows.
    """
    by_date = parse_series_from_dir(in_dir)
    os.makedirs(out_dir, exist_ok=True)

    summary_csv = os.path.join(out_dir, "summary_metrics.csv")
    summary_rows = []
    for ymd, seq in sorted(by_date.items(), key=lambda kv: kv[0]):
        out_root_day = os.path.join(out_dir, ymd)
        rows = evaluate_day(ymd, seq, out_root_day, step_minutes, list(hist_ns), list(horizons))
        summary_rows.extend(rows)

    if summary_rows:
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    return summary_csv, summary_rows

# -------------------- Example main --------------------
def main():
    # Example configuration (edit as needed)
    in_dir = r"output/zhuhai_RGB"   
    out_dir = r"output/zhuhai_RGB_prediction"
    step_minutes = 6
    hist_ns = [3]      # evaluate trailing-average over 2 and 5 flows
    horizons = [3, 5, 8, 12, 18, 24]     # evaluate 2 steps and 8 steps ahead

    # Run
    summary_csv, _ = run_evaluation(
        in_dir=in_dir,
        out_dir=out_dir,
        step_minutes=step_minutes,
        hist_ns=hist_ns,
        horizons=horizons
    )
    print(f"[DONE] Summary metrics saved to: {summary_csv}")

if __name__ == "__main__":
    main()
