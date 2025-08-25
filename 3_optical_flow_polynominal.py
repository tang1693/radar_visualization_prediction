#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 这个python 脚本用于计算光学流，将光学流叠加到图片上, 然后进行预测
# 输入是 geotiff 文件夹
# 输出是 geotiff 文件夹

import os, re, datetime
import numpy as np
import rasterio
from rasterio.enums import Resampling
from affine import Affine
import cv2
from tqdm import tqdm

# ========== 配置 ==========
IN_DIR = r"output/zhuhai_RGB"          # 输入序列（RGBA GeoTIFF，像你之前裁剪/配色后的）
OUT_DIR = r"output/zhuhai_RGB_flow"    # 输出（叠加箭头 & 预测）

# 高分辨率画布（宽, 高）。如需改尺寸，直接改这里：
CANVAS_SIZE = (1024, 1024)  # (W, H)

# 箭头显示
STEP_FOR_ARROWS = 16          # 在“高分辨率画布”上的网格步长（像素）
ARROW_COLOR = (0, 0, 0, 255)  # RGBA 黑色
ARROW_THICK = 1
ARROW_TIP = 0.25
MAX_ARROW_LEN = 24            # 在高分辨率画布上的最大箭头长度（像素）

# 预测控制
STEP_MINUTES = 6              # 每步分钟数（默认 6）
N_PRED_STEPS = 8              # 预测步数（可改）

# 多帧时序拟合（让箭头更稳更顺）
POLY_WINDOW  = 5              # 滑窗长度（3/5/7），需 > degree
POLY_DEGREE  = 2              # 多项式阶数（1=线性, 2=二次 推荐）
POLY_WEIGHTS = "exp"          # None | "tri" | "exp"（越近权重大）

# 硬边预测相关
VEL_EPS      = 0.01           # 认为“速度为0则消失”的阈值（像素/步）
HARD_ALPHA   = True           # 预测后把 alpha 二值化
ALPHA_THRESH = 1              # >1→255, 否则0

# ========== 工具 ==========
def read_rgba(path):
    with rasterio.open(path) as ds:
        r = ds.read(1); g = ds.read(2); b = ds.read(3); a = ds.read(4)
        rgba = np.stack([r, g, b, a], axis=-1).astype(np.uint8)
        profile, transform, crs = ds.profile, ds.transform, ds.crs
    return rgba, profile, transform, crs

def write_rgba_tif(rgba, template_profile, transform, crs, out_path):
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
    # 在“原始低分辨率”上逐像素光流（Farneback）
    return cv2.calcOpticalFlowFarneback(im1, im2, None,
        pyr_scale=0.5, levels=3, winsize=15, iterations=3,
        poly_n=5, poly_sigma=1.2, flags=0).astype(np.float32)

def upscale_radar_nearest(rgba_low, canvas_w, canvas_h):
    # NEAREST 放大雷达，保持像素块清晰
    return cv2.resize(rgba_low, (canvas_w, canvas_h), interpolation=cv2.INTER_NEAREST)

def upscale_flow_and_scale(flow_low, canvas_w, canvas_h):
    """
    把低分辨率光流场放大到高分辨率画布，并对矢量分量按比例缩放：
    - u 分量按水平比例 sx 缩放
    - v 分量按垂直比例 sy 缩放
    """
    h, w = flow_low.shape[:2]
    sx = canvas_w / float(w)
    sy = canvas_h / float(h)

    # 分量 NEAREST 放大（避免平滑），再按比例缩放矢量长度
    u_low = flow_low[:,:,0]
    v_low = flow_low[:,:,1]
    u_up  = cv2.resize(u_low, (canvas_w, canvas_h), interpolation=cv2.INTER_NEAREST).astype(np.float32) * sx
    v_up  = cv2.resize(v_low, (canvas_w, canvas_h), interpolation=cv2.INTER_NEAREST).astype(np.float32) * sy
    flow_up = np.dstack([u_up, v_up]).astype(np.float32)
    return flow_up

def draw_flow_arrows_on_canvas(rgba_canvas, flow_canvas, step, max_arrow_len):
    """
    在“高分辨率画布”上画箭头（OpenCV BGR），并保持 RGBA 返回。
    """
    out = rgba_canvas.copy()
    bgr = np.ascontiguousarray(out[:, :, :3])

    h, w = bgr.shape[:2]
    for y in range(0, h, step):
        for x in range(0, w, step):
            u, v = float(flow_canvas[y, x, 0]), float(flow_canvas[y, x, 1])
            mag = (u*u + v*v) ** 0.5
            if mag < 0.5:
                continue
            if mag > max_arrow_len:
                s = max_arrow_len / (mag + 1e-6)
                u *= s; v *= s
            x1, y1 = int(x), int(y)
            x2, y2 = int(round(x + u)), int(round(y + v))
            x2 = max(0, min(w-1, x2)); y2 = max(0, min(h-1, y2))
            cv2.arrowedLine(
                bgr, (x1, y1), (x2, y2),
                ARROW_COLOR[:3], ARROW_THICK, cv2.LINE_AA, 0, ARROW_TIP
            )
    out[:, :, :3] = bgr
    return out

def predict_next_rgba(last_rgba, flow, hard_alpha=HARD_ALPHA, alpha_thresh=ALPHA_THRESH, vel_eps=VEL_EPS):
    """
    用恒定光流对上一帧做一次平流预测（单步，硬边版）。
    - 颜色与 alpha 都用 INTER_NEAREST（避免与透明背景混合）
    - 速度很小（<=vel_eps）的位置，alpha 清零（消失）
    - 可选将 alpha 二值化（硬边）
    """
    h, w, _ = last_rgba.shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32),
                                 np.arange(h, dtype=np.float32))
    map_x = grid_x - flow[:, :, 0]
    map_y = grid_y - flow[:, :, 1]

    # 分通道最近邻 remap（不会引入灰边）
    out = np.zeros_like(last_rgba)
    for c in range(4):
        out[:, :, c] = cv2.remap(
            last_rgba[:, :, c], map_x, map_y,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )

    # 速度为 0（或很小）的位置 → 直接消失
    if vel_eps is not None:
        mag2 = flow[:, :, 0]**2 + flow[:, :, 1]**2
        zero_mask = mag2 <= (vel_eps * vel_eps)
        if np.any(zero_mask):
            out[..., 3][zero_mask] = 0

    if hard_alpha:
        a = out[:, :, 3]
        out[:, :, 3] = np.where(a > alpha_thresh, 255, 0).astype(np.uint8)

    return out

def parse_series(seed_path):
    dirp = os.path.dirname(seed_path)
    seed_fn = os.path.basename(seed_path)

    # 从种子里取出 yyyymmdd 与 hhmmss（不再强制末尾 dbz_color）
    m = re.search(r"QREF_(\d{8})_(\d{6})", seed_fn)
    if not m:
        raise ValueError(f"文件名无法识别(缺少 QREF_*_* ): {seed_fn}")
    ymd = m.group(1)

    # 允许前面的 14 位时间任意；末尾只要求 .tif 即可
    pat = re.compile(
        rf"^Z_RADA_C_[A-Z]+_\d{{14}}_P_DOR_ACHN_QREF_{ymd}_(\d{{6}}).*\.tif$"
    )

    series = []
    for f in os.listdir(dirp):
        m2 = pat.match(f)
        if m2:
            hhmmss = m2.group(1)
            series.append((hhmmss, os.path.join(dirp, f), f))

    if not series:
        raise RuntimeError(f"没有找到同一天({ymd})的序列帧")

    # 按 HHMMSS 排序
    series.sort(key=lambda x: x[0])

    # 用最后一帧构造命名前缀（到 QREF_yyyymmdd_ 这一段）
    last_fn = series[-1][2]
    prefix_match = re.match(rf"^(.*QREF_{ymd}_)\d{{6}}.*\.tif$", last_fn)
    if not prefix_match:
        raise ValueError(f"无法从文件名构造前缀: {last_fn}")
    prefix_for_predict = prefix_match.group(1)

    return ymd, series, prefix_for_predict

def format_pred_hhmmss(dt: datetime.datetime):
    """按需求：秒固定写 99。"""
    return dt.strftime("%H%M") + "99"

def add_minutes(ymd: str, hhmmss: str, minutes: int):
    dt = datetime.datetime.strptime(ymd+hhmmss,"%Y%m%d%H%M%S")
    return dt + datetime.timedelta(minutes=minutes)

# ---------- 多帧多项式拟合（时间序列平滑流） ----------
def temporal_poly_smooth(flows, dt_minutes=6, window=5, degree=2, weights="tri"):
    """
    对光流序列做时序多项式拟合，返回与 flows 等长的“平滑/拟合”光流序列。
    - flows: list[np.ndarray], 每个 (H,W,2)，表示相邻帧间位移(像素/步)
    - dt_minutes: 帧间时间(用于构造时间轴)
    - window: 滑窗大小 K (奇数更好，如 3/5/7)
    - degree: 多项式阶数(1=线性, 2=二次)
    - weights: None | "tri" | "exp" 时间权重
    返回：list[np.ndarray]，长度与 flows 相同；第 i 个是对第 i 段（t_i→t_{i+1}）的平滑流
    """
    assert len(flows) >= 1, "flows 为空"
    assert 1 <= degree < window, "degree 要小于 window"

    n = len(flows)
    H, W, _ = flows[0].shape
    K = window
    half = K // 2

    # 时间刻度（相对窗口中心）
    t = (np.arange(K) - half).astype(np.float32) * float(dt_minutes)

    # 设计矩阵（K × (degree+1)）
    X = np.vstack([t**p for p in range(degree+1)]).T  # [1, t, t^2, ...]
    # 权重
    if weights == "tri":
        w = 1.0 - np.abs(t) / (np.max(np.abs(t)) + 1e-6)
        w = np.clip(w, 0.2, None)
    elif weights == "exp":
        w = np.exp(- (np.abs(t) / (np.max(np.abs(t))+1e-6)) )
    else:
        w = np.ones_like(t)

    Wm   = np.diag(w)
    XtWX = X.T @ Wm @ X
    XtWy = X.T @ Wm
    pinv = np.linalg.pinv(XtWX) @ XtWy  # (degree+1) × K

    F = np.stack(flows, axis=0).astype(np.float32)  # (N,H,W,2)
    U = F[..., 0]; V = F[..., 1]                    # (N,H,W)

    out = []
    for i in range(n):
        # 窗口边界（居中取 K 段；两端用端点复制补齐）
        a = max(0, i - half)
        b = min(n - 1, i + half)
        idx = np.arange(a, b + 1)
        if len(idx) < K:
            if i < half:
                pad = np.full(half - i, 0, dtype=int)
                idx = np.concatenate([pad, idx])
            if (n - 1 - i) < half:
                pad = np.full(half - (n - 1 - i), n - 1, dtype=int)
                idx = np.concatenate([idx, pad])

        u_win = U[idx, ...]  # (K,H,W)
        v_win = V[idx, ...]

        coef_u = np.tensordot(pinv, u_win, axes=(1, 0))  # (degree+1,H,W)
        coef_v = np.tensordot(pinv, v_win, axes=(1, 0))
        # 在 t=0 处评估（窗口中心）
        u_fit = coef_u[0, ...]
        v_fit = coef_v[0, ...]
        out.append( np.dstack([u_fit, v_fit]).astype(np.float32) )

    return out

# ========== 主流程 ==========
def run():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 找到一个“种子”文件（用于确定 ymd）
    seed = None
    for f in os.listdir(IN_DIR):
        if f.startswith("Z_RADA_C_BABJ") and f.endswith(".tif"):
            seed = os.path.join(IN_DIR,f); break
    if seed is None:
        raise RuntimeError("未找到种子文件 Z_RADA_C_BABJ_..._QREF_yyyymmdd_hhmmss*.tif")

    ymd, series, prefix_for_predict = parse_series(seed)
    if len(series) < 2:
        raise RuntimeError("序列帧数不足")

    # 读取所有帧（低分辨率原始网格）
    rgba_list=[]; gray_list=[]; profs=[]; trans=[]; crs=[]
    for hhmmss, path, orig_fn in tqdm(series, desc="Loading", unit="frame"):
        rgba, prof, tr, cr = read_rgba(path)
        rgba_list.append(rgba)
        gray_list.append(rgba_to_gray_for_flow(rgba))
        profs.append(prof); trans.append(tr); crs.append(cr)

    # 光流（相邻帧，逐像素，低分辨率上）
    flows=[]
    for i in tqdm(range(len(series)-1), desc="Computing flow", unit="pair"):
        flows.append(compute_flow(gray_list[i], gray_list[i+1]))

    # 多帧拟合的平滑流（替代原 flows 来画箭头/预测）
    SMOOTHED_FLOWS = temporal_poly_smooth(
        flows,
        dt_minutes=STEP_MINUTES,
        window=POLY_WINDOW,
        degree=POLY_DEGREE,
        weights=POLY_WEIGHTS
    )

    # 输出叠加（高分辨率画布 + 箭头）
    for i, (hhmmss, _path, orig_fn) in enumerate(tqdm(series, desc="Writing overlays", unit="frame")):
        h_low, w_low, _ = rgba_list[i].shape
        canvas_w, canvas_h = CANVAS_SIZE

        # 1) 放大雷达到画布（NEAREST 保持清晰像素块）
        rgba_canvas = upscale_radar_nearest(rgba_list[i], canvas_w, canvas_h)

        # 2) 放大“平滑流”并按比例缩放矢量
        flow_to_use = SMOOTHED_FLOWS[i if i < len(SMOOTHED_FLOWS) else len(SMOOTHED_FLOWS) - 1]
        flow_canvas = upscale_flow_and_scale(flow_to_use, canvas_w, canvas_h)

        # 3) 在高分辨率画布上画箭头
        over_canvas = draw_flow_arrows_on_canvas(rgba_canvas, flow_canvas,
                                                 step=STEP_FOR_ARROWS,
                                                 max_arrow_len=MAX_ARROW_LEN)

        # 4) 更新 transform（像素变密，像元尺寸按比例缩小）
        sx = canvas_w / float(w_low)
        sy = canvas_h / float(h_low)
        new_transform = trans[i] * Affine.scale(1.0/sx, 1.0/sy)

        # 5) 文件名：加 _flow 后缀
        base, ext = os.path.splitext(orig_fn)
        out_name = f"{base}_flow{ext}"
        write_rgba_tif(over_canvas, profs[i], new_transform, crs[i], os.path.join(OUT_DIR, out_name))

    # ===== 多步预测（在低分辨率网格上逐步外推，再放大到画布保存）=====
    last_hhmmss = series[-1][0]
    last_rgba   = rgba_list[-1]
    flow        = SMOOTHED_FLOWS[-1]  # 用“最后时刻的平滑流”外推

    for k in range(1, N_PRED_STEPS + 1):
        # 低分辨率单步预测（硬边 & 零速消失）
        pred_low = predict_next_rgba(last_rgba, flow,
                                     hard_alpha=HARD_ALPHA,
                                     alpha_thresh=ALPHA_THRESH,
                                     vel_eps=VEL_EPS)

        # 时间 + 命名（秒=99）
        dt_k = add_minutes(ymd, last_hhmmss, k * STEP_MINUTES)
        pred_hhmmss = format_pred_hhmmss(dt_k)
        pred_name = f"{prefix_for_predict}{pred_hhmmss}_dbz_color_flow.tif"

        # 放大到画布（NEAREST 保持清晰），并把“平滑流”也放大叠加箭头（可选）
        canvas_w, canvas_h = CANVAS_SIZE
        pred_canvas = upscale_radar_nearest(pred_low, canvas_w, canvas_h)
        flow_canvas = upscale_flow_and_scale(flow, canvas_w, canvas_h)
        pred_canvas_over = draw_flow_arrows_on_canvas(pred_canvas, flow_canvas,
                                                      step=STEP_FOR_ARROWS,
                                                      max_arrow_len=MAX_ARROW_LEN)

        # 更新 transform
        h_low, w_low, _ = last_rgba.shape
        sx = canvas_w / float(w_low)
        sy = canvas_h / float(h_low)
        new_transform = trans[-1] * Affine.scale(1.0/sx, 1.0/sy)

        write_rgba_tif(pred_canvas_over, profs[-1], new_transform, crs[-1],
                       os.path.join(OUT_DIR, pred_name))

        last_rgba = pred_low  # 逐步外推（下一步从上一步预测继续）

    print(f"[DONE] Overlays: {len(series)} ; Predictions: {N_PRED_STEPS} × +{STEP_MINUTES}min (seconds=99)")
    print(f"[INFO] Poly-smooth: window={POLY_WINDOW}, degree={POLY_DEGREE}, weights={POLY_WEIGHTS}")

if __name__=="__main__":
    run()
