import os, re, datetime
import numpy as np
import rasterio
from rasterio.enums import Resampling
from affine import Affine
import cv2
from tqdm import tqdm

# ========== 配置 ==========
IN_DIR = r"output/zhuhai_RGB"
OUT_DIR = r"output/zhuhai_RGB_flow"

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
    # 在“原始低分辨率”上逐像素光流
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

    # 分量分别 NEAREST 放大（避免平滑），再按比例缩放矢量长度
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

# def predict_next_rgba(last_rgba, flow):
#     """在低分辨率网格上用恒定光流平流一次（单步）。"""
#     h,w,_ = last_rgba.shape
#     grid_x,grid_y = np.meshgrid(np.arange(w,dtype=np.float32),
#                                 np.arange(h,dtype=np.float32))
#     map_x = grid_x - flow[:,:,0]; map_y = grid_y - flow[:,:,1]
#     out = np.zeros_like(last_rgba)
#     for c in range(4):
#         out[:,:,c] = cv2.remap(last_rgba[:,:,c], map_x, map_y,
#                                interpolation=cv2.INTER_LINEAR,
#                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
#     return out


# def predict_next_rgba(last_rgba, flow):
#     """
#     用恒定光流对上一帧做一次平流预测（单步），
#     采用“预乘 alpha -> remap -> 反预乘”以消除灰边/黑边。
#     """
#     h, w, _ = last_rgba.shape
#     # 网格
#     grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32),
#                                  np.arange(h, dtype=np.float32))
#     map_x = grid_x - flow[:, :, 0]
#     map_y = grid_y - flow[:, :, 1]

#     # 转 float32, 归一化
#     rgba = last_rgba.astype(np.float32) / 255.0
#     r, g, b, a = rgba[:, :, 0], rgba[:, :, 1], rgba[:, :, 2], rgba[:, :, 3]

#     # 预乘 alpha
#     r *= a; g *= a; b *= a

#     # remap: 对 r,g,b(已预乘) 与 a 分别线性插值
#     r_w = cv2.remap(r, map_x, map_y, interpolation=cv2.INTER_LINEAR,
#                     borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
#     g_w = cv2.remap(g, map_x, map_y, interpolation=cv2.INTER_LINEAR,
#                     borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
#     b_w = cv2.remap(b, map_x, map_y, interpolation=cv2.INTER_LINEAR,
#                     borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
#     a_w = cv2.remap(a, map_x, map_y, interpolation=cv2.INTER_LINEAR,
#                     borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

#     # 反预乘（避免 0 除）
#     eps = 1e-6
#     mask = a_w > eps
#     r_out = np.zeros_like(r_w); g_out = np.zeros_like(g_w); b_out = np.zeros_like(b_w)
#     r_out[mask] = (r_w[mask] / a_w[mask])
#     g_out[mask] = (g_w[mask] / a_w[mask])
#     b_out[mask] = (b_w[mask] / a_w[mask])

#     # 选配：把非常低的 alpha 去掉，进一步干净边界
#     # a_w = np.where(a_w > 0.02, a_w, 0.0)

#     out = np.stack([r_out, g_out, b_out, a_w], axis=-1)
#     out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
#     return out

def predict_next_rgba(last_rgba, flow, hard_alpha=True, alpha_thresh=1):
    """
    用恒定光流对上一帧做一次平流预测（单步，硬边版）。
    - 颜色与 alpha 都用 INTER_NEAREST（避免与透明背景混合）
    - 可选将 alpha 二值化（硬边），默认阈值 1：>1 -> 255，<=1 -> 0
    """
    h, w, _ = last_rgba.shape

    # 构造采样网格（把目标像素映射回源坐标）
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

    if hard_alpha:
        # 把 alpha 变成 0 或 255 的硬边（避免半透明余晖）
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
    if len(series)<2:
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

    # 输出叠加（高分辨率画布 + 箭头）
    for i, (hhmmss, _path, orig_fn) in enumerate(tqdm(series, desc="Writing overlays", unit="frame")):
        h_low, w_low, _ = rgba_list[i].shape
        canvas_w, canvas_h = CANVAS_SIZE

        # 1) 放大雷达到画布（NEAREST 保持清晰像素块）
        rgba_canvas = upscale_radar_nearest(rgba_list[i], canvas_w, canvas_h)

        # 2) 放大光流并按比例缩放矢量
        flow_to_use = flows[i if i < len(flows) else len(flows) - 1]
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
    flow        = flows[-1]  # 假设后续短时恒定

    for k in range(1, N_PRED_STEPS + 1):
        # 低分辨率单步预测
        pred_low = predict_next_rgba(last_rgba, flow)

        # 时间 + 命名（秒=99）
        dt_k = add_minutes(ymd, last_hhmmss, k * STEP_MINUTES)
        pred_hhmmss = format_pred_hhmmss(dt_k)
        pred_name = f"{prefix_for_predict}{pred_hhmmss}_dbz_color_flow.tif"

        # 放大到画布（NEAREST 保持清晰），并把矢量也放大便于可视化叠加箭头（可选）
        canvas_w, canvas_h = CANVAS_SIZE
        pred_canvas = upscale_radar_nearest(pred_low, canvas_w, canvas_h)
        flow_canvas = upscale_flow_and_scale(flow, canvas_w, canvas_h)  # 用同一流场示意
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

if __name__=="__main__":
    run()
