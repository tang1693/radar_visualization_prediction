#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zhuhai radar → basemap composite → MP4 (optimized)
- Reprojects RGBA once per frame (multi-band)
- Builds basemap ONCE per bbox/size and caches it
- Caches tiles to avoid repeated HTTP downloads
- Writes MP4 directly (no PNG/GIF on disk)
- Keeps radar pixels crisp (NEAREST)
"""

import os, io, re, glob, math
from pathlib import Path
from datetime import datetime
from functools import lru_cache

import numpy as np
import requests, mercantile
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.enums import ColorInterp
from rasterio.transform import from_bounds
from pyproj import CRS, Transformer
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio
from tqdm import tqdm

# ===================== User settings =====================
# Input/Output
CROPPED_DIR = Path(r"output/rgb")
OUT_MP4     = Path(r"output/zhuhai_RGB_prediction/20250815/forvisual/china.mp4")

# Canvas size control
OUTPUT_SIZE = (1600, 900)   # 固定输出尺寸(宽,高)。若为 None，则使用 SCALE_FACTOR 放大原生雷达尺寸
SCALE_FACTOR = 4            # 当 OUTPUT_SIZE=None 时生效：canvas=(W*SCALE_FACTOR, H*SCALE_FACTOR)

# Basemap provider
BASEMAP_ON = True
TILE_PROVIDER = "esri_gray"   # "esri_gray" | "esri_imagery" | "osm"
PROVIDERS = {
    "esri_gray": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}.png",
        "headers": {},
        "attr": ""
    },
    "esri_imagery": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}.png",
        "headers": {},
        "attr": "© Esri — World Imagery"
    },
    "osm": {
        "url": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        "headers": {
            "User-Agent": "ZhuhaiRadarViz/1.0 (contact: you@example.com)",
            "Referer": "https://example.com"
        },
        "attr": "© OpenStreetMap contributors"
    }
}
BASEMAP = PROVIDERS[TILE_PROVIDER]

# Basemap zoom control
AUTO_BASEMAP_ZOOM = True
MIN_ZOOM, MAX_ZOOM = 3, 18     # 全国尺度建议放宽 MIN_ZOOM
FALLBACK_ZOOM = 5              # 全国尺度更合理
ZOOM_CAP = 6                   # 强制设上限，防止全国尺度瓦片爆量

# Visuals
FPS = 2
ANNOTATE_TIMESTAMP = True
FONT_PATH = r"/System/Library/Fonts/Supplemental/Arial.ttf"  # macOS 示例；可换 PingFang.ttc
FONT_SIZE = 36
TEXT_COLOR = (255, 255, 255, 230)
TEXT_BG    = (0, 0, 0, 110)
FIG_DPI = 180
ALPHA_OVERLAY = 1.0            # 0~1，对雷达整体透明度的缩放
FRAME_STRIDE = 1               # 跳帧：每隔多少帧保留一帧（1=不跳）

# ========================================================

WGS84 = CRS.from_epsg(4326)
WEBM  = CRS.from_epsg(3857)
EARTH_RADIUS_M = 6378137.0

# ---------- utils ----------
def find_qref_timestamp(name: str):
    """
    从文件名提取 QREF_YYYYMMDD_HHMMSS 的时间戳。
    - 观测帧：秒 00-59 → 正常解析
    - 预测帧：秒 = 99   → 仍保留，排序用 59 秒占位，但返回原始字符串以便标注 (pred)
    返回: (dt_for_sort: datetime, ts_str: 'YYYYMMDDHHMMSS')
    """
    m = re.search(r"QREF_(\d{8})_(\d{6})", name, flags=re.IGNORECASE)
    if not m:
        return None
    ymd, hms = m.group(1), m.group(2)
    ts_str = ymd + hms
    HH, MM, SS = int(hms[:2]), int(hms[2:4]), int(hms[4:])
    if SS == 99:
        dt = datetime.strptime(f"{ymd}{HH:02d}{MM:02d}59", "%Y%m%d%H%M%S")
        return dt, ts_str
    try:
        dt = datetime.strptime(ts_str, "%Y%m%d%H%M%S")
        return dt, ts_str
    except ValueError:
        return None

def list_tifs_sorted(cropped_dir: Path):
    """列出目录下所有 tif，按 QREF 时间排序。"""
    items = []
    for p in glob.glob(str(cropped_dir / "*.tif*")):
        ts = find_qref_timestamp(os.path.basename(p))
        if ts:
            items.append((Path(p), ts[0], ts[1]))
    items.sort(key=lambda x: x[1])
    return items

def pick_zoom_for_bbox_and_canvas(bbox_3857, canvas_w):
    try:
        sminx, sminy, smaxx, smaxy = bbox_3857
        lon, lat = Transformer.from_crs(WEBM, WGS84, always_xy=True).transform(
            0.5*(sminx+smaxx), 0.5*(sminy+smaxy)
        )
        width_m = max(1.0, smaxx - sminx)
        target_mpp = width_m / max(1, canvas_w)
        denom = math.cos(math.radians(lat)) * 2 * math.pi * EARTH_RADIUS_M / 256.0
        z = math.log2(denom / target_mpp)
        z = int(min(MAX_ZOOM, max(MIN_ZOOM, round(z))))
        return z
    except Exception:
        return FALLBACK_ZOOM

@lru_cache(maxsize=100000)
def _cached_tile_bytes(url):
    s = requests.Session()
    r = s.get(url, headers=BASEMAP["headers"], timeout=15)
    r.raise_for_status()
    return r.content

def download_tile(z, x, y, url_tmpl):
    url = url_tmpl.format(z=z, x=x, y=y)
    try:
        data = _cached_tile_bytes(url)
        return Image.open(io.BytesIO(data)).convert("RGBA")
    except Exception:
        img = Image.new("RGBA", (256,256), (240,240,240,255))
        d = ImageDraw.Draw(img); d.text((6,6), "tile\nfailed", fill=(120,120,120,255))
        return img

def tiles_for_bbox(bbox_3857, z):
    to_wgs = Transformer.from_crs(WEBM, WGS84, always_xy=True).transform
    lonmin, latmin = to_wgs(bbox_3857[0], bbox_3857[1])
    lonmax, latmax = to_wgs(bbox_3857[2], bbox_3857[3])
    return list(mercantile.tiles(lonmin, latmin, lonmax, latmax, z))

def stitch_tiles_for_bbox(bbox_3857, z, url_tmpl):
    """取该帧 bbox 覆盖的瓦片并拼接成大图，然后裁切到 bbox 范围。"""
    tiles = tiles_for_bbox(bbox_3857, z)
    if not tiles:
        return Image.new("RGBA", (256,256), (240,240,240,255))
    xs = sorted({t.x for t in tiles})
    ys = sorted({t.y for t in tiles})
    tile_sz = 256
    W, H = tile_sz*len(xs), tile_sz*len(ys)
    canvas = Image.new("RGBA", (W,H))
    x2i = {x:i for i,x in enumerate(xs)}
    y2i = {y:i for i,y in enumerate(ys)}
    for t in tiles:
        im = download_tile(t.z, t.x, t.y, url_tmpl)
        canvas.paste(im, (x2i[t.x]*tile_sz, y2i[t.y]*tile_sz))
    # 拼接范围（3857）
    minx=miny=+1e100; maxx=maxy=-1e100
    for t in tiles:
        b = mercantile.xy_bounds(t)
        minx=min(minx,b.left); miny=min(miny,b.bottom)
        maxx=max(maxx,b.right); maxy=max(maxy,b.top)
    # 裁切到 bbox
    def map_x(x): return int(round((x - minx) / (maxx - minx) * W))
    def map_y(y): return int(round((maxy - y) / (maxy - miny) * H))
    l = max(0, min(W, map_x(bbox_3857[0])))
    r = max(0, min(W, map_x(bbox_3857[2])))
    t = max(0, min(H, map_y(bbox_3857[3])))
    b = max(0, min(H, map_y(bbox_3857[1])))
    if r<=l or b<=t:
        crop = canvas
    else:
        crop = canvas.crop((l,t,r,b))
    return crop

def to_rgba_preserve_alpha(ds: rasterio.io.DatasetReader):
    """将任意影像转为 RGBA（uint8），保留原生 alpha 或调色板 alpha。"""
    ci = list(ds.colorinterp) if ds.colorinterp else []
    # RGBA
    if ds.count >= 4 and ColorInterp.alpha in ci:
        rgb_idx = [i+1 for i,c in enumerate(ci) if c in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)] or [1,2,3]
        a_idx   = [i+1 for i,c in enumerate(ci) if c == ColorInterp.alpha][0]
        r = ds.read(rgb_idx[0], out_dtype=np.uint8)
        g = ds.read(rgb_idx[1], out_dtype=np.uint8)
        b = ds.read(rgb_idx[2], out_dtype=np.uint8)
        a = ds.read(a_idx,      out_dtype=np.uint8)
        return np.stack([r,g,b,a], axis=0)
    # 单波段 + 调色板
    if ds.count == 1:
        try:
            cmap = ds.colormap(1)  # {idx:(r,g,b,a)}
        except Exception:
            cmap = None
        if cmap:
            idx = ds.read(1)
            maxk = max(cmap.keys())
            lut = np.zeros((maxk+1,4), dtype=np.uint8)
            for k,(rr,gg,bb,aa) in cmap.items(): lut[k]=(rr,gg,bb,aa)
            rgba = lut[idx]  # (H,W,4)
            return np.moveaxis(rgba, -1, 0)
    # RGB（无 alpha）
    if ds.count >= 3:
        r = ds.read(1, out_dtype=np.uint8)
        g = ds.read(2, out_dtype=np.uint8)
        b = ds.read(3, out_dtype=np.uint8)
        a = np.full_like(r, 255, dtype=np.uint8)
        return np.stack([r,g,b,a], axis=0)
    # 灰度兜底
    band = ds.read(1, out_dtype=np.uint8)
    a = np.where(band==0, 0, 255).astype(np.uint8)
    return np.stack([band,band,band,a], axis=0)

def reproject_rgba_to_3857_keep_native(ds):
    """RGBA 四通道重投影到 EPSG:3857；输出尺寸 = 源 H×W（仅变坐标，不变像素数）。(一次性多波段)"""
    src_crs = ds.crs
    H, W = ds.height, ds.width
    to3857 = Transformer.from_crs(src_crs, WEBM, always_xy=True).transform
    (x0,y0) = to3857(ds.bounds.left, ds.bounds.bottom)
    (x1,y1) = to3857(ds.bounds.right, ds.bounds.top)
    xmin,xmax = sorted([x0,x1]); ymin,ymax = sorted([y0,y1])
    dst_transform = from_bounds(xmin, ymin, xmax, ymax, W, H)

    src_rgba = to_rgba_preserve_alpha(ds).astype(np.uint8)  # (4,H,W)
    dst_rgba = np.zeros_like(src_rgba)

    reproject(
        source=src_rgba,
        destination=dst_rgba,
        src_transform=ds.transform, src_crs=src_crs,
        dst_transform=dst_transform, dst_crs=WEBM,
        resampling=Resampling.nearest,
        num_threads=2  # 可调 1~4
    )

    if ALPHA_OVERLAY < 1.0:
        dst_rgba[3] = (dst_rgba[3].astype(np.float32) * ALPHA_OVERLAY).astype(np.uint8)
    rgba = np.moveaxis(dst_rgba, 0, -1)  # (H,W,4)
    return rgba, (xmin,ymin,xmax,ymax)

# -------- basemap cache --------
_BASEMAP_CACHE = {}

def get_basemap_for_bbox(bbox_3857, canvas_w, canvas_h):
    if not BASEMAP_ON:
        return Image.new("RGBA", (canvas_w, canvas_h), (0,0,0,255))
    key = (tuple(map(lambda v:int(round(v)), bbox_3857)), canvas_w, canvas_h, TILE_PROVIDER)
    if key in _BASEMAP_CACHE:
        return _BASEMAP_CACHE[key]
    z = pick_zoom_for_bbox_and_canvas(bbox_3857, canvas_w) if AUTO_BASEMAP_ZOOM else FALLBACK_ZOOM
    z = min(z, ZOOM_CAP)  # 强制限制 zoom 上限，适合全国尺度
    base_crop = stitch_tiles_for_bbox(bbox_3857, z, BASEMAP["url"])
    # 全国尺度没必要 LANCZOS，BILINEAR/BOX 更快
    basemap_canvas = base_crop.resize((canvas_w, canvas_h), resample=Image.BILINEAR)
    _BASEMAP_CACHE[key] = basemap_canvas
    return basemap_canvas

def draw_text_block(img: Image.Image, text: str, pos="tr"):
    if not text:
        return img
    draw = ImageDraw.Draw(img)
    try:
        if FONT_PATH:
            font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
        else:
            # 尝试 Pillow 自带 DejaVuSans
            try:
                import PIL
                pil_dir = os.path.join(os.path.dirname(PIL.__file__), "fonts")
                font = ImageFont.truetype(os.path.join(pil_dir, "DejaVuSans.ttf"), FONT_SIZE)
            except Exception:
                font = ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    pad = 8
    w,h = img.size
    tw,th = draw.textbbox((0,0), text, font=font)[2:]
    x = w - tw - pad if pos in ("tr","br") else pad
    y = pad if pos in ("tr","tl") else h - th - pad
    bg = Image.new("RGBA", (tw+10, th+8), TEXT_BG)
    img.alpha_composite(bg, (x-5, y-4))
    draw.text((x,y), text, fill=TEXT_COLOR, font=font)
    return img

# ---------- main pipeline ----------
def make_media():
    items = list_tifs_sorted(CROPPED_DIR)
    if not items:
        print(f"[WARN] No GeoTIFFs with QREF timestamps found in {CROPPED_DIR.resolve()}")
        return

    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(OUT_MP4, fps=FPS, codec="libx264", quality=8)  # 或者 bitrate="4M"

    try:
        for i,(p, dt, ts_str) in enumerate(tqdm(items, desc="Compositing frames", unit="frame")):
            if i % FRAME_STRIDE != 0:
                continue

            with rasterio.open(p) as ds:
                rgba, bbox_3857 = reproject_rgba_to_3857_keep_native(ds)

            # 画布尺寸
            if OUTPUT_SIZE:
                canvas_w, canvas_h = OUTPUT_SIZE
            else:
                canvas_w, canvas_h = rgba.shape[1] * SCALE_FACTOR, rgba.shape[0] * SCALE_FACTOR

            # 基底图（缓存复用）
            basemap_canvas = get_basemap_for_bbox(bbox_3857, canvas_w, canvas_h)

            # 雷达放大到画布（NEAREST）
            overlay = Image.fromarray(rgba, mode="RGBA").resize((canvas_w, canvas_h), resample=Image.NEAREST)

            # 合成
            canvas = basemap_canvas.copy()
            canvas.alpha_composite(overlay)

            # 标注
            if ANNOTATE_TIMESTAMP:
                label = dt.strftime("%Y-%m-%d %H:%M:%S") + (" (pred)" if ts_str.endswith("99") else "")
                canvas = draw_text_block(canvas, label, pos="tr")
            if BASEMAP.get("attr"):
                canvas = draw_text_block(canvas, BASEMAP["attr"], pos="br")

            # MP4 需要 RGB
            frame_np = np.array(canvas.convert("RGB"))
            writer.append_data(frame_np)

    finally:
        writer.close()
        print(f"[DONE] MP4: {OUT_MP4.resolve()}  fps={FPS}")

def main():
    make_media()

if __name__ == "__main__":
    main()
