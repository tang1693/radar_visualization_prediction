#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 这个python 脚本用于解析MOC文件，将MOC文件转换为GeoTIFF文件
# 输入是.bin 文件
# 输出是 geotiff float文件 和 geotiff rgb文件

import os
import struct
import numpy as np
import matplotlib.pyplot as plt
from rasterio.transform import from_origin
import rasterio
import zlib, gzip, bz2, lzma
from tqdm import tqdm
from PIL import Image  # A方案用到

IN_DIR = r"input"
OUT_DIR = r"output"
ENDIAN = '<'  # 按你现在的解析结果，小端是对的

LEGEND_PNG = r"/path/to/your/legend.png"  # ← 指向你发的色带图片；若用B方案，可留空

# dBZ 分级边界（左闭右开），与常见 CMA 配色刻度一致：5,10,...,80
DBZ_BINS = np.array([5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80], dtype=np.float32)

def _load_palette_from_legend(legend_png_path: str) -> np.ndarray:
    """
    从色带图片抽样得到 16 个 RGB 颜色，顺序对应 DBZ_BINS。
    假设色带是水平排列的 16 段（你给的图片就是这种）。
    返回 shape=(16,3) 的 uint8 数组。
    """
    im = Image.open(legend_png_path).convert("RGB")
    w, h = im.size
    # 在每一段中点取样
    xs = np.linspace(0.5/w, 1-0.5/w, len(DBZ_BINS), endpoint=True) * (w-1)
    y = int(h*0.6)  # 取中下部一条扫描线，避开上方文字
    colors = []
    for x in xs:
        r, g, b = im.getpixel((int(round(x)), y))
        colors.append((r, g, b))
    return np.array(colors, dtype=np.uint8)

def _default_cma_palette() -> np.ndarray:
    """
    B方案：手写一套接近 CMA 的 16 级配色（5→80 dBZ）。
    如需更精确，可改为 A 方案从色带图片取色。
    """
    return np.array([
        [ 80,160,255],  # 5  淡蓝
        [120,220,255],  # 10 天蓝
        [120,255,220],  # 15 青绿
        [100,220,100],  # 20 绿
        [ 40,160, 40],  # 25 深绿
        [160,220, 60],  # 30 黄绿
        [255,255, 60],  # 35 黄
        [255,200, 60],  # 40 橙
        [255,140, 40],  # 45 橙红
        [255, 80, 60],  # 50 红
        [220, 40, 40],  # 55 深红
        [180,  0,  0],  # 60 更深红
        [255, 80,255],  # 65 品红
        [160, 60,200],  # 70 紫
        [180,120,220],  # 75 淡紫
        [200,160,240],  # 80 更淡紫
    ], dtype=np.uint8)

def _colorize_dbz(dbz: np.ndarray, bins: np.ndarray, palette: np.ndarray, nodata_mask=None):
    """
    返回 RGBA (H, W, 4)，其中低于 bins[0] 的像素透明（A=0）。
    """
    H, W = dbz.shape
    idx = np.digitize(dbz, bins, right=False) - 1
    idx = idx.clip(0, len(bins)-1)
    rgb = palette[idx].astype(np.uint8)

    # Alpha 通道：低于最低 bin（<5）为0，否则255
    alpha = np.where(dbz < bins[0], 0, 255).astype(np.uint8)

    if nodata_mask is not None:
        alpha[nodata_mask] = 0  # nodata 也透明

    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = alpha
    return rgba


def _write_float_tif(data, hdr, out_path):
    west = hdr["edge_w"] / 1000.0
    north = hdr["edge_n"] / 1000.0
    dx = hdr["dx"] / 10000.0
    dy = hdr["dy"] / 10000.0
    transform = from_origin(west, north, dx, dy)
    height, width = data.shape

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": rasterio.float32,
        "transform": transform,
        "crs": "EPSG:4326" if hdr.get("coordinate",0) == 3 else None,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "DEFLATE",
        "predictor": 3,   # 浮点/三通道可用 3（水平差分）；对浮点 GDAL 也会合理处理
        "BIGTIFF": "IF_SAFER",
        "ZLEVEL": 6,
    }

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data.astype(np.float32), 1)
        # 内建金字塔（提高浏览体验，不改变分辨率）
        try:
            dst.build_overviews([2,4,8,16], Resampling.average)
            dst.update_tags(ns='rio_overview', resampling='average')
        except Exception:
            pass


def _write_rgba_tif(rgba, hdr, out_path):
    west = hdr["edge_w"] / 1000.0
    north = hdr["edge_n"] / 1000.0
    dx = hdr["dx"] / 10000.0
    dy = hdr["dy"] / 10000.0
    transform = from_origin(west, north, dx, dy)
    height, width, _ = rgba.shape

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 4,  # RGBA
        "dtype": rasterio.uint8,
        "transform": transform,
        "crs": "EPSG:4326" if hdr.get("coordinate",0) == 3 else None,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "DEFLATE",
        "predictor": 2,
        "BIGTIFF": "IF_SAFER",
        "ZLEVEL": 6,
    }

    with rasterio.open(out_path, "w", **profile) as dst:
        for b in range(4):
            dst.write(rgba[:, :, b], b+1)
        try:
            dst.build_overviews([2,4,8,16], Resampling.nearest)
            dst.update_tags(ns='rio_overview', resampling='nearest')
        except Exception:
            pass



def _write_rgb_tif(rgb, hdr, out_path, nodata=None):
    west = hdr["edge_w"] / 1000.0
    north = hdr["edge_n"] / 1000.0
    dx = hdr["dx"] / 10000.0
    dy = hdr["dy"] / 10000.0
    transform = from_origin(west, north, dx, dy)
    height, width, _ = rgb.shape

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 3,
        "dtype": rasterio.uint8,
        "transform": transform,
        "crs": "EPSG:4326" if hdr.get("coordinate",0) == 3 else None,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "DEFLATE",
        "predictor": 2,   # 对于整数/连续色带，2 有时更小；也可用 3
        "BIGTIFF": "IF_SAFER",
        "ZLEVEL": 6,
    }
    if nodata is not None:
        profile["nodata"] = None  # 对 3-band RGB，常见做法是不设 nodata。如需透明，写 RGBA+A=0 更合适。

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(rgb[:,:,0], 1)
        dst.write(rgb[:,:,1], 2)
        dst.write(rgb[:,:,2], 3)
        try:
            dst.build_overviews([2,4,8,16], Resampling.nearest)
            dst.update_tags(ns='rio_overview', resampling='nearest')
        except Exception:
            pass

def write_geotiffs_with_cma_colors(dbz_data, hdr, out_float_tif, out_rgb_tif, nodata_value=None):
    # 1) 定量浮点 TIF（最高原生分辨率，带金字塔）
    _write_float_tif(dbz_data, hdr, out_float_tif)

    # 2) 着色版 RGB TIF（CMA 色带 5–80 dBZ）
    if LEGEND_PNG and os.path.isfile(LEGEND_PNG):
        palette = _load_palette_from_legend(LEGEND_PNG)
    else:
        palette = _default_cma_palette()

    # 缺测处理（可选）
    nodata_mask = None
    if nodata_value is not None:
        nodata_mask = (dbz_data == nodata_value)

    rgb = _colorize_dbz(dbz_data, DBZ_BINS, palette, nodata_mask=nodata_mask)
    _write_rgb_tif(rgb, hdr, out_rgb_tif)


FIELDS = [
    ("label",       "4s"),
    ("Version",     "4s"),
    ("FileBytes",   "I"),
    ("MosaicID",    "H"),
    ("coordinate",  "H"),
    ("varname",     "8s"),
    ("description", "64s"),
    ("BlockPos",    "I"),
    ("BlockLen",    "I"),
    ("TimeZone",    "i"),
    ("yr",          "H"),
    ("mon",         "H"),
    ("day",         "H"),
    ("hr",          "H"),
    ("min",         "H"),
    ("sec",         "H"),
    ("ObsSeconds",  "I"),
    ("ObsDates",    "H"),
    ("GenDates",    "H"),
    ("GenSeconds",  "I"),
    ("edge_s",      "i"),
    ("edge_w",      "i"),
    ("edge_n",      "i"),
    ("edge_e",      "i"),
    ("cx",          "i"),
    ("cy",          "i"),
    ("nX",          "I"),
    ("nY",          "I"),
    ("dx",          "i"),
    ("dy",          "i"),
    ("height",      "h"),
    ("Compress",    "h"),
    ("num_of_radars","I"),
    ("UnZipBytes",  "I"),
    ("scale",       "h"),
    ("unUsed",      "h"),
    ("RgnID",       "8s"),
    ("units",       "8s"),
    ("reserved",    "60s"),
]

def _safe_decode(raw: bytes) -> str:
    s = raw.split(b'\x00', 1)[0]
    for enc in ("ascii", "utf-8", "gbk"):
        try:
            return s.decode(enc)
        except Exception:
            continue
    return s.decode("latin-1", errors="ignore")

def read_header(f):
    out = {}
    for name, fmt in FIELDS:
        size = struct.calcsize(ENDIAN + fmt)
        buf = f.read(size)
        if len(buf) != size:
            raise IOError(f"读取字段 {name} 失败：需要 {size} 字节，实际 {len(buf)}")
        val = struct.unpack(ENDIAN + fmt, buf)[0]
        if fmt.endswith('s'):
            val = _safe_decode(val)
        out[name] = val
    return out


def _decompress_concat_zlib(data: bytes, wbits: int) -> bytes:
    """处理可能由多个 zlib/raw 流拼接而成的压缩数据。"""
    out = bytearray()
    view = memoryview(data)
    while view:
        d = zlib.decompressobj(wbits)
        chunk = d.decompress(view)
        out += chunk
        # 优先使用 unused_data（说明一个完整流结束了，后面还有下一个流）
        if d.unused_data:
            view = memoryview(d.unused_data)
        else:
            # 有些时候 unconsumed_tail 才是剩余的
            view = memoryview(d.unconsumed_tail)
            if not view:
                break
    return bytes(out)

def read_payload(f, hdr):
    f.seek(hdr["BlockPos"])
    comp = f.read(hdr["BlockLen"])
    if len(comp) != hdr["BlockLen"]:
        raise IOError(f"有效载荷读取不足：期望 {hdr['BlockLen']} 字节，实际 {len(comp)}")

    # 期望解压后的字节数
    nX, nY = hdr["nX"], hdr["nY"]
    npx = nX * nY
    uz  = hdr["UnZipBytes"]  # 你这里是 52080000，说明 16-bit
    expected = uz

    # 魔数判定
    sig2 = comp[:2]
    sig3 = comp[:3]
    sig6 = comp[:6]

    def ok(arr_bytes: bytes) -> np.ndarray:
        # 判定 dtype（优先 int16；若你确定是无符号就改为 np.uint16）
        dtype = np.int16 if expected == npx * 2 else np.uint8
        arr = np.frombuffer(arr_bytes, dtype=dtype, count=npx)
        if arr.size != npx:
            raise ValueError(f"解压后像元数不匹配：got {arr.size}, expect {npx}")
        return arr.reshape((nY, nX))

    # 策略 1：zlib 标准头
    if sig2 in (b"\x78\x01", b"\x78\x5E", b"\x78\x9C", b"\x78\xDA"):
        try:
            raw = zlib.decompress(comp)
            if len(raw) == expected:
                arr = ok(raw)
            else:
                # 可能是拼接的多段 zlib
                raw = _decompress_concat_zlib(comp, wbits=zlib.MAX_WBITS)
                arr = ok(raw)
        except Exception:
            # 备用：raw DEFLATE
            raw = zlib.decompress(comp, wbits=-15)
            if len(raw) != expected:
                raw = _decompress_concat_zlib(comp, wbits=-15)
            arr = ok(raw)

    # 策略 2：gzip
    elif sig2 == b"\x1f\x8b":
        try:
            raw = gzip.decompress(comp)
            if len(raw) != expected:
                # 有些 gzip 也会拼接多成员，gzip.decompress 已经支持多成员，不过再严一点就不拼了
                pass
            arr = ok(raw)
        except Exception as e:
            raise ValueError(f"gzip 解压失败: {e}")

    # 策略 3：bz2
    elif sig3 == b"BZh":
        try:
            raw = bz2.decompress(comp)
            arr = ok(raw)
        except Exception as e:
            raise ValueError(f"bz2 解压失败: {e}")

    # 策略 4：xz/lzma
    elif sig6 == b"\xFD7zXZ\x00":
        try:
            raw = lzma.decompress(comp)
            arr = ok(raw)
        except Exception as e:
            raise ValueError(f"xz/lzma 解压失败: {e}")

    else:
        # 未识别魔数：尝试 raw DEFLATE & zlib，并考虑可能有 4 字节前缀
        tried = []

        # 先 raw
        try:
            raw = zlib.decompress(comp, wbits=-15)
            if len(raw) != expected:
                raw = _decompress_concat_zlib(comp, wbits=-15)
            arr = ok(raw)
        except Exception as e:
            tried.append(f"raw-deflate:{e}")
            # 再 zlib
            try:
                raw = zlib.decompress(comp, wbits=zlib.MAX_WBITS)
                if len(raw) != expected:
                    raw = _decompress_concat_zlib(comp, wbits=zlib.MAX_WBITS)
                arr = ok(raw)
            except Exception as e2:
                tried.append(f"zlib:{e2}")
                # 试试跳过 4 字节前缀
                if len(comp) > 4:
                    comp2 = comp[4:]
                    # raw
                    try:
                        raw = zlib.decompress(comp2, wbits=-15)
                        if len(raw) != expected:
                            raw = _decompress_concat_zlib(comp2, wbits=-15)
                        arr = ok(raw)
                    except Exception as e3:
                        tried.append(f"skip4-raw:{e3}")
                        # zlib
                        try:
                            raw = zlib.decompress(comp2, wbits=zlib.MAX_WBITS)
                            if len(raw) != expected:
                                raw = _decompress_concat_zlib(comp2, wbits=zlib.MAX_WBITS)
                            arr = ok(raw)
                        except Exception as e4:
                            tried.append(f"skip4-zlib:{e4}")
                            raise ValueError("无法识别/解压该压缩流；尝试路径：\n  " + "\n  ".join(tried))

    # 反标定
    scale = hdr.get("scale", 0)
    if isinstance(scale, int) and scale > 0:
        data = arr.astype(np.float32) / float(scale)
    else:
        data = arr.astype(np.float32)

    return data




# def read_payload(f, hdr):
#     f.seek(hdr["BlockPos"])
#     comp = f.read(hdr["BlockLen"])
#     if len(comp) != hdr["BlockLen"]:
#         raise IOError(f"有效载荷读取不足：期望 {hdr['BlockLen']} 字节，实际 {len(comp)}")
#     if hdr["Compress"] == 1:
#         raw = zlib.decompress(comp)
#     else:
#         raw = comp

#     nX, nY = hdr["nX"], hdr["nY"]
#     uz = hdr["UnZipBytes"]
#     npx = nX * nY

#     # 判断像元字宽（经验：要么8位，要么16位）
#     if uz == npx:
#         dtype = np.uint8
#         arr = np.frombuffer(raw, dtype=dtype, count=npx)
#     elif uz == npx * 2:
#         dtype = np.int16  # 或者 np.uint16，视协议；如出现负值更像有符号
#         arr = np.frombuffer(raw, dtype=dtype, count=npx)
#     else:
#         raise ValueError(f"UnZipBytes({uz}) 与 nX*nY({npx}) 不匹配，无法判定数据类型")

#     arr = arr.reshape((nY, nX))

#     # 反标定（常见规则：物理量 = 原始/scale；以你的 QREF 为例常见 dBZ = raw/10）
#     scale = hdr.get("scale", 0)
#     if isinstance(scale, int) and scale > 0:
#         data = arr.astype(np.float32) / float(scale)
#     else:
#         data = arr.astype(np.float32)

#     return data

def write_geotiff(data, hdr, out_tif_path):
    # 边界与像元大小：头里是以 1/1000 或 1/10000 度存的整数
    west = hdr["edge_w"] / 1000.0
    north = hdr["edge_n"] / 1000.0
    dx = hdr["dx"] / 10000.0
    dy = hdr["dy"] / 10000.0

    transform = from_origin(west, north, dx, dy)  # 注意：rasterio 会在写入时用负的像元高
    height, width = data.shape

    # coordinate==3 基本可判定为经纬度（度）；默认设为 EPSG:4326
    crs = "EPSG:4326" if hdr.get("coordinate", 0) == 3 else None

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": rasterio.float32,
        "transform": transform,
        "compress": "deflate",
        "tiled": True,
    }
    if crs:
        profile["crs"] = crs

    # rasterio 期望仿射里像元高为正，但写入时从 transform 推导行向下，所以不用手动取负
    with rasterio.open(out_tif_path, "w", **profile) as dst:
        dst.write(data, 1)

def write_png_quicklook(data, out_png_path, vmin=None, vmax=None):
    # 简单做一个色标预览；vmin/vmax 可按业务设定，如 dBZ 取 0..60
    if vmin is None: vmin = np.nanpercentile(data, 2)
    if vmax is None: vmax = np.nanpercentile(data, 98)
    vmax = max(vmax, vmin + 1e-6)

    plt.figure(figsize=(8, 6), dpi=120)
    im = plt.imshow(np.clip(data, vmin, vmax), vmin=vmin, vmax=vmax, origin="upper")
    plt.axis("off")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_png_path, bbox_inches="tight", pad_inches=0.0)
    plt.close()

def process_one(bin_path):
    base = os.path.splitext(os.path.basename(bin_path))[0]
    FLOAT_DIR = os.path.join(OUT_DIR, "float")
    RGB_DIR = os.path.join(OUT_DIR, "rgb")
    os.makedirs(FLOAT_DIR, exist_ok=True)
    os.makedirs(RGB_DIR, exist_ok=True)
    out_float = os.path.join(FLOAT_DIR, base + "_dbz_float32.tif")
    out_rgb   = os.path.join(RGB_DIR, base + "_dbz_color.tif")
    
    # 每文件小进度条：5个阶段
    pbar = tqdm(total=5, desc=base, unit="step", leave=False)

    with open(bin_path, "rb") as f:
        hdr  = read_header(f)
    pbar.update(1)  # 1) 头解析

    with open(bin_path, "rb") as f:
        data = read_payload(f, hdr)   # 已经做了/scale，单位 dBZ
    pbar.update(1)  # 2) 有效载荷读取/解压+重构

    # 3) 调色（5–80 dBZ，中国雷达配色）
    if LEGEND_PNG and os.path.isfile(LEGEND_PNG):
        palette = _load_palette_from_legend(LEGEND_PNG)
    else:
        palette = _default_cma_palette()
    rgba = _colorize_dbz(data, DBZ_BINS, palette)
    pbar.update(1)

    # 4) 写 float32 GeoTIFF
    _write_float_tif(data, hdr, out_float)
    pbar.update(1)

    # 5) 写彩色 RGB GeoTIFF
    _write_rgba_tif(rgba, hdr, out_rgb)
    pbar.update(1)

    pbar.close()
    return out_float, out_rgb


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    files = [os.path.join(IN_DIR, fn) for fn in os.listdir(IN_DIR)
             if os.path.isfile(os.path.join(IN_DIR, fn)) and fn.lower().endswith(".bin")]
    if not files:
        print(f"输入目录为空：{IN_DIR}")
    else:
        for fp in tqdm(sorted(files), desc="Parsing & exporting", unit="file"):
            try:
                tif_float, tif_rgb = process_one(fp)
                tqdm.write(f"[OK] {os.path.basename(fp)}")
            except Exception as e:
                tqdm.write(f"[FAIL] {os.path.basename(fp)}: {e}")
