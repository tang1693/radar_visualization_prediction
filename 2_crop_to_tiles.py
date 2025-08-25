#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 这个python 脚本用于裁剪GeoTIFF文件，将GeoTIFF文件裁剪为圆形区域
# 输入是 geotiff RGB 文件 (全国的)
# 输出是 geotiff RGB 文件 (珠海的)

"""
Crop GeoTIFFs in ./input to a circle (100 km) centered at Zhuhai,
and write results to ./output.
"""

import os
import glob
from pathlib import Path

import numpy as np
import rasterio
from rasterio.mask import mask
from rasterio.errors import RasterioIOError
from shapely.geometry import Point, mapping, box
from shapely.ops import transform as shp_transform
from pyproj import CRS, Transformer
from tqdm import tqdm


# =======================
# 固定参数（直接改这里）
# =======================
IN_DIR = Path(r"output/rgb")     # 输入文件夹
OUT_DIR = Path(r"output/zhuhai_RGB")   # 输出文件夹
FILE_GLOB = "*.tif*"       # 匹配 .tif / .tiff
CENTER_LON = 113.5767      # 珠海经度
CENTER_LAT = 22.2707       # 珠海纬度
RADIUS_KM = 100.0          # 半径（千米）
BUFFER_RESOLUTION = 256    # 圆形边界平滑度（越大越平滑）
# =======================


def build_circle_aoi(center_lon: float, center_lat: float, radius_km: float):
    """
    在以圆心为基准的 AEQD 投影下构造“真 100 km”圆形 AOI（单位米）
    返回：Shapely Polygon（AEQD坐标系）、该 AEQD 的 CRS
    """
    aeqd = CRS.from_proj4(
        f"+proj=aeqd +lat_0={center_lat} +lon_0={center_lon} +datum=WGS84 +units=m +no_defs"
    )
    wgs84 = CRS.from_epsg(4326)
    to_aeqd = Transformer.from_crs(wgs84, aeqd, always_xy=True).transform

    pt_aeqd = shp_transform(to_aeqd, Point(center_lon, center_lat))
    circle_aeqd = pt_aeqd.buffer(radius_km * 1000.0, resolution=BUFFER_RESOLUTION)
    return circle_aeqd, aeqd


def reproject_geom(geom, src_crs: CRS, dst_crs: CRS):
    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    return shp_transform(transformer.transform, geom)


def crop_one_tif(in_path: Path, out_path: Path, circle_aeqd, aeqd_crs: CRS):
    """
    对单个 GeoTIFF 执行裁剪：
      1) 将 AOI 从 AEQD 投影到影像 CRS
      2) 若无交集则跳过
      3) 用 rasterio.mask.mask 裁剪并写出
    """
    try:
        with rasterio.Env():
            with rasterio.open(in_path) as src:
                if src.crs is None:
                    return "error: missing CRS"

                # AOI -> 影像 CRS
                circle_in_src_crs = reproject_geom(circle_aeqd, aeqd_crs, src.crs)

                # 粗判交集
                img_poly = box(*src.bounds)
                if not img_poly.intersects(circle_in_src_crs):
                    return "skip_no_overlap"

                # 精确裁剪
                out_image, out_transform = mask(
                    src,
                    [mapping(circle_in_src_crs)],
                    crop=True,
                    filled=True,
                    nodata=src.nodata if src.nodata is not None else 0,
                )

                out_meta = src.meta.copy()
                out_meta.update(
                    {
                        "height": out_image.shape[1],
                        "width": out_image.shape[2],
                        "transform": out_transform,
                    }
                )

                out_path.parent.mkdir(parents=True, exist_ok=True)
                with rasterio.open(out_path, "w", **out_meta) as dst:
                    dst.write(out_image)

        return "ok"

    except RasterioIOError as e:
        return f"error_io: {e}"
    except Exception as e:
        return f"error: {e}"


def main():
    if not IN_DIR.exists():
        print(f"[ERROR] 输入目录不存在：{IN_DIR.resolve()}")
        return

    circle_aeqd, aeqd_crs = build_circle_aoi(CENTER_LON, CENTER_LAT, RADIUS_KM)

    files = sorted([Path(p) for p in glob.glob(str(IN_DIR / FILE_GLOB)) if Path(p).is_file()])
    if not files:
        print(f"[WARN] 在 {IN_DIR.resolve()} 未找到匹配 {FILE_GLOB} 的文件。")
        return

    print(f"[INFO] 中心=({CENTER_LON}, {CENTER_LAT}), 半径={RADIUS_KM} km；待裁剪文件数：{len(files)}")
    ok_cnt = skip_cnt = err_cnt = 0

    for tif in tqdm(files, desc="Cropping", unit="file"):
        stem = tif.stem
        if stem.lower().endswith(".tif"):
            stem = stem[:-4]
        out_name = f"{stem}.tif"
        out_path = OUT_DIR / out_name

        status = crop_one_tif(tif, out_path, circle_aeqd, aeqd_crs)
        if status == "ok":
            ok_cnt += 1
        elif status == "skip_no_overlap":
            skip_cnt += 1
        else:
            err_cnt += 1
            tqdm.write(f"[ERROR] {tif.name}: {status}")

    print(f"[DONE] 成功: {ok_cnt}, 无重叠跳过: {skip_cnt}, 错误: {err_cnt}. 输出目录: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
