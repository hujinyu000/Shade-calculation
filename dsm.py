#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
DSM construction.

Input:
- DEM raster
- LoD1 building tiles
- CHM rasters

Output:
- three-band GeoTIFF in `{OUTPUT_DIR}/DSM/dsm_{NID}.tif`

The implementation is adapted from the original internal builder, but reduced
to the core logic needed for the open-source release.
"""

import gc
import json
import os
from typing import List, Optional, Tuple

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.transform import Affine, from_bounds
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds as win_from_bounds, transform as win_transform

try:
    from .config import config
    from .utils import atomic_replace
except ImportError:
    from config import config
    from utils import atomic_replace


# Cache the CRS lookup once to avoid repeated I/O.
_CRS_INDEX_CACHE = None


def _load_crs_index():
    """Load the optional LoD1 CRS lookup table once."""
    global _CRS_INDEX_CACHE
    if _CRS_INDEX_CACHE is not None:
        return _CRS_INDEX_CACHE

    crs_index_path = getattr(config, "LOD1_CRS_INDEX_JSON", None)
    if not crs_index_path or not os.path.exists(crs_index_path):
        if config.VERBOSE:
            print("[DSM] CRS index file not found; falling back to on-the-fly CRS detection.")
        _CRS_INDEX_CACHE = {}
        return _CRS_INDEX_CACHE

    try:
        with open(crs_index_path, "r", encoding="utf-8") as file_obj:
            data = json.load(file_obj)
        _CRS_INDEX_CACHE = data.get("crs_index", {})
        if config.VERBOSE:
            print(f"[DSM] Loaded CRS index for {len(_CRS_INDEX_CACHE)} LoD1 tile(s)")
        return _CRS_INDEX_CACHE
    except Exception as exc:
        print(f"[DSM] Failed to load CRS index, using fallback detection: {exc}")
        _CRS_INDEX_CACHE = {}
        return _CRS_INDEX_CACHE


def _infer_actual_crs(gdf_sample):
    """Infer the effective CRS from geometry coordinates instead of file metadata."""
    if len(gdf_sample) == 0:
        return None

    try:
        sample_x = gdf_sample.geometry.iloc[0].centroid.x
        if -180 <= sample_x <= 180:
            return "EPSG:4326"
        return "EPSG:3857"
    except Exception:
        return None


def _read_geojson_robust(path, bbox_geom=None, bbox_crs=None, target_crs=None):
    """
    Read a GeoJSON file while tolerating incorrect CRS declarations.

    The function uses an optional precomputed CRS index, transforms the bbox
    directly with `pyproj`, and only reprojects when it is actually needed.
    """
    from pyproj import Transformer

    crs_index = _load_crs_index()
    filename = os.path.basename(path)
    actual_crs = crs_index.get(filename)

    if actual_crs is None:
        try:
            gdf_sample = gpd.read_file(path, rows=1)
            if len(gdf_sample) == 0:
                return gpd.GeoDataFrame(geometry=[])
            declared_crs = gdf_sample.crs
            inferred_crs = _infer_actual_crs(gdf_sample)
            actual_crs = inferred_crs if inferred_crs else (declared_crs if declared_crs else "EPSG:3857")
            del gdf_sample
        except Exception:
            return gpd.GeoDataFrame(geometry=[])

    bbox_actual = bbox_geom
    if bbox_geom is not None and bbox_crs is not None:
        if str(bbox_crs) != str(actual_crs):
            try:
                transformer = Transformer.from_crs(bbox_crs, actual_crs, always_xy=True)
                x0, y0 = transformer.transform(bbox_geom[0], bbox_geom[1])
                x1, y1 = transformer.transform(bbox_geom[2], bbox_geom[3])
                bbox_actual = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            except Exception:
                bbox_actual = bbox_geom

        try:
            gdf = gpd.read_file(path, bbox=bbox_actual)
        except Exception:
            gdf = gpd.read_file(path)
    else:
        gdf = gpd.read_file(path)

    if len(gdf) == 0:
        return gpd.GeoDataFrame(geometry=[])

    if gdf.crs is None:
        gdf = gdf.set_crs(actual_crs)
    elif str(gdf.crs) != str(actual_crs):
        gdf = gdf.set_crs(actual_crs, allow_override=True)

    if target_crs and str(gdf.crs) != str(target_crs):
        try:
            gdf = gdf.to_crs(target_crs)
        except Exception:
            pass

    return gdf


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _read_window_from_raster(
    src_path: str,
    bounds_wgs84: Tuple[float, float, float, float],
    resolution: float,
) -> Tuple[np.ndarray, Affine, str]:
    """
    Read only the intersecting DEM window and optionally resample it.

    This helper is kept for compatibility, although the main DSM path currently
    uses `_load_merged_dem`.
    """
    from pyproj import Transformer

    with rasterio.open(src_path) as src:
        src_crs = src.crs
        src_transform = src.transform
        src_res_x = abs(src_transform.a)
        src_res_y = abs(src_transform.e)

        transformer = Transformer.from_crs("EPSG:4326", src_crs, always_xy=True)
        minx, miny = transformer.transform(bounds_wgs84[0], bounds_wgs84[1])
        maxx, maxy = transformer.transform(bounds_wgs84[2], bounds_wgs84[3])

        window = win_from_bounds(minx, miny, maxx, maxy, src_transform)
        window = window.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        if window.width <= 0 or window.height <= 0:
            raise ValueError("The DEM window is empty; the grid may not overlap the raster.")

        data = src.read(1, window=window)
        w_transform = win_transform(window, src_transform)

        if (
            resolution is not None
            and resolution > 0
            and (abs(src_res_x - resolution) > 1e-6 or abs(src_res_y - resolution) > 1e-6)
        ):
            width_out = max(1, int(round((data.shape[1] * src_res_x) / resolution)))
            height_out = max(1, int(round((data.shape[0] * src_res_y) / resolution)))
            dst = np.zeros((height_out, width_out), dtype=np.float32)
            dst_transform = Affine(
                resolution,
                w_transform.b,
                w_transform.c,
                w_transform.d,
                -resolution,
                w_transform.f,
            )
            resampling_map = {
                "nearest": Resampling.nearest,
                "bilinear": Resampling.bilinear,
                "cubic": Resampling.cubic,
            }
            rs = resampling_map.get(getattr(config, "DEM_RESAMPLE_METHOD", "bilinear"), Resampling.bilinear)
            reproject(
                source=data.astype(np.float32),
                destination=dst,
                src_transform=w_transform,
                src_crs=src_crs,
                dst_transform=dst_transform,
                dst_crs=src_crs,
                resampling=rs,
            )
            data = dst
            w_transform = dst_transform

        data_dm = np.clip(np.round(data).astype(np.int64), 0, 65535).astype(np.uint16)
        return data_dm, w_transform, str(src_crs)


def _load_merged_dem(bounds, resolution):
    """
    Reproject the merged DEM into a WGS84 grid defined by the target bounds.

    The output geometry follows the original project logic so that DSM, LUT,
    and shade products stay aligned.
    """
    path = config.MERGED_DEM_FILE
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"Merged DEM not found: {path}")

    avg_lat_rad = np.radians((bounds[1] + bounds[3]) / 2.0)
    width = int(round(((bounds[2] - bounds[0]) * 111320.0 * np.cos(avg_lat_rad)) / max(1e-6, resolution)))
    height = int(round(((bounds[3] - bounds[1]) * 110574.0) / max(1e-6, resolution)))
    width = max(1, width)
    height = max(1, height)

    dst_transform = from_bounds(bounds[0], bounds[1], bounds[2], bounds[3], width, height)
    dst_crs = CRS.from_epsg(4326)

    with rasterio.open(path) as src:
        temp_dem = np.full((height, width), src.nodata if src.nodata is not None else -9999, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=temp_dem,
            src_transform=src.transform,
            src_crs=src.crs if src.crs else dst_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=getattr(
                Resampling,
                getattr(config, "DEM_RESAMPLE_METHOD", "bilinear"),
                Resampling.bilinear,
            ),
            dst_nodata=src.nodata if src.nodata is not None else -9999,
        )

        if src.nodata is not None:
            valid_mask = (temp_dem != src.nodata) & (temp_dem != -9999) & (~np.isnan(temp_dem))
        else:
            valid_mask = (temp_dem != -9999) & (~np.isnan(temp_dem)) & (temp_dem > -1000)

        if not np.any(valid_mask):
            return np.zeros((height, width), dtype=np.uint16), dst_transform, str(dst_crs)

        # Keep the same unit conversion used by the original internal pipeline.
        temp_dem_valid = np.where(valid_mask, temp_dem / 10.0, 0)
        temp_dem_valid = np.clip(temp_dem_valid, 0, 65535)
        return temp_dem_valid.astype(np.uint16), dst_transform, str(dst_crs)


def _load_merged_building(
    dem_shape,
    transform: Affine,
    dem_crs: str,
    bounds_wgs84: Tuple[float, float, float, float],
) -> np.ndarray:
    """Legacy merged-building reader kept for backward compatibility."""
    from pyproj import Transformer
    from shapely.geometry import box

    bld_path = getattr(config, "MERGED_BUILDING_FILE", None)
    if not bld_path or not os.path.exists(bld_path):
        return np.zeros(dem_shape, dtype=np.uint16)

    try:
        transformer = Transformer.from_crs("EPSG:4326", dem_crs, always_xy=True)
        minx, miny = transformer.transform(bounds_wgs84[0], bounds_wgs84[1])
        maxx, maxy = transformer.transform(bounds_wgs84[2], bounds_wgs84[3])
        bbox_in_dem = (minx, miny, maxx, maxy)
        window_poly = box(*bbox_in_dem)

        gdf = _read_geojson_robust(
            path=bld_path,
            bbox_geom=bbox_in_dem,
            bbox_crs=dem_crs,
            target_crs=dem_crs,
        )
        if gdf.empty:
            return np.zeros(dem_shape, dtype=np.uint16)

        gdf = gdf[gdf.intersects(window_poly)]
        if gdf.empty:
            return np.zeros(dem_shape, dtype=np.uint16)

        values = []
        for _, row in gdf.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            h_m = float(row.get("Height", 0.0) or 0.0)
            h_dm = int(max(0.0, min(65535.0, round(h_m * 10.0))))
            if h_dm <= 0:
                continue
            values.append((geom, h_dm))

        if not values:
            return np.zeros(dem_shape, dtype=np.uint16)

        out = rasterize(
            shapes=values,
            out_shape=dem_shape,
            fill=0,
            transform=transform,
            dtype="uint16",
            all_touched=False,
        )
        return out.astype(np.uint16)
    except Exception as exc:
        print(f"[DSM] Failed to load merged building data: {exc}")
        return np.zeros(dem_shape, dtype=np.uint16)


def _read_lod1_index(nid: str) -> List[str]:
    """Read the LoD1 JSON index and return tile basenames for the target grid."""
    idx_path = getattr(config, "LOD1_INDEX_JSON", None)
    if not idx_path or not os.path.exists(idx_path):
        return []
    try:
        with open(idx_path, "r", encoding="utf-8") as file_obj:
            obj = json.load(file_obj)
        table = obj.get("nid_to_lod1", {})
        values = table.get(str(nid), [])
        if not isinstance(values, list):
            return []
        out = [item.strip() for item in values if isinstance(item, str) and item.strip()]
        return sorted(list(set(out)))
    except Exception:
        return []


def _load_building_from_lod1(
    dem_shape: Tuple[int, int],
    transform: Affine,
    dem_crs: str,
    bounds_wgs84: Tuple[float, float, float, float],
    nid: str,
) -> np.ndarray:
    """Load LoD1 building tiles and rasterize them into the DEM grid."""
    from pyproj import Transformer
    from shapely.geometry import box

    tiles = _read_lod1_index(nid)
    if not tiles:
        return np.zeros(dem_shape, dtype=np.uint16)

    transformer_dem = Transformer.from_crs("EPSG:4326", dem_crs, always_xy=True)
    dx0, dy0 = transformer_dem.transform(bounds_wgs84[0], bounds_wgs84[1])
    dx1, dy1 = transformer_dem.transform(bounds_wgs84[2], bounds_wgs84[3])
    window_poly = box(min(dx0, dx1), min(dy0, dy1), max(dx0, dx1), max(dy0, dy1))
    bbox_dem = (min(dx0, dx1), min(dy0, dy1), max(dx0, dx1), max(dy0, dy1))

    values = []
    height_key = getattr(config, "BUILDING_HEIGHT_FIELD", "height")
    height_key_lc = str(height_key).lower()

    for base in tiles:
        filename = base if base.lower().endswith(".geojson") else (base + ".geojson")
        path = os.path.join(getattr(config, "LOD1_DIR", ""), filename)
        if not os.path.exists(path):
            continue
        try:
            gdf = _read_geojson_robust(
                path=path,
                bbox_geom=bbox_dem,
                bbox_crs=dem_crs,
                target_crs=dem_crs,
            )
            gdf = gdf[gdf.intersects(window_poly)]
            if gdf.empty:
                del gdf
                gc.collect()
                continue

            cols = {column.lower(): column for column in gdf.columns}
            height_column = cols.get(height_key_lc) or cols.get("height")
            if not height_column:
                del gdf
                gc.collect()
                continue

            for _, row in gdf.iterrows():
                geom = row.geometry
                if geom is None or geom.is_empty:
                    continue
                h_m = float(row.get(height_column, 0.0) or 0.0)
                h_dm = int(max(0.0, min(65535.0, round(h_m * 10.0))))
                if h_dm <= 0:
                    continue
                values.append((geom, h_dm))

            del gdf
            gc.collect()
        except Exception as exc:
            print(f"[DSM] Failed to read LoD1 tile {path}: {exc}")
            continue

    if not values:
        return np.zeros(dem_shape, dtype=np.uint16)

    out = rasterize(
        shapes=values,
        out_shape=dem_shape,
        fill=0,
        transform=transform,
        dtype="uint16",
        all_touched=False,
    )
    return out.astype(np.uint16)


def _read_chm_index(nid: str) -> List[str]:
    """Read the CHM CSV index and return tile IDs for the target grid."""
    try:
        import pandas as pd

        idx_path = config.CHM_INDEX
        if not idx_path or not os.path.exists(idx_path):
            return []
        df = pd.read_csv(idx_path, header=None)
        if df.shape[1] < 2:
            return []
        mask = df.iloc[:, 0].astype(str) == str(nid)
        if not mask.any():
            return []
        return df.loc[mask, 1].astype(str).tolist()
    except Exception:
        return []


def _resolve_chm_paths(ids: List[str]) -> List[str]:
    paths = []
    for fid in ids:
        base, ext = os.path.splitext(fid)
        if ext:
            path = os.path.join(config.CHM_DIR, fid)
            if os.path.exists(path):
                paths.append(path)
        else:
            path = os.path.join(config.CHM_DIR, base + ".tif")
            if os.path.exists(path):
                paths.append(path)
    return paths


def _load_chm(bounds_wgs84, dst_transform: Affine, dst_crs: CRS, out_shape: Tuple[int, int], nid: str) -> np.ndarray:
    """Reproject CHM tiles into the target DSM grid."""
    chm_ids = _read_chm_index(nid)
    chm_paths = _resolve_chm_paths(chm_ids)
    if not chm_paths:
        return np.zeros(out_shape, dtype=np.uint16)

    dst_h, dst_w = out_shape
    dst_chm = np.zeros((dst_h, dst_w), dtype=np.float32)

    for chm_path in chm_paths:
        try:
            with rasterio.open(chm_path) as src:
                src_crs = src.crs if src.crs else dst_crs
                temp = np.zeros((dst_h, dst_w), dtype=np.float32)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=temp,
                    src_transform=src.transform,
                    src_crs=src_crs,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.bilinear,
                    dst_nodata=0,
                )
                valid = temp != 0
                if np.any(valid):
                    temp_dm = np.clip(temp * 10.0, 0, 65535)
                    dst_chm = np.where(valid, temp_dm, dst_chm)
        except Exception as exc:
            print(f"[DSM] Failed to read CHM raster {chm_path}: {exc}")
            continue

    return dst_chm.astype(np.uint16)


def _get_nid_bounds(nid: str):
    """Read the buffered grid polygon and return its WGS84 bounds."""
    try:
        gdf = gpd.read_file(config.NET_BUFFER_SHP)
        selection = gdf[gdf["NID"].astype(str) == str(nid)]
        if len(selection) == 0:
            return None
        if selection.crs is None:
            selection = selection.set_crs("EPSG:4326")
        elif str(selection.crs).upper() != "EPSG:4326":
            selection = selection.to_crs(epsg=4326)
        return tuple(selection.total_bounds.tolist())
    except Exception as exc:
        print(f"[DSM] Failed to read buffered grid bounds: {exc}")
        return None


def build_dsm(nid: str) -> Optional[str]:
    """Build the DSM GeoTIFF for one grid and return the output path."""
    bounds = _get_nid_bounds(nid)
    if bounds is None:
        print(f"[DSM] Grid bounds not found for NID {nid}")
        return None

    dem, transform, crs = _load_merged_dem(bounds, config.DSM_RESOLUTION)
    bld = _load_building_from_lod1(dem.shape, transform, crs, bounds, nid)
    chm = _load_chm(bounds, transform, CRS.from_string(crs), dem.shape, nid)

    dem = dem.astype(np.uint16)
    bld = bld.astype(np.uint16)
    chm = chm.astype(np.uint16)

    out_dir = os.path.join(config.OUTPUT_DIR, "DSM")
    _ensure_dir(out_dir)
    out_file = os.path.join(out_dir, f"dsm_{nid}.tif")

    profile = {
        "driver": "GTiff",
        "height": dem.shape[0],
        "width": dem.shape[1],
        "count": 3,
        "dtype": rasterio.uint16,
        "crs": crs,
        "transform": transform,
        "compress": "lzw",
        "BIGTIFF": "YES",  # Allow outputs larger than 4 GB.
    }

    tmp = out_file + ".tmp"
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(dem, 1)
        dst.write(bld, 2)
        dst.write(chm, 3)

    atomic_replace(tmp, out_file)
    print(f"[DSM] Wrote GeoTIFF: {out_file}")
    return out_file
