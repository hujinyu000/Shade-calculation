#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
LUT generation.

Input:
- a three-band DSM GeoTIFF

Processing:
- build a merged surface
- downsample to the configured LUT resolution
- ray-trace each azimuth to estimate the maximum horizon angle

Output:
- a Zarr LUT store in `{OUTPUT_DIR}/LUT/lut_{NID}.zarr`
"""

import math
import os
from typing import Dict, Tuple

import numpy as np
import rasterio
from rasterio.transform import Affine

try:
    from .config import config
    from .utils import combine_dsm_layers, get_tqdm, is_cuda_available
except ImportError:
    from config import config
    from utils import combine_dsm_layers, get_tqdm, is_cuda_available

try:
    from numba import cuda

    _CUDA_OK = True
except Exception:
    _CUDA_OK = False


def _load_dsm(dsm_file: str) -> Tuple[np.ndarray, Affine, str]:
    with rasterio.open(dsm_file) as src:
        dem = src.read(1).astype(np.float32)
        bld = src.read(2).astype(np.float32)
        chm = src.read(3).astype(np.float32)
        transform = src.transform
        crs = str(src.crs)

    combined = combine_dsm_layers(dem, bld, chm, config.DSM_MODE)
    return combined.astype(np.float32), transform, crs


def _compute_center_points(h: int, w: int, scale: int) -> Tuple[np.ndarray, int, int]:
    lut_h = h // scale
    lut_w = w // scale
    centers = np.zeros((lut_h * lut_w, 2), dtype=np.int32)
    for ly in range(lut_h):
        for lx in range(lut_w):
            idx = ly * lut_w + lx
            centers[idx, 0] = ly * scale + scale // 2
            centers[idx, 1] = lx * scale + scale // 2
    return centers, lut_h, lut_w


def _fast_horizon_angle(
    dsm: np.ndarray,
    x0: int,
    y0: int,
    dx: float,
    dy: float,
    max_steps: int,
    src_res_m: float,
) -> int:
    h, w = dsm.shape
    base = dsm[y0, x0]
    max_tan = 0.0
    for step in range(1, max_steps + 1):
        tx = int(x0 + dx * step)
        ty = int(y0 + dy * step)
        if 0 <= tx < w and 0 <= ty < h:
            cur = dsm[ty, tx]
            if cur > base:
                dh_m = (cur - base) * 0.1  # decimeters -> meters
                dist_m = float(step) * src_res_m
                tan_a = dh_m / max(dist_m, 1e-6)
                if tan_a > max_tan:
                    max_tan = tan_a
    ang_deg = np.degrees(np.arctan(max_tan))
    if ang_deg <= 0:
        return 0
    if ang_deg >= 90:
        return 255
    return int(ang_deg * 255.0 / 90.0 + 0.5)


def _compute_horizon_map(
    dsm: np.ndarray,
    centers: np.ndarray,
    dx: float,
    dy: float,
    max_steps: int,
    lut_h: int,
    lut_w: int,
    src_res_m: float,
) -> np.ndarray:
    out = np.zeros((lut_h, lut_w), dtype=np.uint8)
    for i in range(lut_h * lut_w):
        ly = i // lut_w
        lx = i % lut_w
        cy, cx = int(centers[i, 0]), int(centers[i, 1])
        out[ly, lx] = _fast_horizon_angle(dsm, cx, cy, dx, dy, max_steps, src_res_m)
    return out


def _save_lut_zarr(nid: str, lut: Dict[float, np.ndarray], transform: Affine, crs: str) -> str:
    import shutil
    import zarr

    lut_dir = os.path.join(config.OUTPUT_DIR, "LUT")
    os.makedirs(lut_dir, exist_ok=True)
    store = os.path.join(lut_dir, f"lut_{nid}.zarr")

    if os.path.exists(store):
        shutil.rmtree(store)

    root = zarr.open_group(store, mode="w")
    azimuths = sorted(float(a) for a in lut.keys())
    h, w = next(iter(lut.values())).shape
    arr = root.create_dataset(
        "horizon_angles",
        shape=(len(azimuths), h, w),
        chunks=(1, h, w),
        dtype="u1",
    )
    root.create_dataset("azimuths", data=np.array(azimuths, dtype=np.float32))
    root.create_dataset(
        "transform",
        data=np.array(
            [transform.a, transform.b, transform.c, transform.d, transform.e, transform.f],
            dtype=np.float64,
        ),
    )
    root.attrs.update(
        {
            "crs": crs,
            "azimuth_step": config.LUT_AZIMUTH_STEP,
            "resolution": config.LUT_RESOLUTION,
        }
    )
    for i, azimuth in enumerate(azimuths):
        arr[i] = lut[azimuth]
    print(f"[LUT] Wrote Zarr store: {store}")
    return store


def build_lut(dsm_file: str, nid: str) -> str:
    dsm, old_transform, crs = _load_dsm(dsm_file)
    if dsm is None:
        raise ValueError("Failed to load DSM: None")

    src_res_m = float(config.DSM_RESOLUTION or 1.0)
    scale = int(max(1, round(float(config.LUT_RESOLUTION or 5.0) / src_res_m)))
    centers, lut_h, lut_w = _compute_center_points(dsm.shape[0], dsm.shape[1], scale)
    if lut_h <= 0 or lut_w <= 0 or centers.size == 0:
        raise ValueError(f"Invalid LUT dimensions: {lut_h}x{lut_w}")

    step = config.LUT_AZIMUTH_STEP
    if step is None or float(step) <= 0 or float(step) > 360:
        raise ValueError(f"Invalid LUT_AZIMUTH_STEP: {step}")
    azimuths = np.arange(0, 360, float(step))
    if azimuths.size == 0:
        raise ValueError("The LUT azimuth set is empty")
    max_steps = int(config.LUT_SEARCH_RADIUS / src_res_m)

    use_gpu = bool(config.USE_GPU) and _CUDA_OK and is_cuda_available()
    lut_maps: Dict[float, np.ndarray] = {}

    if use_gpu:
        try:
            directions = np.zeros((len(azimuths), 2), dtype=np.float32)
            for i, azimuth in enumerate(azimuths):
                angle = np.radians(90 - azimuth)
                directions[i, 0] = np.cos(angle)
                directions[i, 1] = -np.sin(angle)

            d_dsm = cuda.to_device(dsm.astype(np.float32))
            d_centers = cuda.to_device(centers)
            d_dirs = cuda.to_device(directions)
            num_points = centers.shape[0]
            d_out = cuda.device_array((len(azimuths), num_points), dtype=np.uint8)

            threads = 256
            blocks = (num_points + threads - 1) // threads
            _gpu_horizon_angle_batch_kernel[blocks, threads](
                d_dsm,
                d_centers,
                d_dirs,
                max_steps,
                np.float32(src_res_m),
                d_out,
            )
            cuda.synchronize()

            host_out = d_out.copy_to_host()
            with get_tqdm(total=len(azimuths), desc="LUT(GPU)") as pbar:
                for i, azimuth in enumerate(azimuths):
                    lut_maps[float(azimuth)] = host_out[i].reshape((lut_h, lut_w))
                    pbar.update(1)

            del d_dsm, d_centers, d_dirs, d_out
            import gc

            gc.collect()
            cuda.synchronize()
        except Exception as exc:
            print(f"[LUT] GPU execution failed, falling back to CPU: {exc}")
            use_gpu = False

    if not use_gpu:
        with get_tqdm(total=len(azimuths), desc="LUT(CPU)") as pbar:
            for azimuth in azimuths:
                angle = np.radians(90 - azimuth)
                dx, dy = float(np.cos(angle)), float(-np.sin(angle))
                lut_map = _compute_horizon_map(dsm, centers, dx, dy, max_steps, lut_h, lut_w, src_res_m)
                lut_maps[float(azimuth)] = lut_map
                pbar.update(1)

    new_transform = Affine(
        old_transform.a * scale,
        old_transform.b,
        old_transform.c,
        old_transform.d,
        old_transform.e * scale,
        old_transform.f,
    )
    if len(lut_maps) == 0:
        raise ValueError("LUT result is empty after GPU/CPU processing")
    return _save_lut_zarr(nid, lut_maps, new_transform, crs)


if _CUDA_OK:
    @cuda.jit
    def _gpu_horizon_angle_batch_kernel(dsm, centers, directions, max_steps, resolution, out_batch):
        idx = cuda.grid(1)
        if idx >= centers.shape[0]:
            return
        cy = int(centers[idx, 0])
        cx = int(centers[idx, 1])
        height = dsm.shape[0]
        width = dsm.shape[1]
        if cy < 0 or cy >= height or cx < 0 or cx >= width:
            for d in range(directions.shape[0]):
                out_batch[d, idx] = 0
            return
        base = float(dsm[cy, cx])
        for d in range(directions.shape[0]):
            dx = directions[d, 0]
            dy = directions[d, 1]
            max_tan = 0.0
            for step in range(1, max_steps + 1):
                tx = int(cx + dx * step)
                ty = int(cy + dy * step)
                if 0 <= tx < width and 0 <= ty < height:
                    cur = float(dsm[ty, tx])
                    if cur > base:
                        dh_m = (cur - base) * 0.1
                        dist_m = float(step) * float(resolution)
                        tan_a = dh_m / (dist_m + 1e-6)
                        if tan_a > max_tan:
                            max_tan = tan_a
            angle = math.degrees(math.atan(max_tan))
            if angle <= 0.0:
                out_batch[d, idx] = 0
            elif angle >= 90.0:
                out_batch[d, idx] = 255
            else:
                out_batch[d, idx] = int(angle * 255.0 / 90.0 + 0.5)
