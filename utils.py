#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
from datetime import datetime, timedelta
from typing import List, Optional

import numpy as np


# Optional tqdm wrapper used by the pipeline.
try:
    from tqdm import tqdm as _tqdm

    def get_tqdm(total: Optional[int] = None, desc: Optional[str] = None):
        return _tqdm(total=total, desc=desc)
except Exception:
    class _DummyTqdm:
        def __init__(self, total: Optional[int] = None, desc: Optional[str] = None):
            self.total = total or 0
            self.n = 0
            self.desc = desc or ""

        def update(self, n: int = 1):
            self.n += n

        def set_description(self, desc: str):
            self.desc = desc

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            self.close()

    def get_tqdm(total: Optional[int] = None, desc: Optional[str] = None):
        return _DummyTqdm(total=total, desc=desc)


def parse_date_input(date_str: Optional[str], base_year: int = 2020) -> List[datetime]:
    """Parse the configured date syntax into a list of UTC dates."""
    if not date_str or date_str.strip() == "":
        return [datetime(base_year, 6, 21)]

    date_str = date_str.strip()
    if date_str == "0":
        start = datetime(base_year, 1, 1)
        end = datetime(base_year, 12, 31)
        days = (end - start).days + 1
        return [start + timedelta(days=i) for i in range(days)]

    if "-" in date_str and "," not in date_str:
        start_token, end_token = date_str.split("-")
        start = datetime(base_year, int(start_token[:2]), int(start_token[2:]))
        end = datetime(base_year, int(end_token[:2]), int(end_token[2:]))
        if end < start:
            start, end = end, start
        days = (end - start).days + 1
        return [start + timedelta(days=i) for i in range(days)]

    if "," in date_str:
        dates = []
        for part in date_str.split(","):
            token = part.strip()
            if len(token) == 4:
                dates.append(datetime(base_year, int(token[:2]), int(token[2:])))
        return sorted(list(set(dates)))

    if len(date_str) == 4:
        return [datetime(base_year, int(date_str[:2]), int(date_str[2:]))]

    return [datetime(base_year, 6, 21)]


def is_cuda_available() -> bool:
    """Return True when `numba.cuda` is available and initialized."""
    try:
        from numba import cuda

        return cuda.is_available()
    except Exception:
        return False


def select_cuda_device(device_id: int = 0) -> bool:
    """Select a CUDA device and return whether the selection succeeded."""
    try:
        from numba import cuda

        cuda.select_device(device_id)
        return True
    except Exception:
        return False


def combine_dsm_layers(
    dem: np.ndarray,
    bld: np.ndarray,
    chm: np.ndarray,
    mode: str = "all",
) -> np.ndarray:
    """
    Merge DEM, building height, and vegetation height into a single surface.

    The logic is shared by the DSM and LUT stages so that both stages use the
    same interpretation of terrain, buildings, and vegetation.
    """
    dem = dem.astype(np.float32)
    bld = bld.astype(np.float32)
    chm = chm.astype(np.float32)

    if mode == "all":
        combined = dem.copy()
        building_mask = bld > 0
        vegetation_mask = (chm > 0) & (~building_mask)
        combined[building_mask] += bld[building_mask]
        combined[vegetation_mask] += chm[vegetation_mask]
    elif mode == "vegetation":
        combined = dem.copy()
        building_mask = bld > 0
        combined[building_mask] += bld[building_mask]
    elif mode == "building":
        combined = dem.copy()
        vegetation_mask = chm > 0
        combined[vegetation_mask] += chm[vegetation_mask]
    elif mode == "dem":
        combined = np.zeros_like(dem, dtype=np.float32)
        building_mask = bld > 0
        vegetation_mask = (chm > 0) & (~building_mask)
        combined[building_mask] = bld[building_mask]
        combined[vegetation_mask] = chm[vegetation_mask]
    else:
        combined = dem.copy()

    return combined


def validate_config(config) -> bool:
    """Validate a configuration object before starting the pipeline."""
    errors = []

    if not os.path.exists(config.BASE_DIR):
        errors.append(f"BASE_DIR does not exist: {config.BASE_DIR}")

    if config.DSM_RESOLUTION <= 0:
        errors.append(f"DSM_RESOLUTION must be > 0: {config.DSM_RESOLUTION}")

    if config.LUT_RESOLUTION <= 0:
        errors.append(f"LUT_RESOLUTION must be > 0: {config.LUT_RESOLUTION}")

    if config.LUT_AZIMUTH_STEP <= 0 or config.LUT_AZIMUTH_STEP > 360:
        errors.append(
            f"LUT_AZIMUTH_STEP must be in the range (0, 360]: {config.LUT_AZIMUTH_STEP}"
        )

    if hasattr(config, "SHADE_PIXELS_PER_GRID"):
        if config.SHADE_PIXELS_PER_GRID is not None and config.SHADE_PIXELS_PER_GRID <= 0:
            errors.append(
                f"SHADE_PIXELS_PER_GRID must be > 0: {config.SHADE_PIXELS_PER_GRID}"
            )

    if hasattr(config, "SHADE_OUTPUT_RESOLUTION_DEG"):
        if (
            config.SHADE_OUTPUT_RESOLUTION_DEG is not None
            and config.SHADE_OUTPUT_RESOLUTION_DEG <= 0
        ):
            errors.append(
                "SHADE_OUTPUT_RESOLUTION_DEG must be > 0: "
                f"{config.SHADE_OUTPUT_RESOLUTION_DEG}"
            )

    valid_tasks = ["dsm", "lut", "shade", "all"]
    if config.TASK not in valid_tasks:
        errors.append(f"TASK must be one of {valid_tasks}: {config.TASK}")

    valid_modes = ["all", "vegetation", "building", "dem"]
    if config.DSM_MODE not in valid_modes:
        errors.append(f"DSM_MODE must be one of {valid_modes}: {config.DSM_MODE}")

    if errors:
        error_msg = "Configuration validation failed:\n" + "\n".join(
            f"  - {item}" for item in errors
        )
        raise ValueError(error_msg)

    return True


def atomic_replace(src_path: str, dst_path: str) -> None:
    """Replace a file atomically enough for pipeline output writes."""
    import shutil

    tmp_backup = dst_path + ".backup"
    if os.path.exists(dst_path):
        shutil.move(dst_path, tmp_backup)
        try:
            shutil.move(src_path, dst_path)
            if os.path.exists(tmp_backup):
                os.remove(tmp_backup)
        except Exception:
            if os.path.exists(tmp_backup):
                shutil.move(tmp_backup, dst_path)
            raise
    else:
        shutil.move(src_path, dst_path)
