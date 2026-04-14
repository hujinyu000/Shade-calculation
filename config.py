#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Urban Shade configuration.

All default paths are repository-relative so the project can be published
without exposing machine-specific directories. Every path can also be
overridden with an environment variable such as `URBAN_SHADE_BASE_DIR`.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


ENV_PREFIX = "URBAN_SHADE"


def _env_or_default(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(f"{ENV_PREFIX}_{name}")
    if value is None or value == "":
        return default
    return value


def _resolve_path(base_dir: str, value: Optional[str]) -> Optional[str]:
    if value is None or value == "":
        return None
    path = Path(value)
    if not path.is_absolute():
        path = Path(base_dir) / path
    return str(path.resolve())


@dataclass
class Config:
    # Root directory used to resolve all relative paths.
    BASE_DIR: str = "."

    # Data sources and indices.
    DEM_DIR: Optional[str] = None
    BUILDING_DIR: Optional[str] = None
    CHM_DIR: Optional[str] = None
    NET_SHP: Optional[str] = None
    NET_BUFFER_SHP: Optional[str] = None
    DEM_INDEX: Optional[str] = None
    CHM_INDEX: Optional[str] = None

    # Outputs.
    OUTPUT_DIR: Optional[str] = None
    SHADE_OUTPUT_DIR: Optional[str] = None

    # Task selection.
    TASK: str = "shade"  # {"dsm", "lut", "shade", "all"}
    NID: Optional[str] = None
    GRID_LIST: Optional[str] = None
    BATCH: bool = True

    # DSM parameters.
    DSM_RESOLUTION: float = 1.0  # meters
    DSM_MODE: str = "all"  # {"all", "vegetation", "building", "dem"}
    DSM_PARALLEL: bool = True
    DSM_MAX_WORKERS: Optional[int] = 110
    DEM_RESAMPLE_METHOD: str = "bilinear"
    MERGED_DEM_FILE: str = "data/DEM/DEM.tif"
    MERGED_BUILDING_FILE: Optional[str] = None

    # LoD1 building inputs.
    LOD1_DIR: Optional[str] = None
    LOD1_INDEX_JSON: Optional[str] = None
    LOD1_CRS_INDEX_JSON: Optional[str] = None
    BUILDING_HEIGHT_FIELD: str = "height"

    # LUT parameters.
    LUT_RESOLUTION: float = 5.0  # meters
    LUT_AZIMUTH_STEP: float = 5.0  # degrees
    LUT_SEARCH_RADIUS: float = 1500  # meters

    # Shade parameters.
    SHADE_TIME_STEP: int = 20  # minutes
    DATE_INPUT: str = "0"  # 0=full year; 0621=single day; 0621-0922=range
    STRICT_DAYLIGHT_HOURS: bool = True
    LUT_ANGLE_BATCHES: Optional[int] = None

    # Shade output resolution.
    SHADE_OUTPUT_RESOLUTION_DEG: float = 0.01
    SHADE_PIXELS_PER_GRID: int = 30

    # Parallel/GPU.
    USE_GPU: bool = True
    GPU_DEVICE_ID: int = 0
    GPU_BLOCK_SIZE: int = 256
    USE_MULTI_GPU: bool = True
    GPU_IDS: Optional[str] = None

    # Storage.
    USE_ZARR: bool = True
    ZARR_COMPRESSOR: str = "lz4"  # {"lz4", "zstd", "blosc"}

    # Logging.
    VERBOSE: bool = True

    def __post_init__(self):
        module_dir = Path(__file__).resolve().parent
        base_dir = _env_or_default("BASE_DIR", self.BASE_DIR) or "."
        base_path = Path(base_dir)
        if not base_path.is_absolute():
            base_path = module_dir / base_path
        self.BASE_DIR = str(base_path.resolve())

        self.DEM_DIR = _resolve_path(
            self.BASE_DIR,
            _env_or_default("DEM_DIR", self.DEM_DIR or "data/DEM"),
        )
        self.BUILDING_DIR = _resolve_path(
            self.BASE_DIR,
            _env_or_default("BUILDING_DIR", self.BUILDING_DIR or "data/building"),
        )
        self.CHM_DIR = _resolve_path(
            self.BASE_DIR,
            _env_or_default("CHM_DIR", self.CHM_DIR or "data/CHM"),
        )
        self.NET_SHP = _resolve_path(
            self.BASE_DIR,
            _env_or_default("NET_SHP", self.NET_SHP or "data/boundary/net/net_c.shp"),
        )
        self.NET_BUFFER_SHP = _resolve_path(
            self.BASE_DIR,
            _env_or_default(
                "NET_BUFFER_SHP",
                self.NET_BUFFER_SHP or "data/boundary/net/net_c_bf.shp",
            ),
        )
        self.DEM_INDEX = _resolve_path(
            self.BASE_DIR,
            _env_or_default("DEM_INDEX", self.DEM_INDEX or "data/index/dem_nid_index2km.csv"),
        )
        self.CHM_INDEX = _resolve_path(
            self.BASE_DIR,
            _env_or_default("CHM_INDEX", self.CHM_INDEX or "data/index/chm_nid_index2km.csv"),
        )

        self.OUTPUT_DIR = _resolve_path(
            self.BASE_DIR,
            _env_or_default("OUTPUT_DIR", self.OUTPUT_DIR or "outputs"),
        )
        shade_output_dir = _env_or_default("SHADE_OUTPUT_DIR", self.SHADE_OUTPUT_DIR)
        self.SHADE_OUTPUT_DIR = _resolve_path(
            self.BASE_DIR,
            shade_output_dir or self.OUTPUT_DIR,
        )

        self.MERGED_DEM_FILE = _resolve_path(
            self.BASE_DIR,
            _env_or_default("MERGED_DEM_FILE", self.MERGED_DEM_FILE),
        )
        self.MERGED_BUILDING_FILE = _resolve_path(
            self.BASE_DIR,
            _env_or_default("MERGED_BUILDING_FILE", self.MERGED_BUILDING_FILE),
        )
        self.LOD1_DIR = _resolve_path(
            self.BASE_DIR,
            _env_or_default("LOD1_DIR", self.LOD1_DIR or "data/LoD1"),
        )
        self.LOD1_INDEX_JSON = _resolve_path(
            self.BASE_DIR,
            _env_or_default("LOD1_INDEX_JSON", self.LOD1_INDEX_JSON or "data/index/lod1_nid_index.json"),
        )
        self.LOD1_CRS_INDEX_JSON = _resolve_path(
            self.BASE_DIR,
            _env_or_default(
                "LOD1_CRS_INDEX_JSON",
                self.LOD1_CRS_INDEX_JSON or "data/lod1_crs_index.json",
            ),
        )

        grid_list_value = _env_or_default("GRID_LIST", self.GRID_LIST)
        self.GRID_LIST = _resolve_path(self.BASE_DIR, grid_list_value) if grid_list_value else None


# Global configuration used by the pipeline entry point.
config = Config()
