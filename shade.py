#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Shade computation.

Workflow:
- load the LUT Zarr store
- compute solar altitude and azimuth for the configured dates
- compare sun position to the nearest LUT azimuth
- aggregate the result to the requested output resolution

Output:
- Zarr 4D cube `[days, 24, H, W]` stored in
  `{SHADE_OUTPUT_DIR}/shade/shade_{NID}.zarr`
"""

import os
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import numpy as np
import pytz
import zarr

try:
    from .config import config
    from .utils import get_tqdm, parse_date_input
except ImportError:
    from config import config
    from utils import get_tqdm, parse_date_input

try:
    from numba import cuda

    _CUDA_OK = cuda.is_available()
except Exception:
    _CUDA_OK = False


def _load_lut_zarr(nid: str) -> Dict:
    lut_file = os.path.join(config.OUTPUT_DIR, "LUT", f"lut_{nid}.zarr")
    if not os.path.exists(lut_file):
        print(f"[SHADE] LUT Zarr store not found: {lut_file}")
        return {}
    root = zarr.open(lut_file, mode="r")
    azimuths = root["azimuths"][:]
    horizon = root["horizon_angles"]
    transform = root["transform"][:]
    crs = root.attrs.get("crs", "EPSG:4326")
    return {
        "azimuths": azimuths.astype(np.float32),
        "horizon": horizon,
        "transform": transform,
        "crs": crs,
    }


def _sun_position(lat: float, lon: float, dt: datetime) -> Tuple[float, float]:
    from pysolar.solar import get_altitude, get_azimuth

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=pytz.UTC)
    altitude = float(get_altitude(lat, lon, dt))
    azimuth = float(get_azimuth(lat, lon, dt) % 360.0)
    return altitude, azimuth


def _get_grid_center(nid: str) -> Tuple[float, float]:
    """Return the grid centroid in WGS84, computed in a projected CRS."""
    import geopandas as gpd

    gdf = gpd.read_file(config.NET_SHP)
    row = gdf[gdf["NID"].astype(str) == str(nid)]
    if len(row) == 0:
        return None, None
    if row.crs is None:
        row = row.set_crs("EPSG:4326")
    row_proj = row.to_crs("EPSG:3857")
    centroid_proj = row_proj.geometry.centroid.iloc[0]
    centroid_geo = gpd.GeoSeries([centroid_proj], crs="EPSG:3857").to_crs("EPSG:4326").geometry.iloc[0]
    return float(centroid_geo.y), float(centroid_geo.x)


def _get_grid_bounds(nid: str) -> Tuple[float, float, float, float]:
    """Return the original grid bounds in WGS84."""
    import geopandas as gpd

    gdf = gpd.read_file(config.NET_SHP)
    row = gdf[gdf["NID"].astype(str) == str(nid)]
    if len(row) == 0:
        raise ValueError(f"NID {nid} not found in grid file")
    if row.crs is None:
        row = row.set_crs("EPSG:4326")
    elif str(row.crs).upper() != "EPSG:4326":
        row = row.to_crs(epsg=4326)
    return tuple(row.total_bounds)


def _aggregate_to_km(
    stack: np.ndarray,
    scale: int,
    nodata: float = 255.0,
    target_shape: tuple = None,
) -> np.ndarray:
    """Aggregate a high-resolution shade stack to the requested output shape."""
    time_count, height, width = stack.shape
    if target_shape:
        out_h, out_w = target_shape
    else:
        out_h, out_w = max(1, height // scale), max(1, width // scale)
    out = np.zeros((time_count, out_h, out_w), dtype=np.float32)

    scale_y = height / out_h
    scale_x = width / out_w

    for t in range(time_count):
        for y in range(out_h):
            ys = int(round(y * scale_y))
            ye = min(int(round((y + 1) * scale_y)), height)
            for x in range(out_w):
                xs = int(round(x * scale_x))
                xe = min(int(round((x + 1) * scale_x)), width)
                if xs >= xe:
                    xe = min(xs + 1, width)
                if ys >= ye:
                    ye = min(ys + 1, height)
                window = stack[t, ys:ye, xs:xe]
                valid = window[window != nodata]
                out[t, y, x] = valid.mean() if valid.size > 0 else nodata
    return out


def _process_lut_angle_batches(
    lut_full,
    azimuths,
    suns,
    is_day,
    time_points,
    height,
    width,
    target_output_h,
    target_output_w,
    batch_count,
):
    """Process the LUT in azimuth batches to reduce GPU memory pressure."""
    import gc

    angle_ranges = []
    for i in range(batch_count):
        start_angle = i * 360.0 / batch_count
        end_angle = (i + 1) * 360.0 / batch_count
        angle_ranges.append((start_angle, end_angle))

    full_agg = np.zeros((len(time_points), target_output_h, target_output_w), dtype=np.float32)
    processed_time_points = set()

    for batch_idx, (angle_start, angle_end) in enumerate(angle_ranges):
        print(
            f"[SHADE] Processing LUT angle batch {batch_idx + 1}/{batch_count}: "
            f"{angle_start:.1f}-{angle_end:.1f} degrees"
        )

        batch_az_indices = []
        batch_azimuths_list = []
        for i, azimuth in enumerate(azimuths):
            if angle_start <= azimuth < angle_end or (batch_idx == batch_count - 1 and azimuth >= angle_start):
                batch_az_indices.append(i)
                batch_azimuths_list.append(azimuth)
        if not batch_az_indices:
            continue

        batch_azimuths = np.array(batch_azimuths_list, dtype=np.float32)

        batch_time_indices = []
        for i, _ in enumerate(time_points):
            if not is_day[i] or i in processed_time_points:
                continue
            sun_azimuth = suns[i, 1]
            if angle_start <= sun_azimuth < angle_end or (
                batch_idx == batch_count - 1 and sun_azimuth >= angle_start
            ):
                batch_time_indices.append(i)
                processed_time_points.add(i)
        if not batch_time_indices:
            continue

        print(
            f"[SHADE]   -> {len(batch_az_indices)} LUT azimuth(s), "
            f"{len(batch_time_indices)} daytime step(s)"
        )

        batch_lut = lut_full[batch_az_indices]
        batch_suns = suns[batch_time_indices]
        batch_is_day = is_day[batch_time_indices]

        try:
            d_lut_batch = cuda.to_device(batch_lut)
            d_az_batch = cuda.to_device(batch_azimuths)
            d_sun_batch = cuda.to_device(batch_suns)
            d_day_batch = cuda.to_device(batch_is_day)

            total_pixels = height * width
            work = len(batch_time_indices) * total_pixels
            threads = max(32, int(getattr(config, "GPU_BLOCK_SIZE", 256)))
            blocks = (work + threads - 1) // threads
            d_shade_batch = cuda.device_array((len(batch_time_indices), total_pixels), dtype=np.float32)

            _gpu_shade_calc_kernel[blocks, threads](
                d_lut_batch,
                d_az_batch,
                d_sun_batch,
                d_day_batch,
                d_shade_batch,
            )
            cuda.synchronize()

            d_shade3d_batch = d_shade_batch.reshape((len(batch_time_indices), height, width))
            d_agg_batch = cuda.device_array(
                (len(batch_time_indices), target_output_h, target_output_w),
                dtype=np.float32,
            )
            work2 = len(batch_time_indices) * target_output_h * target_output_w
            blocks2 = (work2 + threads - 1) // threads
            scale_y = height / float(target_output_h)
            scale_x = width / float(target_output_w)
            _gpu_aggregate_to_km_kernel[blocks2, threads](d_shade3d_batch, scale_y, scale_x, d_agg_batch)
            cuda.synchronize()

            batch_results = d_agg_batch.copy_to_host()
            for idx, time_idx in enumerate(batch_time_indices):
                full_agg[time_idx] = batch_results[idx]

            del d_lut_batch, d_az_batch, d_sun_batch, d_day_batch
            del d_shade_batch, d_shade3d_batch, d_agg_batch
            gc.collect()
            cuda.synchronize()
        except Exception as exc:
            print(f"[SHADE] GPU batch {batch_idx + 1} failed: {exc}")
            continue

    print(f"[SHADE] Finished batched LUT processing for {len(processed_time_points)} time step(s)")
    return full_agg


def _hourly_aggregate(
    time_points: List[datetime],
    agg_stack: np.ndarray,
    altitudes: np.ndarray,
) -> Dict[int, np.ndarray]:
    """Aggregate the timestep stack to hourly outputs in UTC."""
    hours = {}
    height, width = agg_stack.shape[1], agg_stack.shape[2]

    for hour in range(24):
        indices = []
        for i, tp in enumerate(time_points):
            minutes_in_hour = tp.minute
            dist_to_current = minutes_in_hour
            dist_to_next = 60 - minutes_in_hour
            assigned_hour = tp.hour if dist_to_current <= dist_to_next else (tp.hour + 1) % 24
            if assigned_hour == hour:
                indices.append(i)

        if not indices:
            hours[hour] = np.zeros((height, width), dtype=np.float32)
            continue

        all_day = True
        values = []
        for i in indices:
            if altitudes[i] <= 0:
                all_day = False
            else:
                values.append(agg_stack[i])

        if config.STRICT_DAYLIGHT_HOURS:
            if all_day and len(values) > 0:
                hours[hour] = np.mean(np.stack(values), axis=0)
            else:
                hours[hour] = np.zeros((height, width), dtype=np.float32)
        else:
            hours[hour] = (
                np.mean(np.stack(values), axis=0)
                if len(values) > 0
                else np.zeros((height, width), dtype=np.float32)
            )
    return hours


if _CUDA_OK:
    @cuda.jit
    def _gpu_shade_calc_kernel(lut_data, lut_azimuths, sun_positions, is_daytime, shade_results):
        idx = cuda.grid(1)
        num_times = sun_positions.shape[0]
        height = lut_data.shape[1]
        width = lut_data.shape[2]
        total_pixels = height * width
        if idx >= num_times * total_pixels:
            return
        t = idx // total_pixels
        p = idx % total_pixels
        if not is_daytime[t]:
            shade_results[t, p] = 255.0
            return
        y = p // width
        x = p % width
        altitude = sun_positions[t, 0]
        azimuth = sun_positions[t, 1]
        if altitude <= 0.0:
            shade_results[t, p] = 255.0
            return
        min_diff = 360.0
        best = 0
        n_az = lut_azimuths.shape[0]
        for i in range(n_az):
            diff = abs(lut_azimuths[i] - azimuth)
            if diff > 180.0:
                diff = 360.0 - diff
            if diff < min_diff:
                min_diff = diff
                best = i
        lut_val = lut_data[best, y, x]
        sun_mapped = min(255.0, max(0.0, altitude * 255.0 / 90.0))
        shade_results[t, p] = 1.0 if lut_val > sun_mapped else 0.0

    @cuda.jit
    def _gpu_aggregate_to_km_kernel(shade3d, scale_y, scale_x, out3d):
        idx = cuda.grid(1)
        time_count = out3d.shape[0]
        out_h = out3d.shape[1]
        out_w = out3d.shape[2]
        total = time_count * out_h * out_w
        if idx >= total:
            return
        t = idx // (out_h * out_w)
        rp = idx % (out_h * out_w)
        ry = rp // out_w
        rx = rp % out_w
        height = shade3d.shape[1]
        width = shade3d.shape[2]
        y0 = int(ry * scale_y)
        y1 = min(int((ry + 1) * scale_y), height)
        x0 = int(rx * scale_x)
        x1 = min(int((rx + 1) * scale_x), width)
        if y1 <= y0:
            y1 = min(y0 + 1, height)
        if x1 <= x0:
            x1 = min(x0 + 1, width)
        total_value = 0.0
        count = 0
        for yy in range(y0, y1):
            for xx in range(x0, x1):
                value = shade3d[t, yy, xx]
                if value != 255.0:
                    total_value += value
                    count += 1
        out3d[t, ry, rx] = total_value / count if count > 0 else 255.0


def compute_shade(nid: str) -> str:
    """Compute the shade product for one grid."""
    try:
        lut = _load_lut_zarr(nid)
        if not lut:
            raise ValueError("LUT store was not found or could not be opened")

        azimuths = lut["azimuths"]
        horizon = lut["horizon"]
        if horizon is None or azimuths is None:
            raise ValueError("LUT content is empty")
        if len(horizon.shape) != 3 or horizon.shape[0] == 0:
            raise ValueError(f"Unexpected LUT shape: {horizon.shape}")

        full_height, full_width = horizon.shape[1], horizon.shape[2]
        lut_transform = lut["transform"]

        orig_bounds = _get_grid_bounds(nid)
        if orig_bounds is None:
            raise ValueError(f"Failed to read grid bounds for NID {nid}")

        lut_origin_x = lut_transform[2]
        lut_origin_y = lut_transform[5]
        lut_pixel_width = lut_transform[0]
        lut_pixel_height = abs(lut_transform[4])

        crop_left = int(round((orig_bounds[0] - lut_origin_x) / lut_pixel_width))
        crop_right = int(round((orig_bounds[2] - lut_origin_x) / lut_pixel_width))
        crop_top = int(round((lut_origin_y - orig_bounds[3]) / lut_pixel_height))
        crop_bottom = int(round((lut_origin_y - orig_bounds[1]) / lut_pixel_height))

        crop_left = max(0, min(crop_left, full_width - 1))
        crop_right = max(crop_left + 1, min(crop_right, full_width))
        crop_top = max(0, min(crop_top, full_height - 1))
        crop_bottom = max(crop_top + 1, min(crop_bottom, full_height))

        height = crop_bottom - crop_top
        width = crop_right - crop_left

        if config.VERBOSE:
            print(f"[SHADE] Cropped LUT from {full_width}x{full_height} to {width}x{height}")
            print(
                "[SHADE] Crop margins: "
                f"left={crop_left}, right={full_width - crop_right}, "
                f"top={crop_top}, bottom={full_height - crop_bottom}"
            )

        lat, lon = _get_grid_center(nid)
        if lat is None or lon is None:
            raise ValueError("Failed to compute the grid centroid")

        dates = parse_date_input(config.DATE_INPUT)
        if dates is None or len(dates) == 0:
            raise ValueError("DATE_INPUT produced an empty date list")
        step = int(config.SHADE_TIME_STEP or 20)

        use_gpu = bool(config.USE_GPU) and _CUDA_OK

        results_by_day = []
        lut_full_raw = horizon[:].astype(np.float32)
        lut_cropped = lut_full_raw[:, crop_top:crop_bottom, crop_left:crop_right]
        lut_full = np.ascontiguousarray(lut_cropped)
        del lut_full_raw
        del lut_cropped

        d_lut = None
        d_lut_az = None
        batch_count = getattr(config, "LUT_ANGLE_BATCHES", None)
        if batch_count is not None:
            batch_count = int(batch_count)
            if batch_count <= 1:
                batch_count = None

        if use_gpu:
            if batch_count is None:
                d_lut = cuda.to_device(lut_full)
                d_lut_az = cuda.to_device(azimuths.astype(np.float32))
            else:
                print(
                    f"[SHADE] Using LUT angle batching: {batch_count} batch(es), "
                    f"about {len(azimuths) // batch_count} azimuth(s) per batch"
                )

        target_output_w = 30
        target_output_h = 30
        if hasattr(config, "SHADE_OUTPUT_RESOLUTION_DEG") and config.SHADE_OUTPUT_RESOLUTION_DEG > 0:
            bounds = _get_grid_bounds(nid)
            if bounds:
                grid_width_deg = bounds[2] - bounds[0]
                grid_height_deg = bounds[3] - bounds[1]
            else:
                grid_width_deg = 0.3
                grid_height_deg = 0.3

            target_output_w = max(1, int(round(grid_width_deg / config.SHADE_OUTPUT_RESOLUTION_DEG)))
            target_output_h = max(1, int(round(grid_height_deg / config.SHADE_OUTPUT_RESOLUTION_DEG)))
            if abs(config.SHADE_OUTPUT_RESOLUTION_DEG - 0.01) < 0.001:
                target_output_w = 30
                target_output_h = 30

            scale_x = max(1, width // target_output_w)
            scale_y = max(1, height // target_output_h)
            scale = max(1, (scale_x + scale_y) // 2)
        elif hasattr(config, "SHADE_PIXELS_PER_GRID") and config.SHADE_PIXELS_PER_GRID > 0:
            pixels_per_grid = max(1, config.SHADE_PIXELS_PER_GRID)
            target_output_w = pixels_per_grid
            target_output_h = pixels_per_grid
            scale_x = max(1, width // pixels_per_grid)
            scale_y = max(1, height // pixels_per_grid)
            scale = max(1, (scale_x + scale_y) // 2)
        else:
            scale = max(1, int(round(1000.0 / float(config.LUT_RESOLUTION or 5.0))))

        with get_tqdm(total=len(dates), desc="Dates") as pbar_days:
            for date_obj in dates:
                time_points = []
                current = date_obj.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
                end = current + timedelta(days=1)
                while current < end:
                    time_points.append(current)
                    current += timedelta(minutes=step)
                if len(time_points) == 0:
                    raise ValueError("No time points were generated for the configured day")

                suns = np.zeros((len(time_points), 2), dtype=np.float32)
                is_day = np.zeros((len(time_points),), dtype=np.bool_)
                for i, time_point in enumerate(time_points):
                    alt, az = _sun_position(lat, lon, time_point)
                    suns[i, 0] = alt
                    suns[i, 1] = az
                    is_day[i] = alt > 0

                if use_gpu:
                    if d_lut is not None:
                        d_sun = cuda.to_device(suns)
                        d_day = cuda.to_device(is_day)
                        total_pixels = height * width
                        work = len(time_points) * total_pixels
                        threads = max(32, int(getattr(config, "GPU_BLOCK_SIZE", 256)))
                        blocks = (work + threads - 1) // threads
                        d_shade = cuda.device_array((len(time_points), total_pixels), dtype=np.float32)
                        _gpu_shade_calc_kernel[blocks, threads](d_lut, d_lut_az, d_sun, d_day, d_shade)
                        cuda.synchronize()

                        d_shade3d = d_shade.reshape((len(time_points), height, width))
                        agg_h = target_output_h
                        agg_w = target_output_w
                        d_agg = cuda.device_array((len(time_points), agg_h, agg_w), dtype=np.float32)
                        work2 = len(time_points) * agg_h * agg_w
                        blocks2 = (work2 + threads - 1) // threads
                        scale_y = height / float(agg_h)
                        scale_x = width / float(agg_w)
                        _gpu_aggregate_to_km_kernel[blocks2, threads](d_shade3d, scale_y, scale_x, d_agg)
                        cuda.synchronize()
                        agg = d_agg.copy_to_host()
                        del d_sun, d_day, d_shade, d_shade3d, d_agg
                    else:
                        agg = _process_lut_angle_batches(
                            lut_full,
                            azimuths,
                            suns,
                            is_day,
                            time_points,
                            height,
                            width,
                            target_output_h,
                            target_output_w,
                            batch_count,
                        )
                else:
                    stack = np.zeros((len(time_points), height, width), dtype=np.float32)
                    for i in range(len(time_points)):
                        if not is_day[i]:
                            stack[i] = 255.0
                            continue
                        diffs = np.abs(azimuths - suns[i, 1])
                        diffs = np.minimum(diffs, 360.0 - diffs)
                        best = int(np.argmin(diffs))
                        lut_slice = lut_full[best]
                        sun_mapped = float(np.clip(suns[i, 0] * 255.0 / 90.0, 0, 255))
                        stack[i] = np.where(lut_slice > sun_mapped, 1.0, 0.0)
                    agg = _aggregate_to_km(
                        stack,
                        scale,
                        nodata=255.0,
                        target_shape=(target_output_h, target_output_w),
                    )

                hours = _hourly_aggregate(time_points, agg, suns[:, 0])
                results_by_day.append(hours)
                pbar_days.update(1)

        out_dir = os.path.join(config.SHADE_OUTPUT_DIR, "shade")
        os.makedirs(out_dir, exist_ok=True)
        store = os.path.join(out_dir, f"shade_{nid}.zarr")
        if os.path.exists(store):
            import shutil

            shutil.rmtree(store)
        root = zarr.open_group(store, mode="w")

        day_count = len(dates)
        hour_cube = np.zeros((day_count, 24, agg.shape[1], agg.shape[2]), dtype=np.uint8)
        for day_idx, hours in enumerate(results_by_day):
            for hour in range(24):
                arr = hours[hour]
                mapped = np.clip(arr * 200.0, 0, 200).astype(np.uint8)
                hour_cube[day_idx, hour] = mapped

        try:
            from numcodecs import Blosc
        except Exception:
            from zarr import Blosc

        compressor_name = getattr(config, "ZARR_COMPRESSOR", "lz4") or "lz4"
        shade_ds = root.create_dataset(
            "shade_ratio",
            data=hour_cube,
            chunks=(1, 24, hour_cube.shape[2], hour_cube.shape[3]),
            dtype="u1",
            compressor=Blosc(cname=compressor_name, clevel=1, shuffle=1),
        )
        shade_ds.attrs.update(
            {
                "_FillValue": 255,
                "scale_factor": 0.005,  # 0-200 -> 0-1
                "add_offset": 0.0,
                "units": "1",
                "long_name": "Shade ratio",
            }
        )

        import pandas as pd

        time_ds = root.create_dataset("time", data=pd.to_datetime(dates).values)
        time_ds.attrs["long_name"] = "time"
        hour_ds = root.create_dataset("hour", data=np.arange(24, dtype=np.uint8))
        hour_ds.attrs["long_name"] = "hour of day (UTC)"

        from rasterio.transform import Affine

        if hasattr(config, "SHADE_OUTPUT_RESOLUTION_DEG") and config.SHADE_OUTPUT_RESOLUTION_DEG > 0:
            pixel_width = config.SHADE_OUTPUT_RESOLUTION_DEG
            pixel_height = config.SHADE_OUTPUT_RESOLUTION_DEG
            bounds = _get_grid_bounds(nid)
            shadow_transform = Affine(
                pixel_width,
                0,
                bounds[0],
                0,
                -pixel_height,
                bounds[3],
            )
        else:
            shadow_transform = Affine(
                lut["transform"][0] * scale,
                lut["transform"][1],
                lut["transform"][2],
                lut["transform"][3],
                lut["transform"][4] * scale,
                lut["transform"][5],
            )

        root.create_dataset(
            "transform",
            data=np.array(
                [
                    shadow_transform.a,
                    shadow_transform.b,
                    shadow_transform.c,
                    shadow_transform.d,
                    shadow_transform.e,
                    shadow_transform.f,
                ],
                dtype=np.float64,
            ),
        )

        root.attrs.update(
            {
                "grid_id": nid,
                "version": "1.2",
                "time_step": int(config.SHADE_TIME_STEP),
                "time_step_unit": "minutes",
                "timezone": "UTC",
                "time_reference": "All time dimensions use UTC",
                "crs": lut["crs"],
                "shape": [hour_cube.shape[2], hour_cube.shape[3]],
                "temporal_shape": [hour_cube.shape[0], hour_cube.shape[1]],
            }
        )

        print(f"[SHADE] Wrote Zarr store: {store}")
        print(
            f"[SHADE] Output size: {hour_cube.shape[2]}x{hour_cube.shape[3]} pixels "
            f"(aggregation scale: {scale})"
        )
        print(f"[SHADE] CRS: {lut['crs']}")
        return store
    except Exception:
        raise
