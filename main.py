#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Urban Shade pipeline entry point.

The pipeline follows the configured stage order:
`DSM -> LUT -> Shade`

It supports both single-grid and batch execution. When `GRID_LIST` is used,
the first CSV column is interpreted as the grid NID.

Run with:
`python -m urban_shade.main`
"""

import os
import sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

try:
    from .config import config
    from .dsm import build_dsm
    from .lut import build_lut
    from .shade import compute_shade
    from .utils import get_tqdm, validate_config
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from urban_shade.config import config
    from urban_shade.dsm import build_dsm
    from urban_shade.lut import build_lut
    from urban_shade.shade import compute_shade
    from urban_shade.utils import get_tqdm, validate_config


def _load_grid_list() -> list:
    if config.GRID_LIST and os.path.exists(config.GRID_LIST):
        df = pd.read_csv(config.GRID_LIST)
        return df.iloc[:, 0].astype(str).tolist()
    if config.NID:
        return [config.NID]
    return []


def _dsm_done(nid: str) -> bool:
    """Return True when a valid DSM output already exists for the grid."""
    try:
        import rasterio

        fp = os.path.join(config.OUTPUT_DIR, "DSM", f"dsm_{nid}.tif")
        if not os.path.exists(fp):
            return False
        with rasterio.open(fp) as src:
            return src.width > 1 and src.height > 1 and src.count == 3
    except Exception:
        return False


def _lut_done(nid: str) -> bool:
    """Return True when a valid LUT Zarr store already exists for the grid."""
    try:
        import zarr

        fp = os.path.join(config.OUTPUT_DIR, "LUT", f"lut_{nid}.zarr")
        if not os.path.exists(fp):
            return False
        root = zarr.open(fp, mode="r")
        return (
            "horizon_angles" in root
            and root["horizon_angles"].ndim == 3
            and root["horizon_angles"].shape[0] > 0
        )
    except Exception:
        return False


def _shade_done(nid: str) -> bool:
    """Return True when a valid shade output already exists for the grid."""
    try:
        import zarr

        try:
            from .utils import parse_date_input
        except ImportError:
            from urban_shade.utils import parse_date_input

        fp = os.path.join(config.SHADE_OUTPUT_DIR, "shade", f"shade_{nid}.zarr")
        if not os.path.exists(fp):
            return False

        root = zarr.open(fp, mode="r")
        if "shade_ratio" not in root:
            return False

        arr = root["shade_ratio"]
        try:
            expected_days = len(parse_date_input(config.DATE_INPUT))
            return (
                arr.ndim == 4
                and arr.shape[0] >= expected_days
                and arr.shape[1] == 24
                and arr.shape[2] > 0
                and arr.shape[3] > 0
            )
        except Exception:
            return arr.ndim == 4 and arr.shape[1] == 24 and arr.shape[2] > 0 and arr.shape[3] > 0
    except Exception as exc:
        if config.VERBOSE:
            print(f"[DEBUG] _shade_done({nid}) check failed: {exc}")
        return False


def _prefilter_completed_nids(nids: list) -> list:
    """Skip grids whose requested outputs have already been generated."""
    task = config.TASK
    pending = []
    skipped = 0

    print(f"[Pre-check] Inspecting {len(nids)} grid(s) for task '{task}'")

    for nid in nids:
        if task == "dsm" and _dsm_done(nid):
            skipped += 1
            if config.VERBOSE:
                print(f"  [skip] {nid}: DSM already exists")
            continue
        if task == "lut" and _lut_done(nid):
            skipped += 1
            if config.VERBOSE:
                print(f"  [skip] {nid}: LUT already exists")
            continue
        if task == "shade" and _shade_done(nid):
            skipped += 1
            if config.VERBOSE:
                print(f"  [skip] {nid}: shade output already exists")
            continue
        if task == "all" and _dsm_done(nid) and _lut_done(nid) and _shade_done(nid):
            skipped += 1
            if config.VERBOSE:
                print(f"  [skip] {nid}: full pipeline already completed")
            continue

        pending.append(nid)
        if config.VERBOSE:
            print(f"  [todo] {nid}")

    print(f"[Pre-check] Skipped {skipped}, pending {len(pending)}")
    return pending


def _worker_build_dsm(nid: str):
    """Worker process that builds the DSM for a single NID."""
    try:
        built = build_dsm(nid)
        return (nid, bool(built))
    except Exception as exc:
        print(f"DSM worker failed for {nid}: {exc}")
        return (nid, False)


def run_for_nid(nid: str) -> bool:
    """Run the requested pipeline stages for a single grid."""
    try:
        dsm_file = os.path.join(config.OUTPUT_DIR, "DSM", f"dsm_{nid}.tif")

        if config.TASK in ("dsm", "all"):
            if _dsm_done(nid):
                print(f"[skip] DSM already exists: {dsm_file}")
            else:
                try:
                    built = build_dsm(nid)
                    if not built:
                        print(f"[fail] DSM stage failed: {nid}")
                        return False
                    dsm_file = built
                except Exception as exc:
                    print(f"[fail] DSM stage exception for {nid}: {exc}")
                    return False

        if config.TASK in ("lut", "all"):
            try:
                if not os.path.exists(dsm_file) and not _dsm_done(nid):
                    print(f"[fail] Missing DSM input: {dsm_file}")
                    return False
                if _lut_done(nid):
                    print(f"[skip] LUT already exists for {nid}")
                else:
                    lut_store = build_lut(dsm_file, nid)
                    if not lut_store:
                        print(f"[fail] LUT stage failed: {nid}")
                        return False
            except Exception as exc:
                print(f"[fail] LUT stage exception for {nid}: {exc}")
                return False

        if config.TASK in ("shade", "all"):
            try:
                shade_store = compute_shade(nid)
                if not shade_store:
                    print(f"[fail] Shade stage failed: {nid}")
                    return False
            except Exception as exc:
                print(f"[fail] Shade stage exception for {nid}: {exc}")
                return False

        print(f"[done] {nid}")
        return True
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        print(f"[fail] Unhandled exception while processing {nid}: {exc}")
        return False


def _select_device(gpu_id: int):
    try:
        from numba import cuda

        cuda.select_device(gpu_id)
        return True
    except Exception:
        return False


def _worker_run_nid(args_tuple):
    """Worker process that runs the full pipeline for a single NID."""
    nid, gpu_id = args_tuple
    ok = False
    try:
        if config.USE_GPU and config.USE_MULTI_GPU and gpu_id is not None:
            _select_device(gpu_id)
        ok = run_for_nid(nid)
    except Exception as exc:
        print(f"Worker exception while processing {nid}: {exc}")
        ok = False
    return (nid, ok)


def _detect_gpu_ids():
    """Use configured GPU IDs when present, otherwise auto-detect them."""
    ids = []
    if getattr(config, "GPU_IDS", None):
        try:
            ids = [int(x) for x in str(config.GPU_IDS).split(",") if str(x).strip() != ""]
        except Exception:
            ids = []
    if not ids:
        try:
            from numba import cuda

            ids = list(range(len(cuda.gpus)))
        except Exception:
            ids = []
    return ids


def main() -> int:
    try:
        validate_config(config)
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return 1

    nids = _load_grid_list()
    if not nids:
        print("No NID or grid list was configured.")
        return 1

    if getattr(config, "DSM_PARALLEL", False) and config.TASK in ("dsm", "all"):
        todo = [nid for nid in nids if not _dsm_done(nid)]
        if todo:
            max_workers = getattr(config, "DSM_MAX_WORKERS", None) or os.cpu_count() or 1
            max_workers = max(1, int(max_workers))
            print(f"Parallel DSM build for {len(todo)} grid(s), workers={max_workers}")
            done = 0
            with get_tqdm(total=len(todo), desc="DSM") as pbar:
                with ProcessPoolExecutor(
                    max_workers=max_workers,
                    mp_context=mp.get_context("spawn"),
                ) as executor:
                    futures = {executor.submit(_worker_build_dsm, nid): nid for nid in todo}
                    for future in as_completed(list(futures.keys())):
                        nid0 = futures.pop(future)
                        try:
                            nid_done, ok = future.result()
                            if ok:
                                done += 1
                            else:
                                print(f"DSM failed: {nid_done}")
                        except Exception as exc:
                            print(f"DSM exception for {nid0}: {exc}")
                        finally:
                            pbar.update(1)
            print(f"DSM completed: {done}/{len(todo)}")
        else:
            done = 0

        if config.TASK == "dsm":
            return 0 if done == len(todo) else 1

    nids = _prefilter_completed_nids(nids)
    if not nids:
        print("All requested grids have already been processed.")
        return 0

    ok = 0
    total_pending = len(nids)

    if config.USE_GPU and getattr(config, "USE_MULTI_GPU", True):
        gpu_ids = _detect_gpu_ids()
        if not gpu_ids:
            print("No usable GPU was detected. Falling back to serial/CPU mode.")
        else:
            max_workers = min(len(gpu_ids), total_pending)
            queue = list(nids)
            print(
                f"Using {max_workers} GPU worker(s) for {total_pending} grid(s): "
                f"{gpu_ids[:max_workers]}"
            )
            with get_tqdm(total=total_pending, desc="Grids") as pbar:
                with ProcessPoolExecutor(
                    max_workers=max_workers,
                    mp_context=mp.get_context("spawn"),
                ) as executor:
                    futures = {}
                    for i in range(max_workers):
                        if not queue:
                            break
                        nid = queue.pop(0)
                        futures[executor.submit(_worker_run_nid, (nid, gpu_ids[i]))] = (nid, gpu_ids[i])

                    while futures:
                        for future in as_completed(list(futures.keys())):
                            nid_assigned, gpu_id = futures.pop(future)
                            try:
                                nid_done, result = future.result()
                                if result:
                                    ok += 1
                                    print(f"[done] {nid_done} (GPU {gpu_id})")
                                else:
                                    print(f"[fail] {nid_done} (GPU {gpu_id})")
                            except Exception as exc:
                                print(f"[fail] {nid_assigned} (GPU {gpu_id}): {exc}")
                            finally:
                                pbar.update(1)

                            if queue:
                                next_nid = queue.pop(0)
                                futures[
                                    executor.submit(_worker_run_nid, (next_nid, gpu_id))
                                ] = (next_nid, gpu_id)
            print(f"Completed: {ok}/{total_pending}")
            return 0 if ok == total_pending else 1

    with get_tqdm(total=total_pending, desc="Grids") as pbar:
        for nid in nids:
            pbar.set_description(f"Grid {nid}")
            try:
                ok += 1 if run_for_nid(nid) else 0
            except Exception as exc:
                print(f"Unhandled grid exception for {nid}: {exc}")
            finally:
                pbar.update(1)

    print(f"Completed: {ok}/{total_pending}")
    return 0 if ok == total_pending else 1


if __name__ == "__main__":
    sys.exit(main())
