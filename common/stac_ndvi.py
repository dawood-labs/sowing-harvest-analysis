"""NDVI tiles from open STAC catalogs (farmdar.sentinel: Planetary Computer → Earth Search), stored locally.

download_ndvi(aoi_path, start, end, work_dir) →  <work_dir>/s2_raw/   red/nir 5-day composites (resume-safe)
                                              →  <work_dir>/ndvi_tiles/ndvi_grid_<id>.tif  (float32, NaN = no data,
                                                 bands ndvi_YYYY_MM_DD = window end date — the format all sowing pipelines read)
"""
import glob
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio

SENTINEL_LIB_DIR = "/home/jovyan/CropScanCane/scripts"     # sentinel.py (farmdar.sentinel)

# farmdar.sentinel keeps SCL < 8 and != 3. Compared with the Earth Engine NDVI the sowing thresholds were built on
# (s2cloudless > 70 % + shadow projection + 100 m buffer), that lets ~6 % extra observations into the median, and 73 % of
# them are cloud-edge / shadow readings ≥ 0.1 below their neighbours — false dips that change cane ratoon detection.
# So: keep only clear SCL classes (4 vegetation, 5 bare soil, 6 water) AND drop everything within CLOUD_BUFFER_M of a
# cloud / cloud shadow / cirrus pixel (SCL 3, 8, 9, 10), like the Earth Engine buffer.
STRICT_CLOUD_MASK = False      # True = clear SCL only + 100 m cloud buffer (closer to Earth Engine, but much slower)

# Cheap clean-up instead: an observation more than DESPIKE_DROP below BOTH its previous and next valid observation is a
# cloud-edge / shadow reading (real drops — harvest, flooding — stay low afterwards and are kept). Checked on 803 LSM cane
# points: cane classes match the Earth Engine data 88 % (STAC without it: 76 %); removes ~7 % of observations.
DESPIKE_DROP = 0.08


def despike(ndvi, drop=DESPIKE_DROP):
    """ndvi[bands, rows, cols] (time-sorted) → copy with isolated low spikes set to NaN."""
    a = ndvi.reshape(ndvi.shape[0], -1).T.copy()            # [pixels, time]
    n, t = a.shape
    valid = ~np.isnan(a)
    idx = np.where(valid, np.arange(t), -1)
    last = np.maximum.accumulate(idx, axis=1)                 # last valid index at or before t
    nxt = np.where(valid, np.arange(t), t)
    nxt = np.minimum.accumulate(nxt[:, ::-1], axis=1)[:, ::-1]  # next valid index at or after t
    prev_i = np.concatenate([np.full((n, 1), -1), last[:, :-1]], axis=1)
    next_i = np.concatenate([nxt[:, 1:], np.full((n, 1), t)], axis=1)
    rows = np.arange(n)[:, None]
    prev_v = np.where(prev_i >= 0, a[rows, np.clip(prev_i, 0, t - 1)], np.nan)
    next_v = np.where(next_i < t, a[rows, np.clip(next_i, 0, t - 1)], np.nan)
    ref = np.minimum(prev_v, next_v)                          # needs both neighbours (series ends are never removed)
    with np.errstate(invalid="ignore"):
        bad = valid & (a < ref - drop)
    a[bad] = np.nan
    return a.T.reshape(ndvi.shape)

CLOUD_BUFFER_M = 100


def _buffered_scl_mask(scl):
    clear = scl.isin([4, 5, 6])
    cloud = scl.isin([3, 8, 9, 10]).astype("uint8")
    r = max(1, int(round(CLOUD_BUFFER_M / 10)))              # pixels at 10 m
    ydim, xdim = scl.dims[-2], scl.dims[-1]                  # (time, latitude, longitude) or (time, y, x)
    near = cloud.rolling({xdim: 2 * r + 1}, center=True, min_periods=1).max().rolling({ydim: 2 * r + 1}, center=True, min_periods=1).max()
    return clear & (near == 0)


def fetch_raw(aoi_path, start, end, raw_dir, step=5, tile_deg=0.1, workers=4):
    """Red/NIR composites per window into raw_dir. Finished tiles are skipped; failed tiles raise."""
    sys.path.insert(0, SENTINEL_LIB_DIR)
    import sentinel
    from sentinel import fetch_sentinel_imagery
    if STRICT_CLOUD_MASK:
        sentinel._scl_keep_mask = _buffered_scl_mask     # clear land/water only, 100 m away from clouds/shadows
    r = fetch_sentinel_imagery(aoi=aoi_path, start=start, end=end, bands=["red", "nir"], out_dir=raw_dir,
                               step=step, res_m=10, tile_deg=tile_deg, workers=workers,
                               clip_to_aoi=False, build_vrt_mosaic=False)
    failed = [x for x in r["results"] if str(x["status"]).startswith("failed")]
    print(f"STAC tiles: {r['tiles']} | failed: {len(failed)} | {r['elapsed_min']} min")
    if failed:
        raise RuntimeError(f"{len(failed)} tiles failed — run again (finished tiles are kept)")


def raw_to_ndvi(raw_path, ndvi_path):
    """red_/nir_YYYY_MM_DD (uint16, 0 = no data) → ndvi_YYYY_MM_DD float32 (NaN = no data)."""
    if os.path.exists(ndvi_path):
        return "exists"
    with rasterio.open(raw_path) as src:
        desc, arr, prof = src.descriptions, src.read(), src.profile
    red_i = [i for i, d in enumerate(desc) if d.startswith("red_")]
    nir_i = [desc.index("nir_" + desc[i][4:]) for i in red_i]
    red, nir = arr[red_i].astype("float32"), arr[nir_i].astype("float32")
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (nir - red) / (nir + red)
    ndvi[(red <= 0) | (nir <= 0)] = np.nan
    names = ["ndvi_" + desc[i][4:] for i in red_i]
    o = np.argsort(names)
    prof.update(dtype="float32", count=len(names), nodata=None, compress="lzw", tiled=True, blockxsize=256, blockysize=256)
    prof.pop("photometric", None)
    tmp = ndvi_path + ".part"
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(despike(ndvi[o].astype("float32")))
        dst.descriptions = tuple(names[k] for k in o)
    os.replace(tmp, ndvi_path)                       # only complete tiles appear
    return "converted"


def to_ndvi_tiles(raw_dir, ndvi_dir, workers=4):
    os.makedirs(ndvi_dir, exist_ok=True)
    jobs = []
    for f in sorted(glob.glob(os.path.join(raw_dir, "sentinel_*_tile_*.tif"))):
        gid = int(re.search(r"tile_(\d+)\.tif$", f).group(1))
        jobs.append((f, os.path.join(ndvi_dir, f"ndvi_grid_{gid}.tif")))
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda j: raw_to_ndvi(*j), jobs))
    print(f"NDVI tiles: {res.count('converted')} converted, {res.count('exists')} already there → {ndvi_dir}")


def download_ndvi(aoi_path, start, end, work_dir, step=5, tile_deg=0.1, workers=4):
    raw_dir, ndvi_dir = os.path.join(work_dir, "s2_raw"), os.path.join(work_dir, "ndvi_tiles")
    os.makedirs(raw_dir, exist_ok=True)
    fetch_raw(aoi_path, start, end, raw_dir, step, tile_deg, workers)
    to_ndvi_tiles(raw_dir, ndvi_dir)
    return ndvi_dir


def extend_ndvi(base_ndvi_dir, aoi, start, end, work_dir, step=5, tile_deg=0.1, workers=4):
    """Reuse existing NDVI tiles and add only the missing later windows (e.g. sowing Jun–Nov tiles + December for harvest).
    `aoi` must be the AOI the base tiles were downloaded with, so the tiles (ids and bounds) are the same.
    Writes <work_dir>/ndvi_tiles/ndvi_grid_<id>.tif = base bands + new bands."""
    extra_raw, extra_ndvi = os.path.join(work_dir, "s2_raw_extra"), os.path.join(work_dir, "ndvi_extra")
    out_dir = os.path.join(work_dir, "ndvi_tiles")
    os.makedirs(extra_raw, exist_ok=True); os.makedirs(out_dir, exist_ok=True)
    fetch_raw(aoi, start, end, extra_raw, step, tile_deg, workers)
    to_ndvi_tiles(extra_raw, extra_ndvi)
    done = 0
    for f in sorted(glob.glob(os.path.join(base_ndvi_dir, "ndvi_grid_*.tif"))):
        name = os.path.basename(f); out = os.path.join(out_dir, name); ext = os.path.join(extra_ndvi, name)
        if os.path.exists(out):
            continue
        if not os.path.exists(ext):
            raise RuntimeError(f"{name}: no matching new tile — the AOI differs from the one used for {base_ndvi_dir}")
        with rasterio.open(f) as a, rasterio.open(ext) as b:
            if a.transform != b.transform or a.shape != b.shape:
                raise RuntimeError(f"{name}: tile grid differs from {base_ndvi_dir}")
            last = a.descriptions[-1]
            keep = [i for i, d in enumerate(b.descriptions) if d > last]          # only dates after the base tiles
            prof = a.profile; prof.update(count=a.count + len(keep))
            tmp = out + ".part"
            with rasterio.open(tmp, "w", **prof) as dst:
                dst.write(despike(np.concatenate([a.read(), b.read([i + 1 for i in keep])]).astype("float32")))
                dst.descriptions = tuple(a.descriptions) + tuple(b.descriptions[i] for i in keep)
        os.replace(tmp, out); done += 1
    print(f"Extended NDVI tiles: {done} new → {out_dir}")
    return out_dir
