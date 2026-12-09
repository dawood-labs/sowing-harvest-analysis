import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import os
import re
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one maths thread per worker process
import numpy as np
import rasterio
import shutil
import time
from scipy.ndimage import generic_filter
from tqdm import tqdm
from rasterio.mask import mask
from rasterio import features
from shapely.geometry import shape, box
import geopandas as gpd
from rasterio.merge import merge
from pyproj import CRS
from datetime import datetime, timedelta
import math
import multiprocessing as mp
import pandas as pd


# ====================================================
# 0. OUTPUT FOLDER — every result and checkpoint is a file under OUTPUT_ROOT
# ====================================================
# A "key" is a path relative to OUTPUT_ROOT, e.g. "<prefix>/<AOI>/sowing_run_1/final_outputs/<file>".
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "/home/jovyan/Sowing_Harvest_Scripts/sowing_work/almoiz_outputs")


def output_path(key):
    return os.path.join(os.environ.get("OUTPUT_ROOT", OUTPUT_ROOT), key)


def link_or_copy(src, dst):
    """Hard link src to dst (copy if that is not possible). Deleting dst later never touches src."""
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return dst


def save_output(local_path, prefix):
    """Copy a finished file into OUTPUT_ROOT/<prefix>/ (only complete files ever appear there)."""
    dst = output_path(f"{prefix}/{os.path.basename(local_path)}")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + f".part{os.getpid()}"
    shutil.copy2(local_path, tmp)
    os.replace(tmp, dst)
    return dst


def load_output(key, local_path):
    """Bring OUTPUT_ROOT/<key> to local_path (hard link)."""
    src = output_path(key)
    if not os.path.isfile(src):
        raise FileNotFoundError(src)
    return link_or_copy(src, local_path)


def output_exists(key):
    return os.path.isfile(output_path(key))


from typing import List, Tuple
from dateutil.relativedelta import relativedelta  # <-- NEW REQUIRED IMPORT

CLASS_MAP = {
    "No Data / Insufficient": 0,
    "New Sowing": 1,
    "Ratoon 1": 2,
    "Ratoon 2": 3
}

REVERSE_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}

def extract_dates(descriptions: Tuple[str, ...]) -> List[str]:
    dates = []
    valid_prefixes = ('ndvi_', 'vh_', 'vv_', 'ratio_')
    
    for d in descriptions:
        if d and any(prefix in d.lower() for prefix in valid_prefixes):
            parts = d.split('_')
            dates.append('-'.join(parts[1:]))
        else:
            dates.append(f"Band_{len(dates) + 1}")
    return dates

def extract_paired_features(
    y_smooth: np.ndarray,
    dt_dates: pd.DatetimeIndex,
    cutoff_dt: pd.Timestamp,
    rate_threshold: float,
    max_val_threshold: float,
    min_distance: int,
    intra_crop_window_days: int = 120,
    intra_crop_min_drop: float = 0.20
) -> List[Tuple[pd.Timestamp, int, float, str]]:
    
    dy = np.gradient(y_smooth)
    
    is_dipping = (dy < -rate_threshold) & (y_smooth <= max_val_threshold)
    is_rising = (dy > rate_threshold) & (y_smooth <= max_val_threshold)

    def extract_onsets(mask: np.ndarray, min_dist: int) -> List[int]:
        onsets = np.where((~mask[:-1]) & mask[1:])[0] + 1
        if mask[0]:
            onsets = np.insert(onsets, 0, 0)
        if onsets.size == 0:
            return []
            
        filtered = [onsets[0]]
        for i in onsets[1:]:
            if i - filtered[-1] >= min_dist:
                filtered.append(i)
        return filtered

    dip_idx = extract_onsets(is_dipping, min_distance)
    rise_idx = extract_onsets(is_rising, min_distance)
    
    raw_pheno_features = []
    for d_i in dip_idx:
        raw_pheno_features.append((dt_dates[d_i], d_i, y_smooth[d_i], "Start Dip"))
        
    for r_i in rise_idx:
        start_dt = dt_dates[r_i]
        end_dt = start_dt + pd.Timedelta(days=intra_crop_window_days)
        
        window_mask = (dt_dates > start_dt) & (dt_dates <= end_dt)
        is_intra_cropped = False
        
        if np.any(window_mask):
            window_y = y_smooth[window_mask]
            max_idx_local = np.argmax(window_y)
            max_val = window_y[max_idx_local]
            
            post_peak_y = window_y[max_idx_local:]
            if len(post_peak_y) > 0:
                min_val_after_max = np.min(post_peak_y)
                if (max_val - min_val_after_max) >= intra_crop_min_drop:
                    is_intra_cropped = True
                    
        event_label = "Start Rise (Intra)" if is_intra_cropped else "Start Rise"
        raw_pheno_features.append((dt_dates[r_i], r_i, y_smooth[r_i], event_label))
        
    raw_pheno_features.sort(key=lambda x: x[0], reverse=True)
    candidate_features = [f for f in raw_pheno_features if f[0] <= cutoff_dt]

    paired_features = []
    target_next = None

    for f in candidate_features:
        f_type = f[3]
        base_type = "Start Rise" if "Start Rise" in f_type else "Start Dip"

        if target_next is None:
            paired_features.append(f)
            target_next = "Start Rise" if base_type == "Start Dip" else "Start Dip"
        elif base_type == target_next:
            paired_features.append(f)
            target_next = "Start Dip" if base_type == "Start Rise" else "Start Rise"

    return paired_features

def classify_sugarcane_stage_int(
    paired_features: List[Tuple[pd.Timestamp, int, float, str]],
    cutoff_dt: pd.Timestamp,
    exclusion_days: int,
    rapid_growth_days: int,
    min_season_months: float,
    max_season_years: float
) -> int:
    
    valid_features = [
        f for f in paired_features 
        if (cutoff_dt - f[0]).days > exclusion_days
    ]
    
    if not valid_features:
        return CLASS_MAP["New Sowing"]

    start_idx = 0
    while start_idx < len(valid_features) and "Start Rise" not in valid_features[start_idx][3]:
        start_idx += 1
        
    seq = valid_features[start_idx:]
    
    if len(seq) < 3:
        return CLASS_MAP["New Sowing"]

    if "Intra" in seq[0][3]:
        return CLASS_MAP["New Sowing"]

    rise_0, dip_0, rise_1 = seq[0][0], seq[1][0], seq[2][0]
    
    max_duration_days = max_season_years * 365.25
    if (cutoff_dt - rise_0).days > max_duration_days:
        return CLASS_MAP["New Sowing"]

    def is_valid_ratoon_cycle(rise_latest: pd.Timestamp, dip_prev: pd.Timestamp, rise_prev: pd.Timestamp) -> bool:
        is_rapid_growth = (rise_latest - dip_prev).days < rapid_growth_days
        
        int_months = int(min_season_months)
        frac_days = int(round((min_season_months - int_months) * 30.436875))
        
        min_season_threshold = rise_prev + relativedelta(months=int_months, days=frac_days)
        is_long_enough = dip_prev > min_season_threshold
        
        is_not_too_long = (dip_prev - rise_prev).days <= max_duration_days
        
        return is_rapid_growth and is_long_enough and is_not_too_long

    if not is_valid_ratoon_cycle(rise_0, dip_0, rise_1):
        return CLASS_MAP["New Sowing"]

    if len(seq) >= 5:
        if "Intra" in seq[2][3]:
            return CLASS_MAP["Ratoon 1"]

        dip_1, rise_2 = seq[3][0], seq[4][0]
        if is_valid_ratoon_cycle(rise_1, dip_1, rise_2):
            return CLASS_MAP["Ratoon 2"]

    return CLASS_MAP["Ratoon 1"]

def ndvi_to_sugarcane_age_raster(
    input_raster: str, 
    output_raster: str, 
    nodata_value: int = 0,
    **hyperparameters
) -> str:
    import os
    import numpy as np
    import rasterio
    import pandas as pd

    if os.path.exists(output_raster): 
        os.remove(output_raster)

    with rasterio.open(input_raster) as src:
        data = src.read()
        profile = src.profile.copy()
        band_dates = extract_dates(src.descriptions)

    dt_dates = pd.to_datetime(band_dates)
    cutoff_dt = pd.to_datetime(hyperparameters.pop("cutoff_date_str"))

    b, h, w = data.shape
    flat_pixels = data.reshape(b, -1).T
    valid_mask = ~np.all(np.isnan(flat_pixels), axis=1)
    valid_pixels = flat_pixels[valid_mask]
    
    valid_results = []
    for ts in valid_pixels:
        if np.all(np.isnan(ts)) or np.nanmax(ts) == 0:
            valid_results.append(CLASS_MAP["No Data / Insufficient"])
            continue
            
        paired = extract_paired_features(
            y_smooth=ts,
            dt_dates=dt_dates,
            cutoff_dt=cutoff_dt,
            rate_threshold=hyperparameters['rate_threshold'],
            max_val_threshold=hyperparameters['max_val_threshold'],
            min_distance=hyperparameters['min_distance'],
            intra_crop_window_days=hyperparameters.get('intra_crop_window_days', 120),
            intra_crop_min_drop=hyperparameters.get('intra_crop_min_drop', 0.20)
        )
        
        cls = classify_sugarcane_stage_int(
            paired_features=paired,
            cutoff_dt=cutoff_dt,
            exclusion_days=hyperparameters['exclusion_days'],
            rapid_growth_days=hyperparameters['rapid_growth_days'],
            min_season_months=hyperparameters['min_season_months'],
            max_season_years=hyperparameters['max_season_years']
        )
        valid_results.append(cls)

    classified_flat = np.full(flat_pixels.shape[0], nodata_value, dtype=np.uint8)
    classified_flat[valid_mask] = valid_results
    classified_grid = classified_flat.reshape(h, w)

    profile.update({
        "driver": "GTiff", 
        "count": 1, 
        "dtype": rasterio.uint8, 
        "nodata": nodata_value, 
        "compress": "lzw", 
        "BIGTIFF": "YES"
    })

    with rasterio.open(output_raster, "w", **profile) as dst:
        dst.write(classified_grid, 1)
        
    return output_raster


# ====================================================
# 1. WORKER FUNCTION (MUST BE GLOBAL & TOP LEVEL)
# ====================================================

def _worker_gap_fill(tile_geom, subset_geoms, aoi_geometry):
    import shapely
    
    xmin, ymin, xmax, ymax = tile_geom.bounds
    
    local_aoi = shapely.clip_by_rect(aoi_geometry, xmin, ymin, xmax, ymax)
    if shapely.is_empty(local_aoi):
        return []
        
    local_aoi = shapely.make_valid(local_aoi)

    clipped_feats = shapely.clip_by_rect(subset_geoms, xmin, ymin, xmax, ymax)
    
    valid_idx = ~shapely.is_empty(clipped_feats)
    clipped_feats = clipped_feats[valid_idx]
    
    if len(clipped_feats) == 0:
        return [local_aoi]

    clipped_feats = shapely.make_valid(clipped_feats)
    
    local_union = shapely.unary_union(clipped_feats)
    
    if not shapely.is_valid(local_union):
        local_union = shapely.make_valid(local_union)
    
    try:
        gap_geom = shapely.difference(local_aoi, local_union)
    except Exception:
        local_union = local_union.buffer(0)
        gap_geom = shapely.difference(local_aoi, local_union)
    
    if shapely.is_empty(gap_geom):
        return []
        
    if gap_geom.geom_type == 'Polygon':
        return [gap_geom]
    elif gap_geom.geom_type in ['MultiPolygon', 'GeometryCollection']:
        return [g for g in gap_geom.geoms if g.geom_type in ['Polygon', 'MultiPolygon']]
        
    return []
def _worker_clip_chunk(gdf_chunk):
    import geopandas as gpd
    from shapely.geometry import Polygon, MultiPolygon
    from shapely.prepared import prep
    from shapely.ops import unary_union, clip_by_rect, snap
    from shapely.validation import make_valid

    global CLIPPER_GEOM_GLOBAL
    clipper_geom = CLIPPER_GEOM_GLOBAL
    # prep() makes spatial checks (contains/intersects) nearly instant
    prep_clipper = prep(clipper_geom)
    results = []
    
    for idx, row in gdf_chunk.iterrows():
        poly = row.geometry
        if poly is None or poly.is_empty: continue
            
        # ⚡ FAST PATH 1: Fully Inside
        # If the feature is entirely inside, keep it as is. 
        # This skips 100% of the expensive math for internal features.
        if prep_clipper.contains(poly):
            results.append(row)
            continue
            
        # ⚡ FAST PATH 2: Fully Outside
        if not prep_clipper.intersects(poly): 
            continue
            
        # ⚡ SLOW PATH: Boundary Intersection (Only for ~5-10% of features)
        try:
            # Snap to a microscopic local version of the clipper
            xmin, ymin, xmax, ymax = poly.bounds
            local_clipper = clip_by_rect(clipper_geom, xmin - 0.5, ymin - 0.5, xmax + 0.5, ymax + 0.5)
            
            # Snap before intersection prevents floating point area loss
            poly = snap(poly, local_clipper, 0.001)
            
            # Intersection with Buffer(0) safety to fix self-intersections
            clipped = poly.buffer(0).intersection(local_clipper.buffer(0))
            
            if clipped.is_empty: continue

            # Extract only Polygons
            if clipped.geom_type in ['Polygon', 'MultiPolygon']:
                new_row = row.copy()
                new_row.geometry = clipped
                results.append(new_row)
            elif clipped.geom_type == 'GeometryCollection':
                polys = [g for g in clipped.geoms if g.geom_type in ['Polygon', 'MultiPolygon']]
                if polys:
                    new_row = row.copy()
                    new_row.geometry = unary_union(polys)
                    results.append(new_row)
                    
        except Exception:
            # Fallback
            try:
                safe_clip = poly.intersection(clipper_geom)
                if not safe_clip.is_empty:
                    new_row = row.copy()
                    new_row.geometry = safe_clip
                    results.append(new_row)
            except: pass
            
    if not results: return gdf_chunk.iloc[0:0]
    return gpd.GeoDataFrame(results, crs=gdf_chunk.crs)
    
def _memory_worker_merge(gdf_subset, start_thresh, step):
    """
    Runs the merge logic in-memory for a single tile.
    Defined at top level to ensure picklability.
    UPDATED: Allows Small-to-Small merging if no Large neighbor exists.
    """
    # Re-import strictly needed libs for the spawned process
    import geopandas as gpd
    import pandas as pd
    
    # Internal logic for silent batch merge with buffer
    def _internal_batch_merge(gdf, threshold):
        small = gdf[gdf.area_acres <= threshold]
        if small.empty: return gdf
        
        # Prepare indices
        # We merge SMALL features into ANY feature (Large or Small)
        # to ensure no island is left behind.
        small = small.reset_index().rename(columns={"index": "s_idx"})
        targets = gdf.reset_index().rename(columns={"index": "t_idx"})
        
        # BUFFERED JOIN: Ensure touching edges are detected (1cm buffer)
        small_for_join = small.copy()
        small_for_join["geometry"] = small_for_join.geometry.buffer(0.01)
        
        # Spatial join against ALL potential targets
        # We explicitly bring in target area for sorting priority
        candidates = gpd.sjoin(
            small_for_join[["s_idx", "geometry"]], 
            targets[["t_idx", "geometry", "area_acres"]], 
            how="left", 
            predicate="intersects"
        )
        
        # Remove self-intersections (don't merge a polygon with itself)
        candidates = candidates[candidates.s_idx != candidates.t_idx]
        
        if candidates.empty: return gdf

        small_geom = small.set_index("s_idx").geometry
        target_geom = targets.set_index("t_idx").geometry

        def get_len(row):
            try: return small_geom[row.s_idx].boundary.intersection(target_geom[row.t_idx].boundary).length
            except: return 0.0
        
        candidates["shared_len"] = candidates.apply(get_len, axis=1)
        
        # PRIORITY SORTING:
        # 1. Prefer neighbors that are already "Large" (valid) -> Stability
        # 2. Prefer longest shared boundary -> geometric cleanliness
        # 3. Prefer largest neighbor area -> absorb into biggest mass
        candidates["is_target_valid"] = candidates["area_acres"] > threshold
        
        candidates = candidates.sort_values(
            ["s_idx", "is_target_valid", "shared_len", "area_acres"], 
            ascending=[True, False, False, False]
        )
        
        # Deduplicate: Pick the single best target for each small polygon
        best = candidates.groupby("s_idx").first()
        mapping = dict(zip(best.index, best["t_idx"]))

        if not mapping: return gdf
        
        g = gdf.reset_index().rename(columns={"index": "orig_idx"})
        to_drop = set()
        
        # Apply Unions
        for s_idx, t_idx in mapping.items():
            # If the target is also slated to be dropped (chained merge), we skip this turn
            # to avoid complex dependency chains in one batch. It will catch next iteration.
            if s_idx in to_drop or t_idx in to_drop: continue
            
            try:
                # Union the geometries
                s_geo = g[g.orig_idx == s_idx].geometry.iloc[0]
                t_geo = g[g.orig_idx == t_idx].geometry.iloc[0]
                
                new_geom = t_geo.union(s_geo)
                g.loc[g.orig_idx == t_idx, "geometry"] = new_geom
                to_drop.add(s_idx)
            except: 
                pass
        
        return g[~g.orig_idx.isin(to_drop)].drop(columns="orig_idx").reset_index(drop=True)

    # Execute the loop
    thresholds = []
    thr = start_thresh
    min_area = gdf_subset.area_acres.min()
    while thr >= min_area:
        thresholds.append(round(thr, 10))
        thr -= step
    
    for t in thresholds:
        gdf_subset = _internal_batch_merge(gdf_subset, t)
        # Update area so grown polygons can become targets in next pass
        gdf_subset["area_acres"] = (gdf_subset.geometry.area * 0.000247105)
        
    return gdf_subset
# ====================================================
# 2. HELPER FUNCTIONS
# ====================================================

def get_run_version(base_prefix, strategy="resume_latest"):
    max_run = 0
    base = output_path(base_prefix)
    if os.path.isdir(base):
        for folder_name in os.listdir(base):
            if folder_name.startswith('sowing_run_') and os.path.isdir(os.path.join(base, folder_name)):
                try:
                    num = int(folder_name.split('_')[-1])
                    if num > max_run: max_run = num
                except:
                    pass

    if strategy == 'new':
        return f"sowing_run_{max_run + 1}"
    elif strategy == 'resume_latest':
        return f"sowing_run_{max_run}" if max_run > 0 else "sowing_run_1"
    return "sowing_run_1"

def get_completed_grids(chunk_prefix):
    """Grid ids whose class raster is already in OUTPUT_ROOT/<chunk_prefix>/grid_<id>/."""
    completed_ids = set()
    base = output_path(chunk_prefix)
    if not os.path.isdir(base):
        return completed_ids
    for folder in os.listdir(base):
        if folder.startswith('grid_') and folder[5:].isdigit():
            files = os.listdir(os.path.join(base, folder))
            if any(f.startswith("sowing_grid_") and f.endswith(".tif") for f in files):
                completed_ids.add(int(folder[5:]))
    return completed_ids

def sync_missing_chunks(grid_ids, local_dir, chunk_prefix):
    import concurrent.futures
    from tqdm import tqdm

    if not os.path.exists(local_dir):
        os.makedirs(local_dir)

    # 1. Build a flat list of missing files required locally
    tasks = []
    for grid_id in grid_ids:
        files_map = {
            f"sowing_grid_{grid_id}_final.tif": f"sowing_grid_{grid_id}.tif",
            f"sowing_grid_{grid_id}.tif": f"sowing_grid_{grid_id}_raw.tif",
            f"sowing_grid_{grid_id}_merged.tif": f"sowing_grid_{grid_id}_merged.tif",
            f"index_grid_{grid_id}.tif": f"index_grid_{grid_id}.tif",
            f"data_grid_{grid_id}.npz": f"data_grid_{grid_id}.npz"  # <-- FIX: Added NPZ
        }
        
        for out_name, local_name in files_map.items():
            local_path = os.path.join(local_dir, local_name)
            if not os.path.exists(local_path):
                key = f"{chunk_prefix}/grid_{grid_id}/{out_name}"
                tasks.append((key, local_path, out_name, grid_id))

    if not tasks:
        return

    print(f"⚡ Linking {len(tasks)} missing files from the output folder using 32 parallel threads...")
    
    # 2. Worker for ThreadPool
    def _copy_task(task):
        key, local_path, out_name, grid_id = task
        try:
            load_output(key, local_path)
        except Exception:
            # Fallback logic for legacy naming conventions
            if "_final" in out_name:
                 try:
                     fallback = out_name.replace("_final", "")
                     load_output(f"{chunk_prefix}/grid_{grid_id}/{fallback}", local_path)
                 except: pass

    # 3. Execute in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
        list(tqdm(executor.map(_copy_task, tasks), total=len(tasks), desc="Local copies", leave=False))

def whittaker_smooth(y, lmbd=0.5, d=2, clip_bounds=(-1.0, 1.0)):
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n == 0: return y
    mask = np.isfinite(y)
    if not mask.any(): return y.copy()

    E = np.eye(n)
    D = np.diff(E, n=d, axis=0)
    W = np.diag(mask.astype(float))
    
    rhs = np.zeros_like(y)
    rhs[mask] = y[mask]
    A = W + lmbd * (D.T @ D)

    try:
        z = np.linalg.solve(A, W @ rhs)
    except np.linalg.LinAlgError:
        z = np.linalg.lstsq(A, W @ rhs, rcond=None)[0]

    if clip_bounds: z = np.clip(z, *clip_bounds)
    return z

def smooth_raster(in_path, lmbd=5, d=2):
    with rasterio.open(in_path) as src:
        meta = src.meta.copy()
        descriptions = src.descriptions
        data = src.read()

    B, H, W_dim = data.shape
    pixels = data.transpose(1, 2, 0).reshape(-1, B)
    valid_mask = ~np.all(np.isnan(pixels), axis=1)

    if np.sum(valid_mask) > 0:
        valid_pixels = pixels[valid_mask]
        smoothed = np.zeros_like(valid_pixels)
        
        # ⚡ THE SPEED FIX: Precompute heavy penalty matrices ONCE per chunk
        E = np.eye(B)
        D = np.diff(E, n=d, axis=0)
        P = lmbd * (D.T @ D)
        
        # Fast inner loop entirely bypassing apply_along_axis overhead
        for i in range(len(valid_pixels)):
            y = valid_pixels[i]
            mask_y = np.isfinite(y)
            
            if not mask_y.any():
                smoothed[i] = y
                continue
                
            W_mat = np.diag(mask_y.astype(float))
            rhs = np.zeros_like(y)
            rhs[mask_y] = y[mask_y]
            
            A = W_mat + P
            
            try:
                z = np.linalg.solve(A, W_mat @ rhs)
            except np.linalg.LinAlgError:
                z = np.linalg.lstsq(A, W_mat @ rhs, rcond=None)[0]
                
            smoothed[i] = np.clip(z, -1.0, 1.0)
            
        pixels[valid_mask] = smoothed

    clean_data = pixels.reshape(H, W_dim, B).transpose(2, 0, 1)
    base, ext = os.path.splitext(in_path)
    out_path = f"{base}_whittaker{ext}"

    with rasterio.open(out_path, 'w', **meta) as dst:
        dst.write(clean_data)
        for idx, desc in enumerate(descriptions, 1):
            if desc: dst.set_band_description(idx, desc)
            
    return out_path

def ndvi_to_sugarcane_age_raster(
    input_raster: str, 
    output_raster: str, 
    nodata_value: int = 0,
    **hyperparameters
) -> str:
    
    if os.path.exists(output_raster): 
        os.remove(output_raster)

    with rasterio.open(input_raster) as src:
        data = src.read()
        profile = src.profile.copy()
        band_dates = extract_dates(src.descriptions)

    # Pre-parse dates to avoid string conversion overhead in the loop
    dt_dates = pd.to_datetime(band_dates)
    cutoff_dt = pd.to_datetime(hyperparameters.pop("cutoff_date_str"))

    b, h, w = data.shape
    flat_pixels = data.reshape(b, -1).T
    valid_mask = ~np.all(np.isnan(flat_pixels), axis=1)
    valid_pixels = flat_pixels[valid_mask]
    
    valid_results = []
    for ts in valid_pixels:
        if np.all(np.isnan(ts)) or np.nanmax(ts) == 0:
            valid_results.append(CLASS_MAP["No Data / Insufficient"])
            continue
            
        paired = extract_paired_features(
            y_smooth=ts,
            dt_dates=dt_dates,
            cutoff_dt=cutoff_dt,
            rate_threshold=hyperparameters['rate_threshold'],
            max_val_threshold=hyperparameters['max_val_threshold'],
            min_distance=hyperparameters['min_distance']
        )
        
        cls = classify_sugarcane_stage_int(
            paired_features=paired,
            cutoff_dt=cutoff_dt,
            exclusion_days=hyperparameters['exclusion_days'],
            rapid_growth_days=hyperparameters['rapid_growth_days'],
            min_season_months=hyperparameters['min_season_months'],
            max_season_years=hyperparameters['max_season_years']
        )
        valid_results.append(cls)

    classified_flat = np.full(flat_pixels.shape[0], nodata_value, dtype=np.uint8)
    classified_flat[valid_mask] = valid_results
    classified_grid = classified_flat.reshape(h, w)

    profile.update({
        "driver": "GTiff", 
        "count": 1, 
        "dtype": rasterio.uint8, 
        "nodata": nodata_value, 
        "compress": "lzw", 
        "BIGTIFF": "YES"
    })

    with rasterio.open(output_raster, "w", **profile) as dst:
        dst.write(classified_grid, 1)
        
    return output_raster

def merge_outliers_in_raster(input_raster, output_raster, outlier_value=-2, nodata_value=0, max_iters=50):
    with rasterio.open(input_raster) as src:
        arr = src.read(1)
        profile = src.profile.copy()

    unique, counts = np.unique(arr[(arr != outlier_value) & (arr != nodata_value)], return_counts=True)
    label_area = dict(zip(unique, counts))
    h, w = arr.shape

    def get_neighbors(r, c):
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w: yield rr, cc

    for iteration in range(max_iters):
        changes = 0
        outlier_positions = np.argwhere(arr == outlier_value)
        if len(outlier_positions) == 0: break

        for r, c in outlier_positions:
            neighbor_labels = {}
            for rr, cc in get_neighbors(r, c):
                val = arr[rr, cc]
                if val in (outlier_value, nodata_value): continue
                neighbor_labels[val] = neighbor_labels.get(val, 0) + 1

            if not neighbor_labels: continue
            best_label = None; best_count = -1; best_area = -1

            for lbl, cnt in neighbor_labels.items():
                area = label_area.get(lbl, 0)
                if cnt > best_count or (cnt == best_count and area > best_area):
                    best_label = lbl; best_count = cnt; best_area = area

            if best_label is not None:
                arr[r, c] = best_label; label_area[best_label] += 1; changes += 1
        if changes == 0: break

    profile.update(dtype=rasterio.int16, nodata=nodata_value)
    if os.path.exists(output_raster): os.remove(output_raster)
    with rasterio.open(output_raster, "w", **profile) as dst: dst.write(arr, 1)
    return output_raster

def fast_constrained_smoothing(input_raster, output_raster, kernel_size=5, value_tolerance=0, nodata_value=0, passes=3):
    """
    Categorical Majority Filter.
    Optimized for Sugarcane Age Classes (1-4).
    Replaces a pixel with the most frequent neighbor class, ignoring NoData.
    """
    import numpy as np
    import rasterio
    import os
    from scipy.ndimage import generic_filter

    with rasterio.open(input_raster) as src:
        arr = src.read(1)
        profile = src.profile.copy()

    def smooth_pixel(values):
        center = values[len(values) // 2]
        
        if center == nodata_value: 
            return center
        
        valid_neighbors = values[values != nodata_value]
        
        if valid_neighbors.size < (kernel_size * kernel_size) // 3: 
            return center
            
        vals, counts = np.unique(valid_neighbors, return_counts=True)
        majority_class = vals[np.argmax(counts)]
        
        return majority_class

    for i in range(passes):
        arr = generic_filter(arr, smooth_pixel, size=kernel_size, mode="nearest")

    profile.update(dtype=rasterio.uint8, nodata=nodata_value)
    
    if os.path.exists(output_raster): 
        os.remove(output_raster)
        
    with rasterio.open(output_raster, "w", **profile) as dst: 
        dst.write(arr.astype(np.uint8), 1)
        
    return output_raster

# ====================================================
# 3. MAIN WORKER PROCESS — worker_process_chunk is defined in section 7 (production function + start-date tile)
# ====================================================

# ============================================================
# 4. VECTOR & OTHER OPERATIONS
# ============================================================

def clip_raster_polygonize_and_area(
    input_raster_path,      
    aoi_path,
    output_path,
    nodata_value=0,         
    area_field="area_acres",
    decimals=3,
    sieve_size=0 
):
    """
    Pipeline: Clip -> Polygonize -> Reproject -> Area
    """
    import os
    import geopandas as gpd
    import rasterio
    from rasterio.mask import mask
    from rasterio import features
    from shapely.geometry import shape, box
    from pyproj import CRS

    base_dir = os.path.dirname(output_path)
    base_name = os.path.splitext(os.path.basename(input_raster_path))[0]
    clipped_raster_path = os.path.join(base_dir, f"{base_name}_temp_clipped.tif")

    # Cleanup
    for p in [clipped_raster_path, output_path]:
        if os.path.exists(p): os.remove(p)

    # We use 255 as a temporary background value so we don't lose the valid '0' class inside the AOI
    TEMP_BACKGROUND = 255

    # --- 1. CLIP RASTER ---
    aoi = gpd.read_file(aoi_path)
    with rasterio.open(input_raster_path) as src:
        if aoi.crs != src.crs: aoi = aoi.to_crs(src.crs)
        geoms = [geom for geom in aoi.geometry if geom is not None and not geom.is_empty]
        
        # Clip it. Everything outside the AOI becomes 255.
        clipped_data, clipped_transform = mask(src, geoms, crop=True, nodata=TEMP_BACKGROUND)
        
        profile = src.profile.copy()
        profile.update(
            height=clipped_data.shape[1],
            width=clipped_data.shape[2],
            transform=clipped_transform,
            nodata=TEMP_BACKGROUND,
            compress="lzw"
        )
        
        with rasterio.open(clipped_raster_path, "w", **profile) as dst:
            dst.write(clipped_data)

    # --- 2. POLYGONIZE ---
    with rasterio.open(clipped_raster_path) as src:
        raster = src.read(1)
        transform = src.transform
        crs = src.crs
        bounds = src.bounds

    # Extracts polygons where raster != TEMP_BACKGROUND (255)
    # This successfully vectorizes class '0' inside the AOI as legitimate polygons!
    shapes_gen = features.shapes(raster, mask=(raster != TEMP_BACKGROUND), transform=transform)
    records = [{"geometry": shape(geom), "value": int(val)} for geom, val in shapes_gen]

    if not records:
        print("⚠️ Warning: No polygons generated.")
        gdf_utm = gpd.GeoDataFrame(columns=["geometry", "value", area_field], crs=crs)
    else:
        gdf = gpd.GeoDataFrame(records, crs=crs)
        
        # Estimate UTM
        bbox_geom = box(bounds.left, bounds.bottom, bounds.right, bounds.top)
        centroid = bbox_geom.centroid
        lon, lat = centroid.x, centroid.y
        utm_zone = int((lon + 180) / 6) + 1
        hemisphere = "south" if lat < 0 else "north"
        utm_crs = CRS.from_dict({"proj": "utm", "zone": utm_zone, "south": hemisphere == "south"})
        
        gdf_utm = gdf.to_crs(utm_crs)
        gdf_utm[area_field] = (gdf_utm.geometry.area * 0.000247105).round(decimals)

    gdf_utm.to_file(output_path, driver="GPKG")
    
    if os.path.exists(clipped_raster_path): os.remove(clipped_raster_path)
    
    print(f"✔ Polygonization Complete (Exact Geometry). Features: {len(gdf_utm)}")
    return output_path

def choose_utm_crs(gdf):
    centroid = gdf.geometry.union_all().centroid
    lon = centroid.x
    zone = int((lon + 180) / 6) + 1
    return f"EPSG:{32600 + zone}"

def batch_merge_threshold_pass_no_value(gdf, threshold, logger=None):
    # Same logic as worker: Allow merging into ANY neighbor, prioritize Large.
    small = gdf[gdf.area_acres <= threshold]
    if small.empty: return gdf
    
    small = small.reset_index().rename(columns={"index": "s_idx"})
    targets = gdf.reset_index().rename(columns={"index": "t_idx"})
    
    # BUFFERED JOIN
    small_for_join = small.copy()
    small_for_join["geometry"] = small_for_join.geometry.buffer(0.01)
    
    candidates = gpd.sjoin(
        small_for_join[["s_idx", "geometry"]], 
        targets[["t_idx", "geometry", "area_acres"]], 
        how="left", 
        predicate="intersects"
    )
    
    candidates = candidates[candidates.s_idx != candidates.t_idx]
    if candidates.empty: return gdf

    small_geom = small.set_index("s_idx").geometry
    target_geom = targets.set_index("t_idx").geometry

    def get_len(row):
        try: return small_geom[row.s_idx].boundary.intersection(target_geom[row.t_idx].boundary).length
        except: return 0.0
    
    candidates["shared_len"] = candidates.apply(get_len, axis=1)
    
    # Sorting: Valid Target > Shared Len > Target Area
    candidates["is_target_valid"] = candidates["area_acres"] > threshold
    candidates = candidates.sort_values(
        ["s_idx", "is_target_valid", "shared_len", "area_acres"], 
        ascending=[True, False, False, False]
    )
    
    best = candidates.groupby("s_idx").first()
    mapping = dict(zip(best.index, best["t_idx"]))

    if not mapping: return gdf
    
    g = gdf.reset_index().rename(columns={"index": "orig_idx"})
    to_drop = set()
    
    for s_idx, t_idx in mapping.items():
        if s_idx in to_drop or t_idx in to_drop: continue
        try:
            new_geom = g[g.orig_idx == t_idx].geometry.iloc[0].union(g[g.orig_idx == s_idx].geometry.iloc[0])
            g.loc[g.orig_idx == t_idx, "geometry"] = new_geom
            to_drop.add(s_idx)
        except: pass
    
    res = g[~g.orig_idx.isin(to_drop)].drop(columns="orig_idx").reset_index(drop=True)
    res["area_acres"] = (res.geometry.area * 0.000247105) # Update areas
    return res

def iterative_area_only_merge(input_gpkg, output_path, start_threshold=0.1, step=0.05, drop_small=False, logger=None):
    import geopandas as gpd
    import multiprocessing as mp
    import pandas as pd
    from shapely.geometry import box
    import math
    from tqdm import tqdm

    gdf = gpd.read_file(input_gpkg)
    if gdf.empty:
        gdf.to_file(output_path, driver="GPKG")
        return output_path

    if gdf.crs is None or gdf.crs.is_geographic:
        gdf = gdf.to_crs(choose_utm_crs(gdf))

    total_features = len(gdf)
    print(f"🔥 Starting Parallel Merge on {total_features} features (Drop Small: {drop_small})...")

    # --- SERIAL FALLBACK (< 5000 features) ---
    if total_features < 5000:
        thresholds = []
        thr = start_threshold
        min_area = gdf.area_acres.min()
        while thr >= min_area:
            thresholds.append(round(thr, 10))
            thr -= step

        for thr in tqdm(thresholds, desc="Merging Thresholds", leave=False):
            gdf = batch_merge_threshold_pass_no_value(gdf, thr)
            
        gdf = gdf.explode(index_parts=False).reset_index(drop=True)
        gdf["geometry"] = gdf.geometry.buffer(0)
        gdf = gdf[~gdf.geometry.is_empty]
        
        gdf["area_acres"] = (gdf.geometry.area * 0.000247105).round(3)
        
        # KILL SWITCH
        if drop_small:
            before_drop = len(gdf)
            gdf = gdf[gdf.area_acres >= start_threshold]
            print(f"✂️ Dropped {before_drop - len(gdf)} isolated features < {start_threshold} ac")
        
        gdf.to_file(output_path, driver="GPKG")
        return output_path

    # --- PARALLEL TILING ---
    n_workers = mp.cpu_count()
    n_tiles_side = int(math.sqrt(n_workers * 4))
    if n_tiles_side < 2: n_tiles_side = 2

    xmin, ymin, xmax, ymax = gdf.total_bounds
    width = (xmax - xmin) / n_tiles_side
    height = (ymax - ymin) / n_tiles_side

    grid_cells = []
    for i in range(n_tiles_side):
        for j in range(n_tiles_side):
            l = xmin + i * width
            b = ymin + j * height
            r = l + width
            t = b + height
            grid_cells.append(box(l, b, r, t))

    # --- TILE ASSIGNMENT ---
    print(f"🔪 Partitioning into {len(grid_cells)} tiles...")
    tiles_gdf = gpd.GeoDataFrame({'geometry': grid_cells, 't_id': range(len(grid_cells))}, crs=gdf.crs)
    
    centroids = gdf.geometry.centroid
    gdf_centroids = gpd.GeoDataFrame({'orig_index': gdf.index}, geometry=centroids, crs=gdf.crs)
    
    joined = gpd.sjoin(gdf_centroids, tiles_gdf, how='inner', predicate='intersects')
    
    valid_indices = joined['orig_index'].unique()
    gdf_processing = gdf.loc[valid_indices].copy()
    joined_mapping = joined.set_index('orig_index')['t_id']
    gdf_processing['t_id'] = joined_mapping
    gdf_processing['t_id'] = gdf_processing['t_id'].astype(int)

    subsets = []
    for tile_id, group in gdf_processing.groupby('t_id'):
        if not group.empty: subsets.append(group.copy())

    print(f"⚡ Processing {len(subsets)} tiles on {n_workers} cores...")
    import cane_processing_lib as mpl_self
    with mp.Pool(n_workers) as pool:
        results = pool.starmap(
            mpl_self._memory_worker_merge,
            [(sub, start_threshold, step) for sub in subsets]
        )

    print("🧩 Stitching tiles...")
    if results:
        final_gdf = gpd.GeoDataFrame(pd.concat(results, ignore_index=True), crs=gdf.crs)
    else:
        final_gdf = gdf

    print("🧹 Final boundary cleanup pass...")
    final_gdf = batch_merge_threshold_pass_no_value(final_gdf, start_threshold)
    
    final_gdf = final_gdf.explode(index_parts=False).reset_index(drop=True)
    final_gdf["geometry"] = final_gdf.geometry.buffer(0)
    final_gdf = final_gdf[~final_gdf.geometry.is_empty]

    final_gdf["area_acres"] = (final_gdf.geometry.area * 0.000247105).round(3)
    
    # KILL SWITCH
    if drop_small:
        before_drop = len(final_gdf)
        final_gdf = final_gdf[final_gdf.area_acres >= start_threshold] 
        print(f"✂️ Dropped {before_drop - len(final_gdf)} isolated features < {start_threshold} ac")

    final_gdf.to_file(output_path, driver="GPKG")
    print(f"✔ Parallel Merge Complete. Final Feature Count: {len(final_gdf)}")
    return output_path

def attribute_sugarcane_class(
    input_gpkg: str, 
    output_path: str, 
    value_field: str = "value", 
    area_field: str = "area_acres"
) -> str:
    import geopandas as gpd
    
    SQM_TO_ACRE = 1.0 / 4046.8564224
    gdf = gpd.read_file(input_gpkg)
    
    if gdf.empty:
        gdf.to_file(output_path, driver="GPKG")
        return output_path
    
    if gdf.crs is None or gdf.crs.is_geographic:
        gdf = gdf.to_crs(choose_utm_crs(gdf))
    
    gdf[area_field] = (gdf.geometry.area * SQM_TO_ACRE).round(3)
    
    # Map the integer values to sugarcane age classes
    gdf["cane_class"] = gdf[value_field].map(REVERSE_CLASS_MAP).fillna("Unknown")
    
    gdf.to_file(output_path, driver="GPKG")
    return output_path

def run_gap_filling_tiled(input_gpkg, output_path, aoi_path, temp_dir=None, nodata_value=0):
    """
    Step A: Tiled Gap Filling. 
    Fills holes in the geometry coverage without clipping or merging small features yet.
    UPDATED: Uses nodata_value=0 to match sugarcane age categorical map.
    """
    import geopandas as gpd
    import pandas as pd
    import multiprocessing as mp
    import time
    from shapely.geometry import box
    # Import self to access the global worker
    import cane_processing_lib as mpl_self

    print(f"🔧 Starting Step A: Tiled Gap Filling...")
    t0 = time.time()
    
    # Load Data
    gdf = gpd.read_file(input_gpkg)
    aoi_raw = gpd.read_file(aoi_path)
    
    # Ensure CRS consistency
    if gdf.crs and gdf.crs.is_geographic: 
        gdf = gdf.to_crs(mpl_self.choose_utm_crs(gdf))
    if aoi_raw.crs != gdf.crs: 
        aoi_raw = aoi_raw.to_crs(gdf.crs)

    # Dissolve AOI for the 'Target' shape
    if len(aoi_raw) == 1:
        aoi_union_geom = aoi_raw.geometry.values[0] 
    else:
        print("  ↳ Dissolving AOI for gap reference...")
        aoi = aoi_raw.dissolve()
        aoi['geometry'] = aoi.geometry.simplify(tolerance=0.01, preserve_topology=True)
        aoi_union_geom = aoi.geometry.unary_union

    # 1. Create Grid Tiles (10x10)
    n_split = 10 
    xmin, ymin, xmax, ymax = aoi_union_geom.bounds
    w, h = (xmax - xmin) / n_split, (ymax - ymin) / n_split
    
    tasks = []
    if not gdf.has_sindex: gdf.sindex
    
    print(f"  ↳ Tiling area into {n_split}x{n_split} grid...")
    
    for i in range(n_split):
        for j in range(n_split):
            tile_box = box(xmin + i*w, ymin + j*h, xmin + (i+1)*w, ymin + (j+1)*h)
            if not tile_box.intersects(aoi_union_geom): continue
            
            possible_matches_index = list(gdf.sindex.query(tile_box))
            subset_geoms = gdf.iloc[possible_matches_index].geometry.values
            
            # Uses the existing _worker_gap_fill you have in the file
            tasks.append((tile_box, subset_geoms, aoi_union_geom))

    print(f"  ↳ Processing {len(tasks)} tiles on {mp.cpu_count()} cores...")
    
    with mp.Pool(mp.cpu_count()) as pool:
        results = pool.starmap(mpl_self._worker_gap_fill, tasks)
        
    all_gaps = [g for res in results for g in res]
    print(f"  ↳ Found {len(all_gaps)} gap fragments.")

    if all_gaps:
        gaps_gdf = gpd.GeoDataFrame({"geometry": all_gaps}, crs=gdf.crs)
        # ---> CHANGED HERE: Assigns 0 instead of -9999 <---
        gaps_gdf["value"] = nodata_value 
        gdf_filled = pd.concat([gdf, gaps_gdf], ignore_index=True).reset_index(drop=True)
    else:
        gdf_filled = gdf.copy()

    # Update Area
    gdf_filled["area_acres"] = (gdf_filled.geometry.area * 0.000247105).round(3)
    gdf_filled.to_file(output_path, driver="GPKG")
    
    print(f"✔ Gap Filling Complete ({time.time() - t0:.2f}s). Saved to {output_path}")
    return output_path

import time
import concurrent.futures
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box

def _thread_clip_chunk(chunk_gdf: gpd.GeoDataFrame, clipper_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Worker function executed by threads. 
    Shapely 2.0 releases the GIL for these C-level vectorized operations.
    """
    return gpd.clip(chunk_gdf, clipper_gdf)

def clip_vectors_to_aoi_parallel(
    input_gpkg: str, 
    output_path: str, 
    clipper_gpkg_path: str
) -> str:
    import time
    import concurrent.futures
    import numpy as np
    import pandas as pd
    import geopandas as gpd
    import shapely
    from shapely.geometry import box
    import multiprocessing as mp
    
    print("Starting Fast-Path Parallel Clip (Threaded & I/O Optimized)...")
    t0 = time.time()

    clipper_gdf: gpd.GeoDataFrame = gpd.read_file(clipper_gpkg_path, engine="pyogrio")
    gdf: gpd.GeoDataFrame = gpd.read_file(input_gpkg, engine="pyogrio")
    
    # 1. Aggressive Target Sanitization
    # make_valid fixes structural errors. buffer(0) physically reconstructs vertices 
    # to eliminate floating-point precision conflicts in the GEOS backend.
    gdf["geometry"] = shapely.make_valid(gdf.geometry.values)
    gdf["geometry"] = gdf.geometry.buffer(0)
    
    # make_valid can sometimes output GeometryCollections (points/lines) if polygons collapse.
    # We must explicitly filter these out to prevent STRTree crashes.
    gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    
    if gdf.crs != clipper_gdf.crs:
        print(f"  ↳ Reprojecting AOI from {clipper_gdf.crs} to {gdf.crs} to align for clipping...")
        clipper_gdf = clipper_gdf.to_crs(gdf.crs)

    # 2. Aggressive Clipper Sanitization
    clipper_gdf["geometry"] = shapely.make_valid(clipper_gdf.geometry.values)
    clipper_gdf["geometry"] = clipper_gdf.geometry.buffer(0)
    
    unified_clipper = clipper_gdf.geometry.union_all()
    if not shapely.is_valid(unified_clipper):
        unified_clipper = shapely.make_valid(unified_clipper)
        unified_clipper = unified_clipper.buffer(0)
        
    clean_clipper_gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {"geometry": [unified_clipper]}, 
        crs=gdf.crs
    )

    # 3. Vectorized Bounding Box Filter (In-Memory STRTree)
    clipper_bounds = clean_clipper_gdf.total_bounds
    bounding_box = box(*clipper_bounds)
    
    candidates_idx = gdf.sindex.query(bounding_box, predicate="intersects")
    
    if len(candidates_idx) == 0:
        print("No features intersect the AOI.")
        return output_path

    candidate_polys: gpd.GeoDataFrame = gdf.iloc[candidates_idx].copy()
    
    # 4. Threaded Parallel Execution
    n_cores: int = mp.cpu_count()
    print(f"Parallelizing {len(candidate_polys)} features across {n_cores} threads...")

    chunk_size: int = int(np.ceil(len(candidate_polys) / n_cores))
    chunks = [candidate_polys.iloc[i:i + chunk_size] for i in range(0, len(candidate_polys), chunk_size)]
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_cores) as executor:
        futures = [executor.submit(_thread_clip_chunk, chunk, clean_clipper_gdf) for chunk in chunks]
        processed_chunks = [f.result() for f in futures]

    # 5. Reconstruct Pipeline
    gdf_final: gpd.GeoDataFrame = pd.concat([c for c in processed_chunks if not c.empty], ignore_index=True)

    if gdf_final.empty:
        print("No features remained after precise clipping.")
        return output_path

    # 6. Final Geometry Fix & Area Calculation 
    gdf_final = gdf_final.explode(index_parts=False).reset_index(drop=True)
    gdf_final["geometry"] = shapely.make_valid(gdf_final.geometry.values)
    gdf_final["geometry"] = gdf_final.geometry.buffer(0)
    gdf_final = gdf_final[gdf_final.geom_type.isin(["Polygon", "MultiPolygon"])]
    
    gdf_final["area_acres"] = (gdf_final.geometry.area * 0.000247105).round(4)
    
    # 7. High-Performance Write
    gdf_final.to_file(output_path, driver="GPKG", engine="pyogrio")
    
    final_area: float = gdf_final["area_acres"].sum()
    print(f"Final Clip Complete ({time.time() - t0:.2f}s). Final Area: {final_area:,.2f} ac")
    
    return output_path

import time
import geopandas as gpd
import pandas as pd
import numpy as np
import shapely

def force_merge_small_features(input_gpkg, output_path, threshold=0.1):
    """
    OPTIMIZED & ROBUST: Uses Vectorized Dissolve with Topology Repair.
    Fixes 'TopologyException' by scrubbing geometry before processing.
    """
    import geopandas as gpd
    import pandas as pd
    import numpy as np
    import time
    from shapely.validation import make_valid

    print(f"🧹 Starting Vectorized Force Merge (Threshold: {threshold} acres)...")
    t0 = time.time()
    
    # Load Data
    gdf = gpd.read_file(input_gpkg)
    if gdf.empty:
        gdf.to_file(output_path, driver="GPKG")
        return output_path

    # Ensure Projected CRS
    if gdf.crs and gdf.crs.is_geographic:
        from cane_processing_lib import choose_utm_crs
        gdf = gdf.to_crs(choose_utm_crs(gdf))
    
    # ⚡ CRITICAL FIX: Repair Topology
    # This prevents 'non-noded intersection' errors during dissolve.
    print(f"  🩹 Repairing topology for {len(gdf)} features...")
    # 1. Fix standard invalidities (bowties, etc)
    gdf["geometry"] = gdf.geometry.apply(lambda g: make_valid(g) if not g.is_valid else g)
    # 2. The "Nuclear Option": buffer(0) resolves deep node errors
    gdf["geometry"] = gdf.geometry.buffer(0)
    
    # Ensure we didn't create Empty geometries during repair
    gdf = gdf[~gdf.geometry.is_empty].copy()

    # Track lineages
    if "orig_id" not in gdf.columns:
        gdf["orig_id"] = gdf.index
    
    # Iteration Loop
    max_iters = 3 
    
    for i in range(max_iters):
        iteration_start = time.time()
        
        # 1. Update Area
        gdf["area_acres"] = (gdf.geometry.area * 0.000247105).round(3)
        
        # 2. Identify Small Features
        small_mask = gdf.area_acres <= threshold
        small = gdf[small_mask].copy()
        targets = gdf[~small_mask].copy()
        
        if small.empty:
            print("  ✔ No small features remaining.")
            break

        print(f"  [Iter {i+1}] Processing {len(small)} small features...")

        # 3. Spatial Join
        # Buffer slightly to ensure touches are caught
        small_buffered = small.copy()
        small_buffered["geometry"] = small_buffered.geometry.buffer(0.01)
        
        join = gpd.sjoin(
            small_buffered[["geometry"]], 
            targets[["geometry"]], 
            how="left", 
            predicate="intersects"
        )
        
        # 4. Remove rows where no target was found (NaN values)
        matched_join = join.dropna(subset=["index_right"])
        
        if matched_join.empty:
            print("  ⚠️ Remaining small features are isolated islands.")
            break

        # 5. EXECUTE MERGE
        # Group ID Mapping
        gdf["group_id"] = gdf.index
        
        # Map indices: Small feature index -> Target index
        # remove duplicates to ensure 1-to-1 mapping
        first_matches = matched_join[~matched_join.index.duplicated(keep='first')]
        mapping = dict(zip(first_matches.index, first_matches["index_right"].astype(int)))
        
        for s_idx, t_idx in mapping.items():
            gdf.at[s_idx, "group_id"] = t_idx
            
        # 6. Dissolve (Wrapped in try/catch for safety)
        try:
            gdf = gdf.sort_values("area_acres", ascending=False)
            gdf = gdf.dissolve(by="group_id", aggfunc="first").reset_index(drop=True)
        except Exception as e:
            print(f"  ⚠️ Dissolve Error: {e}. Attempting emergency repair...")
            gdf["geometry"] = gdf.geometry.buffer(0)
            gdf = gdf.dissolve(by="group_id", aggfunc="first").reset_index(drop=True)
        
        print(f"    ↳ Batch Merge Complete ({time.time() - iteration_start:.2f}s)")
        
    # Final Area Update
    gdf["area_acres"] = (gdf.geometry.area * 0.000247105).round(3)
    
    gdf.to_file(output_path, driver="GPKG")
    print(f"✔ Force Merge Complete ({time.time() - t0:.2f}s). Final Count: {len(gdf)}")
    return output_path


def _init_worker(clipper_path):
    """
    Initializer for the pool workers.
    Loads the clipper geometry from disk ONCE per process.
    """
    global CLIPPER_GEOM_GLOBAL
    import pickle
    with open(clipper_path, 'rb') as f:
        CLIPPER_GEOM_GLOBAL = pickle.load(f)


# ====================================================
# 5. SPEED-UP — output-identical versions of the 2 slow per-tile steps
# ====================================================
# smooth_raster and ndvi_to_sugarcane_age_raster below REPLACE the production versions above
# (Python uses the last definition). Verified bit-for-bit identical on 80 real LSM tiles
# (109,200 pixels) for intercrop settings A and B. The intercrop window / drop from
# PIPELINE_PARAMS are now passed to the logic (production silently used 120 / 0.20).


INTRA_DEFAULT_WINDOW_DAYS = 120     # extract_paired_features defaults in v2.7
# Ratoon regrowth limit depends on the harvest (dip) month: after Nov–Dec / Jan harvests the stubble
# buds stay dormant in the cold (Punjab trials), so regrowth takes longer. Other months use
# rapid_growth_days (75). Chosen from the LSM analysis (sowing_work/_analysis_rapid_growth).
RAPID_GROWTH_DAYS_BY_HARVEST_MONTH = {11: 120, 12: 120, 1: 90}

# ---------------- adaptive rules (on top of v2.7; approved Oct 2026 — set ADAPTIVE_RULES = False for pure v2.7) ----------------
# 1. Valley level: a harvest whose NDVI stays above 0.35 (trash / weeds / mixed pixel, e.g. 0.80 → 0.37) is missed by v2.7.
#    A deep valley (drop ≥ 0.40 × the pixel's own range p95 − p5, kept within 0.25–0.35) with its bottom between 0.30 and 0.50
#    gets its own level = max(0.35, bottom + 0.3 × drop), only around the bottom. Normal valleys (bottom ≤ 0.30) stay exactly v2.7.
# 2. One crop per ratoon cycle: inside R→H the NDVI must not fall ≥ 75 % of the cycle's own height (field nearly empty again =
#    two crops, e.g. kharif + rabi, and ≥ 90 days left to the harvest for that second crop) → otherwise the cycle fails
#    (Ratoon 1 → New Sowing, Ratoon 2 → Ratoon 1). A shorter gap (e.g. Dec dip, Feb harvest) is the cane's own winter dip.
# 3. Events of the last exclusion_days are dropped BEFORE the rise–dip pairing (v2.7 dropped them after, so an ignored late
#    rise could push a valid one out of the chain).
ADAPTIVE_RULES = True
VALLEY_DROP_FRACTION, VALLEY_DROP_LIMITS = 0.40, (0.25, 0.35)
VALLEY_LEVEL_FRACTION = 0.30
VALLEY_MIN_BOTTOM, VALLEY_MAX_BOTTOM = 0.30, 0.50
INNER_FRACTION, INNER_MIN_DROP = 0.75, 0.10
SECOND_CROP_MIN_DAYS = 90      # a second crop needs valley → harvest ≥ 90 days (rabi ~100–150 d); a shorter gap is a cane winter dip
# 4. Cloud dip: a valley the valley rule would add that recovers 75 % of its drop within 30 days is cloud / shadow → no own level.
# 5. Bare-field rise: a rise starting ≤ 0.35 that never takes NDVI above 0.35 and meets a dip within 90 days is not a new crop.
# 6. Replant: a 3rd valid cane cycle behind Ratoon 2 (plant + Ratoon 1 + Ratoon 2 done) → the field was replanted → New Sowing.
# 7. Dip after rise: a dip ≤ 90 days after a rise (no other event between) that falls < 0.15 from the highest NDVI since that
#    rise is a wobble of the young crop, not a harvest.
# 8. Green cycle: a ratoon cycle R→H must stay green (NDVI ≥ 0.35) at least 150 days; a shorter green crop is another crop,
#    not cane (Ratoon 1 → New Sowing, Ratoon 2 → Ratoon 1) — cane planted after another crop is New Sowing.
CLOUD_RECOVERY_DAYS, CLOUD_RECOVERY_FRACTION = 30, 0.75
BARE_WIGGLE_DAYS = 90
DIP_AFTER_RISE_DAYS, DIP_AFTER_RISE_DROP = 90, 0.15
GREEN_MIN_DAYS, GREEN_LEVEL = 150, 0.35


def _adaptive_level(y, max_val):
    """Bands where a rise / dip may start: v2.7 (≤ max_val) + the own level of deep valleys that stop above it."""
    from scipy.signal import find_peaks
    lvl = y <= max_val
    if not np.isfinite(y).all():
        return lvl
    D = float(np.clip(VALLEY_DROP_FRACTION * (np.percentile(y, 95) - np.percentile(y, 5)), *VALLEY_DROP_LIMITS))
    m, p = find_peaks(-y, prominence=D)
    for i, pr, a, b in zip(m, p["prominences"], p["left_bases"], p["right_bases"]):
        if y[i] <= VALLEY_MIN_BOTTOM or y[i] > VALLEY_MAX_BOTTOM:
            continue
        back = y[i] + CLOUD_RECOVERY_FRACTION * pr                 # 4. fast recovery = cloud, not a harvest
        j = np.where(y[i:b + 1] >= back)[0]
        if len(j) and j[0] * 5 <= CLOUD_RECOVERY_DAYS:
            continue
        t = max(max_val, y[i] + VALLEY_LEVEL_FRACTION * pr)
        lo, hi = i, i
        while lo > a and y[lo - 1] <= t:
            lo -= 1
        while hi < b and y[hi + 1] <= t:
            hi += 1
        lvl[lo:hi + 1] = True
    return lvl


def _inner_valleys(y, a, b):
    """Valleys inside rise band a .. harvest band b that fall ≥ INNER_FRACTION of the cycle's own height (a second crop)."""
    from scipy.signal import find_peaks
    if b - a < 3:
        return []
    seg = y[a:b + 1]
    base = min(float(y[a]), float(np.min(y[b:min(len(y), b + 13)])))
    m, p = find_peaks(-seg, prominence=INNER_MIN_DROP)
    out = []
    for i in m:
        peak = float(np.max(seg[:i + 1]))
        if peak - base > 0 and (peak - seg[i]) >= INNER_FRACTION * (peak - base) and (b - (a + i)) * 5 >= SECOND_CROP_MIN_DAYS:
            out.append(a + i)
    return out


def _one_crop(y, valid, cls):
    """A ratoon cycle with a second crop inside fails: Ratoon 1 → New Sowing, Ratoon 2 → Ratoon 1."""
    k = 0
    while k < len(valid) and not valid[k][2]:
        k += 1
    seq = valid[k:]
    if len(seq) >= 3 and _inner_valleys(y, seq[2][1], seq[1][1]):
        return NEW_SOWING
    if cls == RATOON_2 and len(seq) >= 5 and _inner_valleys(y, seq[4][1], seq[3][1]):
        return RATOON_1
    return cls


def _bare_wiggles(y, dip, rise, max_val):
    """5. Drop rise runs that start ≤ max_val, keep NDVI ≤ max_val up to the next dip, and meet that dip within BARE_WIGGLE_DAYS."""
    rise = rise.copy()
    d = np.diff(np.r_[0, rise.astype(int), 0])
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        nd = np.where(dip[b:])[0]
        if y[a] > max_val or not len(nd):
            continue
        end = b + nd[0]
        if (end - a) * 5 < BARE_WIGGLE_DAYS and np.nanmax(y[a:end + 1]) <= max_val:
            rise[a:b] = False
    return rise


def _dip_after_rise(y, dip, rise):
    """7. Drop a dip run ≤ DIP_AFTER_RISE_DAYS after a rise (no other event between) that falls < DIP_AFTER_RISE_DROP from the highest NDVI since that rise."""
    dip = dip.copy(); n = len(y)
    re_ = np.where(np.diff(np.r_[0, rise.astype(int), 0]) == -1)[0]
    de_ = np.where(np.diff(np.r_[0, dip.astype(int), 0]) == -1)[0]
    d = np.diff(np.r_[0, dip.astype(int), 0])
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        pr = re_[re_ <= a]; pd_ = de_[de_ <= a]
        if not len(pr) or (len(pd_) and pd_[-1] > pr[-1]):
            continue
        r_end = pr[-1]
        if (a - r_end) * 5 > DIP_AFTER_RISE_DAYS:
            continue
        nr = np.where(rise[b:])[0]; stop = min(n, a + 18, b + nr[0] + 1 if len(nr) else n)
        if np.nanmax(y[r_end:a + 1]) - np.nanmin(y[a:stop]) < DIP_AFTER_RISE_DROP:
            dip[a:b] = False
    return dip


def _green_days(y, a, b):
    """Days between rise band a and harvest band b with NDVI ≥ GREEN_LEVEL."""
    return int((np.asarray(y[a:b + 1]) >= GREEN_LEVEL).sum() * 5)


def _green_cycles(y, valid, cls):
    """8. A ratoon cycle green < GREEN_MIN_DAYS is another crop: Ratoon 1 → New Sowing, Ratoon 2 → Ratoon 1."""
    k = 0
    while k < len(valid) and not valid[k][2]:
        k += 1
    seq = valid[k:]
    if len(seq) >= 3 and _green_days(y, seq[2][1], seq[1][1]) < GREEN_MIN_DAYS:
        return NEW_SOWING
    if cls == RATOON_2 and len(seq) >= 5 and _green_days(y, seq[4][1], seq[3][1]) < GREEN_MIN_DAYS:
        return RATOON_1
    return cls


def _third_cycle(y, valid, season_thr, rgl, max_dur):
    """6. True if behind Ratoon 2 a 3rd full cane cycle (R2 ← H3 ← R3) also passes the v2.7 checks and the one-crop check."""
    k = 0
    while k < len(valid) and not valid[k][2]:
        k += 1
    seq = valid[k:]
    if len(seq) < 7 or seq[4][3]:
        return False
    r_new, d_prev, r_prev = seq[4], seq[5], seq[6]
    ok = ((r_new[0] - d_prev[0]) < rgl[d_prev[1]] and d_prev[0] > season_thr[r_prev[1]] and (d_prev[0] - r_prev[0]) <= max_dur)
    ok = ok and _green_days(y, r_prev[1], d_prev[1]) >= GREEN_MIN_DAYS
    return bool(ok and not _inner_valleys(y, r_prev[1], d_prev[1]))


def _adaptive_masks(ts, dy_row, day, cut_day, hp):
    """dip / rise masks of one curve with the adaptive rules."""
    lvl = _adaptive_level(ts, hp["max_val_threshold"])
    late = day > cut_day - hp["exclusion_days"]
    dip, rise = (dy_row < -hp["rate_threshold"]) & lvl & ~late, (dy_row > hp["rate_threshold"]) & lvl & ~late
    rise = _bare_wiggles(ts, dip, rise, hp["max_val_threshold"])
    dip = _dip_after_rise(ts, dip, rise)
    return dip, rise
INTRA_DEFAULT_MIN_DROP = 0.20


# ----------------------------------------------------------------------------
# 1. Whittaker smoothing
# ----------------------------------------------------------------------------
def smooth_raster(in_path, lmbd=5, d=2):
    with rasterio.open(in_path) as src:
        meta = src.meta.copy()
        descriptions = src.descriptions
        data = src.read()

    B, H, W_dim = data.shape
    pixels = data.transpose(1, 2, 0).reshape(-1, B)
    valid_mask = ~np.all(np.isnan(pixels), axis=1)

    if np.sum(valid_mask) > 0:
        valid_pixels = pixels[valid_mask]
        smoothed = np.zeros_like(valid_pixels)

        E = np.eye(B)
        D = np.diff(E, n=d, axis=0)
        P = lmbd * (D.T @ D)

        masks = np.isfinite(valid_pixels)
        _, group = np.unique(np.packbits(masks, axis=1), axis=0, return_inverse=True)
        group = group.ravel()
        for g in np.unique(group):
            rows = np.where(group == g)[0]
            mask_y = masks[rows[0]]
            if not mask_y.any():
                smoothed[rows] = valid_pixels[rows]
                continue
            A = np.diag(mask_y.astype(float)) + P                      # = W_mat + P
            RHS = np.where(mask_y, valid_pixels[rows].astype(float), 0.0)   # = W_mat @ rhs
            try:
                Z = np.linalg.solve(A, RHS.T).T
            except np.linalg.LinAlgError:
                Z = np.empty_like(RHS)
                for j, r in enumerate(RHS):
                    try:
                        Z[j] = np.linalg.solve(A, r)
                    except np.linalg.LinAlgError:
                        Z[j] = np.linalg.lstsq(A, r, rcond=None)[0]
            smoothed[rows] = np.clip(Z, -1.0, 1.0)

        pixels[valid_mask] = smoothed

    clean_data = pixels.reshape(H, W_dim, B).transpose(2, 0, 1)
    base, ext = os.path.splitext(in_path)
    out_path = f"{base}_whittaker{ext}"

    with rasterio.open(out_path, 'w', **meta) as dst:
        dst.write(clean_data)
        for idx, desc in enumerate(descriptions, 1):
            if desc: dst.set_band_description(idx, desc)

    return out_path


# ----------------------------------------------------------------------------
# 2. Sugarcane stage classification
# ----------------------------------------------------------------------------
NO_DATA, NEW_SOWING, RATOON_1, RATOON_2 = 0, 1, 2, 3     # = CLASS_MAP in production


def _onsets(mask_row, min_dist):
    """Production extract_onsets (first index of each run, min spacing)."""
    onsets = np.where((~mask_row[:-1]) & mask_row[1:])[0] + 1
    if mask_row[0]:
        onsets = np.insert(onsets, 0, 0)
    if onsets.size == 0:
        return []
    filtered = [onsets[0]]
    for i in onsets[1:]:
        if i - filtered[-1] >= min_dist:
            filtered.append(i)
    return filtered


def _classify_pixel(y, dip_mask, rise_mask, day, win_end, season_thr, cut_day,
                    min_distance, intra_min_drop, exclusion_days, rapid_growth_limit, max_duration_days, out=None):
    # --- extract_paired_features -------------------------------------------------
    events = []                                    # (day, band index, is_rise, is_intra)
    for d_i in _onsets(dip_mask, min_distance):
        events.append((day[d_i], d_i, False, False))
    for r_i in _onsets(rise_mask, min_distance):
        is_intra = False
        e = win_end[r_i]
        if e > r_i:                                # window (start, start + window] has bands
            window_y = y[r_i + 1:e + 1]
            max_idx_local = np.argmax(window_y)
            max_val = window_y[max_idx_local]
            post_peak_y = window_y[max_idx_local:]
            if len(post_peak_y) > 0:
                min_val_after_max = np.min(post_peak_y)
                if (max_val - min_val_after_max) >= intra_min_drop:
                    is_intra = True
        events.append((day[r_i], r_i, True, is_intra))
    events.sort(key=lambda x: x[0], reverse=True)

    paired = []
    target_next = None                             # True = expect a rise, False = expect a dip
    for f in events:
        if f[0] > cut_day:
            continue
        if target_next is None:
            paired.append(f)
            target_next = not f[2]
        elif f[2] == target_next:
            paired.append(f)
            target_next = not f[2]

    # --- classify_sugarcane_stage_int --------------------------------------------
    valid = [f for f in paired if (cut_day - f[0]) > exclusion_days]
    if out is not None:
        out["valid"] = valid                       # events used for the class (for the start date)
    if not valid:
        return NEW_SOWING
    start_idx = 0
    while start_idx < len(valid) and not valid[start_idx][2]:
        start_idx += 1
    seq = valid[start_idx:]
    if len(seq) < 3:
        return NEW_SOWING
    if seq[0][3]:
        return NEW_SOWING
    rise_0, dip_0, rise_1 = seq[0], seq[1], seq[2]
    if (cut_day - rise_0[0]) > max_duration_days:
        return NEW_SOWING

    def is_valid_ratoon_cycle(rise_latest, dip_prev, rise_prev):
        is_rapid_growth = (rise_latest[0] - dip_prev[0]) < rapid_growth_limit[dip_prev[1]]   # limit of the harvest band's month
        is_long_enough = dip_prev[0] > season_thr[rise_prev[1]]
        is_not_too_long = (dip_prev[0] - rise_prev[0]) <= max_duration_days
        return is_rapid_growth and is_long_enough and is_not_too_long

    if not is_valid_ratoon_cycle(rise_0, dip_0, rise_1):
        return NEW_SOWING
    if len(seq) >= 5:
        if seq[2][3]:
            return RATOON_1
        dip_1, rise_2 = seq[3], seq[4]
        if is_valid_ratoon_cycle(rise_1, dip_1, rise_2):
            return RATOON_2
    return RATOON_1


def ndvi_to_sugarcane_age_raster(input_raster, output_raster, nodata_value=0, **hyperparameters):
    if os.path.exists(output_raster):
        os.remove(output_raster)

    hp = dict(hyperparameters)
    with rasterio.open(input_raster) as src:
        data = src.read()
        profile = src.profile.copy()
        band_dates = extract_dates(src.descriptions)

    dt_dates = pd.to_datetime(band_dates)
    cutoff_dt = pd.to_datetime(hp.pop("cutoff_date_str"))
    window_days = hp.get("intra_crop_window_days", INTRA_DEFAULT_WINDOW_DAYS)
    min_drop = hp.get("intra_crop_min_drop", INTRA_DEFAULT_MIN_DROP)

    # integer day numbers (exact: all dates are at midnight)
    day = dt_dates.values.astype("datetime64[D]").astype(np.int64)
    cut_day = int(np.datetime64(cutoff_dt.normalize(), "D").astype(np.int64))
    assert cutoff_dt == cutoff_dt.normalize() and (dt_dates == dt_dates.normalize()).all()
    assert np.all(np.diff(day) > 0), "band dates must be strictly increasing"
    # last band inside (start, start + window] for every possible start band
    win_end = np.searchsorted(day, day + window_days, side="right") - 1
    # rise date + min season (relativedelta), pre-computed per band date
    msm = hp["min_season_months"]
    int_months = int(msm)
    frac_days = int(round((msm - int_months) * 30.436875))
    season_thr = np.array([int(np.datetime64((d + relativedelta(months=int_months, days=frac_days)).normalize(), "D").astype(np.int64))
                           for d in dt_dates])
    max_duration_days = hp["max_season_years"] * 365.25
    # regrowth limit for a harvest on each band date (by month; default = rapid_growth_days)
    rapid_growth_limit = np.array([RAPID_GROWTH_DAYS_BY_HARVEST_MONTH.get(int(m), hp["rapid_growth_days"])
                                   for m in dt_dates.month])

    b, h, w = data.shape
    flat_pixels = data.reshape(b, -1).T
    valid_mask = ~np.all(np.isnan(flat_pixels), axis=1)
    valid_pixels = flat_pixels[valid_mask]

    results = np.empty(len(valid_pixels), dtype=np.uint8)
    start_days = np.zeros(len(valid_pixels), dtype=np.uint16)     # days before cutoff (0 = no date)
    start_rule = np.zeros(len(valid_pixels), dtype=np.uint16)
    band_month = np.asarray(dt_dates.month)
    if len(valid_pixels):
        dy = np.gradient(valid_pixels, axis=1)
        dip_masks = (dy < -hp["rate_threshold"]) & (valid_pixels <= hp["max_val_threshold"])
        rise_masks = (dy > hp["rate_threshold"]) & (valid_pixels <= hp["max_val_threshold"])
        for i, ts in enumerate(valid_pixels):
            if np.all(np.isnan(ts)) or np.nanmax(ts) == 0:
                results[i] = NO_DATA
                continue
            ev = {}
            dm, rm = (_adaptive_masks(ts, dy[i], day, cut_day, hp) if ADAPTIVE_RULES else (dip_masks[i], rise_masks[i]))
            results[i] = _classify_pixel(
                ts, dm, rm, day, win_end, season_thr, cut_day,
                hp["min_distance"], min_drop, hp["exclusion_days"], rapid_growth_limit, max_duration_days, out=ev)
            if ADAPTIVE_RULES and results[i] in (RATOON_1, RATOON_2):
                results[i] = _one_crop(ts, ev.get("valid", []), int(results[i]))
            if ADAPTIVE_RULES and results[i] in (RATOON_1, RATOON_2):
                results[i] = _green_cycles(ts, ev.get("valid", []), int(results[i]))
            if ADAPTIVE_RULES and results[i] == RATOON_2 and _third_cycle(ts, ev.get("valid", []), season_thr, rapid_growth_limit, max_duration_days):
                results[i] = NEW_SOWING
            st = _start_date_pixel(ts, day, ev.get("valid", []), int(results[i]), band_month, cut_day, hp["exclusion_days"])
            if st is not None and 0 < cut_day - st["date"] < 65535:
                start_days[i] = cut_day - st["date"]
                start_rule[i] = st["rule"]

    classified_flat = np.full(flat_pixels.shape[0], nodata_value, dtype=np.uint8)
    classified_flat[valid_mask] = results
    classified_grid = classified_flat.reshape(h, w)

    profile.update({"driver": "GTiff", "count": 1, "dtype": rasterio.uint8,
                    "nodata": nodata_value, "compress": "lzw", "BIGTIFF": "YES"})
    with rasterio.open(output_raster, "w", **profile) as dst:
        dst.write(classified_grid, 1)

    # sowing / ratoon-start date tile (same grid): band 1 = days before cutoff, band 2 = rule
    start_flat = np.zeros((2, flat_pixels.shape[0]), dtype=np.uint16)
    start_flat[0, valid_mask] = start_days
    start_flat[1, valid_mask] = start_rule
    sprof = profile.copy()
    sprof.update({"count": 2, "dtype": rasterio.uint16, "nodata": 0})
    with rasterio.open(os.path.splitext(output_raster)[0] + "_start.tif", "w", **sprof) as dst:
        dst.write(start_flat.reshape(2, h, w))
        dst.set_band_description(1, "days_before_cutoff")
        dst.set_band_description(2, "date_rule")
    return output_raster


# ====================================================
# 6. LOCAL INPUTS — NDVI tiles and AOI shapefile
# ====================================================
def list_ndvi_tiles(ndvi_dir):
    """Task table for Step 14: one row per ndvi_grid_<id>.tif in ndvi_dir."""
    rows = []
    for f in os.listdir(ndvi_dir):
        m = re.fullmatch(r"ndvi_grid_(\d+)\.tif", f)
        if m:
            rows.append({"grid_id": int(m.group(1)), "ndvi_path": os.path.join(ndvi_dir, f)})
    return pd.DataFrame(rows, columns=["grid_id", "ndvi_path"]).sort_values("grid_id").reset_index(drop=True)


def copy_shapefile_set(shp_path, out_dir):
    """Hard-link the AOI shapefile (.shp + sidecar files) into out_dir; returns the local .shp."""
    base = os.path.splitext(shp_path)[0]
    name = os.path.basename(base)
    print(f"  📂 AOI from local inputs: {name}.shp")
    for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
        if os.path.exists(base + ext):
            link_or_copy(base + ext, os.path.join(out_dir, name + ext))
        elif ext in (".shp", ".shx", ".dbf"):
            raise FileNotFoundError(base + ext)
    return os.path.join(out_dir, name + ".shp")


# ====================================================
# 7. SOWING / RATOON-START DATE — from the same events as the class
# ====================================================
# New Sowing:  sowing = trough (lowest NDVI before the crop's rise) − offset(trough month),
#              but never before the field became bare (walk back from the trough while
#              NDVI <= trough + BARE_SOIL_NDVI_MARGIN). Offsets: germination is slower in the cold.
# Ratoon 1/2:  ratoon start = trough after the harvest dip (no offset).
# Trough window: from the previous harvest dip (max TROUGH_LOOKBACK_DAYS back) to
#                TROUGH_AFTER_RISE_DAYS after the rise; ties -> the later date.
from rasterio.windows import Window
from scipy.ndimage import median_filter
from concurrent.futures import ProcessPoolExecutor, as_completed

SOWING_OFFSET_DAYS_BY_TROUGH_MONTH = {12: 35, 1: 35, 2: 35, 3: 35, 4: 25, 5: 15,
                                      6: 15, 7: 15, 8: 15, 9: 15, 10: 20, 11: 25}
BARE_SOIL_NDVI_MARGIN = 0.05
TROUGH_LOOKBACK_DAYS = 150
TROUGH_AFTER_RISE_DAYS = 30
DATE_RULES = {1: "offset", 2: "bare_start", 3: "ratoon_trough", 4: "filled_nearest", 5: "latest_dip"}
# A crop standing at the cutoff cannot have started more than ~20 months earlier. If the date from the
# latest rise is older than that, the date is taken from the trough after the latest valid dip instead,
# or (if there is none) from the lowest NDVI point of the last ~20 months.
MAX_START_AGE_DAYS = 610
START_SMOOTHING = dict(filter_size=5, max_diff=8, iterations=5)      # Saraye production values


def _date_from_window(y, day, w, cls, band_month):
    """Trough in window w (latest on ties) -> start date by the class rule. Returns dict or None."""
    if w.size == 0 or np.all(np.isnan(y[w])):
        return None
    yw = y[w]
    tv = np.nanmin(yw)
    ti = int(w[np.where(yw == tv)[0][-1]])
    trough = int(day[ti])
    if cls != NEW_SOWING:
        return {"date": trough, "rule": 3, "trough": trough, "bare": trough}
    i = ti
    while i - 1 >= w[0] and y[i - 1] <= tv + BARE_SOIL_NDVI_MARGIN:
        i -= 1
    bare = int(day[i])
    offset_date = trough - SOWING_OFFSET_DAYS_BY_TROUGH_MONTH[int(band_month[ti])]
    if offset_date >= bare:
        return {"date": offset_date, "rule": 1, "trough": trough, "bare": bare}
    return {"date": bare, "rule": 2, "trough": trough, "bare": bare}


def _start_date_pixel(y, day, valid, cls, band_month, cut_day=None, exclusion_days=153):
    """Start date (integer day number) of the current crop of one pixel, or None.
    Returns dict(date, rule, trough, bare)."""
    if cls not in (NEW_SOWING, RATOON_1, RATOON_2):
        return None
    rises = [f for f in valid if f[2]]                 # valid is newest first
    if not rises:
        return None
    r0 = rises[0]
    lo = r0[0] - TROUGH_LOOKBACK_DAYS
    dips = [f for f in valid if not f[2] and f[0] < r0[0]]
    if dips:
        lo = max(lo, dips[0][0])
    st = _date_from_window(y, day, np.where((day >= lo) & (day <= r0[0] + TROUGH_AFTER_RISE_DAYS))[0], cls, band_month)
    # too old for a crop standing at the cutoff -> use the trough after the latest valid dip
    if st is not None and cut_day is not None and cut_day - st["date"] > MAX_START_AGE_DAYS:
        all_dips = [f for f in valid if not f[2]]
        if all_dips:
            d0 = all_dips[0][0]
            last_event_day = cut_day - exclusion_days          # same limit as the events (31 Jul for a 31 Dec cutoff)
            st2 = _date_from_window(y, day, np.where((day >= d0) & (day <= min(d0 + TROUGH_LOOKBACK_DAYS, last_event_day)))[0], cls, band_month)
            if st2 is not None and st2["date"] > st["date"]:
                st2["rule"] = 5
                st = st2
    # still too old (NDVI never fell to an event in the last ~20 months): the latest dip is the lowest
    # NDVI point between (cutoff - MAX_START_AGE_DAYS) and the last date events are counted
    if st is not None and cut_day is not None and cut_day - st["date"] > MAX_START_AGE_DAYS:
        w3 = np.where((day >= cut_day - MAX_START_AGE_DAYS) & (day <= cut_day - exclusion_days))[0]
        st3 = _date_from_window(y, day, w3, cls, band_month)
        if st3 is not None and st3["date"] > st["date"]:
            st3["rule"] = 5
            st = st3
    return st


def start_date_for_curve(y, dates, age_params):
    """QA helper: class and start date of ONE smoothed NDVI curve, same logic as the tiles."""
    hp = dict(age_params)
    hp.pop("nodata_value", None)
    dt_dates = pd.to_datetime(list(dates))
    cutoff_dt = pd.to_datetime(hp.pop("cutoff_date_str"))
    window_days = hp.get("intra_crop_window_days", INTRA_DEFAULT_WINDOW_DAYS)
    min_drop = hp.get("intra_crop_min_drop", INTRA_DEFAULT_MIN_DROP)
    day = dt_dates.values.astype("datetime64[D]").astype(np.int64)
    cut_day = int(np.datetime64(cutoff_dt.normalize(), "D").astype(np.int64))
    win_end = np.searchsorted(day, day + window_days, side="right") - 1
    msm = hp["min_season_months"]; im = int(msm); fd = int(round((msm - im) * 30.436875))
    season_thr = np.array([int(np.datetime64((d + relativedelta(months=im, days=fd)).normalize(), "D").astype(np.int64))
                           for d in dt_dates])
    rgl = np.array([RAPID_GROWTH_DAYS_BY_HARVEST_MONTH.get(int(m), hp["rapid_growth_days"]) for m in dt_dates.month])
    y = np.asarray(y, dtype=np.float32)
    dy = np.gradient(y[None, :], axis=1)[0]
    dip = (dy < -hp["rate_threshold"]) & (y <= hp["max_val_threshold"])
    rise = (dy > hp["rate_threshold"]) & (y <= hp["max_val_threshold"])
    if ADAPTIVE_RULES:
        dip, rise = _adaptive_masks(y, dy, day, cut_day, hp)
    ev = {}
    cls = _classify_pixel(y, dip, rise, day, win_end, season_thr, cut_day, hp["min_distance"], min_drop,
                          hp["exclusion_days"], rgl, hp["max_season_years"] * 365.25, out=ev)
    if ADAPTIVE_RULES and cls in (RATOON_1, RATOON_2):
        cls = _one_crop(y, ev.get("valid", []), int(cls))
    if ADAPTIVE_RULES and cls in (RATOON_1, RATOON_2):
        cls = _green_cycles(y, ev.get("valid", []), int(cls))
    if ADAPTIVE_RULES and cls == RATOON_2 and _third_cycle(y, ev.get("valid", []), season_thr, rgl, hp["max_season_years"] * 365.25):
        cls = NEW_SOWING
    st = _start_date_pixel(y, day, ev.get("valid", []), int(cls), np.asarray(dt_dates.month), cut_day, hp["exclusion_days"])
    to_ts = lambda d: pd.Timestamp(np.datetime64(int(d), "D")) if d is not None else None
    if st is None:
        return {"class": int(cls), "date": None, "rule": None, "trough": None, "bare": None}
    return {"class": int(cls), "date": to_ts(st["date"]), "rule": DATE_RULES[st["rule"]],
            "trough": to_ts(st["trough"]), "bare": to_ts(st["bare"])}


def worker_process_chunk(task_row, config, local_root, chunk_prefix):
    try:
        grid_id = int(task_row['grid_id'])
        worker_dir = os.path.join(local_root, f"temp_worker_{grid_id}")
        os.makedirs(worker_dir, exist_ok=True)
        
        # 1. Local NDVI tile & Smooth
        raw_path = link_or_copy(task_row['ndvi_path'], os.path.join(worker_dir, os.path.basename(task_row['ndvi_path'])))
        smoothed_path = smooth_raster(raw_path, lmbd=config['lmbd'])
        
        # 2. Index & NPZ (Unchanged)
        with rasterio.open(smoothed_path) as src:
            data = src.read()
            flat_data = data.transpose(1, 2, 0).reshape(-1, data.shape[0])
            valid_mask = ~np.all(np.isnan(flat_data), axis=1)
            valid_indices = np.where(valid_mask)[0]
            
            npz_name = f"data_grid_{grid_id}.npz"
            npz_path = os.path.join(worker_dir, npz_name)
            np.savez_compressed(npz_path, data=flat_data[valid_indices], dates=src.descriptions)
            
            index_name = f"index_grid_{grid_id}.tif"
            index_array = np.full((src.height * src.width), -1, dtype=np.float64)
            encoded_vals = grid_id + (np.arange(len(valid_indices)) / 1_000_000.0)
            index_array[valid_indices] = encoded_vals
            idx_path = os.path.join(worker_dir, index_name)
            
            idx_meta = src.profile.copy()
            idx_meta.update(dtype=rasterio.float64, count=1, nodata=-1, compress="lzw")
            with rasterio.open(idx_path, "w", **idx_meta) as dst:
                dst.write(index_array.reshape(src.height, src.width), 1)

        # 3. Generate Sugarcane Age Rasters
        age_name = f"sowing_grid_{grid_id}.tif"  # Keeping name identical to keep the output file names
        age_path = os.path.join(worker_dir, age_name)
        
        # ---> CHANGED HERE <---
        params = config['age_params'].copy()
        nodata_val = params.pop("nodata_value", 0)
        ndvi_to_sugarcane_age_raster(smoothed_path, age_path, nodata_value=nodata_val, **params)
        
        # For categorical classes, we skip merge_outliers_in_raster as it was designed 
        # for continuous int days. We go straight to fast_constrained_smoothing.
        merged_path = age_path.replace(".tif", "_merged.tif")
        import shutil
        shutil.copy(age_path, merged_path) # Bypass outlier merge, keep file chain valid

        # C) Final Cleaned 
        clean_path = age_path.replace(".tif", "_final.tif")
        fast_constrained_smoothing(
            merged_path, clean_path, 
            nodata_value=nodata_val, 
            **config['fast_smooth']
        )
        
        # 4. Save to the output folder
        grid_folder = f"{chunk_prefix}/grid_{grid_id}"
        save_output(clean_path, grid_folder)
        save_output(merged_path, grid_folder)
        save_output(age_path, grid_folder)
        save_output(idx_path, grid_folder)
        save_output(npz_path, grid_folder)
        start_path = age_path.replace(".tif", "_start.tif")                      # sowing / ratoon-start dates
        if os.path.exists(start_path): save_output(start_path, grid_folder)
        
        # 5. Cleanup & Move (Unchanged)
        completed_dir = os.path.join(local_root, "completed_chunks")
        os.makedirs(completed_dir, exist_ok=True)
        
        shutil.move(clean_path, os.path.join(completed_dir, age_name))
        shutil.move(age_path, os.path.join(completed_dir, f"sowing_grid_{grid_id}_raw.tif"))
        shutil.move(merged_path, os.path.join(completed_dir, f"sowing_grid_{grid_id}_merged.tif"))
        shutil.move(idx_path, os.path.join(completed_dir, index_name))
        shutil.move(npz_path, os.path.join(completed_dir, npz_name))
        if os.path.exists(start_path): shutil.move(start_path, os.path.join(completed_dir, f"start_grid_{grid_id}.tif"))
        
        shutil.rmtree(worker_dir)
        return grid_id
    except Exception as e:
        print(f"Error grid {task_row.get('grid_id')}: {e}")
        return None


# --- Saraye production conditional median smoothing (saraye_sowing_date_v1.1, unchanged) ---
def process_spatial_window(
    in_path: str, 
    base_window: Window, 
    margin: int, 
    filter_size: int, 
    nodata_val: int,
    max_diff: int,
    iterations: int
) -> Tuple[Window, np.ndarray]:
    
    with rasterio.open(in_path) as src:
        row_start = max(0, base_window.row_off - margin)
        row_end = min(src.height, base_window.row_off + base_window.height + margin)
        col_start = max(0, base_window.col_off - margin)
        col_end = min(src.width, base_window.col_off + base_window.width + margin)
        
        expanded_window = Window.from_slices((row_start, row_end), (col_start, col_end))
        data = src.read(1, window=expanded_window)
        
        nodata_mask = (data == nodata_val)
        current_data = data.copy()
        
        # Iteratively apply the conditional median filter
        for _ in range(iterations):
            smoothed_data = median_filter(current_data, size=filter_size)
            
            # Vectorized condition: cast to int32 to prevent uint16 underflow
            diff = np.abs(current_data.astype(np.int32) - smoothed_data.astype(np.int32))
            
            # Apply smoothing only where the diff <= max_diff
            current_data = np.where(diff <= max_diff, smoothed_data, current_data)
            
            # Enforce nodata mask to prevent edge smearing into blank space
            current_data[nodata_mask] = nodata_val
            
        row_offset = base_window.row_off - expanded_window.row_off
        col_offset = base_window.col_off - expanded_window.col_off
        
        cropped_smoothed = current_data[
            row_offset : row_offset + base_window.height,
            col_offset : col_offset + base_window.width
        ]
        
        return base_window, cropped_smoothed


def apply_spatial_smoothing_parallel(
    in_path: str, 
    out_path: str, 
    filter_size: int = 5, 
    max_diff: int = 8,
    iterations: int = 5,
    workers: int = 4
) -> str:
    
    # Margin must cover the largest possible spatial pull.
    # We multiply by iterations because information can bleed across windows over multiple passes.
    margin = (filter_size // 2) * iterations
    
    with rasterio.open(in_path) as src:
        meta = src.meta.copy()
        nodata = src.nodata if src.nodata is not None else 0
        block_shapes = list(src.block_windows(1))
        
    with rasterio.open(out_path, 'w', **meta) as dst:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    process_spatial_window, 
                    in_path, win, margin, filter_size, nodata, max_diff, iterations
                ): win for _, win in block_shapes
            }
            
            for future in as_completed(futures):
                win, result_data = future.result()
                dst.write(result_data, 1, window=win)
                
    return out_path


def assign_start_dates(final_gpkg, class_mosaic_path, start_days_path, rule_path, output_path, cutoff_date_str):
    """Give every final polygon one start date: majority of the pixels inside it that have the
    polygon's own class (Saraye-style zonal majority), then nearest polygon of the same class."""
    import geopandas as gpd
    from rasterio.features import rasterize
    gdf = gpd.read_file(final_gpkg)
    with rasterio.open(class_mosaic_path) as s:
        cls = s.read(1); tr = s.transform; crs = s.crs; shape = cls.shape
    with rasterio.open(start_days_path) as s:
        assert s.shape == shape and s.transform == tr, "start mosaic and class mosaic grids differ"
        sd = s.read(1)
    with rasterio.open(rule_path) as s:
        rl = s.read(1)
    g = gdf.to_crs(crs)
    ids = rasterize(((geom, i + 1) for i, geom in enumerate(g.geometry) if geom is not None and not geom.is_empty),
                    out_shape=shape, transform=tr, fill=0, dtype="int32")
    m = (ids > 0) & (sd > 0)
    pid = ids[m] - 1; pv = sd[m].astype(np.int64); pr = rl[m].astype(np.int64); pc = cls[m]
    pv_cls = gdf["value"].values[pid]
    # same class as the polygon AND a date rule of that class (pixel class may differ after the majority filter)
    keep = (pc == pv_cls) & (((pv_cls == NEW_SOWING) & ((pr == 1) | (pr == 2) | (pr == 5))) | ((pv_cls != NEW_SOWING) & ((pr == 3) | (pr == 5))))
    pid, pv, pr = pid[keep], pv[keep], pr[keep]

    def mode_by_polygon(vals):
        key = pid.astype(np.int64) * 65536 + vals
        u, c = np.unique(key, return_counts=True)
        up, uv = u // 65536, u % 65536
        o = np.lexsort((uv, -c, up))                 # polygon, most pixels, smaller value on ties
        first = np.r_[True, up[o][1:] != up[o][:-1]]
        out = np.full(len(gdf), np.nan)
        out[up[o][first]] = uv[o][first]
        return out

    gdf["days_bf_cut"] = mode_by_polygon(pv)
    rule = mode_by_polygon(pr)
    gdf["date_rule"] = pd.Series(rule).map(DATE_RULES).values

    # nearest polygon of the same class for polygons without a date
    for v in (NEW_SOWING, RATOON_1, RATOON_2):
        miss = gdf.index[(gdf["value"] == v) & gdf["days_bf_cut"].isna()]
        have = gdf[(gdf["value"] == v) & gdf["days_bf_cut"].notna()]
        if len(miss) and len(have):
            j = gpd.sjoin_nearest(gdf.loc[miss, ["geometry"]], have[["geometry", "days_bf_cut"]], how="left")
            j = j[~j.index.duplicated(keep="first")]
            gdf.loc[miss, "days_bf_cut"] = j["days_bf_cut"].values
            gdf.loc[miss, "date_rule"] = DATE_RULES[4]

    cutoff = pd.Timestamp(cutoff_date_str)
    ok = gdf["days_bf_cut"].notna() & gdf["value"].isin([NEW_SOWING, RATOON_1, RATOON_2])
    dates = cutoff - pd.to_timedelta(gdf.loc[ok, "days_bf_cut"], unit="D")
    gdf["start_type"] = gdf["value"].map({NEW_SOWING: "Sowing", RATOON_1: "Ratoon start", RATOON_2: "Ratoon start"})
    gdf["start_date"] = None; gdf["start_month"] = None; gdf["start_week"] = None
    gdf.loc[ok, "start_date"] = dates.dt.strftime("%Y-%m-%d")
    gdf.loc[ok, "start_month"] = dates.dt.strftime("%b %Y")
    wk_start = dates - pd.to_timedelta(dates.dt.dayofweek, unit="D")
    gdf.loc[ok, "start_week"] = ("Wk " + dates.dt.isocalendar().week.astype(str) + " (" + wk_start.dt.strftime("%b %d")
                                 + " - " + (wk_start + pd.Timedelta(days=6)).dt.strftime("%b %d") + ")")
    gdf.loc[~ok, ["start_type", "date_rule"]] = None
    gdf["days_bf_cut"] = gdf["days_bf_cut"].where(ok).astype("Int64")
    gdf.to_file(output_path, driver="GPKG")
    return output_path
