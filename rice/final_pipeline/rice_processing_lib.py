import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import os
import re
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


# ====================================================
# 1. WORKER FUNCTION (MUST BE GLOBAL & TOP LEVEL)
# ====================================================

def _worker_gap_fill(tile_geom, subset_geoms, aoi_geometry):
    """
    Worker to find gaps within a specific tile.
    1. Clips the global AOI to this tile (Target Area).
    2. Unions the existing features within this tile (Occupied Area).
    3. Returns (Target - Occupied) = Gaps.
    """
    from shapely.ops import unary_union, clip_by_rect
    from shapely.geometry import box
    
    # 1. Define the Local Target Area (The AOI inside this tile)
    # We use clip_by_rect for speed to get the piece of the AOI we care about
    xmin, ymin, xmax, ymax = tile_geom.bounds
    local_aoi = clip_by_rect(aoi_geometry, xmin, ymin, xmax, ymax)
    
    if local_aoi.is_empty:
        return []

    # 2. Define the Local Occupied Area (The features inside this tile)
    # We must clip features to the tile so we don't process their parts outside
    clipped_feats = []
    for g in subset_geoms:
        # Fast clip of feature to the tile
        c = clip_by_rect(g, xmin, ymin, xmax, ymax)
        if not c.is_empty:
            clipped_feats.append(c)
            
    if not clipped_feats:
        # If no features here, the whole local_aoi is a gap
        return [local_aoi]

    # 3. The Heavy Lifting: Union only the local features
    # This is fast because N is small (e.g., 500 features instead of 150k)
    local_union = unary_union(clipped_feats)
    
    # 4. Find the Difference
    gap_geom = local_aoi.difference(local_union)
    
    if gap_geom.is_empty:
        return []
        
    # Flatten GeometryCollections/MultiPolygons into a list of Polygons
    if gap_geom.geom_type in ['Polygon']:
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

    tasks = []
    for grid_id in grid_ids:
        files_map = {
            f"sowing_grid_{grid_id}_final.tif": f"sowing_grid_{grid_id}.tif",
            f"sowing_grid_{grid_id}.tif": f"sowing_grid_{grid_id}_raw.tif",
            f"sowing_grid_{grid_id}_merged.tif": f"sowing_grid_{grid_id}_merged.tif",
            f"index_grid_{grid_id}.tif": f"index_grid_{grid_id}.tif",
        }
        for out_name, local_name in files_map.items():
            local_path = os.path.join(local_dir, local_name)
            if not os.path.exists(local_path):
                tasks.append((f"{chunk_prefix}/grid_{grid_id}/{out_name}", local_path))
    for key, local_path in tqdm(tasks, desc="Local copies", leave=False):
        try:
            load_output(key, local_path)
        except FileNotFoundError:
            pass


# ====================================================
# 6. LOCAL INPUTS — NDVI tiles and AOI shapefile
# ====================================================
def list_ndvi_tiles(ndvi_dir):
    """Task table for Step 11: one row per ndvi_grid_<id>.tif in ndvi_dir."""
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


def whittaker_smooth(y, lmbd=2, d=2, clip_bounds=(-1.0, 1.0)):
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

def smooth_raster(in_path, lmbd=2, d=2):
    with rasterio.open(in_path) as src:
        meta = src.meta.copy()
        descriptions = src.descriptions
        data = src.read()

    B, H, W = data.shape
    pixels = data.transpose(1, 2, 0).reshape(-1, B)
    valid_mask = ~np.all(np.isnan(pixels), axis=1)

    if np.sum(valid_mask) > 0:
        pixels[valid_mask] = np.apply_along_axis(whittaker_smooth, 1, pixels[valid_mask], lmbd, d)
        
    clean_data = pixels.reshape(H, W, B).transpose(2, 0, 1)
    base, ext = os.path.splitext(in_path)
    out_path = f"{base}_whittaker{ext}"

    with rasterio.open(out_path, 'w', **meta) as dst:
        dst.write(clean_data)
        for idx, desc in enumerate(descriptions, 1):
            if desc: dst.set_band_description(idx, desc)
    return out_path

import os
import numpy as np
import rasterio

def ndvi_to_sowing_raster(
    input_raster, 
    output_raster, 
    season_start_date, 
    season_end_date, 
    peak_threshold_date, 
    outlier_start, 
    outlier_end, 
    peak_end_date='2025-08-01', # New parameter added
    outlier_ndvi_ceiling=0.4, 
    step_days=5, 
    max_gap_threshold=70, 
    target_range=(0.15, 0.25), 
    nodata_value=-9999
):
    season_start_dt = np.datetime64(season_start_date)
    season_end_dt   = np.datetime64(season_end_date)
    peak_thresh_dt  = np.datetime64(peak_threshold_date)
    peak_end_dt     = np.datetime64(peak_end_date) # Convert to numpy datetime
    out_start_dt    = np.datetime64(outlier_start)
    out_end_dt      = np.datetime64(outlier_end)
    target_min, target_max = target_range

    if os.path.exists(output_raster): os.remove(output_raster)

    with rasterio.open(input_raster) as src:
        band_dates = []
        for i, desc in enumerate(src.descriptions):
            # Assumes description format: prefix_YYYY_MM_DD_...
            y, m, d = desc.split("_")[1:4]
            band_dates.append(np.datetime64(f"{y}-{m}-{d}"))
        band_dates = np.array(band_dates)

        season_mask  = (band_dates >= season_start_dt) & (band_dates <= season_end_dt)
        # Updated peak_mask to include the upper bound constraint
        peak_mask    = (band_dates > peak_thresh_dt) & (band_dates <= peak_end_dt) & season_mask
        outlier_mask = (band_dates >= out_start_dt) & (band_dates <= out_end_dt)

        profile = src.profile.copy()
        profile.update({
            "driver": "GTiff", 
            "count": 1, 
            "dtype": rasterio.int16, 
            "nodata": nodata_value, 
            "compress": "lzw", 
            "BIGTIFF": "YES"
        })
        windows = list(src.block_windows(1))

        with rasterio.open(output_raster, "w", **profile) as dst:
            for _, window in windows:
                data = src.read(window=window)
                h, w = data.shape[1], data.shape[2]
                out = np.full((h, w), nodata_value, dtype=np.int16)
                
                # Flatten spatial dims for vectorized masking
                pixels = data.reshape(data.shape[0], -1).T
                season_pixels = pixels[:, season_mask]
                valid_idx = np.where(~np.all(np.isnan(season_pixels), axis=1))[0]

                for i in valid_idx:
                    ts = pixels[i]
                    vals = ts[outlier_mask]
                    
                    # Outlier/Fallow Check
                    if vals.size and np.nanmax(vals) <= outlier_ndvi_ceiling:
                        out.flat[i] = -2; continue

                    # Peak Search
                    peak_search_indices = np.where(peak_mask)[0]
                    if peak_search_indices.size == 0: out.flat[i] = -3; continue
                        
                    peak_vals = ts[peak_search_indices]
                    if np.isnan(peak_vals).all(): out.flat[i] = -3; continue

                    peak_local_i = np.nanargmax(peak_vals)
                    peak_i = peak_search_indices[peak_local_i]
                    peak_dt = band_dates[peak_i]

                    # Sowing/Emergence Logic
                    pre_peak_mask = band_dates <= peak_dt
                    pre_peak_indices = np.where(pre_peak_mask)[0]
                    pre_peak_y = ts[pre_peak_indices]
                    pre_peak_d = band_dates[pre_peak_indices]

                    if pre_peak_y.size == 0 or np.isnan(pre_peak_y).all(): 
                        out.flat[i] = -3; continue

                    emg_idx_sub = np.nanargmin(pre_peak_y)
                    emg_dt = pre_peak_d[emg_idx_sub]
                    gap_days = (peak_dt - emg_dt).astype(int)

                    # Dynamic rollback if gap is too large
                    if gap_days > max_gap_threshold:
                        constraint_dt = peak_dt - np.timedelta64(max_gap_threshold, 'D')
                        constrained_indices = np.where((pre_peak_d >= constraint_dt) & (pre_peak_d <= peak_dt))[0]
                        
                        if constrained_indices.size > 2:
                            c_y = pre_peak_y[constrained_indices]
                            c_d = pre_peak_d[constrained_indices]
                            days_from_start = (c_d - c_d[0]).astype(int)
                            
                            # Acceleration detection
                            dy_dt = np.gradient(c_y, days_from_start)
                            d2y_dt2 = np.gradient(dy_dt, days_from_start)
                            accel_idx = np.argmax(d2y_dt2)
                            
                            rollback_dt = c_d[accel_idx] - np.timedelta64(step_days, 'D')
                            current_dt = max(rollback_dt, constraint_dt) 
                            
                            # Target range search
                            search_indices = np.where((pre_peak_d <= current_dt) & (pre_peak_d >= constraint_dt))[0][::-1]
                            found_range = False
                            for idx in search_indices:
                                if target_min <= pre_peak_y[idx] <= target_max:
                                    emg_dt = pre_peak_d[idx]; found_range = True; break
                            if not found_range: emg_dt = current_dt

                    sowing_val = (emg_dt - season_start_dt).astype(int)
                    out.flat[i] = sowing_val if sowing_val >= 0 else -3
                
                dst.write(out, 1, window=window)
                
    return output_raster

def merge_outliers_in_raster(input_raster, output_raster, outlier_value=-2, nodata_value=-9999, max_iters=50):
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

def fast_constrained_smoothing(input_raster, output_raster, kernel_size=5, value_tolerance=5, nodata_value=-9999, passes=3):
    with rasterio.open(input_raster) as src:
        arr = src.read(1)
        profile = src.profile.copy()

    def smooth_pixel(values):
        center = values[len(values) // 2]
        if center == nodata_value or center < 0: return center
        neighbors = values[(values != nodata_value) & (np.abs(values - center) <= value_tolerance)]
        if neighbors.size < 3: return center
        vals, counts = np.unique(neighbors, return_counts=True)
        return vals[np.argmax(counts)]

    for i in range(passes):
        arr = generic_filter(arr, smooth_pixel, size=kernel_size, mode="nearest")

    profile.update(dtype=rasterio.int16, nodata=nodata_value)
    if os.path.exists(output_raster): os.remove(output_raster)
    with rasterio.open(output_raster, "w", **profile) as dst: dst.write(arr, 1)
    return output_raster

# ====================================================
# 3. MAIN WORKER PROCESS
# ====================================================

def worker_process_chunk(task_row, config, local_root, chunk_prefix):
    try:
        grid_id = int(task_row['grid_id'])
        worker_dir = os.path.join(local_root, f"temp_worker_{grid_id}")
        os.makedirs(worker_dir, exist_ok=True)
        
        # 1. Local NDVI tile & Smooth
        raw_path = link_or_copy(task_row['ndvi_path'], os.path.join(worker_dir, os.path.basename(task_row['ndvi_path'])))
        smoothed_path = smooth_raster(raw_path, lmbd=config['lmbd'])
        
        # 2. Index & NPZ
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

        # 3. Generate Sowing Rasters
        # A) Raw Sowing (output of ndvi_to_sowing_raster)
        sowing_name = f"sowing_grid_{grid_id}.tif"
        sowing_path = os.path.join(worker_dir, sowing_name)
        ndvi_to_sowing_raster(smoothed_path, sowing_path, **config['sowing_params'])
        
        # B) Merged Outliers (output of merge_outliers_in_raster) <--- NEW: Explicit Save
        merged_path = sowing_path.replace(".tif", "_merged.tif")
        merge_outliers_in_raster(sowing_path, merged_path)

        # C) Final Cleaned Sowing (output of fast_constrained_smoothing)
        clean_path = sowing_path.replace(".tif", "_final.tif")
        fast_constrained_smoothing(merged_path, clean_path, **config['fast_smooth'])
        
        # 4. Save to the output folder
        grid_folder = f"{chunk_prefix}/grid_{grid_id}"
        save_output(clean_path, grid_folder)   # Final
        save_output(merged_path, grid_folder)  # Merged (NEW)
        save_output(sowing_path, grid_folder)  # Raw
        save_output(idx_path, grid_folder)
        save_output(npz_path, grid_folder)
        
        # 5. Cleanup & Move
        completed_dir = os.path.join(local_root, "completed_chunks")
        os.makedirs(completed_dir, exist_ok=True)
        
        # Move FINAL to standard name (for mosaic compatibility)
        shutil.move(clean_path, os.path.join(completed_dir, sowing_name))
        
        # Move RAW to _raw name 
        shutil.move(sowing_path, os.path.join(completed_dir, f"sowing_grid_{grid_id}_raw.tif"))

        # Move MERGED to _merged name <--- NEW
        shutil.move(merged_path, os.path.join(completed_dir, f"sowing_grid_{grid_id}_merged.tif"))
        
        shutil.move(idx_path, os.path.join(completed_dir, index_name))
        shutil.move(npz_path, os.path.join(completed_dir, npz_name))
        
        shutil.rmtree(worker_dir)
        return grid_id
    except Exception as e:
        print(f"Error grid {task_row.get('grid_id')}: {e}")
        return None

# ============================================================
# 4. VECTOR & OTHER OPERATIONS
# ============================================================

def clip_raster_polygonize_and_area(
    sowing_raster_path,
    aoi_path,
    output_path,
    nodata_value=-9999,
    area_field="area_acres",
    decimals=3,
    sieve_size=0 # <--- Disabled by default
):
    """
    Pipeline: Clip -> Polygonize -> Reproject -> Area
    Updates: Removed aggressive sieving to preserve exact AOI shape and edges.
    """
    base_dir = os.path.dirname(output_path)
    base_name = os.path.splitext(os.path.basename(sowing_raster_path))[0]
    clipped_raster_path = os.path.join(base_dir, f"{base_name}_temp_clipped.tif")

    # Cleanup
    for p in [clipped_raster_path, output_path]:
        if os.path.exists(p): os.remove(p)

    # --- 1. CLIP RASTER ---
    aoi = gpd.read_file(aoi_path)
    with rasterio.open(sowing_raster_path) as src:
        if aoi.crs != src.crs: aoi = aoi.to_crs(src.crs)
        geoms = [geom for geom in aoi.geometry if geom is not None and not geom.is_empty]
        
        # Standard mask. All pixels outside AOI become nodata.
        # All pixels inside are preserved exactly as is.
        clipped_data, clipped_transform = mask(src, geoms, crop=True, nodata=nodata_value)
        
        # --- REMOVED SIEVE OPERATION HERE ---
        # We rely on the Parallel Vector Merge to handle small features later.
        
        profile = src.profile.copy()
        profile.update(
            height=clipped_data.shape[1],
            width=clipped_data.shape[2],
            transform=clipped_transform,
            nodata=nodata_value,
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

    shapes_gen = features.shapes(raster, mask=raster != nodata_value, transform=transform)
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

def iterative_area_only_merge(input_gpkg, output_path, start_threshold=0.5, step=0.05, drop_small=False, logger=None):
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
    import rice_processing_lib as mpl_self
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

def add_date_month_week_and_recompute_area(input_gpkg, output_path, season_start_date="2025-06-01", value_field="value", area_field="area_acres"):
    import geopandas as gpd
    from datetime import datetime, timedelta
    
    SQM_TO_ACRE = 1.0 / 4046.8564224
    gdf = gpd.read_file(input_gpkg)
    
    if gdf.empty:
        gdf.to_file(output_path, driver="GPKG")
        return output_path
    
    if gdf.crs is None or gdf.crs.is_geographic:
        gdf = gdf.to_crs(choose_utm_crs(gdf))
    
    gdf[area_field] = (gdf.geometry.area * SQM_TO_ACRE).round(3)
    season_start = datetime.strptime(season_start_date, "%Y-%m-%d")
    
    dates, months, weeks, week_dates = [], [], [], []
    
    for v in gdf[value_field]:
        if v is None or v < 0:
            dates.append(None)
            months.append(None)
            weeks.append(None)
            week_dates.append(None)
            continue
        
        d = season_start + timedelta(days=int(v))
        
        # Get ISO calendar details to safely handle week boundaries
        iso_year, iso_week, _ = d.isocalendar()
        
        dates.append(d.strftime("%d_%B_%y"))
        months.append("Oct sowing" if d.month == 10 else f"{d.strftime('%B')} sowing")
        weeks.append(int(iso_week))
        
        # Calculate Start (Monday=1) and End (Sunday=7) of the week
        w_start = datetime.fromisocalendar(iso_year, iso_week, 1)
        w_end   = datetime.fromisocalendar(iso_year, iso_week, 7)
        
        # Format: Week 23 June 02, 2025 - June 08, 2025
        fmt = "%B %d, %Y"
        w_label = f"Week {iso_week} {w_start.strftime(fmt)} - {w_end.strftime(fmt)}"
        week_dates.append(w_label)
        
    gdf["date"] = dates
    gdf["month"] = months
    gdf["week"] = weeks
    gdf["week_dates"] = week_dates
    
    gdf.to_file(output_path, driver="GPKG")
    return output_path

def run_gap_filling_tiled(input_gpkg, output_path, aoi_path, temp_dir=None):
    """
    Step A: Tiled Gap Filling. 
    Fills holes in the geometry coverage without clipping or merging small features yet.
    """
    import geopandas as gpd
    import pandas as pd
    import multiprocessing as mp
    import time
    from shapely.geometry import box
    # Import self to access the global worker
    import rice_processing_lib as mpl_self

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
        gaps_gdf["value"] = -9999 
        gdf_filled = pd.concat([gdf, gaps_gdf], ignore_index=True).reset_index(drop=True)
    else:
        gdf_filled = gdf.copy()

    # Update Area
    gdf_filled["area_acres"] = (gdf_filled.geometry.area * 0.000247105).round(3)
    gdf_filled.to_file(output_path, driver="GPKG")
    
    print(f"✔ Gap Filling Complete ({time.time() - t0:.2f}s). Saved to {output_path}")
    return output_path

def clip_vectors_to_aoi_parallel(input_gpkg, output_path, clipper_gpkg_path):
    import geopandas as gpd
    import pandas as pd
    import multiprocessing as mp
    import numpy as np
    import pickle
    import os
    import time
    import rice_processing_lib as mpl_self

    print(f"✂️ Starting Final Clip (Fast-Path Optimization)...")
    t0 = time.time()
    
    gdf = gpd.read_file(input_gpkg)
    clipper_gdf = gpd.read_file(clipper_gpkg_path)
    clipper_geom = clipper_gdf.geometry.unary_union
    
    # ⚡ OPTIMIZATION: Use Bounding Box for R-Tree (Instantly finds candidates)
    if not gdf.has_sindex: gdf.sindex
    # Query using the simple rectangular bounds of the AOI
    bbox = clipper_geom.bounds # (xmin, ymin, xmax, ymax)
    candidates_idx = gdf.sindex.query(box(*bbox), predicate='intersects')
    
    if len(candidates_idx) == 0:
        print("⚠️ No features intersect the AOI.")
        return output_path, {"area_loss_acres": 0}

    candidate_polys = gdf.iloc[candidates_idx].copy()
    print(f"  🚀 Parallelizing {len(candidate_polys)} features...")

    # Save Clipper for Workers
    base_dir = os.path.dirname(output_path)
    temp_clipper_path = os.path.join(base_dir, "temp_clipper_final.pkl")
    with open(temp_clipper_path, 'wb') as f:
        pickle.dump(clipper_geom, f)
        
    n_cores = mp.cpu_count()
    chunk_size = int(np.ceil(len(candidate_polys) / n_cores))
    chunks = [candidate_polys.iloc[i:i + chunk_size].copy() for i in range(0, len(candidate_polys), chunk_size)]
    
    with mp.Pool(n_cores, initializer=mpl_self._init_worker, initargs=(temp_clipper_path,)) as pool:
        processed_chunks = pool.map(mpl_self._worker_clip_chunk, chunks)
    
    gdf_final = pd.concat(processed_chunks) if processed_chunks else gdf.iloc[0:0]

    if os.path.exists(temp_clipper_path): os.remove(temp_clipper_path)

    # ⚡ FINAL FIX: Area updating
    gdf_final = gdf_final.explode(index_parts=False).reset_index(drop=True)
    gdf_final["area_acres"] = (gdf_final.geometry.area * 0.000247105).round(4)
    
    gdf_final.to_file(output_path, driver="GPKG")
    
    final_area = gdf_final["area_acres"].sum()
    print(f"✔ Final Clip Complete ({time.time() - t0:.2f}s). Final Area: {final_area:,.2f} ac")
    
    return output_path

import time
import geopandas as gpd
import pandas as pd
import numpy as np
import shapely

def force_merge_small_features(input_gpkg: str, output_path: str, threshold: float = 0.5) -> str:
    """
    Vectorized dissolve with robust multi-tier topology scrubbing.
    Isolates GEOS exceptions to prevent single-feature crashes in large ETL pipelines.
    """
    print(f"Starting Vectorized Force Merge (Threshold: {threshold} acres)...")
    t0 = time.time()
    
    gdf: gpd.GeoDataFrame = gpd.read_file(input_gpkg)
    if gdf.empty:
        gdf.to_file(output_path, driver="GPKG")
        return output_path

    if gdf.crs and gdf.crs.is_geographic:
        from rice_processing_lib import choose_utm_crs
        gdf = gdf.to_crs(choose_utm_crs(gdf))
    
    print(f"Scrubbing topology for {len(gdf)} features...")
    
    # 1. Vectorized initial validation
    geoms = shapely.make_valid(gdf.geometry.values)
    
    # 2. Vectorized micro-buffer (shrink-and-grow) to eliminate micro-holes/slivers
    # +1mm then -1mm expansion/contraction
    geoms = shapely.buffer(geoms, 0.001)
    geoms = shapely.buffer(geoms, -0.001)
    geoms = shapely.make_valid(geoms)
    
    # 3. Vectorized precision snap with element-wise fallback
    try:
        geoms = shapely.set_precision(geoms, grid_size=0.001)
    except Exception as e:
        print(f"Vectorized precision failed ({e}). Falling back to safe element-wise isolation...")
        # Fallback: Isolate the specific geometry causing the GEOS array crash
        safe_geoms = []
        for g in geoms:
            try:
                safe_geoms.append(shapely.set_precision(g, grid_size=0.001))
            except Exception:
                # Destructive repair for the isolated failing geometry: 
                # Extract the exterior ring to completely eliminate the invalid "free hole"
                if g.geom_type == 'Polygon':
                    exterior = shapely.Polygon(shapely.get_exterior_ring(g))
                    safe_geoms.append(shapely.set_precision(exterior, grid_size=0.001))
                elif g.geom_type == 'MultiPolygon':
                    parts = [shapely.Polygon(shapely.get_exterior_ring(p)) for p in g.geoms]
                    multi = shapely.MultiPolygon(parts)
                    safe_geoms.append(shapely.set_precision(multi, grid_size=0.001))
                else:
                    safe_geoms.append(shapely.buffer(g, 0))
        geoms = np.array(safe_geoms)

    gdf["geometry"] = shapely.make_valid(geoms)
    gdf = gdf[~gdf.geometry.is_empty].copy()

    if "orig_id" not in gdf.columns:
        gdf["orig_id"] = gdf.index
    
    max_iters: int = 3 
    
    for i in range(max_iters):
        iteration_start = time.time()
        
        gdf["area_acres"] = (gdf.geometry.area * 0.000247105).round(3)
        
        small_mask: pd.Series = gdf.area_acres <= threshold
        small: gpd.GeoDataFrame = gdf[small_mask].copy()
        targets: gpd.GeoDataFrame = gdf[~small_mask].copy()
        
        if small.empty:
            print("No small features remaining.")
            break

        print(f"[Iter {i+1}] Processing {len(small)} small features...")

        small_buffered: gpd.GeoDataFrame = small.copy()
        small_buffered["geometry"] = shapely.buffer(small_buffered.geometry.values, 0.01)
        
        join: gpd.GeoDataFrame = gpd.sjoin(
            small_buffered[["geometry"]], 
            targets[["geometry"]], 
            how="left", 
            predicate="intersects"
        )
        
        matched_join: pd.DataFrame = join.dropna(subset=["index_right"])
        
        if matched_join.empty:
            print("Remaining small features are isolated islands.")
            break

        gdf["group_id"] = gdf.index
        first_matches: pd.DataFrame = matched_join[~matched_join.index.duplicated(keep='first')]
        gdf.loc[first_matches.index, "group_id"] = first_matches["index_right"].values
        
        try:
            gdf = gdf.sort_values("area_acres", ascending=False)
            gdf = gdf.dissolve(by="group_id", aggfunc="first").reset_index(drop=True)
        except Exception as e:
            print(f"Dissolve Error: {e}. Executing fallback topology reset...")
            gdf["geometry"] = shapely.buffer(gdf.geometry.values, 0.001)
            gdf["geometry"] = shapely.buffer(gdf.geometry.values, -0.001)
            gdf["geometry"] = shapely.make_valid(gdf.geometry.values)
            gdf = gdf.dissolve(by="group_id", aggfunc="first").reset_index(drop=True)
        
        print(f"Batch Merge Complete ({time.time() - iteration_start:.2f}s)")
        
    gdf["area_acres"] = (gdf.geometry.area * 0.000247105).round(3)
    gdf.to_file(output_path, driver="GPKG")
    print(f"Force Merge Complete ({time.time() - t0:.2f}s). Final Count: {len(gdf)}")
    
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
# 5. SPEED-UP — output-identical versions of the 3 slow per-tile steps
# ====================================================
# smooth_raster, ndvi_to_sowing_raster and fast_constrained_smoothing below REPLACE the
# production versions above (Python uses the last definition). Same math, same
# floating-point operations and the same tie-breaking — only the per-pixel Python loops
# are replaced by array operations. Verified bit-for-bit identical on real Badin 2021
# tiles (smoothed NDVI, raw sowing codes, majority filter, final tile). 2.4x–12x faster.
import os
import numpy as np
import rasterio
from numpy.lib.stride_tricks import sliding_window_view


# ----------------------------------------------------------------------------
# 1. Whittaker smoothing (replaces smooth_raster)
# ----------------------------------------------------------------------------
def _whittaker_one(y, lmbd=2, d=2, clip_bounds=(-1.0, 1.0)):
    """Production whittaker_smooth, unchanged (used as fallback)."""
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


def _whittaker_batch(Y, lmbd=2, d=2, clip_bounds=(-1.0, 1.0), chunk=8000):
    """Whittaker for many pixels at once. Y: (N, n) float. Returns (N, n) float64."""
    Y = np.asarray(Y, dtype=float)
    N, n = Y.shape
    E = np.eye(n)
    D = np.diff(E, n=d, axis=0)
    LDtD = lmbd * (D.T @ D)                      # same bits as in the per-pixel version
    out = np.empty((N, n), dtype=float)
    diag = np.arange(n)
    for s in range(0, N, chunk):
        y = Y[s:s + chunk]
        mask = np.isfinite(y)
        rhs = np.where(mask, y, 0.0)             # = W @ rhs (W is a 0/1 diagonal)
        A = np.broadcast_to(LDtD, (len(y), n, n)).copy()
        A[:, diag, diag] = mask.astype(float) + LDtD[diag, diag]   # = W + lmbd*DtD
        try:
            z = np.linalg.solve(A, rhs)          # one LAPACK gesv (nrhs=1) per pixel, as before
        except np.linalg.LinAlgError:
            z = np.array([_whittaker_one(r, lmbd, d, None) for r in y])
        if clip_bounds: z = np.clip(z, *clip_bounds)
        out[s:s + chunk] = z
    return out


def smooth_raster(in_path, lmbd=2, d=2):
    with rasterio.open(in_path) as src:
        meta = src.meta.copy()
        descriptions = src.descriptions
        data = src.read()

    B, H, W = data.shape
    pixels = data.transpose(1, 2, 0).reshape(-1, B)
    valid_mask = ~np.all(np.isnan(pixels), axis=1)

    if np.sum(valid_mask) > 0:
        pixels[valid_mask] = _whittaker_batch(pixels[valid_mask], lmbd, d)

    clean_data = pixels.reshape(H, W, B).transpose(2, 0, 1)
    base, ext = os.path.splitext(in_path)
    out_path = f"{base}_whittaker{ext}"

    with rasterio.open(out_path, 'w', **meta) as dst:
        dst.write(clean_data)
        for idx, desc in enumerate(descriptions, 1):
            if desc: dst.set_band_description(idx, desc)
    return out_path


# ----------------------------------------------------------------------------
# 2. Sowing detection (replaces ndvi_to_sowing_raster)
# ----------------------------------------------------------------------------
def _sowing_one_pixel(ts, band_dates, peak_mask, outlier_mask, season_start_dt,
                      outlier_ndvi_ceiling, step_days, max_gap_threshold, target_min, target_max):
    """Production per-pixel loop body, unchanged. Returns the int16 code."""
    vals = ts[outlier_mask]
    if vals.size and np.nanmax(vals) <= outlier_ndvi_ceiling:
        return -2
    peak_search_indices = np.where(peak_mask)[0]
    if peak_search_indices.size == 0: return -3
    peak_vals = ts[peak_search_indices]
    if np.isnan(peak_vals).all(): return -3
    peak_local_i = np.nanargmax(peak_vals)
    peak_i = peak_search_indices[peak_local_i]
    peak_dt = band_dates[peak_i]
    pre_peak_mask = band_dates <= peak_dt
    pre_peak_indices = np.where(pre_peak_mask)[0]
    pre_peak_y = ts[pre_peak_indices]
    pre_peak_d = band_dates[pre_peak_indices]
    if pre_peak_y.size == 0 or np.isnan(pre_peak_y).all():
        return -3
    emg_idx_sub = np.nanargmin(pre_peak_y)
    emg_dt = pre_peak_d[emg_idx_sub]
    gap_days = (peak_dt - emg_dt).astype(int)
    if gap_days > max_gap_threshold:
        constraint_dt = peak_dt - np.timedelta64(max_gap_threshold, 'D')
        constrained_indices = np.where((pre_peak_d >= constraint_dt) & (pre_peak_d <= peak_dt))[0]
        if constrained_indices.size > 2:
            c_y = pre_peak_y[constrained_indices]
            c_d = pre_peak_d[constrained_indices]
            days_from_start = (c_d - c_d[0]).astype(int)
            dy_dt = np.gradient(c_y, days_from_start)
            d2y_dt2 = np.gradient(dy_dt, days_from_start)
            accel_idx = np.argmax(d2y_dt2)
            rollback_dt = c_d[accel_idx] - np.timedelta64(step_days, 'D')
            current_dt = max(rollback_dt, constraint_dt)
            search_indices = np.where((pre_peak_d <= current_dt) & (pre_peak_d >= constraint_dt))[0][::-1]
            found_range = False
            for idx in search_indices:
                if target_min <= pre_peak_y[idx] <= target_max:
                    emg_dt = pre_peak_d[idx]; found_range = True; break
            if not found_range: emg_dt = current_dt
    sowing_val = (emg_dt - season_start_dt).astype(int)
    return sowing_val if sowing_val >= 0 else -3


def ndvi_to_sowing_raster(
    input_raster,
    output_raster,
    season_start_date,
    season_end_date,
    peak_threshold_date,
    outlier_start,
    outlier_end,
    peak_end_date='2025-08-01',
    outlier_ndvi_ceiling=0.4,
    step_days=5,
    max_gap_threshold=70,
    target_range=(0.15, 0.25),
    nodata_value=-9999
):
    season_start_dt = np.datetime64(season_start_date)
    season_end_dt   = np.datetime64(season_end_date)
    peak_thresh_dt  = np.datetime64(peak_threshold_date)
    peak_end_dt     = np.datetime64(peak_end_date)
    out_start_dt    = np.datetime64(outlier_start)
    out_end_dt      = np.datetime64(outlier_end)
    target_min, target_max = target_range

    if os.path.exists(output_raster): os.remove(output_raster)

    with rasterio.open(input_raster) as src:
        band_dates = []
        for i, desc in enumerate(src.descriptions):
            y, m, d = desc.split("_")[1:4]
            band_dates.append(np.datetime64(f"{y}-{m}-{d}"))
        band_dates = np.array(band_dates)
        dates_sorted = bool(np.all(band_dates[1:] > band_dates[:-1]))

        season_mask  = (band_dates >= season_start_dt) & (band_dates <= season_end_dt)
        peak_mask    = (band_dates > peak_thresh_dt) & (band_dates <= peak_end_dt) & season_mask
        outlier_mask = (band_dates >= out_start_dt) & (band_dates <= out_end_dt)
        peak_idx = np.where(peak_mask)[0]
        nb = len(band_dates)

        profile = src.profile.copy()
        profile.update({"driver": "GTiff", "count": 1, "dtype": rasterio.int16,
                        "nodata": nodata_value, "compress": "lzw", "BIGTIFF": "YES"})
        windows = list(src.block_windows(1))

        one = lambda ts: _sowing_one_pixel(ts, band_dates, peak_mask, outlier_mask, season_start_dt,
                                           outlier_ndvi_ceiling, step_days, max_gap_threshold,
                                           target_min, target_max)

        with rasterio.open(output_raster, "w", **profile) as dst:
            for _, window in windows:
                data = src.read(window=window)
                h, w = data.shape[1], data.shape[2]
                out = np.full((h, w), nodata_value, dtype=np.int16)
                pixels = data.reshape(data.shape[0], -1).T
                season_pixels = pixels[:, season_mask]
                valid_idx = np.where(~np.all(np.isnan(season_pixels), axis=1))[0]

                if valid_idx.size == 0:
                    dst.write(out, 1, window=window); continue
                if not dates_sorted or peak_idx.size == 0:
                    for i in valid_idx: out.flat[i] = one(pixels[i])   # unusual input: original path
                    dst.write(out, 1, window=window); continue

                P = pixels[valid_idx]
                code = np.zeros(len(P), dtype=np.int64)
                todo = np.ones(len(P), dtype=bool)

                # Fallow check — compared in float64, exactly like the scalar comparison in production
                if outlier_mask.any():
                    with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as sup:
                        sup.filter(RuntimeWarning)
                        mx = np.nanmax(P[:, outlier_mask], axis=1)
                    fallow = mx.astype(np.float64) <= outlier_ndvi_ceiling
                    code[fallow] = -2; todo &= ~fallow

                # Peak (first maximum, NaN ignored)
                pv = P[:, peak_idx]
                no_peak = np.isnan(pv).all(axis=1) & todo
                code[no_peak] = -3; todo &= ~no_peak
                local = np.argmax(np.where(np.isnan(pv), -np.inf, pv), axis=1)
                peak_i = peak_idx[local]

                # Emergence = first minimum on or before the peak (NaN ignored)
                col = np.arange(nb)[None, :]
                pre = col <= peak_i[:, None]
                pre_nan = np.isnan(P) | ~pre
                no_pre = pre_nan.all(axis=1) & todo
                code[no_pre] = -3; todo &= ~no_pre
                emg_i = np.argmin(np.where(pre_nan, np.inf, P), axis=1)
                gap = (band_dates[peak_i] - band_dates[emg_i]).astype(int)

                # > max_gap days: acceleration fallback, batched by peak date
                # (pixels with the same peak share the same 70-day window and band dates)
                slow = todo & (gap > max_gap_threshold)
                for pk in np.unique(peak_i[slow]):
                    rows = np.where(slow & (peak_i == pk))[0]
                    peak_dt = band_dates[pk]
                    pre_peak_d = band_dates[:pk + 1]
                    constraint_dt = peak_dt - np.timedelta64(max_gap_threshold, 'D')
                    ci = np.where((pre_peak_d >= constraint_dt) & (pre_peak_d <= peak_dt))[0]
                    if ci.size <= 2:                       # keep the nanargmin emergence date
                        sv = (band_dates[emg_i[rows]] - season_start_dt).astype(int)
                        code[rows] = np.where(sv >= 0, sv, -3); continue
                    c_y = P[rows][:, ci]
                    c_d = pre_peak_d[ci]
                    days_from_start = (c_d - c_d[0]).astype(int)
                    if np.isnan(c_y).any():                # NaNs inside the window: original code
                        for j in rows: code[j] = one(P[j])
                        continue
                    dy_dt = np.gradient(c_y, days_from_start, axis=1)
                    d2y_dt2 = np.gradient(dy_dt, days_from_start, axis=1)
                    accel_idx = np.argmax(d2y_dt2, axis=1)
                    rollback_dt = c_d[accel_idx] - np.timedelta64(step_days, 'D')
                    current_dt = np.maximum(rollback_dt, constraint_dt)
                    # latest date in [constraint_dt, current_dt] with NDVI in target range (float64 compare)
                    yv = P[rows][:, :pk + 1].astype(np.float64)
                    in_win = (pre_peak_d[None, :] <= current_dt[:, None]) & (pre_peak_d[None, :] >= constraint_dt)
                    ok = in_win & (target_min <= yv) & (yv <= target_max)
                    last = pk - np.argmax(ok[:, ::-1], axis=1)
                    found = ok.any(axis=1)
                    emg_dt = np.where(found, pre_peak_d[last], current_dt)
                    sv = (emg_dt - season_start_dt).astype(int)
                    code[rows] = np.where(sv >= 0, sv, -3)
                fast = todo & ~slow
                sv = (band_dates[emg_i[fast]] - season_start_dt).astype(int)
                code[fast] = np.where(sv >= 0, sv, -3)

                out.flat[valid_idx] = code.astype(np.int16)
                dst.write(out, 1, window=window)

    return output_raster


# ----------------------------------------------------------------------------
# 3. Majority filter (replaces fast_constrained_smoothing)
# ----------------------------------------------------------------------------
def fast_constrained_smoothing(input_raster, output_raster, kernel_size=5, value_tolerance=5, nodata_value=-9999, passes=3):
    with rasterio.open(input_raster) as src:
        arr = src.read(1)
        profile = src.profile.copy()

    r = kernel_size // 2
    tol = int(value_tolerance)
    assert float(value_tolerance) == tol, "vectorised filter assumes an integer tolerance"
    for _ in range(passes):
        center = arr.astype(np.int32)
        rr, cc = np.nonzero(center >= 0)                 # nodata / negative codes are returned unchanged
        if rr.size == 0: break
        win = sliding_window_view(np.pad(center, r, mode="edge"), (kernel_size, kernel_size))[rr, cc]
        c = center[rr, cc]
        # count neighbours equal to center+k for k = -tol..tol  (same set as |v - center| <= tol, v != nodata)
        counts = np.stack([(win == (c + k)[:, None, None]).sum(axis=(1, 2)) for k in range(-tol, tol + 1)])
        total = counts.sum(axis=0)
        best = c + (np.argmax(counts, axis=0) - tol)     # first max = smallest value, like np.unique+argmax
        new = center.copy()
        new[rr, cc] = np.where(total < 3, c, best)
        arr = new.astype(arr.dtype)

    profile.update(dtype=rasterio.int16, nodata=nodata_value)
    if os.path.exists(output_raster): os.remove(output_raster)
    with rasterio.open(output_raster, "w", **profile) as dst: dst.write(arr, 1)
    return output_raster

# ====================================================
# 6. SPEED-UP — output-identical versions of the slow polygon steps
# ====================================================
# Step 4 (vector merge): shared-boundary lengths in one vectorised call + O(1) row lookups
#                        in the union loop (same candidates, same sort, same unions, same order).
# Step 7 (force merge):  the make_valid / ±1 mm buffer scrub runs on all cores; the precision
#                        snap stays in the main process (its 0.001 m grid is lost between processes).
# Step 9 (final clip):   the AOI piece around each polygon is cut only from nearby AOI parts
#                        (STRtree) instead of the whole AOI.
# Verified on real Badin 2021 data: every intermediate and the final sowing GPKG are
# bit-for-bit identical to production (218,357 / 218,357 features).
import numpy as np


def _shared_lengths(candidates, small_geom, target_geom):
    """= candidates.apply(get_len, axis=1) from production, vectorised (falls back to it on error)."""
    import shapely
    def get_len(row):
        try: return small_geom[row.s_idx].boundary.intersection(target_geom[row.t_idx].boundary).length
        except: return 0.0
    try:
        if candidates["t_idx"].isna().any():
            raise ValueError("unmatched rows")
        sg = small_geom.loc[candidates["s_idx"].values].values
        tg = target_geom.loc[candidates["t_idx"].values].values
        return shapely.length(shapely.intersection(shapely.boundary(sg), shapely.boundary(tg)))
    except Exception:
        return candidates.apply(get_len, axis=1).values


def _apply_unions(g, mapping):
    """= production union loop (t.union(s), skip chained merges), with O(1) row lookups."""
    pos = {k: i for i, k in enumerate(g["orig_idx"].values)}
    geoms = g.geometry.values.copy()
    to_drop = set()
    for s_idx, t_idx in mapping.items():
        if s_idx in to_drop or t_idx in to_drop: continue
        try:
            new_geom = geoms[pos[t_idx]].union(geoms[pos[s_idx]])
            geoms[pos[t_idx]] = new_geom
            to_drop.add(s_idx)
        except:
            pass
    g = g.copy()
    g["geometry"] = geoms
    return g, to_drop


def _memory_worker_merge(gdf_subset, start_thresh, step):
    import geopandas as gpd
    import pandas as pd

    def _internal_batch_merge(gdf, threshold):
        small = gdf[gdf.area_acres <= threshold]
        if small.empty: return gdf
        small = small.reset_index().rename(columns={"index": "s_idx"})
        targets = gdf.reset_index().rename(columns={"index": "t_idx"})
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
        candidates["shared_len"] = _shared_lengths(candidates, small_geom, target_geom)
        candidates["is_target_valid"] = candidates["area_acres"] > threshold
        candidates = candidates.sort_values(
            ["s_idx", "is_target_valid", "shared_len", "area_acres"],
            ascending=[True, False, False, False]
        )
        best = candidates.groupby("s_idx").first()
        mapping = dict(zip(best.index, best["t_idx"]))
        if not mapping: return gdf
        g = gdf.reset_index().rename(columns={"index": "orig_idx"})
        g, to_drop = _apply_unions(g, mapping)
        return g[~g.orig_idx.isin(to_drop)].drop(columns="orig_idx").reset_index(drop=True)

    thresholds = []
    thr = start_thresh
    min_area = gdf_subset.area_acres.min()
    while thr >= min_area:
        thresholds.append(round(thr, 10))
        thr -= step
    for t in thresholds:
        gdf_subset = _internal_batch_merge(gdf_subset, t)
        gdf_subset["area_acres"] = (gdf_subset.geometry.area * 0.000247105)
    return gdf_subset


def batch_merge_threshold_pass_no_value(gdf, threshold, logger=None):
    import geopandas as gpd
    small = gdf[gdf.area_acres <= threshold]
    if small.empty: return gdf
    small = small.reset_index().rename(columns={"index": "s_idx"})
    targets = gdf.reset_index().rename(columns={"index": "t_idx"})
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
    candidates["shared_len"] = _shared_lengths(candidates, small_geom, target_geom)
    candidates["is_target_valid"] = candidates["area_acres"] > threshold
    candidates = candidates.sort_values(
        ["s_idx", "is_target_valid", "shared_len", "area_acres"],
        ascending=[True, False, False, False]
    )
    best = candidates.groupby("s_idx").first()
    mapping = dict(zip(best.index, best["t_idx"]))
    if not mapping: return gdf
    g = gdf.reset_index().rename(columns={"index": "orig_idx"})
    g, to_drop = _apply_unions(g, mapping)
    res = g[~g.orig_idx.isin(to_drop)].drop(columns="orig_idx").reset_index(drop=True)
    res["area_acres"] = (res.geometry.area * 0.000247105)
    return res


import numpy as np


def _scrub_chunk(geoms):
    """First part of the production scrub (make_valid, +1 mm, -1 mm, make_valid), element-wise.
    The precision snap stays in the main process: the 0.001 m precision grid it attaches to each
    geometry is not kept when geometries are sent between processes."""
    import shapely
    geoms = shapely.make_valid(geoms)
    geoms = shapely.buffer(geoms, 0.001)
    geoms = shapely.buffer(geoms, -0.001)
    return shapely.make_valid(geoms)


def _precision_snap(geoms):
    """Production precision step (vectorised, with the element-wise fallback), then make_valid."""
    import shapely
    try:
        geoms = shapely.set_precision(geoms, grid_size=0.001)
    except Exception as e:
        print(f"Vectorized precision failed ({e}). Falling back to safe element-wise isolation...")
        safe_geoms = []
        for g in geoms:
            try:
                safe_geoms.append(shapely.set_precision(g, grid_size=0.001))
            except Exception:
                if g.geom_type == 'Polygon':
                    exterior = shapely.Polygon(shapely.get_exterior_ring(g))
                    safe_geoms.append(shapely.set_precision(exterior, grid_size=0.001))
                elif g.geom_type == 'MultiPolygon':
                    parts = [shapely.Polygon(shapely.get_exterior_ring(p)) for p in g.geoms]
                    multi = shapely.MultiPolygon(parts)
                    safe_geoms.append(shapely.set_precision(multi, grid_size=0.001))
                else:
                    safe_geoms.append(shapely.buffer(g, 0))
        geoms = np.array(safe_geoms)
    return shapely.make_valid(geoms)


def force_merge_small_features(input_gpkg: str, output_path: str, threshold: float = 0.5) -> str:
    import time
    import multiprocessing as mp
    import geopandas as gpd
    import pandas as pd
    import shapely
    import rice_processing_lib as mpl_self

    print(f"Starting Vectorized Force Merge (Threshold: {threshold} acres)...")
    t0 = time.time()

    gdf: gpd.GeoDataFrame = gpd.read_file(input_gpkg)
    if gdf.empty:
        gdf.to_file(output_path, driver="GPKG")
        return output_path

    if gdf.crs and gdf.crs.is_geographic:
        from rice_processing_lib import choose_utm_crs
        gdf = gdf.to_crs(choose_utm_crs(gdf))

    print(f"Scrubbing topology for {len(gdf)} features (parallel)...")
    geoms = gdf.geometry.values
    n = mp.cpu_count()
    chunks = [np.asarray(c) for c in np.array_split(np.asarray(geoms, dtype=object), n * 4) if len(c)]
    with mp.Pool(n) as pool:
        parts = pool.map(mpl_self._scrub_chunk, chunks)
    gdf["geometry"] = _precision_snap(np.concatenate(parts))
    gdf = gdf[~gdf.geometry.is_empty].copy()

    if "orig_id" not in gdf.columns:
        gdf["orig_id"] = gdf.index

    max_iters: int = 3

    for i in range(max_iters):
        iteration_start = time.time()

        gdf["area_acres"] = (gdf.geometry.area * 0.000247105).round(3)

        small_mask: pd.Series = gdf.area_acres <= threshold
        small: gpd.GeoDataFrame = gdf[small_mask].copy()
        targets: gpd.GeoDataFrame = gdf[~small_mask].copy()

        if small.empty:
            print("No small features remaining.")
            break

        print(f"[Iter {i+1}] Processing {len(small)} small features...")

        small_buffered: gpd.GeoDataFrame = small.copy()
        small_buffered["geometry"] = shapely.buffer(small_buffered.geometry.values, 0.01)

        join: gpd.GeoDataFrame = gpd.sjoin(
            small_buffered[["geometry"]],
            targets[["geometry"]],
            how="left",
            predicate="intersects"
        )

        matched_join: pd.DataFrame = join.dropna(subset=["index_right"])

        if matched_join.empty:
            print("Remaining small features are isolated islands.")
            break

        gdf["group_id"] = gdf.index
        first_matches: pd.DataFrame = matched_join[~matched_join.index.duplicated(keep='first')]
        gdf.loc[first_matches.index, "group_id"] = first_matches["index_right"].values

        try:
            gdf = gdf.sort_values("area_acres", ascending=False)
            gdf = gdf.dissolve(by="group_id", aggfunc="first").reset_index(drop=True)
        except Exception as e:
            print(f"Dissolve Error: {e}. Executing fallback topology reset...")
            gdf["geometry"] = shapely.buffer(gdf.geometry.values, 0.001)
            gdf["geometry"] = shapely.buffer(gdf.geometry.values, -0.001)
            gdf["geometry"] = shapely.make_valid(gdf.geometry.values)
            gdf = gdf.dissolve(by="group_id", aggfunc="first").reset_index(drop=True)

        print(f"Batch Merge Complete ({time.time() - iteration_start:.2f}s)")

    gdf["area_acres"] = (gdf.geometry.area * 0.000247105).round(3)
    gdf.to_file(output_path, driver="GPKG")
    print(f"Force Merge Complete ({time.time() - t0:.2f}s). Final Count: {len(gdf)}")

    return output_path


import numpy as np


def _init_worker(clipper_path):
    """Loads the clipper ONCE per process, plus a spatial index of its parts."""
    global CLIPPER_GEOM_GLOBAL, CLIPPER_PARTS_GLOBAL, CLIPPER_TREE_GLOBAL
    import pickle
    import shapely
    with open(clipper_path, 'rb') as f:
        CLIPPER_GEOM_GLOBAL = pickle.load(f)
    if CLIPPER_GEOM_GLOBAL.geom_type == "MultiPolygon":
        CLIPPER_PARTS_GLOBAL = np.array(list(CLIPPER_GEOM_GLOBAL.geoms), dtype=object)
        CLIPPER_TREE_GLOBAL = shapely.STRtree(CLIPPER_PARTS_GLOBAL)
    else:
        CLIPPER_PARTS_GLOBAL = CLIPPER_TREE_GLOBAL = None


def _local_clipper(clipper_geom, xmin, ymin, xmax, ymax):
    """= clip_by_rect(clipper_geom, xmin, ymin, xmax, ymax), using only the nearby parts."""
    from shapely.ops import clip_by_rect
    from shapely.geometry import MultiPolygon, box
    tree = globals().get("CLIPPER_TREE_GLOBAL")
    if tree is None:
        return clip_by_rect(clipper_geom, xmin, ymin, xmax, ymax)
    idx = np.sort(tree.query(box(xmin, ymin, xmax, ymax)))      # keep the original part order
    return clip_by_rect(MultiPolygon(list(CLIPPER_PARTS_GLOBAL[idx])), xmin, ymin, xmax, ymax)


def _worker_clip_chunk(gdf_chunk):
    import geopandas as gpd
    from shapely.geometry import Polygon, MultiPolygon
    from shapely.prepared import prep
    from shapely.ops import unary_union, clip_by_rect, snap
    from shapely.validation import make_valid

    global CLIPPER_GEOM_GLOBAL
    clipper_geom = CLIPPER_GEOM_GLOBAL
    prep_clipper = prep(clipper_geom)
    results = []

    for idx, row in gdf_chunk.iterrows():
        poly = row.geometry
        if poly is None or poly.is_empty: continue

        if prep_clipper.contains(poly):
            results.append(row)
            continue

        if not prep_clipper.intersects(poly):
            continue

        try:
            xmin, ymin, xmax, ymax = poly.bounds
            local_clipper = _local_clipper(clipper_geom, xmin - 0.5, ymin - 0.5, xmax + 0.5, ymax + 0.5)

            poly = snap(poly, local_clipper, 0.001)
            clipped = poly.buffer(0).intersection(local_clipper.buffer(0))

            if clipped.is_empty: continue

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
            try:
                safe_clip = poly.intersection(clipper_geom)
                if not safe_clip.is_empty:
                    new_row = row.copy()
                    new_row.geometry = safe_clip
                    results.append(new_row)
            except: pass

    if not results: return gdf_chunk.iloc[0:0]
    return gpd.GeoDataFrame(results, crs=gdf_chunk.crs)


# ====================================================
# 9. RICE SOWING (TRANSPLANTING) DATE — research-based rule (replaces the v8.6 rule above)
# ====================================================
# Per pixel, after the boss's outlier (-2) and peak (-3) checks:
#   valley  = walk back from the peak while NDVI keeps falling (stops at a previous crop's hump), ≤ max_days_trough_to_peak
#   green-up = last valley point with NDVI ≤ valley min + greenup_fraction × (peak − min)   (start of the real rise)
#   sowing  = green-up − sowing_offset_days (transplanting → visible green-up, 15–25 d);
#             if NDVI at that date is not below the green-up NDVI, the lowest NDVI between them (field still bare/flooded)
# Extra codes: -4 trough NDVI > trough_max_ndvi, -5 trough→peak < min_days_trough_to_peak.
# Research: PhenoRice (EVI min < 0.25, max 40–112 d after min); transplanting→heading 60–80 d; IRRI-6 transplanting→harvest 110–120 d.
def _sowing_pixel_v9(y, day, p, greenup_fraction, sowing_offset_days, valley_noise, max_days_trough_to_peak,
                     min_days_trough_to_peak, trough_max_ndvi):
    v = p
    while v > 0 and day[p] - day[v - 1] <= max_days_trough_to_peak and y[v - 1] <= y[v] + valley_noise:
        v -= 1
    b = np.arange(v, p + 1)
    lo = np.nanmin(y[b])
    if lo > trough_max_ndvi:
        return -4
    g = b[np.where(y[b] <= lo + greenup_fraction * (y[p] - lo))[0][-1]]
    if day[p] - day[g] < min_days_trough_to_peak:
        return -5
    s = day[g] - sowing_offset_days
    if s < day[0]:
        return day[0]
    if np.interp(s, day, y) >= y[g]:
        w = np.where((day >= s) & (day <= day[g]))[0]
        s = day[w[np.nanargmin(y[w])]]
    return s


def ndvi_to_sowing_raster(input_raster, output_raster, season_start_date, season_end_date, peak_threshold_date,
                          outlier_start, outlier_end, peak_end_date='2025-10-31', outlier_ndvi_ceiling=0.4,
                          greenup_fraction=0.15, sowing_offset_days=20, valley_noise=0.05, max_days_trough_to_peak=112,
                          min_days_trough_to_peak=40, trough_max_ndvi=0.3, nodata_value=-9999, **kwargs):
    import warnings
    if os.path.exists(output_raster): os.remove(output_raster)
    with rasterio.open(input_raster) as src:
        band_dates = np.array([np.datetime64("{}-{}-{}".format(*d.split("_")[1:4])) for d in src.descriptions])
        data = src.read(); profile = src.profile.copy()
    profile.update({"driver": "GTiff", "count": 1, "dtype": rasterio.int16, "nodata": nodata_value, "compress": "lzw", "BIGTIFF": "YES"})
    n_b, H, W = data.shape
    pixels = data.reshape(n_b, -1).T
    out = np.full(H * W, nodata_value, dtype=np.int16)
    day = band_dates.astype("datetime64[D]").astype(np.int64)
    s0 = np.datetime64(season_start_date).astype("datetime64[D]").astype(np.int64)
    season_mask = (band_dates >= np.datetime64(season_start_date)) & (band_dates <= np.datetime64(season_end_date))
    peak_idx = np.where((band_dates > np.datetime64(peak_threshold_date)) & (band_dates <= np.datetime64(peak_end_date)) & season_mask)[0]
    outlier_mask = (band_dates >= np.datetime64(outlier_start)) & (band_dates <= np.datetime64(outlier_end))
    todo = np.where(~np.all(np.isnan(pixels[:, season_mask]), axis=1))[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if todo.size and outlier_mask.any():
            is_out = np.nanmax(pixels[todo][:, outlier_mask], axis=1) <= outlier_ndvi_ceiling
            out[todo[is_out]] = -2; todo = todo[~is_out]
        if peak_idx.size == 0:
            out[todo] = -3; todo = todo[:0]
        pv = pixels[todo][:, peak_idx]
        no_peak = np.isnan(pv).all(axis=1)
        out[todo[no_peak]] = -3; todo, pv = todo[~no_peak], pv[~no_peak]
        pk = peak_idx[np.nanargmax(pv, axis=1)] if todo.size else np.array([], int)
    for i, p in zip(todo, pk):
        r = _sowing_pixel_v9(pixels[i], day, p, greenup_fraction, sowing_offset_days, valley_noise,
                             max_days_trough_to_peak, min_days_trough_to_peak, trough_max_ndvi)
        out[i] = r if r < 0 else (r - s0 if r - s0 >= 0 else -3)
    with rasterio.open(output_raster, "w", **profile) as dst:
        dst.write(out.reshape(H, W), 1)
    return output_raster
