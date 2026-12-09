"""Autumn (fall) maize 2026 for a very large AOI (e.g. the 1.25 M acre Crop-Scan maize mask): sowing + harvest + Grain/Silage per pixel.

Same rules as sowing_fall_maize_final / harvest_fall_maize_final (fall_maize_harvest_lib.py), built to be fast on one machine:
  * the AOI is cut into blocks (parts, default 1° × 1°): each part is downloaded, processed and written on its own (resume-safe);
  * downloading (network) and processing (CPU) run at the same time: `all` starts a download process and processes every part
    as soon as its NDVI tiles are complete;
  * ONE NDVI download per part (1 Jun → today−3 / 31 Dec) is used for both sowing and harvest; the raw red/NIR files are deleted
    after the NDVI tiles are made (disk);
  * tiles and polygons are worked on all CPU cores; pixels are kept as Parquet (pixel GPKG only on request, it is ~60× bigger).

    python fall_maize_pipeline.py <fields.shp> <out_dir> [--year 2026] [--step all|split|download|process|merge]
                                  [--block-deg 1.0] [--dl-workers 16] [--procs N] [--pixel-gpkg all|<part>,<part>]

Output  <out_dir>/parts/<part>/<part>.shp                       fields of the part (field_id = row number, src_fid = row in the input)
                         .../sowing_fallmaize_<Y>/ndvi_tiles/   NDVI tiles (QC reads them)
                         .../pixels.parquet                     every pixel: sowing / harvest dates, rules, Grain/Silage
                         .../sowing_fallmaize_<Y>/<part>_fall_sowing_<Y>_polygons.gpkg   (+ _pixels.gpkg with --pixel-gpkg)
                         .../harvest_fallmaize_<Y>/<part>_fall_harvest_<Y>_polygons.gpkg (+ _pixels.gpkg with --pixel-gpkg)
                         .../<part>_pixel_index.tif             pixel_id raster (QGIS Identify → QC)
        <out_dir>/final/fall_maize_<Y>_sowing_polygons.gpkg, fall_maize_<Y>_harvest_polygons.gpkg   ⭐ all parts together
QC of one part: sowing/harvest_fall_maize_qa_final.ipynb with AOI_PATH = <out_dir>/parts/<part>/<part>.shp (needs --pixel-gpkg for that part).
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import argparse
import glob
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from datetime import date, timedelta

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import shapely
from rasterio import features

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import fall_maize_harvest_lib as mh          # thresholds: written by harvest_fall_maize_final Step 8
import pixel_gpkg as pg
import stac_ndvi

STEP_DAYS, TILE_DEG = 5, 0.1
ACRE = 4046.8564224


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


NDVI_END = None          # --ndvi-end: last day of NDVI to download (default: today − 3 days, at most 31 Dec)


def ndvi_end(year):
    if NDVI_END:
        return NDVI_END
    return min(date(year, 12, 31), date.today() - timedelta(days=3)).isoformat()


def part_dirs(out, year, key):
    p = os.path.join(out, "parts", key)
    return p, os.path.join(p, f"sowing_fallmaize_{year}"), os.path.join(p, f"harvest_fallmaize_{year}")


def parts(out):
    return sorted(os.path.basename(d) for d in glob.glob(os.path.join(out, "parts", "*")) if os.path.isdir(d))


# ------------------------------------------------------------------ 1. split the AOI into blocks
def _safe(name):
    return "".join(ch if ch.isalnum() else "_" for ch in str(name)).strip("_") or "unknown"


def step_split(aoi, out, block, districts=None, district_col=None):
    if parts(out):
        log(f"split: {len(parts(out))} parts already there"); return
    t = time.time()
    g = gpd.read_file(aoi).to_crs(4326)
    g["src_fid"] = np.arange(len(g))
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    bad = ~g.is_valid
    g.loc[bad, "geometry"] = g.loc[bad, "geometry"].make_valid()
    g = g[g.geom_type.isin(["Polygon", "MultiPolygon", "GeometryCollection"])]
    g["geometry"] = g.geometry.apply(lambda s: shapely.unary_union([p for p in getattr(s, "geoms", [s]) if p.geom_type in ("Polygon", "MultiPolygon")])
                                     if s.geom_type == "GeometryCollection" else s)
    rp = g.geometry.representative_point()
    if districts:                                      # one part per district: a polygon goes to the district its inside point falls in
        d = gpd.read_file(districts).to_crs(4326)
        col = district_col or next(c for c in d.columns if c.lower() in ("district", "dist_name", "adm2_en", "name_2", "name"))
        j = gpd.sjoin(gpd.GeoDataFrame(geometry=rp, crs=4326), d[[col, "geometry"]], how="left", predicate="within")
        j = j[~j.index.duplicated(keep="first")]
        g["part"] = j[col].fillna("outside_districts").map(_safe).values
    else:
        g["part"] = [f"x{int(np.floor(x / block) * block * 100):05d}_y{int(np.floor(y / block) * block * 100):04d}" for x, y in zip(rp.x, rp.y)]
    for k, sub in g.groupby("part"):
        p, _, _ = part_dirs(out, 0, k)
        os.makedirs(p, exist_ok=True)
        sub.drop(columns="part").reset_index(drop=True).to_file(os.path.join(p, f"{k}.shp"))
    a = g.to_crs(32643).area / ACRE
    log(f"split: {len(g):,} polygons ({bad.sum():,} repaired), {a.sum():,.0f} acres → {g.part.nunique()} parts of {block}° "
        f"in {time.time() - t:.0f}s")
    print(a.groupby(g.part).sum().round(0).astype(int).to_string())


# ------------------------------------------------------------------ 2. download (one part after the other; tiles resume)
def step_download(out, year, workers):
    end = ndvi_end(year)
    for k in parts(out):
        p, sw, _ = part_dirs(out, year, k)
        done = os.path.join(sw, ".ndvi_done")
        if os.path.exists(done):
            continue
        t = time.time()
        f = gpd.read_file(os.path.join(p, f"{k}.shp"))
        raw, nd = os.path.join(sw, "s2_raw"), os.path.join(sw, "ndvi_tiles")
        os.makedirs(raw, exist_ok=True)
        geom = shapely.GeometryCollection(list(f.geometry.make_valid()))
        for attempt in range(3):
            try:
                stac_ndvi.fetch_raw(geom, f"{year}-06-01", end, raw, step=STEP_DAYS, tile_deg=TILE_DEG, workers=workers)
                break
            except RuntimeError as e:
                log(f"{k}: {e} — retry {attempt + 1}")
        else:
            log(f"{k}: download incomplete — run again later"); continue
        stac_ndvi.to_ndvi_tiles(raw, nd, workers=8)
        n_raw, n_nd = len(glob.glob(os.path.join(raw, "*_tile_*.tif"))), len(glob.glob(os.path.join(nd, "ndvi_grid_*.tif")))
        if n_raw and n_raw == n_nd:
            shutil.rmtree(raw)                                  # raw red/NIR not needed any more (disk)
            open(done, "w").write(end)
            log(f"{k}: {n_nd} NDVI tiles (→ {end}) in {(time.time() - t) / 60:.1f} min")
        else:
            log(f"{k}: {n_nd} NDVI tiles for {n_raw} raw — run again")


# ------------------------------------------------------------------ 3. process: every pixel, all cores
_F = None


def _init(fields):
    global _F
    _F = fields


def _tile(args):
    """One NDVI tile → (pixel table, smoothed curves float32) of the pixels inside the part's fields. Expensive step → cached."""
    tile = args
    ndvi, dates, prof = mh.read_ndvi(tile)
    H, W = ndvi.shape[1:]
    tr = prof["transform"]
    sub = _F.cx[tr.c: tr.c + W * tr.a, tr.f + H * tr.e: tr.f]
    if sub.empty:
        return None
    ids = features.rasterize(zip(sub.geometry, sub.index + 1), out_shape=(H, W), transform=tr, fill=0, dtype="int32")
    r, c = np.nonzero(ids)
    if not len(r):
        return None
    Y = mh.whittaker(ndvi[:, r, c].T).astype("float32")         # cloud-dip filter + Whittaker (float32: same results as before)
    xs, ys = rasterio.transform.xy(tr, r, c, offset="center")
    base = pd.DataFrame({"field_id": ids[r, c] - 1, "lon": np.round(xs, 6), "lat": np.round(ys, 6)})
    base["rx"], base["ry"] = tr.a, -tr.e
    return base, Y, dates.values.astype("datetime64[D]").astype(int)


def _rules(args):
    """Sowing / harvest / crop type for rows a..b of the cached curves (cheap step: re-run whenever a rule changes)."""
    path, a, b, day, year, sowing_only = args
    Y = np.load(path, mmap_mode="r")[a:b].astype("float32")
    rows = []
    for y in Y:
        e = mh.explain_pixel(y, day, year)
        s = e["sow"] if e["rule"] > 0 else np.nan
        if sowing_only:
            rows.append((s, mh.RULES[e["rule"]], np.nan, None, None)); continue
        h, hr = mh.harvest_pixel(y, day, year)
        rule = mh.HARVEST_RULES[hr]
        if hr > 0 and not np.isnan(s) and h < s + mh.MIN_SOWING_TO_HARVEST_DAYS:
            rule = "too_soon_after_sowing"
        ok = rule == "ok"
        ctype = ("Silage" if mh.is_silage(y, day, year, h) else "Grain") if ok and mh.WITH_CROP_TYPE else None
        rows.append((s, mh.RULES[e["rule"]], h if ok else np.nan, rule, ctype))
    return pd.DataFrame(rows, columns=["sow_day", "sowing_rule", "harvest_day", "harvest_rule", "crop_type"])


def _days_to_text(v):
    a = np.asarray(v, dtype="float64"); o = np.full(len(a), np.datetime64("NaT"), dtype="datetime64[ns]"); m = ~np.isnan(a)
    o[m] = a[m].astype("int64").astype("datetime64[D]")
    return pg.fmt(pd.Series(o)).values


def _light(px):
    """Pixel table as the GeoDataFrame pixel_gpkg.polygons / index_raster need (geometry only on the first row: pixel size)."""
    rx, ry = px.rx.iloc[0], px.ry.iloc[0]
    geom = [shapely.box(px.lon.iloc[0] - rx / 2, px.lat.iloc[0] - ry / 2, px.lon.iloc[0] + rx / 2, px.lat.iloc[0] + ry / 2)] + [None] * (len(px) - 1)
    return gpd.GeoDataFrame(px.drop(columns=["rx", "ry"]), geometry=geom, crs=4326)


def _poly_chunk(args):
    px, date_col, cat, same = args
    return pg.polygons(_light(px), date_col, cat_col=cat, tol_days=5, min_acres=0.5, sieve=True, drop_acres=0.15, same_cat_only=same, min_dated_share=0.5)


def _polygons(px, date_col, cat, same, procs):
    """pixel_gpkg.polygons on groups of fields in parallel (fields are independent)."""
    f = px.field_id.values
    grp = pd.Series(np.unique(f)).sample(frac=1, random_state=0).values           # shuffle: big fields spread over the workers
    which = dict(zip(grp, np.arange(len(grp)) % max(1, procs * 3)))
    chunks = [(g, date_col, cat, same) for _, g in px.groupby(px.field_id.map(which)) if len(g)]
    with mp.Pool(procs) as pool:
        res = pool.map(_poly_chunk, chunks)
    return gpd.GeoDataFrame(pd.concat([r for r in res if r is not None and len(r)], ignore_index=True), crs=4326)


def _pixel_gpkg(px, path):
    rx, ry = px.rx.values, px.ry.values
    g = gpd.GeoDataFrame(px.drop(columns=["rx", "ry"]),
                         geometry=shapely.box(px.lon - rx / 2, px.lat - ry / 2, px.lon + rx / 2, px.lat + ry / 2), crs=4326)
    g.to_file(path, driver="GPKG")


def build_cache(out, year, k, procs):
    """Expensive, done once per part: NDVI tiles → pixels inside the fields + their smoothed curves (cache/)."""
    p, sw, hw = part_dirs(out, year, k)
    cd = os.path.join(p, "cache")
    if os.path.exists(os.path.join(cd, "curves.npy")):
        return cd
    t = time.time()
    os.makedirs(cd, exist_ok=True)
    fields = gpd.read_file(os.path.join(p, f"{k}.shp"))
    nd = os.path.join(hw, "ndvi_tiles") if glob.glob(os.path.join(hw, "ndvi_tiles", "*.tif")) else os.path.join(sw, "ndvi_tiles")
    tiles = sorted(glob.glob(os.path.join(nd, "ndvi_grid_*.tif")))
    with mp.Pool(procs, initializer=_init, initargs=(fields,)) as pool:
        res = [r for r in pool.imap_unordered(_tile, tiles) if r is not None]
    base = pd.concat([r[0] for r in res], ignore_index=True)
    Y = np.concatenate([r[1] for r in res])
    keep = ~base.duplicated(["lon", "lat"]).values
    base, Y = base[keep], Y[keep]
    order = np.lexsort((base.lon.values, -base.lat.values, base.field_id.values))
    base, Y = base.iloc[order].reset_index(drop=True), Y[order]
    part_no = parts(out).index(k)
    base.insert(1, "pixel_id", np.int64(part_no) * 10_000_000 + np.arange(len(base)))
    base["area_acres"] = np.round(base.rx * 111320 * np.cos(np.radians(base.lat)) * base.ry * 110574 / ACRE, 4)
    np.save(os.path.join(cd, "curves.npy.tmp.npy"), Y); os.replace(os.path.join(cd, "curves.npy.tmp.npy"), os.path.join(cd, "curves.npy"))
    np.save(os.path.join(cd, "day.npy"), res[0][2])
    base.to_parquet(os.path.join(cd, "base.parquet"))
    open(os.path.join(cd, "source.txt"), "w").write(f"{nd}\n{len(tiles)} tiles · {len(base):,} pixels · {Y.shape[1]} images\n")
    log(f"{k}: cache {len(base):,} pixels × {Y.shape[1]} images from {len(tiles)} tiles in {(time.time() - t) / 60:.1f} min")
    return cd


def process_part(out, year, k, procs, pixel_gpkg=False, sowing_only=False):
    p, sw, hw = part_dirs(out, year, k)
    t = time.time()
    fields = gpd.read_file(os.path.join(p, f"{k}.shp"))
    pq = os.path.join(p, "pixels.parquet")
    if not os.path.exists(pq):
        cd = build_cache(out, year, k, procs)              # expensive, once
        t1 = time.time()
        base = pd.read_parquet(os.path.join(cd, "base.parquet"))
        day = np.load(os.path.join(cd, "day.npy"))
        n = len(base); step = max(20000, n // (procs * 8) + 1)
        with mp.Pool(procs) as pool:
            r = pd.concat(pool.map(_rules, [(os.path.join(cd, "curves.npy"), a, min(n, a + step), day, year, sowing_only) for a in range(0, n, step)]),
                          ignore_index=True)
        px = pd.concat([base, r], axis=1)
        px["sowing_date"] = _days_to_text(px.sow_day)
        px["harvest_date"] = _days_to_text(px.harvest_day)
        end_day = int(day[-1])                                          # last NDVI image (data end)
        standing = (px.harvest_rule == "standing") & px.sow_day.notna()
        px["crop_age_days"] = np.where(standing, end_day - px.sow_day, px.harvest_day - px.sow_day)   # harvested: harvest − sowing; standing: data end − sowing
        px["age_basis"] = np.where(px.harvest_day.notna(), "harvest", np.where(standing, f"standing (to {_days_to_text([end_day])[0]})", None))
        px["confidence"] = np.where(px.sowing_date.isna(), None, np.where(px.sowing_rule.isin(mh.LOW_CONFIDENCE_RULES), "low", "normal"))
        px = px.drop(columns=["sow_day", "harvest_day"] + ([] if mh.WITH_CROP_TYPE else ["crop_type"]))
        px.to_parquet(pq)
        log(f"{k}: rules on {len(px):,} cached pixels in {(time.time() - t1) / 60:.1f} min")
    px = pd.read_parquet(pq)
    os.makedirs(sw, exist_ok=True); os.makedirs(hw, exist_ok=True)
    sow_px = px.drop(columns=[c for c in ("harvest_date", "harvest_rule", "crop_type", "crop_age_days", "age_basis") if c in px]).rename(columns={"sowing_rule": "date_rule"})
    end_day = int(np.load(os.path.join(p, "cache", "day.npy"))[-1]) if os.path.exists(os.path.join(p, "cache", "day.npy")) else None
    hv_px = px.drop(columns=["confidence"])
    jobs = [(os.path.join(sw, f"{k}_fall_sowing_{year}_polygons.gpkg"), sow_px, "sowing_date", None, False),
            (os.path.join(hw, f"{k}_fall_harvest_{year}_polygons.gpkg"), hv_px, "harvest_date",
             "crop_type" if mh.WITH_CROP_TYPE else None, mh.WITH_CROP_TYPE)]
    if sowing_only:
        jobs = jobs[:1]
    for path, d, col, cat, same in jobs:
        if not os.path.exists(path):
            t2 = time.time()
            poly = _polygons(d, col, cat, same, procs)
            poly["src_fid"] = poly.field_id.map(fields.src_fid)
            if col == "harvest_date":       # crop age of the polygon: harvest − sowing; standing: data end − sowing
                sow = pd.to_datetime(poly.sowing_date, format=pg.DATE_FMT)
                hv = pd.to_datetime(poly.harvest_date, format=pg.DATE_FMT)
                standing = (poly.harvest_rule == "standing") & hv.isna() & sow.notna() & (end_day is not None)
                end = pd.Timestamp(np.datetime64(end_day, "D")) if end_day is not None else pd.NaT
                age = np.where(standing, (end - sow).dt.days, (hv - sow).dt.days)
                basis = np.where(hv.notna(), "harvest", np.where(standing, f"standing (to {end:%d-%b-%Y})" if end_day is not None else None, None))
                poly = poly.drop(columns=[c for c in ("crop_age_days", "sowing_to_harvest_days", "age_basis") if c in poly])
                at = poly.columns.get_loc("harvest_week") + 1
                poly.insert(at, "crop_age_days", age); poly.insert(at + 1, "age_basis", basis)
            poly.to_file(path + ".tmp.gpkg", driver="GPKG"); os.replace(path + ".tmp.gpkg", path)
            log(f"{k}: {os.path.basename(path)} {len(poly):,} polygons in {(time.time() - t2) / 60:.1f} min")
        if pixel_gpkg:
            pp = path.replace("_polygons.gpkg", "_pixels.gpkg")
            if not os.path.exists(pp):
                _pixel_gpkg(pg.add_month_week(d), pp)
    idx = os.path.join(p, f"{k}_pixel_index.tif")
    if not os.path.exists(idx):
        pg.index_raster(_light(px), idx)
    open(os.path.join(p, ".processed"), "w").write(time.strftime("%Y-%m-%d %H:%M"))
    log(f"{k}: done in {(time.time() - t) / 60:.1f} min")


def step_redo(out, year, level):
    """Delete what depends on the rules (level 'rules': cache kept → seconds per part) or also the cache (level 'smooth')."""
    for k in parts(out):
        p, sw, hw = part_dirs(out, year, k)
        gone = [os.path.join(p, "pixels.parquet"), os.path.join(p, ".processed")]
        gone += glob.glob(os.path.join(sw, "*_polygons.gpkg")) + glob.glob(os.path.join(sw, "*_pixels.gpkg"))
        gone += glob.glob(os.path.join(hw, "*_polygons.gpkg")) + glob.glob(os.path.join(hw, "*_pixels.gpkg"))
        for f in gone:
            if os.path.exists(f):
                os.remove(f)
        if level == "smooth" and os.path.isdir(os.path.join(p, "cache")):
            shutil.rmtree(os.path.join(p, "cache"))
    for f in glob.glob(os.path.join(out, "final", "*.gpkg")):
        os.remove(f)
    log(f"redo {level}: outputs removed (NDVI tiles{'' if level == 'smooth' else ' and smoothed-curve cache'} kept)")


def step_process(out, year, procs, pixel_gpkg_parts, wait_for_download=False, dl=None, sowing_only=False):
    todo = [k for k in parts(out) if not os.path.exists(os.path.join(part_dirs(out, year, k)[0], ".processed"))]
    while todo:
        ready = [k for k in todo if os.path.exists(os.path.join(part_dirs(out, year, k)[1], ".ndvi_done"))]
        if not ready:
            if wait_for_download and dl is not None and dl.poll() is None:
                time.sleep(30); continue
            log(f"process: {len(todo)} parts have no complete NDVI yet — run the download again"); break
        k = ready[0]
        process_part(out, year, k, procs, pixel_gpkg=(pixel_gpkg_parts == "all" or k in pixel_gpkg_parts.split(",")), sowing_only=sowing_only)
        todo.remove(k)


# ------------------------------------------------------------------ 5. clean noise polygons (after merge)
ATTRS = {"sowing": ["sowing_date", "sowing_month", "sowing_year", "sowing_week", "date_rule", "confidence"],
         "harvest": ["harvest_date", "harvest_month", "harvest_year", "harvest_week", "crop_age_days", "age_basis", "harvest_rule", "crop_type"]}
KEEP_UNDATED = {"sowing": (), "harvest": ("standing",)}       # undated but real: a standing (not yet harvested) crop is not noise


def clean_noise(g, stage="sowing", share=1.0):
    """Polygons of a week with < share % of the area, and undated polygons (except KEEP_UNDATED, e.g. standing), are noise:
    touching a good polygon → merged into the good neighbour with the LONGEST common boundary (its date attributes win);
    touching none → gets the date attributes of the NEAREST good polygon (geometry kept)."""
    g = g.reset_index(drop=True)
    attrs = [c for c in ATTRS[stage] if c in g]
    u = g.to_crs(32643)
    wk = g[f"{stage}_week"].fillna("No date")
    rule = g["date_rule" if stage == "sowing" else "harvest_rule"].fillna("")
    pct = u.area.groupby(wk).sum() / u.area.sum() * 100
    noise_weeks = sorted(set(pct[(pct < share) & (pct.index != "No date")].index))
    bad = (wk.isin(noise_weeks) | ((wk == "No date") & ~rule.isin(KEEP_UNDATED[stage]))).values
    good_idx = np.flatnonzero(~bad)
    sidx = u.geometry.iloc[good_idx].sindex
    target, nearest = {}, {}
    for i in np.flatnonzero(bad):
        gi = u.geometry.iloc[i]
        best, blen = None, 0.0
        for j in good_idx[sidx.query(gi, predicate="intersects")]:
            L = gi.boundary.intersection(u.geometry.iloc[j].boundary).length
            if L > blen:
                best, blen = j, L
        if best is not None:
            target[i] = best
        else:
            nearest[i] = good_idx[sidx.nearest(gi, return_all=False)[1][0]]
    out = g.copy()
    out["noise_fix"] = None
    for i, j in nearest.items():
        out.loc[i, attrs] = g.loc[j, attrs].values
        out.loc[i, "noise_fix"] = "nearest"
    if target:
        groups = pd.Series(target).groupby(pd.Series(target)).groups      # good row → noise rows merged into it
        for j, rows in groups.items():
            out.at[j, "geometry"] = shapely.union_all([g.geometry.iloc[j]] + [g.geometry.iloc[r] for r in rows])
            out.loc[j, "n_pixels"] = g.n_pixels.iloc[[j, *rows]].sum()
            out.loc[j, "area_acres"] = round(g.area_acres.iloc[[j, *rows]].sum(), 3)
            out.loc[j, "noise_fix"] = f"merged {len(rows)}"
        out = out.drop(index=list(target))
    out = out.reset_index(drop=True)
    log(f"clean {stage}: noise = weeks {noise_weeks} + undated (not {KEEP_UNDATED[stage]}) → {len(target):,} merged into a neighbour, "
        f"{len(nearest):,} took the nearest polygon's date")
    return gpd.GeoDataFrame(out, crs=g.crs)


def step_clean(out, year, share):
    for stage in ("sowing", "harvest"):
        src = os.path.join(out, "final", f"fall_maize_{year}_{stage}_polygons.gpkg")
        if not os.path.exists(src):
            continue
        dst = src.replace("_polygons.gpkg", "_polygons_clean.gpkg")
        c = clean_noise(gpd.read_file(src), stage, share)
        c.to_file(dst + ".tmp.gpkg", driver="GPKG"); os.replace(dst + ".tmp.gpkg", dst)
        log(f"clean {stage}: {len(c):,} polygons → {dst}")


# ------------------------------------------------------------------ 6. deliver one district into its folder
def _link(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)                                   # same disk: no copy, no extra space
    except OSError:
        shutil.copy2(src, dst)


def step_deliver(out, year, folder, name):
    """<folder>/output/<name>_fall_maize_<sowing|harvest>_<year>.gpkg = clean polygons;
    <folder>/<name>_fall_maize_<stage>_<year>_pixels.gpkg + <name>_fall_maize_<year>_pixel_index.tif one level up."""
    ks = parts(out)
    assert len(ks) == 1, f"deliver needs one part (one district run), found {ks}"
    k = ks[0]; p, sw, hw = part_dirs(out, year, k)
    os.makedirs(os.path.join(folder, "output"), exist_ok=True)
    for stage, d in (("sowing", sw), ("harvest", hw)):
        clean = os.path.join(out, "final", f"fall_maize_{year}_{stage}_polygons_clean.gpkg")
        if os.path.exists(clean):
            _link(clean, os.path.join(folder, "output", f"{name}_fall_maize_{stage}_{year}.gpkg"))
        pix = os.path.join(d, f"{k}_fall_{stage}_{year}_pixels.gpkg")
        if os.path.exists(pix):
            _link(pix, os.path.join(folder, f"{name}_fall_maize_{stage}_{year}_pixels.gpkg"))
    _link(os.path.join(p, f"{k}_pixel_index.tif"), os.path.join(folder, f"{name}_fall_maize_{year}_pixel_index.tif"))
    log(f"deliver: {name} → {folder}")


# ------------------------------------------------------------------ 4. merge all parts
def step_merge(out, year):
    os.makedirs(os.path.join(out, "final"), exist_ok=True)
    for stage in ("sowing", "harvest"):
        files = sorted(glob.glob(os.path.join(out, "parts", "*", f"{stage}_fallmaize_{year}", f"*_fall_{stage}_{year}_polygons.gpkg")))
        if not files:
            continue
        g = pd.concat([gpd.read_file(f).assign(part=os.path.basename(f).split(f"_fall_{stage}")[0]) for f in files], ignore_index=True)
        dst = os.path.join(out, "final", f"fall_maize_{year}_{stage}_polygons.gpkg")
        gpd.GeoDataFrame(g, crs=4326).to_file(dst, driver="GPKG")
        log(f"merge: {len(files)} parts → {len(g):,} {stage} polygons, {g.area_acres.sum():,.0f} acres → {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("aoi"); ap.add_argument("out")
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--step", default="all", choices=["all", "split", "download", "process", "merge", "clean", "deliver"])
    ap.add_argument("--deliver", default=None, metavar="DISTRICT_FOLDER", help="also put the final files into this district folder (output/ + pixels/raster)")
    ap.add_argument("--name", default=None, help="district name used in the delivered file names")
    ap.add_argument("--redo", default="", choices=["", "rules", "smooth"], help="rules: re-run the rules on the cached curves (fast); smooth: rebuild the curve cache too")
    ap.add_argument("--ndvi-end", default=None, help="last NDVI day to download, e.g. 2026-12-02 (default: today − 3 days)")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="TEST a rule value without changing the code, e.g. --set LOWEST_POINT_TOL=0.02 (repeatable)")
    ap.add_argument("--noise-share", type=float, default=1.0, help="clean: weeks with less than this %% of the area (and undated polygons) are merged into neighbours")
    ap.add_argument("--block-deg", type=float, default=1.0)
    ap.add_argument("--districts", default=None, help="district boundary file (shp/gpkg): one part per district instead of blocks")
    ap.add_argument("--district-col", default=None, help="district name column (default: DISTRICT / ADM2_EN / NAME_2 / NAME)")
    ap.add_argument("--dl-workers", type=int, default=16)
    ap.add_argument("--procs", type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument("--sowing-only", action="store_true", help="only the sowing polygons / pixel GPKG (harvest is skipped)")
    ap.add_argument("--pixel-gpkg", default="", help="all, or comma-separated part names: also write pixel GPKGs (needed for the QC notebooks)")
    a = ap.parse_args()
    out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
    if a.ndvi_end:
        NDVI_END = a.ndvi_end
    import ast as _ast
    for kv in a.set:                                   # rule overrides for a test run (workers are forked → they inherit them)
        name, val = kv.split("=", 1)
        assert hasattr(mh, name), f"unknown rule {name}"
        setattr(mh, name, _ast.literal_eval(val))
        log(f"TEST override: {name} = {getattr(mh, name)!r}")
        open(os.path.join(out, "overrides.txt"), "a").write(f"{kv}\n")
    log(f"machine: {mp.cpu_count()} cores · procs {a.procs} · download workers {a.dl_workers} · NDVI {a.year}-06-01 → {ndvi_end(a.year)}")
    if a.redo:
        step_redo(out, a.year, a.redo)
    if a.step in ("all", "split"):
        step_split(a.aoi, out, a.block_deg, a.districts, a.district_col)
    if a.step == "download":
        step_download(out, a.year, a.dl_workers)
    if a.step == "all":
        dl = subprocess.Popen([sys.executable, os.path.abspath(__file__), a.aoi, out, "--year", str(a.year), "--step", "download",
                               "--dl-workers", str(a.dl_workers)] + (["--ndvi-end", a.ndvi_end] if a.ndvi_end else []), stdout=open(os.path.join(out, "download.log"), "a"), stderr=subprocess.STDOUT)
        log(f"download running in the background (pid {dl.pid}, log {os.path.join(out, 'download.log')}); parts are processed as they finish")
        step_process(out, a.year, a.procs, a.pixel_gpkg, wait_for_download=True, dl=dl, sowing_only=a.sowing_only)
        dl.wait()
        step_process(out, a.year, a.procs, a.pixel_gpkg, sowing_only=a.sowing_only)
    if a.step == "process":
        step_process(out, a.year, a.procs, a.pixel_gpkg, sowing_only=a.sowing_only)
    if a.step in ("all", "merge"):
        step_merge(out, a.year)
    if a.step in ("all", "clean"):
        step_clean(out, a.year, a.noise_share)
    if a.deliver and a.step in ("all", "deliver"):
        step_deliver(out, a.year, a.deliver, a.name or os.path.basename(os.path.normpath(a.deliver)))
