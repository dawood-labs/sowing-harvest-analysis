"""Sugarcane harvest in the CURRENT crushing season only (HARVEST_SEASON_START of YEAR → HARVEST_SEASON_END of YEAR+1).

Per pixel (Whittaker-smoothed NDVI, same tiles as the cane sowing notebook):
  harvested  = NDVI was mature cane (≥ MATURE_MIN_NDVI) and fell to ≤ HARVESTED_MAX_NDVI within MAX_DROP_DAYS,
               the fall reaching ≤ HARVESTED_MAX_NDVI on/after HARVEST_SEASON_START; harvest date = steepest decline in that fall.
               The crop must have been mature (NDVI ≥ MATURE_MIN_NDVI) for ≥ MIN_MATURE_DAYS in the year before (a cane canopy,
               not a short crop) and — when the field's start date is known — be ≥ MIN_CROP_AGE_DAYS old.
  standing   = no harvest and NDVI at the season end ≥ MATURE_MIN_NDVI
  low_ndvi   = no harvest and NDVI low at the season end (harvested before the season start, young crop, or not cane)
Per field: harvested if ≥ HARVESTED_FIELD_SHARE of its pixels are harvested (date = majority pixel date), else the majority status.
Research: crushing season 15 Nov → Mar/Apr (Sindh from Oct); mature cane NDVI 0.7–0.85, after harvest 0.15–0.30, drop within
5–10 days; NDVI ≤ 0.30–0.35 used as harvested in published methods; harvest age: ratoon ~9–10 months, spring plant ~10 (8–12).
"""
import glob
import os

import numpy as np
import pandas as pd
import rasterio
from rasterio import features

# ---------------- thresholds ----------------
LAMBDA                = 0.5     # Whittaker smoothing (as the cane sowing pipeline)
HARVEST_SEASON_START  = "11-10" # MM-DD of YEAR   — season start (manager: 10 Nov; Punjab mills notified from 15 Nov)
HARVEST_SEASON_END    = "03-15" # MM-DD of YEAR+1 — season end (manager: mid-March; most mills close mid/late March)
MATURE_MIN_NDVI       = 0.50    # standing cane canopy
HARVESTED_MAX_NDVI    = 0.35    # bare soil / trash after harvest
MAX_DROP_DAYS         = 90      # last mature obs → first harvested obs (45 missed 8 % of cuts: winter cane NDVI drifts below 0.5 before the cut)
MIN_MATURE_DAYS       = 120     # days with NDVI ≥ MATURE_MIN_NDVI in the 365 days before the harvest (cane, not a short crop)
MIN_CROP_AGE_DAYS     = 210     # ~7 months from sowing / ratoon start (research ≥ 8 months; 1 month margin for the start-date estimate)
HARVESTED_FIELD_SHARE = 0.5     # share of a field's pixels that must be harvested


def read_ndvi(tile_path):
    with rasterio.open(tile_path) as src:
        desc, arr, prof = src.descriptions, src.read().astype("float32"), src.profile
    dates = pd.to_datetime([d[5:].replace("_", "-") for d in desc])
    o = np.argsort(dates.values)
    return arr[o], dates[o], prof


def whittaker(Y, lmbd=LAMBDA):
    """Weighted Whittaker (d=2) for curves Y[n_pix, n_t]; NaN = weight 0. Same gap pattern → one solve."""
    n = Y.shape[1]
    D = np.diff(np.eye(n), 2, axis=0)
    P = lmbd * D.T @ D
    W = ~np.isnan(Y)
    out = np.full(Y.shape, np.nan, dtype="float32")
    patterns, inv = np.unique(W, axis=0, return_inverse=True)
    for k, w in enumerate(patterns):
        if w.sum() < 6:
            continue
        rows = np.where(inv.ravel() == k)[0]
        out[rows] = np.linalg.solve(np.diag(w.astype(float)) + P, np.nan_to_num(Y[rows]).T).T
    return out


def harvest_pixel(y, day, season_start, season_end, step=5):
    """(harvest day or nan, status) for one smoothed curve."""
    if np.isnan(y).all():
        return np.nan, "no_data"
    low = np.where((day >= season_start) & (day <= season_end) & (y <= HARVESTED_MAX_NDVI))[0]
    for k in low:
        prev = np.where((day < day[k]) & (day >= day[k] - MAX_DROP_DAYS) & (y >= MATURE_MIN_NDVI))[0]
        if not prev.size:
            continue
        a = prev[-1]
        if np.sum((day >= day[a] - 365) & (day <= day[a]) & (y >= MATURE_MIN_NDVI)) * step < MIN_MATURE_DAYS:
            continue
        seg = np.arange(a, k + 1)
        h = day[seg][np.argmin(np.gradient(y[seg], day[seg]))] if seg.size > 1 else day[k]
        if h < season_start:                                # the fall started before the season → first date inside it
            h = day[seg][day[seg] >= season_start][0]
        return h, "harvested"
    end = np.where(day <= season_end)[0][-1]
    return np.nan, ("standing" if y[end] >= MATURE_MIN_NDVI else "low_ndvi")


def harvest_for_polygons(polys, tile_dir, year, start_dates=None):
    """Per field: harvest_date, harvest_status, pct_pixels_harvested (+ crop_age_at_harvest_days when start_dates given)."""
    season_start = np.datetime64(f"{year}-{HARVEST_SEASON_START}").astype("datetime64[D]").astype(int)
    season_end = np.datetime64(f"{year + 1}-{HARVEST_SEASON_END}").astype("datetime64[D]").astype(int)
    start = None if start_dates is None else pd.Series(pd.to_datetime(start_dates).values.astype("datetime64[D]").astype("float64"), index=polys.index)
    if start is not None:
        start[pd.isna(pd.to_datetime(start_dates)).values] = np.nan
    rows = []
    for t in sorted(glob.glob(os.path.join(tile_dir, "ndvi_grid_*.tif"))):
        ndvi, dates, prof = read_ndvi(t)
        H, W = ndvi.shape[1:]; tr = prof["transform"]
        sub = polys.to_crs(prof["crs"]).cx[tr.c: tr.c + W * tr.a, tr.f + H * tr.e: tr.f]
        if sub.empty:
            continue
        ids = features.rasterize(zip(sub.geometry, sub.index + 1), out_shape=(H, W), transform=tr, fill=0, dtype="int32")
        r, c = np.nonzero(ids)
        Y = whittaker(ndvi[:, r, c].T)
        day = dates.values.astype("datetime64[D]").astype(int)
        res = [harvest_pixel(y, day, season_start, season_end) for y in Y]
        rows.append(pd.DataFrame({"f": ids[r, c] - 1, "h": [x[0] for x in res], "s": [x[1] for x in res]}))
    px = pd.concat(rows, ignore_index=True)
    if start is not None:                                   # too young for a harvest → not a harvest of this crop
        too_young = (px.s == "harvested") & (px.h - start.reindex(px.f).values < MIN_CROP_AGE_DAYS)
        px.loc[too_young, "s"] = "too_young"; px.loc[too_young, "h"] = np.nan
    out = polys.copy()
    share = px.groupby("f").s.apply(lambda s: (s == "harvested").mean()).reindex(out.index)
    hdate = px[px.s == "harvested"].groupby("f").h.agg(lambda s: s.mode().iloc[0]).reindex(out.index)
    other = px[px.s != "harvested"].groupby("f").s.agg(lambda s: s.mode().iloc[0]).reindex(out.index)
    is_h = share >= HARVESTED_FIELD_SHARE
    out["harvest_date"] = pd.to_datetime(hdate.where(is_h), unit="D")
    out["harvest_status"] = np.where(is_h, "harvested", other.fillna("no_data"))
    out["pct_pixels_harvested"] = (share * 100).round(1)
    if start is not None:
        out["crop_age_at_harvest_days"] = (hdate.where(is_h) - start).values
    return out
