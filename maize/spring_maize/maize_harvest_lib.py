"""Spring maize sowing date: green-up (trough) − offset; if NDVI at the offset date is not below the trough, the lowest NDVI between them.

Input : maize polygons + NDVI tiles (Earth Engine ndvi_YYYY_MM_DD, from maize_sowing_end_to_end.ipynb;
        red_/nir_ STAC tiles also work).
Output: polygons with sowing_date, date_rule, n_pixels.
"""
import glob
import os
from datetime import date

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio import features

# ---------------- thresholds ----------------
LAMBDA                  = 0.5     # Whittaker smoothing strength (as cane)
PEAK_MIN_NDVI           = 0.55    # lower peak = no maize crop → no date
TROUGH_MAX_NDVI         = 0.35    # the trough must be below this
MIN_RISE_AMPLITUDE      = 0.25    # peak − trough
MIN_DAYS_TROUGH_TO_PEAK = 30
MAX_DAYS_TROUGH_TO_PEAK = 120     # how far back from the peak the trough is searched
# offset = sowing→emergence (Jan 25–35 d, Feb 14–20 d, Mar 8–11 d; 100–120 GDD base 10 °C) + emergence→NDVI green-up (~7 d)
# −10 days vs the first research values (Chiniot 2026 ground truth: early bias of ~10 days removed, MAE 8.6 → 5.8 days)
SOWING_OFFSET_DAYS_BY_TROUGH_MONTH = {12: 25, 1: 25, 2: 20, 3: 15}
OTHER_MONTHS_OFFSET     = 15      # April onwards (5 made a 10-day jump at 31 Mar / 1 Apr; GT: MAE 5.3 → 4.9 days)
LOWEST_POINT_RULE       = True    # a lower NDVI after the offset date (before the trough) → sowing on that lowest point
LOWEST_POINT_TOL        = 0.0     # any lower point counts (Chiniot GT: 0.02 → 0 gave MAE 5.8 → 5.3 days)
LOW_CONFIDENCE_RULES    = ("series_start", "out_of_window")   # dates from these rules are flagged confidence = low
PEAK_WINDOW             = ("03-15", "07-15")   # maize peak is searched here (MM-DD of the season year)
TROUGH_RISE_FRACTION    = 0.15    # trough = LAST valley point with NDVI ≤ min + 15 % of (peak − min) = start of the real rise
VALLEY_NOISE            = 0.05    # walking back from the peak stops when NDVI rises by more than this (previous crop)
SOWING_WINDOW           = ("01-01", "04-15")   # sowing outside this is flagged

RULES = {1: "offset", 2: "valley_min", 3: "series_start", 4: "out_of_window",
         -1: "no_peak", -2: "high_trough", -3: "short_rise", -4: "no_data"}


def read_ndvi(tile_path):
    """(ndvi[bands, rows, cols] float32 with NaN, band dates, profile).
    Earth Engine tiles: bands ndvi_YYYY_MM_DD. STAC tiles: red_/nir_YYYY_MM_DD (uint16, 0 = no data)."""
    with rasterio.open(tile_path) as src:
        desc, arr, prof = src.descriptions, src.read(), src.profile
    if desc[0].startswith("ndvi_"):
        ndvi = arr.astype("float32")
        dates = pd.to_datetime([d[5:].replace("_", "-") for d in desc])
    else:
        red_i = [i for i, d in enumerate(desc) if d.startswith("red_")]
        nir_i = [desc.index("nir_" + desc[i][4:]) for i in red_i]
        red, nir = arr[red_i].astype("float32"), arr[nir_i].astype("float32")
        with np.errstate(invalid="ignore", divide="ignore"):
            ndvi = (nir - red) / (nir + red)
        ndvi[(red <= 0) | (nir <= 0)] = np.nan
        dates = pd.to_datetime([desc[i][4:].replace("_", "-") for i in red_i])
    o = np.argsort(dates.values)
    return ndvi[o], dates[o], prof


def whittaker(Y, lmbd=LAMBDA):
    """Weighted Whittaker (d=2) for many curves Y[n_pix, n_t]; NaN = weight 0. Pixels with the same gap pattern share one solve."""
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
        A = np.diag(w.astype(float)) + P
        out[rows] = np.linalg.solve(A, np.nan_to_num(Y[rows]).T).T
    return out


def explain_pixel(y, day, year):
    """All steps of the sowing rule for one smoothed curve (day = days since 1970-01-01). Indices are band positions."""
    e = {"peak": None, "trough": None, "bare": None, "sow": np.nan, "offset": None, "rule": -4}
    if np.isnan(y).all():
        return e
    w0 = np.datetime64(f"{year}-{PEAK_WINDOW[0]}").astype(int)
    w1 = np.datetime64(f"{year}-{PEAK_WINDOW[1]}").astype(int)
    win = np.where((day >= w0) & (day <= w1))[0]
    pk = win[np.nanargmax(y[win])]
    e["peak"] = pk
    if y[pk] < PEAK_MIN_NDVI:
        e["rule"] = -1; return e
    # valley before the rise: walk back from the peak while NDVI keeps falling (stop at the previous crop's hump)
    v = pk
    while v > 0 and day[v - 1] >= day[pk] - MAX_DAYS_TROUGH_TO_PEAK and y[v - 1] <= y[v] + VALLEY_NOISE:
        v -= 1
    back = np.arange(v, pk + 1)
    low = np.nanmin(y[back])
    # trough = last valley point still in the lowest part of the rise (start of the real rise)
    tr = back[np.where(y[back] <= low + TROUGH_RISE_FRACTION * (y[pk] - low))[0][-1]]
    e["trough"] = tr
    if y[tr] > TROUGH_MAX_NDVI:
        e["rule"] = -2; return e
    if y[pk] - y[tr] < MIN_RISE_AMPLITUDE or day[pk] - day[tr] < MIN_DAYS_TROUGH_TO_PEAK:
        e["rule"] = -3; return e
    month = int(str(np.datetime64(int(day[tr]), "D"))[5:7])
    e["offset"] = SOWING_OFFSET_DAYS_BY_TROUGH_MONTH.get(month, OTHER_MONTHS_OFFSET)
    sow = day[tr] - e["offset"]
    # NDVI at the offset date must be below the trough (field still bare). If not (previous crop still standing,
    # or NDVI already rising again), sowing = the lowest NDVI between the offset date and the trough.
    rule = 1
    if sow < day[0]:
        rule = 3                                   # offset date before the data start
    elif np.interp(sow, day, y) >= y[tr]:
        rule = 2
    elif LOWEST_POINT_RULE:                        # field not fully bare yet at the offset date: NDVI still falls afterwards
        w_ = np.where((day >= sow) & (day <= day[tr]))[0]
        if w_.size and np.nanmin(y[w_]) < np.interp(sow, day, y) - LOWEST_POINT_TOL:
            rule = 2
    if rule != 1:
        w = np.where((day >= sow) & (day <= day[tr]))[0]
        m = w[np.nanargmin(y[w])]
        e["bare"], sow = m, day[m]
    s0 = np.datetime64(f"{year}-{SOWING_WINDOW[0]}").astype(int)
    s1 = np.datetime64(f"{year}-{SOWING_WINDOW[1]}").astype(int)
    if not (s0 <= sow <= s1) and rule != 3:
        rule = 4
    e["sow"], e["rule"] = sow, rule
    return e


def sowing_pixel(y, day, year):
    """Sowing day number (days since 1970-01-01), rule and trough day for one smoothed curve."""
    e = explain_pixel(y, day, year)
    return e["sow"], e["rule"], (day[e["trough"]] if e["trough"] is not None else np.nan)


def sowing_for_tile(tile_path, polys, year):
    """Pixel sowing dates for pixels inside polygons. Returns DataFrame(poly_idx, sow_day, rule)."""
    ndvi, dates, prof = read_ndvi(tile_path)
    H, W = ndvi.shape[1:]
    sub = polys.to_crs(prof["crs"]).cx[prof["transform"].c: prof["transform"].c + W * prof["transform"].a,
                                        prof["transform"].f + H * prof["transform"].e: prof["transform"].f]
    if sub.empty:
        return pd.DataFrame(columns=["poly_idx", "sow_day", "rule"])
    ids = features.rasterize(zip(sub.geometry, sub.index + 1), out_shape=(H, W), transform=prof["transform"], fill=0, dtype="int32")
    r, c = np.nonzero(ids)
    Y = whittaker(ndvi[:, r, c].T)
    day = dates.values.astype("datetime64[D]").astype(int)
    res = [sowing_pixel(y, day, year) for y in Y]
    return pd.DataFrame({"poly_idx": ids[r, c] - 1, "sow_day": [x[0] for x in res], "rule": [x[1] for x in res]})


def sowing_for_polygons(polys, tile_dir, year):
    """Per polygon: most common pixel sowing date among pixels with a date; else the most common failure rule."""
    px = pd.concat([sowing_for_tile(t, polys, year) for t in sorted(glob.glob(os.path.join(tile_dir, "*.tif")))], ignore_index=True)
    out = polys.copy()
    good = px[px.rule > 0]
    mode = good.groupby("poly_idx").sow_day.agg(lambda s: s.mode().iloc[0])
    rule = good.groupby(["poly_idx", "sow_day"]).rule.first()
    out["n_pixels"] = px.groupby("poly_idx").size().reindex(out.index).fillna(0).astype(int)
    out["pct_dated"] = (good.groupby("poly_idx").size() / px.groupby("poly_idx").size() * 100).reindex(out.index).round(1)
    out["sowing_date"] = pd.to_datetime(mode.reindex(out.index), unit="D")
    out["date_rule"] = [RULES[rule[(i, mode[i])]] if i in mode.index else None for i in out.index]
    fail = px[px.rule < 0].groupby("poly_idx").rule.agg(lambda s: s.mode().iloc[0])
    miss = out.sowing_date.isna() & out.index.isin(fail.index)
    out.loc[miss, "date_rule"] = fail.reindex(out.index[miss]).map(RULES).values
    out["confidence"] = np.where(out.sowing_date.isna(), None, np.where(out.date_rule.isin(LOW_CONFIDENCE_RULES), "low", "normal"))
    return out


# ====================================================================
# HARVEST — spring maize (boss maize_harvest_v2.0 logic + research thresholds)
# ====================================================================
HARVEST_SEARCH_WINDOW      = 75    # days after the peak (60 cut off 8 % of pixels at the window edge; research: silking → harvest 45–55 d)
MIN_SOWING_TO_HARVEST_DAYS = 70    # harvest must be ≥ this long after sowing (research: earliest silage cut ≈ 70–72 DAS)
# Silage = cut while still green: harvest soon after the peak AND almost no NDVI loss before the cut.
# Grain = gradual senescence (leaves dry for weeks) before the harvest drop. Checked on 15k Pakpattan pixels: the
# sowing → harvest duration (boss rule: < 80 d = silage) does not separate them (both ≈ 110 d), the curve shape does.
SILAGE_MAX_DAYS_AFTER_PEAK = 30    # harvest within this many days of the peak (Nov 2026: 25 → 30, silage ≈ 1.4 → 5.7 % of pixels; expected 3–10 %)
SILAGE_MAX_PRE_LOSS        = 0.20  # share of the harvest drop already lost 10 days before the harvest (Nov 2026: 0.10 → 0.20)
HARVEST_RULES = {1: "ok", -1: "no_peak", -4: "no_data", -6: "too_soon_after_sowing"}


def harvest_pixel(y, day, year):
    """Harvest day (days since 1970-01-01) for one smoothed curve: steepest NDVI decline within
    [peak, peak + HARVEST_SEARCH_WINDOW] (boss harvest logic, np.gradient); peak as for sowing."""
    if np.isnan(y).all():
        return np.nan, -4
    w0 = np.datetime64(f"{year}-{PEAK_WINDOW[0]}").astype(int)
    w1 = np.datetime64(f"{year}-{PEAK_WINDOW[1]}").astype(int)
    win = np.where((day >= w0) & (day <= w1))[0]
    pk = win[np.nanargmax(y[win])]
    if y[pk] < PEAK_MIN_NDVI:
        return np.nan, -1
    w = np.where((day >= day[pk]) & (day <= day[pk] + HARVEST_SEARCH_WINDOW))[0]
    if w.size < 2:
        return day[pk] + 1, 1
    h = day[w][np.nanargmin(np.gradient(y[w], day[w] - day[w[0]]))]
    return (h if h > day[pk] else day[pk] + 1), 1


def is_silage(y, day, year, h):
    """Green cut: harvest ≤ SILAGE_MAX_DAYS_AFTER_PEAK after the peak and < SILAGE_MAX_PRE_LOSS of the drop lost before it."""
    w0 = np.datetime64(f"{year}-{PEAK_WINDOW[0]}").astype(int)
    w1 = np.datetime64(f"{year}-{PEAK_WINDOW[1]}").astype(int)
    win = np.where((day >= w0) & (day <= w1))[0]
    pk = win[np.nanargmax(y[win])]
    after = y[(day > h) & (day <= h + 30)]
    if not after.size:
        return False
    amp = y[pk] - np.nanmin(after)
    if amp <= 0.1:
        return False
    pre_loss = (y[pk] - np.interp(h - 10, day, y)) / amp
    return (h - day[pk] <= SILAGE_MAX_DAYS_AFTER_PEAK) and (pre_loss < SILAGE_MAX_PRE_LOSS)


def harvest_for_tile(tile_path, polys, year):
    """Per pixel inside the fields: sowing (same rule as the sowing notebook) and harvest."""
    ndvi, dates, prof = read_ndvi(tile_path)
    H, W = ndvi.shape[1:]
    t = prof["transform"]
    sub = polys.to_crs(prof["crs"]).cx[t.c: t.c + W * t.a, t.f + H * t.e: t.f]
    if sub.empty:
        return pd.DataFrame(columns=["poly_idx", "sow_day", "sow_rule", "hrv_day", "hrv_rule", "silage"])
    ids = features.rasterize(zip(sub.geometry, sub.index + 1), out_shape=(H, W), transform=t, fill=0, dtype="int32")
    r, c = np.nonzero(ids)
    Y = whittaker(ndvi[:, r, c].T)
    day = dates.values.astype("datetime64[D]").astype(int)
    sw = [sowing_pixel(y, day, year)[:2] for y in Y]
    hv = [harvest_pixel(y, day, year) for y in Y]
    sil = [is_silage(y, day, year, h[0]) if h[1] > 0 else False for y, h in zip(Y, hv)]
    return pd.DataFrame({"poly_idx": ids[r, c] - 1, "sow_day": [s[0] for s in sw], "sow_rule": [s[1] for s in sw],
                         "hrv_day": [h[0] for h in hv], "hrv_rule": [h[1] for h in hv], "silage": sil})


def harvest_for_polygons(polys, tile_dir, year, sowing_dates=None):
    """Per field: harvest = majority pixel harvest among pixels ≥ sowing + MIN_SOWING_TO_HARVEST_DAYS.
    sowing_dates (Series of Timestamps, from a sowing GPKG) is used when given, otherwise the field's own pixel sowing majority.
    Adds harvest_date, harvest_rule, sowing_to_harvest_days, crop_type (Grain / Silage by curve shape), silage_pixel_share."""
    px = pd.concat([harvest_for_tile(t, polys, year) for t in sorted(glob.glob(os.path.join(tile_dir, "*.tif")))], ignore_index=True)
    out = polys.copy()
    if sowing_dates is None:
        good = px[px.sow_rule > 0]
        sow = good.groupby("poly_idx").sow_day.agg(lambda s: s.mode().iloc[0]).reindex(out.index)
        out["sowing_date"] = pd.to_datetime(sow, unit="D")
        out["sowing_rule"] = good.groupby("poly_idx").sow_rule.agg(lambda s: s.mode().iloc[0]).reindex(out.index).map(RULES)
    else:
        sow = pd.Series((pd.to_datetime(sowing_dates).values.astype("datetime64[D]").astype("float64")), index=out.index)
        sow[pd.isna(pd.to_datetime(sowing_dates)).values] = np.nan
    s_px = sow.reindex(px.poly_idx).values
    px["ok"] = (px.hrv_rule > 0) & (np.isnan(s_px) | (px.hrv_day >= s_px + MIN_SOWING_TO_HARVEST_DAYS))
    best = px[px.ok].groupby("poly_idx").hrv_day.agg(lambda s: s.mode().iloc[0]).reindex(out.index)
    had = out.index.isin(px[px.hrv_rule > 0].poly_idx)
    out["n_pixels"] = px.groupby("poly_idx").size().reindex(out.index).fillna(0).astype(int)
    out["harvest_date"] = pd.to_datetime(best, unit="D")
    out["harvest_rule"] = np.where(best.notna(), "ok", np.where(had, "too_soon_after_sowing", "no_harvest"))
    out["sowing_to_harvest_days"] = (best - sow).values
    sil_share = px[px.ok].groupby("poly_idx").silage.mean().reindex(out.index)
    out["silage_pixel_share"] = sil_share.round(2)
    out["crop_type"] = np.where(sil_share.isna(), None, np.where(sil_share > 0.5, "Silage", "Grain"))
    return out
