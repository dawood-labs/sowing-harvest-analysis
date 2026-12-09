"""AUTUMN (fall / kharif) maize sowing date: green-up (trough) − offset; if NDVI at the offset date is not below the trough, the lowest NDVI between them.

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
TROUGH_MAX_NDVI         = 0.55    # hard cap only (monsoon: bare soil often hidden in a cloud gap, the smoothed valley stays ~0.5); the rise itself is pixel-relative (MIN_RISE_FRACTION)
MIN_RISE_AMPLITUDE      = 0.15    # absolute floor of peak − trough
MIN_RISE_FRACTION       = 0.35    # ADAPTIVE: peak − trough must be ≥ 35 % of this pixel's own peak (peak 0.75 → 0.26, peak 0.60 → 0.21)
CLOUD_SPIKE            = 0.08    # a single-image dip ≥ this below both neighbours is cloud/shadow, not bare soil (ignored for the valley low)
MIN_DAYS_TROUGH_TO_PEAK = 20      # autumn maize rises fast (Pakpattan: green-up → peak median 25 d); spring 30
MAX_DAYS_TROUGH_TO_PEAK = 90      # autumn crop is short: green-up → peak ≈ 45–70 d (spring 120)
# offset = sowing → green-up on a 10 m pixel in the hot monsoon months (no ground truth for autumn yet)
SOWING_OFFSET_DAYS_BY_TROUGH_MONTH = {6: 10, 7: 10, 8: 11, 9: 13, 10: 13}   # Nov 2026: +2 d (was 8/8/9/11/11): emergence 3–5 d + 5–7 d until the 15 % green-up shows; slower as it cools
OTHER_MONTHS_OFFSET     = 12      # any other trough month
LOWEST_POINT_RULE       = True    # a lower NDVI after the offset date (before the trough) → sowing on that lowest point
LOWEST_POINT_TOL        = 0.02    # autumn (Nov 2026): NDVI must fall ≥ 0.02 below the offset-date value to use the lowest point — tiny noise no longer splits neighbouring pixels (spring GT used 0)
LOW_CONFIDENCE_RULES    = ("series_start", "out_of_window")   # dates from these rules are flagged confidence = low
PEAK_WINDOW             = ("08-25", "11-20")   # autumn maize peak (≈ 55–70 DAS: mid-Sep – mid-Oct; late sowings early Nov)
TROUGH_RISE_FRACTION    = 0.15    # trough = LAST valley point with NDVI ≤ min + 15 % of (peak − min) = start of the real rise
VALLEY_NOISE            = 0.05    # walking back from the peak stops when NDVI rises by more than this (previous crop)
SOWING_WINDOW           = ("07-01", "09-10")   # official 15 Jul – 15 Aug, modal 1–15 Aug; outside → out_of_window (low confidence)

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


CLOUD_RUN_FILTER  = False   # Nov 2026: OFF by user decision (v3 test dropped); True = remove the short cloud/haze dips below
CLOUD_RUN_DROP    = 0.20    # 1–2 images in a row ≥ this below BOTH the clear image before and after them …
CLOUD_RUN_MAX_GAP = 30      # … with NDVI back up within this many days (before → after) …
CLOUD_RUN_RECOVER = 0.15    # … to (nearly) the SAME level as before (after ≥ before − 0.15) = cloud / haze, not a harvest + new crop


def cloud_runs(Y, step_days=5):
    """Set to NaN runs of 1–2 consecutive images that dip ≥ CLOUD_RUN_DROP below both neighbouring clear images when those are
    ≤ CLOUD_RUN_MAX_GAP days apart (a crop cannot fall and come back that fast; despike only catches single images)."""
    Y = np.array(Y, dtype="float32", copy=True)
    n, t = Y.shape
    ar = np.arange(t)
    for L in (2, 1):
        valid = ~np.isnan(Y)
        last = np.maximum.accumulate(np.where(valid, ar, -1), axis=1)                        # last clear image at or before
        nxt = np.minimum.accumulate(np.where(valid, ar, t)[:, ::-1], axis=1)[:, ::-1]       # next clear image at or after
        rows = np.arange(n)
        for s in range(1, t - L):
            e = s + L - 1
            ok = valid[:, s:e + 1].all(1)
            p, q = last[:, s - 1], nxt[:, e + 1]
            ok &= (p >= 0) & (q < t) & ((q - p) * step_days <= CLOUD_RUN_MAX_GAP)
            if not ok.any():
                continue
            i = rows[ok]
            before, after = Y[i, p[ok]], Y[i, q[ok]]
            bad = (np.nanmax(Y[i, s:e + 1], axis=1) < np.minimum(before, after) - CLOUD_RUN_DROP) & (after >= before - CLOUD_RUN_RECOVER)
            Y[i[bad], s:e + 1] = np.nan
    return Y


def whittaker(Y, lmbd=LAMBDA):
    """Weighted Whittaker (d=2) for many curves Y[n_pix, n_t]; NaN = weight 0. Pixels with the same gap pattern share one solve.
    Short cloud/haze dips (cloud_runs) are removed first when CLOUD_RUN_FILTER is on."""
    if CLOUD_RUN_FILTER:
        Y = cloud_runs(Y)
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
    vb = y[back]                                    # cloud check: a one-image dip below both neighbours is not the bare-soil level
    nb = np.minimum(np.r_[np.inf, vb[:-1]], np.r_[vb[1:], np.inf])
    spike = vb < nb - CLOUD_SPIKE
    low = np.nanmin(vb[~spike]) if (~spike).any() else np.nanmin(vb)
    # trough = last valley point still in the lowest part of the rise (start of the real rise)
    tr = back[np.where(y[back] <= low + TROUGH_RISE_FRACTION * (y[pk] - low))[0][-1]]
    e["trough"] = tr
    if y[tr] > TROUGH_MAX_NDVI:
        e["rule"] = -2; return e
    if y[pk] - y[tr] < max(MIN_RISE_AMPLITUDE, MIN_RISE_FRACTION * y[pk]) or day[pk] - day[tr] < MIN_DAYS_TROUGH_TO_PEAK:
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
