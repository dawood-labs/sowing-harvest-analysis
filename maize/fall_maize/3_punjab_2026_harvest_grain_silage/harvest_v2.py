"""Fall maize 2026 HARVEST on the final Crop-Scan districts (Aoi/districts_cropscan).

Sowing is NOT recomputed: the sowing date of every pixel comes from <D>_fall_maize_sowing_2026_pixels.gpkg.
The harvest is searched after the SAME peak the sowing rule used (Option D: first 1 Jul – 1 Oct, else 1 Aug – 1 Nov,
peak = start of the plateau; the harvest peak = top of that hump within 30 days), with the unchanged harvest logic of
fall_maize_harvest_lib: steepest decline within 75 d after the peak, drop >= max(0.15, 40 % of the own rise) lasting
>= 15 d (5 candidates; END_CONFIRM at the data end), harvest >= 70 d after sowing; otherwise standing.

Writes, per district (same format as before):
  <D>/fall_maize_2026/<D>_fall_maize_harvest_2026_pixels.gpkg   (sowing_date, harvest_date, harvest_rule, crop_age_days, age_basis)
  <D>/fall_maize_2026/output/<D>_fall_maize_harvest_2026.gpkg   (clean polygons; standing kept)
  <D>/fall_maize_2026/harvest_age.parquet                       (pixel area + crop age + status, for the Grain/Silage report)
    python harvest_v2.py <procs> <District> [...]
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import os, sys, time, warnings
import multiprocessing as mp
import numpy as np, pandas as pd, geopandas as gpd, pyogrio
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sowing_v2 as v2, fall_maize_harvest_lib as mh, pixel_gpkg as pg, fall_maize_pipeline as fp

ROOT = f"{v2.BASE}/districts_cropscan"
YEAR = 2026
HUMP_TOP_DAYS = 30
log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def harvest_from_peak(y, day, pk):
    """mh.harvest_pixel with a given peak index (same steps and thresholds)."""
    if y[pk] < mh.PEAK_MIN_NDVI:
        return np.nan, -1
    pre = np.where((day >= day[pk] - mh.MAX_DAYS_TROUGH_TO_PEAK) & (day <= day[pk]))[0]
    pre_low = np.nanmin(y[pre])
    need = max(mh.STANDING_MIN_DROP, mh.STANDING_DROP_FRACTION * (y[pk] - pre_low))
    low = y[pk] - need
    w = np.where((day >= day[pk]) & (day <= day[pk] + mh.HARVEST_SEARCH_WINDOW))[0]
    if w.size < 2:
        return np.nan, -5
    g = np.gradient(y[w], day[w] - day[w[0]])
    skip_until = -np.inf
    for j in np.argsort(g)[:mh.HARVEST_CANDIDATES]:
        h = day[w][j]
        h = h if h > day[pk] else day[pk] + 1
        if h <= skip_until:
            continue
        after = np.where(day > h)[0]
        below = after[y[after] <= low]
        if not below.size:
            continue
        k = below[0]
        while k + 1 < len(y) and y[k + 1] <= low + 0.05:
            k += 1
        if day[k] - day[below[0]] >= mh.HARVEST_CONFIRM_DAYS:
            return h, 1
        if k == len(y) - 1:
            n_end = 0
            while n_end < len(y) and y[len(y) - 1 - n_end] <= low + 0.05:
                n_end += 1
            if mh.END_CONFIRM and n_end >= mh.END_CONFIRM_IMAGES and y[-1] <= pre_low + mh.END_BARE_MARGIN:
                return h, 1
            return np.nan, -5
        skip_until = day[k]
    return np.nan, -5

def harvest_fn(y, day, raw=None):
    """(peak_day, harvest_day, harvest code, last image day) of one curve — the peak is the sowing rule's peak.
    Images after the pixel's last real observation (e.g. an empty December band) are dropped: no extrapolated end."""
    if raw is not None:
        ok = np.where(np.isfinite(raw))[0]
        if ok.size:
            n = ok[-1] + 1
            y, day = y[:n], day[:n]
    e = v2.explain(y, day)
    pk = e["peak"]
    if pk is None or e["rule"] <= 0:
        return (np.nan, np.nan, -7, float(day[-1]))                  # no sowing → no harvest of that crop
    top = np.where((day >= day[pk]) & (day <= day[pk] + HUMP_TOP_DAYS))[0]
    pk = top[np.nanargmax(y[top])] if top.size else pk
    h, code = harvest_from_peak(y, day, pk)
    return (float(day[pk]), h, code, float(day[-1]))

RULES = dict(mh.HARVEST_RULES); RULES[-7] = "no_sowing"

def run(D, procs):
    t = time.time(); d = f"{ROOT}/{D}/fall_maize_2026"
    v2.FN = harvest_fn
    v2.QC = v2.load_qc(f"{d}/qa", D)
    with mp.get_context("fork").Pool(procs) as pool:
        res = [r for rr in pool.imap_unordered(v2._field, sorted(v2.QC.px.field_id.unique()), chunksize=4) for r in rr]
    hv = pd.DataFrame(res, columns=["pixel_id", "peak_day", "harvest_day", "code", "end_day"]).drop_duplicates("pixel_id").set_index("pixel_id")
    px = pyogrio.read_dataframe(f"{d}/{D}_fall_maize_sowing_2026_pixels.gpkg", use_arrow=True)
    h = hv.reindex(px.pixel_id)
    sow = pd.to_datetime(px.sowing_date, format="%d-%b-%Y").values.astype("datetime64[D]").astype("float64")
    sow[pd.isna(px.sowing_date).values] = np.nan
    hday = h.harvest_day.values.astype("float64"); code = h.code.fillna(-4).astype(int).values
    rule = np.array([RULES.get(c, "no_data") for c in code], dtype=object)
    soon = (code == 1) & ~np.isnan(sow) & (hday < sow + mh.MIN_SOWING_TO_HARVEST_DAYS)
    rule[soon] = "too_soon_after_sowing"; hday[soon] = np.nan
    rule[np.isnan(sow)] = "no_sowing"; hday[np.isnan(sow)] = np.nan
    end_day = h.end_day.fillna(np.datetime64(f"{YEAR}-12-02").astype(int)).values      # last real image of each pixel (band date)
    standing = (rule == "standing") & ~np.isnan(sow)
    age = np.where(~np.isnan(hday), hday - sow, np.where(standing, end_day - sow, np.nan))
    end_txt = fp._days_to_text(end_day)
    basis = np.where(~np.isnan(hday), "harvest", np.where(standing, np.char.add(np.char.add("standing (to ", end_txt.astype(str)), ")"), None))
    out = px[["field_id", "pixel_id", "lon", "lat", "area_acres", "sowing_date", "geometry"]].copy()
    out["harvest_date"] = fp._days_to_text(hday)
    out["harvest_rule"] = rule
    out["crop_age_days"] = pd.array(np.where(np.isnan(age), np.nan, age), dtype="Float64").round(0).astype("Int64")
    out["age_basis"] = basis
    out = pg.add_month_week(out.drop(columns=[c for c in out if c.startswith("sowing_") and c != "sowing_date"]))
    log(f"{D}: harvested {(rule == 'ok').mean() * 100:.1f}% | standing {(rule == 'standing').mean() * 100:.1f}% | "
        f"no_sowing {(rule == 'no_sowing').mean() * 100:.1f}% | too_soon {(rule == 'too_soon_after_sowing').mean() * 100:.1f}% | other {np.isin(rule, ['no_peak', 'no_data']).mean() * 100:.1f}%")
    pd.DataFrame({"area_acres": out.area_acres.values, "rule": rule, "age": age}).to_parquet(f"{d}/harvest_age.parquet")
    # polygons exactly like the sowing ones: pixel_gpkg.polygons (sieve) + crop age per polygon + clean_noise (standing kept)
    b = out.geometry.iloc[0].bounds
    light = pd.DataFrame(out.drop(columns="geometry")); light["rx"], light["ry"] = b[2] - b[0], b[3] - b[1]
    poly = fp._polygons(light, "harvest_date", None, False, procs)
    poly["src_fid"] = poly.field_id.map(v2.QC.fields.src_fid)
    s_ = pd.to_datetime(poly.sowing_date, format=pg.DATE_FMT); h_ = pd.to_datetime(poly.harvest_date, format=pg.DATE_FMT)
    st = (poly.harvest_rule == "standing") & h_.isna() & s_.notna()
    ends = out.groupby("field_id").apply(lambda g: g.age_basis[g.age_basis.fillna("").str.startswith("standing")].str[13:24].max())
    endt = pd.to_datetime(poly.field_id.map(ends).fillna(f"02-Dec-{YEAR}"), format=pg.DATE_FMT)
    poly["crop_age_days"] = pd.array(np.where(st, (endt - s_).dt.days, (h_ - s_).dt.days), dtype="Float64").astype("Int64")
    poly["age_basis"] = np.where(h_.notna(), "harvest", np.where(st, "standing (to " + endt.dt.strftime("%d-%b-%Y") + ")", None))
    poly = fp.clean_noise(poly, "harvest", 1.0)
    poly = poly.drop(columns=[c for c in ("part",) if c in poly])
    f_px, f_poly = f"{d}/{D}_fall_maize_harvest_2026_pixels.gpkg", f"{d}/output/{D}_fall_maize_harvest_2026.gpkg"
    gpd.GeoDataFrame(out, geometry="geometry", crs=4326).to_file(f_px + ".tmp.gpkg", driver="GPKG"); os.replace(f_px + ".tmp.gpkg", f_px)
    poly.to_file(f_poly + ".tmp.gpkg", driver="GPKG"); os.replace(f_poly + ".tmp.gpkg", f_poly)
    log(f"{D}: DONE harvest {len(poly):,} polygons, {poly.area_acres.sum():,.0f} acres | {time.time() - t:.0f}s")

if __name__ == "__main__":
    procs = int(sys.argv[1])
    for D in sys.argv[2:]:
        run(D, procs)
