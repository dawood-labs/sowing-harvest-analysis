"""Re-date the SOWING pixels (peak window 1 Aug – 20 Nov, sowing window 1 Jun – 10 Sep) of some new (Crop-Scan) districts with the plateau-start peak rule, then rebuild their polygons.

Rule change (only here): the peak used to walk back from = the FIRST image in the peak window whose NDVI is
>= PLATEAU x the window maximum (start of the plateau), not the highest image. A late, slightly higher hump
(e.g. after a cloudy September dip) no longer hides a June/July sowing.

    python peak_fix_districts.py <District> [<District> ...]      (backup of the old files: <dir>/_before_peak_fix/)
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import os, sys, shutil, time, warnings
import multiprocessing as mp
import numpy as np, pandas as pd, geopandas as gpd, pyogrio, shapely
from scipy.spatial import cKDTree
from pyproj import Transformer
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qa_cropscan as qa, fall_maize_sowing as fs, pixel_gpkg as pg, fall_maize_pipeline as fp

PLATEAU, YEAR, PROCS = 0.95, 2026, 4
# central Punjab (Dec 2026, user): June sowings → peak from 1 Aug, sowing window from 1 Jun (only for the districts run here)
fs.PEAK_WINDOW = ("08-01", "11-20")
fs.SOWING_WINDOW = ("06-01", "09-10")
ROOT = qa.ROOT
log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def explain_plateau(y, day, year=YEAR):
    w0 = np.datetime64(f"{year}-{fs.PEAK_WINDOW[0]}").astype(int); w1 = np.datetime64(f"{year}-{fs.PEAK_WINDOW[1]}").astype(int)
    win = np.where((day >= w0) & (day <= w1))[0]
    if np.isnan(y[win]).all():
        return fs.explain_pixel(y, day, year)
    mx = np.nanmax(y[win]); ok = np.where(y[win] >= mx - (1 - PLATEAU) * abs(mx))[0]
    first = win[ok[0]] if len(ok) else win[np.nanargmax(y[win])]
    y2 = y.copy(); later = win[win > first]
    y2[later] = np.minimum(y2[later], y[first])            # 'first' becomes the window maximum for the unchanged rule
    return fs.explain_pixel(y2, day, year)

QC = None
def _field(i):
    """New sow_day / rule for the pixels (pixel_id) of field i, matched by position to the curve pixels."""
    qc = QC; qc._xy = None
    try:
        Y, raw, dates, day = qc.pixels(i)[:4]
    except Exception:
        return []
    x, y_, crs = qc.last_xy
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(np.asarray(x), np.asarray(y_))
    p = qc.px[qc.px.field_id == i]
    if not len(p) or not len(Y):
        return []
    d, k = cKDTree(np.c_[lon, lat]).query(np.c_[p.lon.values, p.lat.values])
    out = []
    for pid, dk, kk in zip(p.pixel_id.values, d, k):
        if dk > 5e-5:                                      # > ~half a pixel: curve not in this tile → keep the old date
            continue
        e = explain_plateau(Y[kk], day)
        out.append((pid, e["sow"] if e["rule"] > 0 else np.nan, fs.RULES[e["rule"]]))
    return out

def run(D):
    global QC
    t = time.time(); d = f"{ROOT}/{D}/fall_maize_2026"
    f_px, f_poly = f"{d}/{D}_fall_maize_sowing_2026_pixels.gpkg", f"{d}/output/{D}_fall_maize_sowing_2026.gpkg"
    bk = f"{d}/_before_peak_fix"; os.makedirs(bk, exist_ok=True)
    for f in (f_px, f_poly):
        if not os.path.exists(os.path.join(bk, os.path.basename(f))):
            shutil.copy2(f, bk)
    QC = qa.load(D)
    fs.PEAK_WINDOW, fs.SOWING_WINDOW = ("08-01", "11-20"), ("06-01", "09-10")   # qc_plots reloads the module: set again
    assert QC.lib.PEAK_WINDOW == ("08-01", "11-20") or QC.lib is not fs
    QC.lib.PEAK_WINDOW, QC.lib.SOWING_WINDOW = fs.PEAK_WINDOW, fs.SOWING_WINDOW
    fields = sorted(QC.px.field_id.unique())
    with mp.get_context("fork").Pool(PROCS) as pool:
        res = [r for rr in pool.imap_unordered(_field, fields, chunksize=4) for r in rr]
    new = pd.DataFrame(res, columns=["pixel_id", "sow_day", "rule"]).set_index("pixel_id")
    px = pyogrio.read_dataframe(os.path.join(bk, os.path.basename(f_px)), use_arrow=True)
    old_date = px.sowing_date.copy()
    m = px.pixel_id.isin(new.index)
    nd = new.reindex(px.pixel_id[m])
    px.loc[m, "sowing_date"] = fp._days_to_text(nd.sow_day.values)
    px.loc[m, "date_rule"] = nd.rule.values
    px["confidence"] = np.where(px.sowing_date.isna(), None, np.where(px.date_rule.isin(fs.LOW_CONFIDENCE_RULES), "low", "normal"))
    px = pg.add_month_week(px)
    changed = (px.sowing_date.fillna("") != old_date.fillna(""))
    log(f"{D}: {m.sum():,}/{len(px):,} pixels re-dated, {changed.sum():,} changed ({changed.mean() * 100:.1f}%)")
    # polygons exactly as the pipeline: pixel_gpkg.polygons (sieve) + clean_noise
    b = px.geometry.iloc[0].bounds
    light = pd.DataFrame(px.drop(columns="geometry")); light["rx"], light["ry"] = b[2] - b[0], b[3] - b[1]
    poly = fp._polygons(light, "sowing_date", None, False, PROCS)
    poly["src_fid"] = poly.field_id.map(QC.fields.src_fid)
    poly = fp.clean_noise(poly, "sowing", 1.0)
    poly = poly.drop(columns=[c for c in ("part",) if c in poly])
    gpd.GeoDataFrame(px, geometry="geometry", crs=4326).to_file(f_px + ".tmp.gpkg", driver="GPKG"); os.replace(f_px + ".tmp.gpkg", f_px)
    poly.to_file(f_poly + ".tmp.gpkg", driver="GPKG"); os.replace(f_poly + ".tmp.gpkg", f_poly)
    log(f"{D}: {len(poly):,} polygons, {poly.area_acres.sum():,.0f} acres | {time.time() - t:.0f}s")

if __name__ == "__main__":
    for D in sys.argv[1:]:
        run(D)
