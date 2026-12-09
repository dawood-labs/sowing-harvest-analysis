"""Fall maize 2026 SOWING v2 (Crop-Scan districts): re-date every pixel with
    peak window 1 Aug – 1 Nov, peak = start of the plateau (first image >= 95 % of the window max),
    sowing window 1 Jun – 10 Sep (outside = low confidence),
and write a self-contained district folder in the same format as before:

  <NEW>/<D>/fall_maize_2026/output/<D>_fall_maize_sowing_2026.gpkg
  <NEW>/<D>/fall_maize_2026/<D>_fall_maize_sowing_2026_pixels.gpkg
  <NEW>/<D>/fall_maize_2026/<D>_fall_maize_2026_pixel_index.tif
  <NEW>/<D>/fall_maize_2026/qa/   (fields + pixel link + NDVI tile links → Aoi/fall_maize_2026_ndvi/jun_dec or /may)

Input = the v1 district folder (pixel ids / positions / fields); it is only read.
    python sowing_v2.py <procs> <District> [<District> ...]
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import os, sys, glob, shutil, time, types, warnings
import multiprocessing as mp
import numpy as np, pandas as pd, geopandas as gpd, pyogrio, rasterio
from scipy.spatial import cKDTree
from pyproj import Transformer
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qc_plots, fall_maize_sowing as fs, pixel_gpkg as pg, fall_maize_pipeline as fp

BASE = "/home/jovyan/Sowing_Harvest_Scripts/Aoi"
OLD, NEW, TILES = f"{BASE}/districts_cropscan", f"{BASE}/districts_cropscan_v2", f"{BASE}/fall_maize_2026_ndvi/jun_dec"
PEAK_WINDOW, SOWING_WINDOW, PLATEAU, YEAR = ("08-01", "11-01"), ("06-01", "09-10"), 0.95, 2026
log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def set_windows(lib):
    lib.PEAK_WINDOW, lib.SOWING_WINDOW = PEAK_WINDOW, SOWING_WINDOW

OLD = os.environ.get("V2_SRC", OLD)              # input district folders (pixel ids / positions / fields / NDVI links)
MAY_TILES = f"{BASE}/fall_maize_2026_ndvi/may"
if os.environ.get("V2_SOW_START"):                 # e.g. 05-15 when the NDVI starts in May
    SOWING_WINDOW = (os.environ["V2_SOW_START"], SOWING_WINDOW[1])
MODE = os.environ.get("V2_MODE", "plateau")      # "plateau" (v2) | "two": first 1 Jul – 1 Oct, if no date there 1 Aug – 1 Nov
NEW = os.environ.get("V2_OUT", NEW)

def explain(y, day, year=YEAR):
    if MODE == "two":
        e = _explain(y, day, year, ("07-01", "10-01"))
        return e if e["rule"] > 0 else _explain(y, day, year, ("08-01", "11-01"))
    return _explain(y, day, year, PEAK_WINDOW)

def _explain(y, day, year, pw):
    set_windows(fs); fs.PEAK_WINDOW = pw                  # the unchanged rule must search the same window
    w0 = np.datetime64(f"{year}-{pw[0]}").astype(int); w1 = np.datetime64(f"{year}-{pw[1]}").astype(int)
    win = np.where((day >= w0) & (day <= w1))[0]
    if not len(win) or np.isnan(y[win]).all():
        return fs.explain_pixel(y, day, year)
    mx = np.nanmax(y[win]); ok = np.where(y[win] >= mx - (1 - PLATEAU) * abs(mx))[0]
    first = win[ok[0]] if len(ok) else win[np.nanargmax(y[win])]
    y2 = y.copy(); later = win[win > first]
    y2[later] = np.minimum(y2[later], y[first])            # 'first' becomes the window maximum for the unchanged rule
    return fs.explain_pixel(y2, day, year)

def load_qc(qa_dir, D, poly=None):
    """QC on a district qa/ folder; every field reads only the NDVI tiles of the run that dated it."""
    global MODE
    rf = f"{qa_dir}/rule.txt"
    global SOWING_WINDOW
    if os.path.exists(rf):
        p = open(rf).read().split()
        MODE = p[0]
        SOWING_WINDOW = (p[1] if len(p) > 1 else "06-01", "09-10")     # each folder's own window (no carry-over)
    qc = qc_plots.load("fallmaize", "sowing", YEAR, f"{qa_dir}/{D}.shp", poly=poly)
    set_windows(qc.lib)
    all_tiles, run, base = list(qc.tiles), qc.fields["ndvi_run"].values, qc.pixels
    def pixels(i):
        qc.tiles = [t for t in all_tiles if os.path.basename(t).split("__")[0].split("_", 1)[1] == run[i]] or all_tiles
        try:
            return base(i)
        finally:
            qc.tiles = all_tiles
    qc.pixels = pixels
    lib = types.SimpleNamespace(**{k: getattr(qc.lib, k) for k in dir(qc.lib) if not k.startswith("__")})
    set_windows(lib); lib.explain_pixel = lambda y, day, year: explain(y, day, year)
    qc.lib = lib
    return qc

def sow_fn(y, day, raw=None):
    e = explain(y, day)
    return (e["sow"] if e["rule"] > 0 else np.nan, fs.RULES[e["rule"]])

FN = sow_fn                 # per-pixel function of the smoothed curve (harvest_v2 swaps it)
QC = None
def _field(i):
    """(pixel_id, sow_day, rule) for every pixel of field i; a field over several tiles is read tile by tile."""
    qc = QC; p = qc.px[qc.px.field_id == i]
    left = pd.Series(True, index=p.index); out = []; tried = set()
    while left.any():
        r = p[left].iloc[0]; qc._xy = (r.lon, r.lat)
        try:
            Y, raw, dates, day = qc.pixels(i)[:4]
        except Exception:
            break
        x, y_, crs = qc.last_xy
        if not len(Y) or not len(np.asarray(x)):
            break                                          # nothing rasterised: the point-by-point reading below takes these pixels
        key = (round(float(np.asarray(x)[0]), 3), len(Y))
        if key in tried:
            break
        tried.add(key)
        lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(np.asarray(x), np.asarray(y_))
        q = p[left]; d, k = cKDTree(np.c_[lon, lat]).query(np.c_[q.lon.values, q.lat.values])
        hit = d <= 5e-5
        for pid, kk in zip(q.pixel_id.values[hit], k[hit]):
            out.append((pid,) + FN(Y[kk], day, raw[kk]))
        left.loc[q.index[hit]] = False
        if not hit.any():
            break
    if left.any():                                         # edge pixels (pipeline used a wider field mask): read them point by point
        q = p[left]; own = [t for t in qc.tiles if os.path.basename(t).split("__")[0].split("_", 1)[1] == qc.fields["ndvi_run"].values[i]] or qc.tiles
        for t in own:
            if not left.any():
                break
            bb = qc.bounds[t]; q = p[left]
            inside = (q.lon >= bb.left) & (q.lon <= bb.right) & (q.lat >= bb.bottom) & (q.lat <= bb.top)
            if not inside.any():
                continue
            q = q[inside]
            with rasterio.open(t) as src:
                xs, ys = Transformer.from_crs(4326, src.crs, always_xy=True).transform(q.lon.values, q.lat.values)
                vals = np.array(list(src.sample(zip(xs, ys))), dtype="float32")          # n × bands
                desc = src.descriptions
            dates = pd.to_datetime([dd[5:].replace("_", "-") for dd in desc]); o = np.argsort(dates.values)
            raw = vals[:, o]; day = dates[o].values.astype("datetime64[D]").astype(int)
            Y = qc.lib.whittaker(raw)
            for pid, y, r_ in zip(q.pixel_id.values, Y, raw):
                out.append((pid,) + FN(y, day, r_))
            left.loc[q.index] = False
    qc._xy = None
    return out

def run(D, procs):
    global QC
    t = time.time()
    src, dst = f"{OLD}/{D}/fall_maize_2026", f"{NEW}/{D}/fall_maize_2026"
    os.makedirs(f"{dst}/output", exist_ok=True)
    f_px_src = f"{src}/{D}_fall_maize_sowing_2026_pixels.gpkg"
    QC = load_qc(f"{src}/qa", D)
    with mp.get_context("fork").Pool(procs) as pool:
        res = [r for rr in pool.imap_unordered(_field, sorted(QC.px.field_id.unique()), chunksize=4) for r in rr]
    new = pd.DataFrame(res, columns=["pixel_id", "sow_day", "rule"]).drop_duplicates("pixel_id").set_index("pixel_id")
    px = pyogrio.read_dataframe(f_px_src, use_arrow=True)
    old = px.sowing_date.copy()
    m = px.pixel_id.isin(new.index); nd = new.reindex(px.pixel_id[m])
    px.loc[m, "sowing_date"] = fp._days_to_text(nd.sow_day.values)
    px.loc[m, "date_rule"] = nd.rule.values
    px.loc[~m, ["sowing_date", "date_rule"]] = [None, "no_data"]      # not re-dated with the new rule → no date (none expected)
    px["confidence"] = np.where(px.sowing_date.isna(), None, np.where(px.date_rule.isin(fs.LOW_CONFIDENCE_RULES), "low", "normal"))
    px = pg.add_month_week(px)
    log(f"{D}: {m.sum():,}/{len(px):,} pixels re-dated ({(~m).sum():,} not found), {(px.sowing_date.fillna('') != old.fillna('')).mean() * 100:.1f}% changed")
    b = px.geometry.iloc[0].bounds
    light = pd.DataFrame(px.drop(columns="geometry")); light["rx"], light["ry"] = b[2] - b[0], b[3] - b[1]
    poly = fp._polygons(light, "sowing_date", None, False, procs)
    poly["src_fid"] = poly.field_id.map(QC.fields.src_fid)
    poly = fp.clean_noise(poly, "sowing", 1.0)
    poly = poly.drop(columns=[c for c in ("part",) if c in poly])
    # ---- write the new district folder
    f_px, f_poly = f"{dst}/{D}_fall_maize_sowing_2026_pixels.gpkg", f"{dst}/output/{D}_fall_maize_sowing_2026.gpkg"
    gpd.GeoDataFrame(px, geometry="geometry", crs=4326).to_file(f_px + ".tmp.gpkg", driver="GPKG"); os.replace(f_px + ".tmp.gpkg", f_px)
    poly.to_file(f_poly + ".tmp.gpkg", driver="GPKG"); os.replace(f_poly + ".tmp.gpkg", f_poly)
    shutil.copy2(f"{src}/{D}_fall_maize_2026_pixel_index.tif", f"{dst}/{D}_fall_maize_2026_pixel_index.tif")
    q = f"{dst}/qa"; shutil.rmtree(q, ignore_errors=True); os.makedirs(f"{q}/sowing_fallmaize_2026/ndvi_tiles")
    for f in glob.glob(f"{src}/qa/{D}.*"):
        shutil.copy2(f, q)
    os.symlink(f"../../{D}_fall_maize_sowing_2026_pixels.gpkg", f"{q}/sowing_fallmaize_2026/{D}_pixels.gpkg")
    open(f"{q}/rule.txt", "w").write(f"{MODE} {SOWING_WINDOW[0]}")
    for l in glob.glob(f"{src}/qa/sowing_fallmaize_2026/ndvi_tiles/*.tif"):
        tgt = os.path.realpath(l); assert tgt.startswith(TILES) or tgt.startswith(MAY_TILES), tgt
        nl = f"{q}/sowing_fallmaize_2026/ndvi_tiles/{os.path.basename(l)}"
        os.symlink(os.path.relpath(tgt, os.path.dirname(nl)), nl)
    log(f"{D}: DONE {len(poly):,} polygons, {poly.area_acres.sum():,.0f} acres | {time.time() - t:.0f}s")

if __name__ == "__main__":
    procs = int(sys.argv[1])
    for D in sys.argv[2:]:
        run(D, procs)
