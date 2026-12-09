"""Make every district's sowing + harvest outputs cover EXACTLY  Crop-Scan maize polygons ∩ new (Crop-Scan) district boundary.

Per district (Aoi/districts_cropscan/<D>/fall_maize_2026):
 1. duplicate pixels (same 10 m cell twice, from overlapping old boundaries) → keep one;
 2. every 10 m cell whose centre lies in (maize ∩ district) but has no pixel yet → read its NDVI (same tiles / VRTs),
    sowing with the folder's rule (qa/rule.txt, Option D) and harvest after the same peak (harvest_v2 logic);
    new cells outside every existing field get a new field = the maize polygon piece they lie in;
 3. polygons rebuilt as before (pixel_gpkg.polygons + clean_noise), then CLIPPED to (maize ∩ district); the uncovered
    rest (field edges) takes the attributes of the nearest polygon (noise_fix = 'area_fill');
    area_acres = geometry area (equal-area EPSG:6933) → total = input area exactly;
 4. pixels gpkgs, pixel_index.tif, qa/<D>.shp (+ tile links), harvest_age.parquet rewritten; weeks = month-weeks.
    python fix_area.py <procs> <District> [...]
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import os, sys, glob, time, warnings
import multiprocessing as mp
import numpy as np, pandas as pd, geopandas as gpd, pyogrio, rasterio, shapely
from rasterio import features
from rasterio.windows import from_bounds
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sowing_v2 as v2, harvest_v2 as hv, fall_maize_sowing as fs, fall_maize_harvest_lib as mh
import pixel_gpkg as pg, fall_maize_pipeline as fp, month_weeks as mw

BASE = "/home/jovyan/Sowing_Harvest_Scripts/Aoi"
R = f"{BASE}/districts_cropscan"; NDVI = f"{BASE}/fall_maize_2026_ndvi"
SRC = glob.glob(f"{BASE}/Crop-Scan_Maize_10m_Fall-2026_2026-10-28_Corteva_classification_46_UPDATED/*.shp")[0]
BND = glob.glob(f"{BASE}/Crop-Scan_Maize_10m_Fall-2026_2026-10-28_Corteva_district_boundary/*.shp")[0]
EA, AC, YEAR = "EPSG:6933", 4046.856, 2026
log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
RES = 8.983152905210509e-05                     # 10 m pixel in degrees (all tiles share one global grid)
def key(lon, lat):
    """Grid cell id (column, row on the global 10 m grid) — robust to 6-decimal rounding of stored lon/lat."""
    return np.floor(np.asarray(lon) / RES).astype(np.int64) * 10_000_000 + np.floor(np.asarray(lat) / RES).astype(np.int64)   # centre = k + 0.5 → floor is stable

def region(D):
    """Crop-Scan maize polygons ∩ district D (new boundary), one row per piece, with sid = source row."""
    nb = gpd.read_file(BND)[["name", "geometry"]]; nb["geometry"] = nb.geometry.make_valid()
    g = nb[nb.name.str.strip().str.replace(" ", "_") == D].geometry.union_all()
    s = pyogrio.read_dataframe(SRC, bbox=g.bounds)[["geometry"]]; s["sid"] = s.index.values
    s = s[s.intersects(g)].copy(); s["geometry"] = s.geometry.make_valid().intersection(g)
    s = s[~s.is_empty].explode(index_parts=False)
    return s[s.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)

def tiles_of(d):
    """{link name: VRT path} of the district's qa NDVI links."""
    out = {}
    for l in glob.glob(f"{d}/qa/sowing_fallmaize_2026/ndvi_tiles/*.tif"):
        out[os.path.basename(l)] = os.path.realpath(l)
    return out

def new_cells(reg, have, tiles):
    """Cells (centre in reg) missing from `have` keys: lon, lat, piece index, raw NDVI series per tile."""
    out, seen = [], set(np.asarray(have).tolist())
    for name, path in sorted(tiles.items()):
        with rasterio.open(path) as src:
            b = src.bounds
            sub = reg.cx[b.left:b.right, b.bottom:b.top]
            if not len(sub):
                continue
            win = from_bounds(*sub.total_bounds, transform=src.transform).round_offsets().round_lengths()
            win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            if win.width <= 0 or win.height <= 0:
                continue
            tr = src.window_transform(win)
            lab = features.rasterize([(gm, i + 1) for i, gm in zip(sub.index, sub.geometry)], out_shape=(int(win.height), int(win.width)),
                                     transform=tr, fill=0, dtype="int32", all_touched=False)
            rr, cc = np.nonzero(lab)
            if not rr.size:
                continue
            xs, ys = rasterio.transform.xy(tr, rr, cc)
            lon, lat = np.asarray(xs), np.asarray(ys); k = key(lon, lat)
            new = ~np.isin(k, np.fromiter(seen, dtype=np.int64, count=len(seen))) if seen else np.ones(len(k), bool)
            if not new.any():
                continue
            arr = src.read(window=win).astype("float32")
            dates = pd.to_datetime([dd[5:].replace("_", "-") for dd in src.descriptions]); o = np.argsort(dates.values)
            raw = arr[o][:, rr[new], cc[new]].T
            day = dates[o].values.astype("datetime64[D]").astype(int)
            seen.update(k[new].tolist())
            out.append(dict(lon=lon[new], lat=lat[new], piece=lab[rr[new], cc[new]] - 1, raw=raw, day=day, link=name,
                            res=(abs(src.res[0]), abs(src.res[1]))))
    return out

_PIECES = None
def _clip_chunk(geoms):
    tree = shapely.STRtree(_PIECES); out = []
    for g in geoms:
        idx = tree.query(g, predicate="intersects")
        out.append(shapely.intersection(g, shapely.union_all(_PIECES[idx])) if len(idx) else shapely.Polygon())
    return out

def _clip_local(geoms, reg_union_ea, procs=int(os.environ.get("CLIP_PROCS", "12"))):
    """intersection(each polygon, region) using only the region pieces near it, in parallel (same result, much faster)."""
    global _PIECES
    _PIECES = np.array(list(getattr(reg_union_ea, "geoms", [reg_union_ea])), dtype=object)
    chunks = np.array_split(np.asarray(geoms, dtype=object), max(1, procs * 4))
    with mp.get_context("fork").Pool(procs) as pool:
        res = pool.map(_clip_chunk, [list(c) for c in chunks])
    return np.array([g for r in res for g in r], dtype=object)

def clip_fill(poly, reg_union_ea):
    """Clip every polygon to (maize ∩ district) and MERGE each uncovered edge piece into its nearest polygon
    (same polygon count as before; that polygon keeps its own dates). area_acres = exact geometry area."""
    P = poly.to_crs(EA).reset_index(drop=True).copy()
    geo = _clip_local(P.geometry.values, reg_union_ea)
    geo = np.array([g if g.geom_type in ("Polygon", "MultiPolygon") else
                    shapely.union_all([x for x in getattr(g, "geoms", []) if x.geom_type in ("Polygon", "MultiPolygon")]) for g in geo], dtype=object)
    P["geometry"] = geo
    P = P[~P.geometry.is_empty & P.geometry.notna()].reset_index(drop=True)
    geoms = list(P.geometry.values); tree = shapely.STRtree(geoms)            # remove tiny overlaps: later polygon loses the shared part
    a, b = tree.query(geoms, predicate="overlaps")
    for i, j in sorted({(min(x, y), max(x, y)) for x, y in zip(a, b) if x != y}):
        geoms[j] = shapely.difference(geoms[j], geoms[i])
    P["geometry"] = [g if g.geom_type in ("Polygon", "MultiPolygon") else
                     shapely.union_all([x for x in getattr(g, "geoms", []) if x.geom_type in ("Polygon", "MultiPolygon")]) for g in geoms]
    P = P[~P.geometry.is_empty].reset_index(drop=True)
    rest = shapely.difference(reg_union_ea, shapely.union_all(P.geometry.values))
    F = gpd.GeoDataFrame(geometry=gpd.GeoSeries([rest], crs=EA).explode(index_parts=False).values, crs=EA)
    F = F[F.area > 0]
    if len(F):
        j = gpd.sjoin_nearest(F, P[["geometry"]], how="left")
        j = j[~j.index.duplicated()]
        add = j.groupby("index_right").geometry.apply(lambda s: shapely.union_all(s.values))
        P.loc[add.index, "geometry"] = [shapely.union(P.geometry.iloc[k], add[k]) for k in add.index]
        P.loc[add.index, "noise_fix"] = P.loc[add.index, "noise_fix"].fillna("") .where(P.loc[add.index, "noise_fix"].fillna("") != "", "area_fill")
    geo = shapely.make_valid(P.geometry.values)                               # valid output (no self-intersections)
    P["geometry"] = [g if g.geom_type in ("Polygon", "MultiPolygon") else
                     shapely.union_all([x for x in getattr(g, "geoms", []) if x.geom_type in ("Polygon", "MultiPolygon")]) for g in geo]
    P = P[~P.geometry.is_empty].reset_index(drop=True)
    P["area_acres"] = P.area / AC                     # exact geometry area (no rounding: totals = input)
    return gpd.GeoDataFrame(P, geometry="geometry", crs=EA).to_crs(4326)

def predicted(dates):
    """Label code of the sowing week (predicted_label.xlsx): 233 + (month − 1) × 4 + (month-week − 1); June Week 1 = 253."""
    d = pd.to_datetime(dates, format="%d-%b-%Y")
    w = np.minimum(4, (d.dt.day - 1) // 7 + 1)
    return (233 + (d.dt.month - 1) * 4 + (w - 1)).astype("Int32")

OUT_DIR = os.environ.get("FIX_OUT")                # optional: write the four GPKGs + tif here instead of in place

def outp(path):
    if not OUT_DIR:
        return path
    os.makedirs(OUT_DIR, exist_ok=True); return os.path.join(OUT_DIR, os.path.basename(path))

def write(g, path):
    path = outp(path)
    gpd.GeoDataFrame(g, geometry="geometry", crs=4326).to_file(path + ".tmp.gpkg", driver="GPKG"); os.replace(path + ".tmp.gpkg", path)

def run(D, procs):
    t0 = time.time(); d = f"{R}/{D}/fall_maize_2026"
    p = open(f"{d}/qa/rule.txt").read().split()
    v2.MODE = p[0]; v2.SOWING_WINDOW = (p[1] if len(p) > 1 else "06-01", "09-10")
    reg = region(D); reg_ea = shapely.union_all(reg.to_crs(EA).geometry.values); A_in = reg_ea.area / AC
    sp = pyogrio.read_dataframe(f"{d}/{D}_fall_maize_sowing_2026_pixels.gpkg", use_arrow=True)
    hp = pyogrio.read_dataframe(f"{d}/{D}_fall_maize_harvest_2026_pixels.gpkg", use_arrow=True)
    k = key(sp.lon.values, sp.lat.values); dup = pd.Series(k).duplicated().values
    sp = sp[~dup].reset_index(drop=True); hp = hp[hp.pixel_id.isin(sp.pixel_id)].reset_index(drop=True)
    fields = gpd.read_file(f"{d}/qa/{D}.shp")
    # ---- missing cells
    cells = new_cells(reg, key(sp.lon.values, sp.lat.values), tiles_of(d))
    n_new = sum(len(c["lon"]) for c in cells)
    rows_s, rows_h = [], []
    pid = int(sp.pixel_id.max()) + 1; fid_next = int(fields.field_id.max()) + 1; new_fields = {}
    area1 = float(sp.area_acres.median())
    for c in cells:
        Y = fs.whittaker(c["raw"]) if len(c["raw"]) else c["raw"]
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(c["lon"], c["lat"]), crs=4326)
        inf = gpd.sjoin(pts, fields[["field_id", "geometry"]], how="left", predicate="within"); inf = inf[~inf.index.duplicated()]
        run_ = c["link"].split("__")[0].split("_", 1)[1]
        for j in range(len(c["lon"])):
            f = inf.field_id.iloc[j]
            if pd.isna(f):
                pc = int(c["piece"][j])
                if pc not in new_fields:
                    new_fields[pc] = (fid_next, run_); fid_next += 1
                f = new_fields[pc][0]
            y, r_ = Y[j], c["raw"][j]
            sow, srule = v2.sow_fn(y, c["day"], r_)
            pk, h, code, end = hv.harvest_fn(y, c["day"], r_)
            rx, ry = c["res"]
            geom = shapely.box(c["lon"][j] - rx / 2, c["lat"][j] - ry / 2, c["lon"][j] + rx / 2, c["lat"][j] + ry / 2)
            rows_s.append(dict(field_id=int(f), pixel_id=pid, lon=c["lon"][j], lat=c["lat"][j], area_acres=area1, date_rule=srule,
                               sow=sow, geometry=geom))
            rows_h.append(dict(field_id=int(f), pixel_id=pid, lon=c["lon"][j], lat=c["lat"][j], area_acres=area1, sow=sow,
                               hday=h, code=code, end=end, geometry=geom))
            pid += 1
    if rows_s:
        ns = pd.DataFrame(rows_s); ns["sowing_date"] = fp._days_to_text(ns.sow.values)
        ns["confidence"] = np.where(ns.sowing_date.isna(), None, np.where(ns.date_rule.isin(fs.LOW_CONFIDENCE_RULES), "low", "normal"))
        sp = pd.concat([sp, gpd.GeoDataFrame(ns.drop(columns="sow"), geometry="geometry", crs=4326)], ignore_index=True)
        nh = pd.DataFrame(rows_h); sow = nh.sow.values; hday = nh.hday.values.astype(float); code = nh.code.values.astype(int)
        rule = np.array([hv.RULES.get(c_, "no_data") for c_ in code], dtype=object)
        soon = (code == 1) & ~np.isnan(sow) & (hday < sow + mh.MIN_SOWING_TO_HARVEST_DAYS); rule[soon] = "too_soon_after_sowing"; hday[soon] = np.nan
        rule[np.isnan(sow)] = "no_sowing"; hday[np.isnan(sow)] = np.nan
        st = (rule == "standing") & ~np.isnan(sow)
        age = np.where(~np.isnan(hday), hday - sow, np.where(st, nh.end.values - sow, np.nan))
        nh["sowing_date"] = fp._days_to_text(sow); nh["harvest_date"] = fp._days_to_text(hday); nh["harvest_rule"] = rule
        nh["crop_age_days"] = pd.array(np.where(np.isnan(age), np.nan, np.round(age)), dtype="Float64").astype("Int64")
        nh["age_basis"] = np.where(~np.isnan(hday), "harvest", np.where(st, np.char.add(np.char.add("standing (to ", fp._days_to_text(nh.end.values).astype(str)), ")"), None))
        hp = pd.concat([hp, gpd.GeoDataFrame(nh.drop(columns=["sow", "hday", "code", "end"]), geometry="geometry", crs=4326)], ignore_index=True)
    if new_fields:
        pieces = reg.loc[list(new_fields)]
        nf = gpd.GeoDataFrame({"field_id": [new_fields[i][0] for i in pieces.index], "src_fid": pieces.sid.values,
                               "ndvi_run": [new_fields[i][1] for i in pieces.index]}, geometry=pieces.geometry.values, crs=4326)
        fields = pd.concat([fields, nf], ignore_index=True)
    # ---- pixel columns (month/week) and rewrite
    sp = pg.add_month_week(sp.drop(columns=[c for c in sp if c.startswith("sowing_") and c != "sowing_date"]))
    sp["sowing_week"] = sp.sowing_date.map(mw.label)
    hp = pg.add_month_week(hp.drop(columns=[c for c in hp if (c.startswith("sowing_") and c != "sowing_date") or (c.startswith("harvest_") and c not in ("harvest_date", "harvest_rule"))]))
    hp["sowing_week"] = hp.sowing_date.map(mw.label); hp["harvest_week"] = hp.harvest_date.map(mw.label)
    log(f"{D}: dup removed {int(dup.sum()):,} | new cells {n_new:,} ({len(new_fields)} new fields) | pixels {len(sp):,}")
    # ---- sowing polygons
    b = sp.geometry.iloc[0].bounds; rx, ry = b[2] - b[0], b[3] - b[1]
    light = pd.DataFrame(sp.drop(columns="geometry")); light["rx"], light["ry"] = rx, ry
    ps = fp._polygons(light, "sowing_date", None, False, procs)
    ps["src_fid"] = ps.field_id.map(fields.set_index("field_id").src_fid)
    ps = fp.clean_noise(ps, "sowing", 1.0); ps = ps.drop(columns=[c for c in ("part",) if c in ps])
    ps = clip_fill(ps, reg_ea); ps["sowing_week"] = ps.sowing_date.map(mw.label); ps["predicted"] = predicted(ps.sowing_date)
    # ---- harvest polygons
    light = pd.DataFrame(hp.drop(columns="geometry")); light["rx"], light["ry"] = rx, ry
    ph = fp._polygons(light, "harvest_date", None, False, procs)
    ph["src_fid"] = ph.field_id.map(fields.set_index("field_id").src_fid)
    s_ = pd.to_datetime(ph.sowing_date, format=pg.DATE_FMT); h_ = pd.to_datetime(ph.harvest_date, format=pg.DATE_FMT)
    st = (ph.harvest_rule == "standing") & h_.isna() & s_.notna(); endt = pd.Timestamp(f"{YEAR}-11-30")
    ph["crop_age_days"] = pd.array(np.where(st, (endt - s_).dt.days, (h_ - s_).dt.days), dtype="Float64").astype("Int64")
    ph["age_basis"] = np.where(h_.notna(), "harvest", np.where(st, "standing (to 30-Nov-2026)", None))
    ph = fp.clean_noise(ph, "harvest", 1.0); ph = ph.drop(columns=[c for c in ("part",) if c in ph])
    ph = clip_fill(ph, reg_ea); ph["sowing_week"] = ph.sowing_date.map(mw.label); ph["harvest_week"] = ph.harvest_date.map(mw.label)
    # ---- write
    write(sp, f"{d}/{D}_fall_maize_sowing_2026_pixels.gpkg"); write(hp, f"{d}/{D}_fall_maize_harvest_2026_pixels.gpkg")
    write(ps, f"{d}/output/{D}_fall_maize_sowing_2026.gpkg"); write(ph, f"{d}/output/{D}_fall_maize_harvest_2026.gpkg")
    tif = outp(f"{d}/{D}_fall_maize_2026_pixel_index.tif")
    pg.index_raster(gpd.GeoDataFrame(sp, geometry="geometry", crs=4326), tif + ".tmp.tif"); os.replace(tif + ".tmp.tif", tif)
    if new_fields:
        fields.to_file(outp(f"{d}/qa/{D}.shp"))
    pd.DataFrame({"area_acres": hp.area_acres.values, "rule": hp.harvest_rule.values,
                  "age": hp.crop_age_days.astype("float64").values}).to_parquet(outp(f"{d}/harvest_age.parquet"))
    log(f"{D}: DONE | input {A_in:,.2f} ac | sowing {ps.area_acres.sum():,.2f} ac | harvest {ph.area_acres.sum():,.2f} ac | {time.time() - t0:.0f}s")

if __name__ == "__main__":
    procs = int(sys.argv[1])
    for D in sys.argv[2:]:
        run(D, procs)
