"""Re-assign fall maize SOWING results to a new district boundary (by location). Harvest is dropped.

    python resplit_districts.py <new_boundary.shp> <name_col> <out_root> [old_district ...]

Polygons: clipped at the new boundary; each piece keeps its dates; area_acres / n_pixels scaled by the clipped share.
Pixels:   assigned by their centre (lon/lat).
In every new district field_id and pixel_id are renumbered from 0 (the old ids restarted in every old district),
polygons and pixels of the same field get the same new field_id.  The old `part` column is dropped.
Writes, per new district <D> (spaces → _):
  <out_root>/<D>/fall_maize_2026/output/<D>_fall_maize_sowing_2026.gpkg       clean sowing polygons
  <out_root>/<D>/fall_maize_2026/<D>_fall_maize_sowing_2026_pixels.gpkg       pixels
  <out_root>/<D>/fall_maize_2026/<D>_fall_maize_2026_pixel_index.tif          pixel_id raster (QGIS Identify → QA)
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import glob, os, shutil, sys, time, warnings
import geopandas as gpd, pandas as pd, numpy as np, pyogrio
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pixel_gpkg as pg

OLD = "/home/jovyan/Sowing_Harvest_Scripts/Aoi/districts"
bnd, col, root = sys.argv[1], sys.argv[2], sys.argv[3]
only = sys.argv[4:]
log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

nb = gpd.read_file(bnd)[[col, "geometry"]].to_crs(4326)
nb["geometry"] = nb.geometry.make_valid()
nb["D"] = nb[col].str.strip().str.replace(" ", "_")
nb_m = nb.to_crs(32643)
tmp = os.path.join(root, "_tmp_resplit"); shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)

olds = sorted(p.split("/")[-4] for p in glob.glob(f"{OLD}/*/fall_maize_2026/output/*_fall_maize_sowing_2026.gpkg"))
if only:
    olds = [o for o in olds if o in only]

# ---------------------------------------------------------------- 1. split every old district by location
polys = {}
for o in olds:
    t = time.time(); base = f"{OLD}/{o}/fall_maize_2026"
    p = gpd.read_file(f"{base}/output/{o}_fall_maize_sowing_2026.gpkg").to_crs(32643)
    p = p.drop(columns=[c for c in ("part", "old_district") if c in p])
    p["geometry"] = p.geometry.make_valid(); p["_a0"] = p.area; p["_old"] = o
    x = gpd.overlay(p, nb_m[["D", "geometry"]], how="intersection", keep_geom_type=True)
    share = x.area / x._a0
    x["area_acres"] = (x.area_acres * share).round(4)
    if "n_pixels" in x:
        x["n_pixels"] = np.maximum(1, np.round(x.n_pixels * share)).astype(int)
    x = x[x.area_acres >= 0.01].drop(columns="_a0")
    for D, g in x.groupby("D"):
        polys.setdefault(D, []).append(g.drop(columns="D").to_crs(4326))

    px = pyogrio.read_dataframe(f"{base}/{o}_fall_maize_sowing_2026_pixels.gpkg", use_arrow=True)
    pt = gpd.GeoDataFrame(index=px.index, geometry=gpd.points_from_xy(px.lon, px.lat), crs=4326)
    j = gpd.sjoin(pt, nb[["D", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    px["D"] = j.D.reindex(px.index).values; px["_old"] = o
    miss = int(px.D.isna().sum())
    for D, g in px[px.D.notna()].groupby("D"):
        g.drop(columns="D").to_parquet(os.path.join(tmp, f"{D}__{o}.parquet"))
    log(f"{o}: {len(p):,} polygons → {x.D.nunique()} new districts | {len(px):,} pixels ({miss} outside the new boundary) | {time.time() - t:.0f}s")
    del px, pt, j

# ---------------------------------------------------------------- 2. build every new district
summary = []
for D in sorted(set(polys) | {f.split("__")[0] for f in os.listdir(tmp)}):
    t = time.time()
    d = os.path.join(root, D, "fall_maize_2026"); os.makedirs(os.path.join(d, "output"), exist_ok=True)
    f_poly = os.path.join(d, "output", f"{D}_fall_maize_sowing_2026.gpkg")
    f_px = os.path.join(d, f"{D}_fall_maize_sowing_2026_pixels.gpkg")
    f_idx = os.path.join(d, f"{D}_fall_maize_2026_pixel_index.tif")
    g = pd.concat(polys.get(D, []), ignore_index=True) if D in polys else None
    chunks = sorted(glob.glob(os.path.join(tmp, f"{D}__*.parquet")))
    px = pd.concat([gpd.read_parquet(c) for c in chunks], ignore_index=True) if chunks else None
    # new field_id: one per (old district, old field_id), shared by polygons and pixels
    keys = pd.concat([k[["_old", "field_id"]] for k in (g, px) if k is not None]).drop_duplicates().sort_values(["_old", "field_id"])
    fmap = pd.Series(np.arange(len(keys)), index=pd.MultiIndex.from_frame(keys))
    if g is not None:
        g["field_id"] = fmap.reindex(pd.MultiIndex.from_frame(g[["_old", "field_id"]])).values
        g = gpd.GeoDataFrame(g.drop(columns="_old"), geometry="geometry", crs=4326)
        g.to_file(f_poly + ".tmp.gpkg", driver="GPKG"); os.replace(f_poly + ".tmp.gpkg", f_poly)
    if px is not None:
        px["field_id"] = fmap.reindex(pd.MultiIndex.from_frame(px[["_old", "field_id"]])).values
        px = px.drop(columns="_old").sort_values(["field_id", "pixel_id"]).reset_index(drop=True)
        px["pixel_id"] = np.arange(len(px))
        px = gpd.GeoDataFrame(px, geometry="geometry", crs=4326)
        pyogrio.write_dataframe(px, f_px + ".tmp.gpkg", driver="GPKG", use_arrow=True); os.replace(f_px + ".tmp.gpkg", f_px)
        pg.index_raster(px, f_idx + ".tmp.tif"); os.replace(f_idx + ".tmp.tif", f_idx)
    for c in chunks:
        os.remove(c)
    acres = g.area_acres.sum() if g is not None else 0
    summary.append((D, 0 if g is None else len(g), acres, 0 if px is None else len(px)))
    log(f"NEW {D}: {summary[-1][1]:,} polygons, {acres:,.0f} acres, {summary[-1][3]:,} pixels | {time.time() - t:.0f}s")
    del g, px
shutil.rmtree(tmp, ignore_errors=True)
log(f"done: {len(summary)} districts, {sum(s[2] for s in summary):,.0f} acres, {sum(s[3] for s in summary):,} pixels")
