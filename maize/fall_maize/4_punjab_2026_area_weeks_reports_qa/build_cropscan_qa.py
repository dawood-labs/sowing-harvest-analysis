"""Make every new (Crop-Scan boundary) district self-contained for QA:

  <root>/<D>/fall_maize_2026/qa/<D>.shp                                fields, row i = new field_id i (old field clipped to D)
  <root>/<D>/fall_maize_2026/qa/sowing_fallmaize_2026/<D>_pixels.gpkg  → symlink to ../../<D>_fall_maize_sowing_2026_pixels.gpkg
  <root>/<D>/fall_maize_2026/qa/sowing_fallmaize_2026/ndvi_tiles/*.tif → symlinks to <root>/_ndvi_tiles/<old>/ndvi_grid_*.tif
NDVI tiles are MOVED from the old work folders to <root>/_ndvi_tiles/<old>/ (same disk: no copy).
The new field_id is rebuilt exactly as in resplit_districts.py (sorted (old district, old field_id) keys of the
clipped polygons >= 0.01 ac and the pixels that fall in D).

    python build_cropscan_qa.py <new_boundary.shp> <name_col> <root>
"""
import glob, os, shutil, sys, time, warnings
import geopandas as gpd, pandas as pd, numpy as np, pyogrio, rasterio, shapely
warnings.filterwarnings("ignore")
BASE = "/home/jovyan/Sowing_Harvest_Scripts"
OLD, WORK = f"{BASE}/Aoi/districts", f"{BASE}/sowing_work"
bnd, col, root = sys.argv[1:4]
log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

nb = gpd.read_file(bnd)[[col, "geometry"]].to_crs(4326)
nb["geometry"] = nb.geometry.make_valid(); nb["D"] = nb[col].str.strip().str.replace(" ", "_")
nb_m = nb.to_crs(32643); geomD = dict(zip(nb.D, nb.geometry))
olds = sorted(p.split("/")[-4] for p in glob.glob(f"{OLD}/*/fall_maize_2026/output/*_fall_maize_sowing_2026.gpkg"))

keys = {}            # D -> list of DataFrames (_old, field_id)
part = {}            # old -> part folder
for o in olds:
    t = time.time()
    p = gpd.read_file(f"{OLD}/{o}/fall_maize_2026/output/{o}_fall_maize_sowing_2026.gpkg").to_crs(32643)
    p = p.drop(columns=[c for c in ("part", "old_district") if c in p])
    p["geometry"] = p.geometry.make_valid(); p["_a0"] = p.area; p["_old"] = o
    x = gpd.overlay(p, nb_m[["D", "geometry"]], how="intersection", keep_geom_type=True)
    x["area_acres"] = (x.area_acres * x.area / x._a0).round(4)
    x = x[x.area_acres >= 0.01]
    for D, g in x.groupby("D"):
        keys.setdefault(D, []).append(g[["_old", "field_id"]])
    px = pyogrio.read_dataframe(f"{OLD}/{o}/fall_maize_2026/{o}_fall_maize_sowing_2026_pixels.gpkg",
                                columns=["field_id", "lon", "lat"], read_geometry=False, use_arrow=True)
    pt = gpd.GeoDataFrame(index=px.index, geometry=gpd.points_from_xy(px.lon, px.lat), crs=4326)
    j = gpd.sjoin(pt, nb[["D", "geometry"]], how="left", predicate="within"); j = j[~j.index.duplicated()]
    px["D"] = j.D.reindex(px.index).values; px["_old"] = o
    for D, g in px[px.D.notna()].groupby("D"):
        keys.setdefault(D, []).append(g[["_old", "field_id"]].drop_duplicates())
    part[o] = next(d for d in os.listdir(f"{WORK}/fall_maize_2026_{o}/parts") if d.lower() == o.lower())
    log(f"keys {o} ({time.time() - t:.0f}s)")

# ---- move NDVI tiles once
tiles = {}
for o in olds:
    src = f"{WORK}/fall_maize_2026_{o}/parts/{part[o]}/sowing_fallmaize_2026/ndvi_tiles"
    dst = f"{root}/_ndvi_tiles/{o}"; os.makedirs(dst, exist_ok=True)
    if os.path.isdir(src):
        for f in glob.glob(f"{src}/*.tif"):
            os.replace(f, os.path.join(dst, os.path.basename(f)))
    tiles[o] = sorted(glob.glob(f"{dst}/*.tif"))
log("NDVI tiles moved: " + ", ".join(f"{o} {len(v)}" for o, v in tiles.items()))
bounds = {t: shapely.box(*rasterio.open(t).bounds) for v in tiles.values() for t in v}

# ---- old fields (row number = old field_id)
fields_old = {o: gpd.read_file(f"{WORK}/fall_maize_2026_{o}/parts/{part[o]}/{part[o]}.shp").to_crs(4326) for o in olds}

for D in sorted(keys):
    k = pd.concat(keys[D]).drop_duplicates().sort_values(["_old", "field_id"]).reset_index(drop=True)
    rows = []
    for o, g in k.groupby("_old", sort=False):
        f = fields_old[o].iloc[g.field_id.values]
        rows.append(gpd.GeoDataFrame({"src_fid": f["src_fid"].values if "src_fid" in f else -1, "ndvi_run": o}, geometry=f.geometry.values, crs=4326))
    fl = pd.concat(rows, ignore_index=True)
    def _poly(g):                                                    # keep only the polygon part of the clip
        if g is None or g.is_empty: return None
        if g.geom_type in ("Polygon", "MultiPolygon"): return g
        parts = [p for p in getattr(g, "geoms", []) if p.geom_type in ("Polygon", "MultiPolygon")]
        return shapely.unary_union(parts) if parts else None
    clipped = [_poly(g) for g in fl.geometry.make_valid().intersection(geomD[D])]
    fl["geometry"] = [c if c is not None else o for c, o in zip(clipped, fl.geometry.make_valid())]
    fl["geometry"] = [g if g.geom_type in ("Polygon", "MultiPolygon") else shapely.unary_union([p for p in getattr(g, "geoms", [g]) if p.geom_type in ("Polygon", "MultiPolygon")]) for g in fl.geometry]
    fl.insert(0, "field_id", np.arange(len(fl)))
    q = f"{root}/{D}/fall_maize_2026/qa"; shutil.rmtree(q, ignore_errors=True)
    sw = f"{q}/sowing_fallmaize_2026"; os.makedirs(f"{sw}/ndvi_tiles")
    gpd.GeoDataFrame(fl, geometry="geometry", crs=4326).to_file(f"{q}/{D}.shp")
    os.symlink(f"../../{D}_fall_maize_sowing_2026_pixels.gpkg", f"{sw}/{D}_pixels.gpkg")
    ext = shapely.box(*fl.total_bounds)
    n = 0
    for o in sorted(tiles, key=lambda o: (o == "Pakpattan", o)):      # Pakpattan (NDVI to 23-Nov) last
        for t in tiles[o]:
            if bounds[t].intersects(ext) and fl.intersects(bounds[t]).any():
                pre = "2" if o == "Pakpattan" else "1"
                os.symlink(os.path.relpath(t, f"{sw}/ndvi_tiles"), f"{sw}/ndvi_tiles/{pre}_{o}__{os.path.basename(t)}"); n += 1
    log(f"QA {D}: {len(fl):,} fields, {n} NDVI tiles")
log("done")
