"""Cane sowing experiment: OLD (boss 0.35) vs NEW (cane_adaptive) for every pixel of a cane sowing run.

    python cane_adaptive_compare.py <sowing_cane_YEAR work folder> [out folder]

Writes <name>_pixels_adaptive.gpkg (both results per pixel: old_class / old_start_date / cane_class / start_date / change …)
and <name>_polygons_adaptive.gpkg (NEW result as smoothed polygons), and prints the comparison (% acres).
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import glob
import multiprocessing as mp
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

W = os.path.abspath(sys.argv[1])
OUT = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(W, "adaptive_test")
os.makedirs(OUT, exist_ok=True)
os.environ["OUTPUT_ROOT"] = W
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import cane_adaptive as ca
import cane_processing_lib as L
import pixel_gpkg as pg

NAMES = {1: "New Sowing", 2: "Ratoon 1", 3: "Ratoon 2"}
PX_FILE = sorted(glob.glob(os.path.join(W, "*_pixels.gpkg")))[0]
NAME = os.path.basename(PX_FILE).replace("_pixels.gpkg", "")
px = gpd.read_file(PX_FILE)[["field_id", "pixel_id", "lon", "lat", "area_acres", "geometry"]]
GRIDS, SETUP = {}, {}
KEY, GRID = np.full(len(px), -1), np.full(len(px), -1)
for f in sorted(glob.glob(os.path.join(W, "chunks", "grid_*", "data_grid_*.npz"))):
    g = int(os.path.basename(f).split("_")[-1].split(".")[0])
    with rasterio.open(os.path.join(W, "chunks", f"grid_{g}", f"index_grid_{g}.tif")) as s:
        b = s.bounds
        inside = (px.lon >= b.left) & (px.lon <= b.right) & (px.lat >= b.bottom) & (px.lat <= b.top) & (GRID < 0)
        v = np.array([x[0] for x in s.sample(zip(px.lon[inside], px.lat[inside]))]) if inside.any() else np.array([])
    j = np.where(inside)[0]; ok = v >= 0
    KEY[j[ok]] = np.round((v[ok] - g) * 1e6).astype(int); GRID[j[ok]] = g
    npz = np.load(f, allow_pickle=True)
    GRIDS[g] = npz["data"].astype("float32")
    SETUP[g] = ca.Setup(L, ca.age_params(W), L.extract_dates(tuple(npz["dates"])))


def run(j):
    g = GRID[j]
    if g < 0:
        return (np.nan,) * 7
    y = GRIDS[g][KEY[j]]; s = SETUP[g]
    o, n = s.classify(y, adaptive=False), s.classify(y, adaptive=True)
    return (o["cls"], o["start"], o["rule"], n["cls"], n["start"], n["rule"],
            max([v[3] for v in n["valleys"] if v[3] > s.hp["max_val_threshold"] + 1e-6], default=np.nan))


if __name__ == "__main__":
    with mp.Pool(min(8, mp.cpu_count())) as p:
        r = np.array(p.map(run, range(len(px)), chunksize=1000), dtype="float64")
    Dt = lambda a: pg.fmt(pd.to_datetime(pd.Series(a), unit="D")).values
    px["old_class"] = pd.Series(r[:, 0]).map(NAMES).values
    px["old_start_date"] = Dt(r[:, 1]); px["old_date_rule"] = pd.Series(r[:, 2]).map(L.DATE_RULES).values
    px["cane_class"] = pd.Series(r[:, 3]).map(NAMES).values
    px["start_date"] = Dt(r[:, 4]); px["date_rule"] = pd.Series(r[:, 5]).map(L.DATE_RULES).values
    px["start_type"] = np.where(px.start_date.isna(), None, np.where(px.cane_class == "New Sowing", "sowing", "ratoon start"))
    px["class_changed"] = px.old_class != px.cane_class
    px["change"] = np.where(px.class_changed, px.old_class.fillna("—") + " → " + px.cane_class.fillna("—"), "same")
    od, nd = pd.to_datetime(px.old_start_date, format=pg.DATE_FMT), pd.to_datetime(px.start_date, format=pg.DATE_FMT)
    px["start_shift_days"] = (nd - od).dt.days
    px["high_valley_level"] = np.round(r[:, 6], 3)
    px = pg.add_month_week(px)
    f_px = os.path.join(OUT, f"{NAME}_pixels_adaptive.gpkg"); px.to_file(f_px)
    keep = px.drop(columns=[c for c in px.columns if c.startswith("old_")] + ["change", "class_changed", "start_shift_days"])
    poly = pg.polygons(keep, "start_date", cat_col="cane_class")
    f_po = os.path.join(OUT, f"{NAME}_polygons_adaptive.gpkg"); poly.to_file(f_po)
    a = px.area_acres
    print(f_px); print(f_po)
    print(pd.DataFrame({"old %": (a.groupby(px.old_class).sum() / a.sum() * 100).round(1), "new %": (a.groupby(px.cane_class).sum() / a.sum() * 100).round(1)}).to_string())
    print((a.groupby(px.change).sum() / a.sum() * 100).round(2).sort_values(ascending=False).to_string())
    dd = px.start_shift_days.abs()
    print(f"class changed {a[px.class_changed].sum() / a.sum() * 100:.1f}% | date moved > 30 d {a[dd > 30].sum() / a.sum() * 100:.1f}% | "
          f"class or date {a[px.class_changed | (dd > 30)].sum() / a.sum() * 100:.1f}% (acres) | pixels {len(px):,} | polygons {len(poly):,}")
