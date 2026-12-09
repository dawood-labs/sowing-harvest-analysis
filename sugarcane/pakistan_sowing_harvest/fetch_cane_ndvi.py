"""Download the cane NDVI (farmdar.sentinel / STAC) for one AOI from a terminal — exactly what sowing_cane_final Steps 3–5 do,
into the same folders, so the notebook later finds the tiles and skips the download.

    python fetch_cane_ndvi.py <fields .gpkg/.shp> <YEAR> <CUTOFF YYYY-MM-DD> [workers]

Work folder: <fields folder>/sowing_cane_<YEAR>/  (s2_raw/ raw red+NIR, ndvi_tiles/ NDVI). Finished tiles are skipped,
so the command can be stopped and started again at any time.
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import os
import sys
import time
from datetime import date, timedelta

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import geopandas as gpd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import stac_ndvi

AOI_PATH, YEAR, CUTOFF = os.path.abspath(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 4
NAME = os.path.splitext(os.path.basename(AOI_PATH))[0]
WORK = os.path.join(os.path.dirname(AOI_PATH), f"sowing_cane_{YEAR}")
AOI_DIR, RAW, NDVI = os.path.join(WORK, "aoi"), os.path.join(WORK, "s2_raw"), os.path.join(WORK, "ndvi_tiles")
COPY = os.path.join(AOI_DIR, f"{NAME}.shp")
START = (date.fromisoformat(CUTOFF) - timedelta(days=1374)).isoformat()      # 3.75 years (275 five-day windows), as the notebook
for d in (WORK, AOI_DIR, RAW, NDVI):
    os.makedirs(d, exist_ok=True)

if not os.path.exists(COPY):                                                  # same AOI copy as notebook Step 3
    a = gpd.read_file(AOI_PATH)
    a = a[a.geometry.notna() & ~a.geometry.is_empty]
    a.to_crs("EPSG:4326").to_file(COPY)
aoi = gpd.read_file(COPY)
print(f"{NAME}: {len(aoi):,} fields | NDVI {START} → {CUTOFF} | {WORKERS} workers | → {WORK}", flush=True)

# ---- live progress: one line every PROGRESS_SEC seconds (done / downloading / total tiles) ----
import glob, threading
sys.path.insert(0, stac_ndvi.SENTINEL_LIB_DIR)
import sentinel
import shapely
GEOM = shapely.GeometryCollection(list(aoi.geometry.make_valid()))   # no union: same tiles, much faster for 20k+ fields
TOTAL = len(sentinel._build_tiles(sentinel._load_aoi_geometry(GEOM), 0.05, 10 * sentinel._DEG_PER_M))
PROGRESS_SEC = 60
_stop = threading.Event()


def _progress():
    while not _stop.wait(PROGRESS_SEC):
        done = len([f for f in glob.glob(os.path.join(RAW, "sentinel_*_tile_*.tif"))])
        busy = len(glob.glob(os.path.join(RAW, "*.tmp")))
        m = (time.time() - t0) / 60
        eta = f" | ~{(TOTAL - done) * m / done / 60:.1f} h left" if done else ""
        print(f"[{time.strftime('%H:%M')}] tiles done {done}/{TOTAL} ({done / TOTAL * 100:.0f}%) | writing now {busy} | {m:.0f} min{eta}", flush=True)


print(f"total download tiles: {TOTAL}", flush=True)
t0 = time.time()
threading.Thread(target=_progress, daemon=True).start()
stac_ndvi.fetch_raw(GEOM, START, CUTOFF, RAW, step=5, tile_deg=0.05, workers=WORKERS)   # notebook Step 4
_stop.set()
print("download finished — converting to NDVI …", flush=True)
stac_ndvi.to_ndvi_tiles(RAW, NDVI)                                                                                        # notebook Step 5
print(f"✅ {NAME} done in {(time.time() - t0) / 60:.0f} min → {NDVI}", flush=True)
