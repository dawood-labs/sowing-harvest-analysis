"""Add the newest NDVI (window 2 – 4 Dec 2026, band ndvi_2026_12_05 = window end like all bands) to every tile the
final districts use, without copying the big tiles:
  fall_maize_2026_ndvi/dec/<run>/ndvi_grid_N_dec.tif          1-band Dec tile (same grid)
  fall_maize_2026_ndvi/full/<run>/ndvi_grid_N.vrt             Jun–Dec bands + Dec band
  fall_maize_2026_ndvi/full_may/<run>/ndvi_grid_N.vrt         May + Jun–Dec + Dec (tiles of the 12-May districts)
then re-links every districts_cropscan/<D>/fall_maize_2026/qa NDVI link to the matching VRT.
    python dec_extend.py <tiles.json {run: [ndvi_grid_N.tif]}> <threads>
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import json, os, sys, glob, shutil, time, tempfile
from concurrent.futures import ThreadPoolExecutor
import rasterio, shapely
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stac_ndvi
from may_extend import vrt

N = "/home/jovyan/Sowing_Harvest_Scripts/Aoi/fall_maize_2026_ndvi"
FINAL = "/home/jovyan/Sowing_Harvest_Scripts/Aoi/districts_cropscan"
START, END = "2026-12-02", "2026-12-05"
log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def bands(p):
    with rasterio.open(p) as s:
        return s.descriptions

def one(run_tile):
    run, name = run_tile
    src = f"{N}/jun_dec/{run}/{name}"; dd = f"{N}/dec/{run}"; os.makedirs(dd, exist_ok=True)
    dec = f"{dd}/{name[:-4]}_dec.tif"
    if not os.path.exists(dec):
        with rasterio.open(src) as s:
            b, res, tr, shape = s.bounds, s.res[0], s.transform, s.shape
        aoi = shapely.box(b.left + res / 2, b.bottom + res / 2, b.right - res / 2, b.top - res / 2)
        tmp = tempfile.mkdtemp(prefix="dec_", dir=dd)
        try:
            for attempt in range(3):
                try:
                    stac_ndvi.fetch_raw(aoi, START, END, tmp, step=5, tile_deg=0.1, workers=4); break
                except RuntimeError as e:
                    log(f"{run}/{name}: {e} — retry {attempt + 1}")
            raws = [f for f in os.listdir(tmp) if f.startswith("sentinel_") and f.endswith(".tif")]
            assert len(raws) == 1, f"{run}/{name}: {len(raws)} raw tiles"
            stac_ndvi.raw_to_ndvi(os.path.join(tmp, raws[0]), dec)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        with rasterio.open(dec) as m:
            assert m.transform.almost_equals(tr) and m.shape == shape, f"{run}/{name}: Dec grid differs"
    jd = [(src, i + 1, d) for i, d in enumerate(bands(src))]
    dc = [(dec, i + 1, d) for i, d in enumerate(bands(dec))]
    os.makedirs(f"{N}/full/{run}", exist_ok=True)
    vrt(jd + dc, src, f"{N}/full/{run}/{name[:-4]}.vrt")
    mv = f"{N}/may/{run}/{name[:-4]}.vrt"
    if os.path.exists(mv):
        mt = f"{N}/may/{run}/{name[:-4]}_may.tif"
        os.makedirs(f"{N}/full_may/{run}", exist_ok=True)
        vrt([(mt, i + 1, d) for i, d in enumerate(bands(mt))] + jd + dc, src, f"{N}/full_may/{run}/{name[:-4]}.vrt")
    return "ok"

def relink():
    n = 0
    for l in glob.glob(f"{FINAL}/*/fall_maize_2026/qa/sowing_fallmaize_2026/ndvi_tiles/*.tif"):
        t = os.path.realpath(l); kind = t.split("/fall_maize_2026_ndvi/")[1].split("/")[0]
        if kind in ("full", "full_may"):
            continue
        run, base = t.split("/")[-2], os.path.basename(t)[:-4]
        new = f"{N}/{'full_may' if kind == 'may' else 'full'}/{run}/{base}.vrt"
        assert os.path.exists(new), new
        os.remove(l); os.symlink(os.path.relpath(new, os.path.dirname(l)), l); n += 1
    log(f"relinked {n} qa links")

if __name__ == "__main__":
    need = json.load(open(sys.argv[1])); jobs = [(r, t) for r, ts in need.items() for t in ts]
    log(f"{len(jobs)} tiles, window {START} – {END}")
    with ThreadPoolExecutor(int(sys.argv[2])) as ex:
        for k, r in enumerate(ex.map(one, jobs), 1):
            if k % 50 == 0 or k == len(jobs):
                log(f"{k}/{len(jobs)} {r}")
    relink()
    log("done")
