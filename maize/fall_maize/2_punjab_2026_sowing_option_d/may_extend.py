"""Add 12 May – 1 Jun 2026 NDVI (4 windows, same 5-day grid: band names = window end 17/22/27 May, 01 Jun) to given NDVI tiles,
without copying the big tiles: a small May-only tile per tile + a VRT = May bands + the existing Jun–Dec bands.

    python may_extend.py <tiles.json: {old_run: [ndvi_grid_N.tif, ...]}> <threads>
Writes Aoi/fall_maize_2026_ndvi/may/<old_run>/{ndvi_grid_N_may.tif, ndvi_grid_N.vrt}
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import json, os, sys, shutil, time, tempfile
from concurrent.futures import ThreadPoolExecutor
from xml.sax.saxutils import escape
import rasterio, shapely
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stac_ndvi

BASE = "/home/jovyan/Sowing_Harvest_Scripts/Aoi"
TILES, MAY = f"{BASE}/fall_maize_2026_ndvi/jun_dec", f"{BASE}/fall_maize_2026_ndvi/may"
START, END = "2026-05-12", "2026-06-01"
log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def vrt(paths_bands, like, out):
    """VRT whose bands are (path, band, description) in order, on the grid of `like`."""
    with rasterio.open(like) as s:
        w, h, tr, crs = s.width, s.height, s.transform, s.crs.to_wkt()
    gt = ", ".join(repr(v) for v in (tr.c, tr.a, tr.b, tr.f, tr.d, tr.e))
    x = [f'<VRTDataset rasterXSize="{w}" rasterYSize="{h}"><SRS>{escape(crs)}</SRS><GeoTransform>{gt}</GeoTransform>']
    for i, (p, b, d) in enumerate(paths_bands, 1):
        x.append(f'<VRTRasterBand dataType="Float32" band="{i}"><Description>{d}</Description>'
                 f'<SimpleSource><SourceFilename relativeToVRT="0">{escape(p)}</SourceFilename><SourceBand>{b}</SourceBand>'
                 f'<SrcRect xOff="0" yOff="0" xSize="{w}" ySize="{h}"/><DstRect xOff="0" yOff="0" xSize="{w}" ySize="{h}"/></SimpleSource></VRTRasterBand>')
    x.append("</VRTDataset>")
    open(out, "w").write("".join(x))

def one(run_tile):
    run, name = run_tile
    src = f"{TILES}/{run}/{name}"; od = f"{MAY}/{run}"; os.makedirs(od, exist_ok=True)
    may = f"{od}/{name[:-4]}_may.tif"; out = f"{od}/{name[:-4]}.vrt"
    if os.path.exists(out):
        return "exists"
    with rasterio.open(src) as s:
        b, res, tr, shape, desc = s.bounds, s.res[0], s.transform, s.shape, s.descriptions
    aoi = shapely.box(b.left + res / 2, b.bottom + res / 2, b.right - res / 2, b.top - res / 2)   # snaps back to this exact tile
    tmp = tempfile.mkdtemp(prefix="may_", dir=od)
    try:
        for attempt in range(3):
            try:
                stac_ndvi.fetch_raw(aoi, START, END, tmp, step=5, tile_deg=0.1, workers=4); break
            except RuntimeError as e:
                log(f"{run}/{name}: {e} — retry {attempt + 1}")
        raws = [f for f in os.listdir(tmp) if f.startswith("sentinel_") and f.endswith(".tif")]
        assert len(raws) == 1, f"{run}/{name}: {len(raws)} raw tiles"
        stac_ndvi.raw_to_ndvi(os.path.join(tmp, raws[0]), may)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with rasterio.open(may) as m:
        assert m.transform.almost_equals(tr) and m.shape == shape, f"{run}/{name}: May grid differs"
        mdesc = m.descriptions
    vrt([(may, i + 1, d) for i, d in enumerate(mdesc)] + [(src, i + 1, d) for i, d in enumerate(desc)], src, out)
    return f"ok {len(mdesc)} May bands"

if __name__ == "__main__":
    need = json.load(open(sys.argv[1])); jobs = [(r, t) for r, ts in need.items() for t in ts]
    log(f"{len(jobs)} tiles")
    with ThreadPoolExecutor(int(sys.argv[2])) as ex:
        for k, r in enumerate(ex.map(one, jobs), 1):
            if k % 10 == 0 or k == len(jobs):
                log(f"{k}/{len(jobs)} {r}")
    log("done")
