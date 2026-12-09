"""Input folders for the May-extended run: Option D pixels / index / fields, NDVI links → the May VRTs (12 May – 2 Dec)."""
import glob, os, shutil, sys
B = "/home/jovyan/Sowing_Harvest_Scripts/Aoi"
SRC, STAGE, MAY = f"{B}/districts_cropscan", f"{B}/_stage_may", f"{B}/fall_maize_2026_ndvi/may"
for D in sys.argv[1:]:
    s, d = f"{SRC}/{D}/fall_maize_2026", f"{STAGE}/{D}/fall_maize_2026"
    shutil.rmtree(f"{STAGE}/{D}", ignore_errors=True); os.makedirs(f"{d}/qa/sowing_fallmaize_2026/ndvi_tiles")
    for f in (f"{D}_fall_maize_sowing_2026_pixels.gpkg", f"{D}_fall_maize_2026_pixel_index.tif"):
        os.symlink(f"{s}/{f}", f"{d}/{f}")
    for f in glob.glob(f"{s}/qa/{D}.*"):
        shutil.copy2(f, f"{d}/qa/")
    os.symlink(f"../../{D}_fall_maize_sowing_2026_pixels.gpkg", f"{d}/qa/sowing_fallmaize_2026/{D}_pixels.gpkg")
    n = 0
    for l in glob.glob(f"{s}/qa/sowing_fallmaize_2026/ndvi_tiles/*.tif"):
        t = os.path.realpath(l); run, name = t.split("/")[-2], os.path.basename(t)
        v = f"{MAY}/{run}/{name[:-4]}.vrt"; assert os.path.exists(v), v
        os.symlink(v, f"{d}/qa/sowing_fallmaize_2026/ndvi_tiles/{os.path.basename(l)}"); n += 1
    print(D, n, "tiles → May VRT")
