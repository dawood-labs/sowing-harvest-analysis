"""Repair the few invalid polygons in the final sowing / harvest outputs (make_valid, keep polygonal part); area_acres unchanged
unless the geometry area really changed (reported)."""
import glob, os, sys, warnings
import geopandas as gpd, shapely
warnings.filterwarnings("ignore")
R = "/home/jovyan/Sowing_Harvest_Scripts/Aoi/districts_cropscan"
for f in sorted(glob.glob(f"{R}/*/fall_maize_2026/output/*_fall_maize_*_2026.gpkg")):
    g = gpd.read_file(f); bad = ~g.is_valid
    if not bad.any():
        continue
    before = g[bad].to_crs("EPSG:6933").area.sum() / 4046.856
    fixed = []
    for x in shapely.make_valid(g.geometry[bad].values):
        if x.geom_type not in ("Polygon", "MultiPolygon"):
            x = shapely.union_all([p for p in getattr(x, "geoms", []) if p.geom_type in ("Polygon", "MultiPolygon")])
        fixed.append(x)
    g.loc[bad, "geometry"] = fixed
    after = g[bad].to_crs("EPSG:6933").area.sum() / 4046.856
    g.to_file(f + ".tmp.gpkg", driver="GPKG"); os.replace(f + ".tmp.gpkg", f)
    print(f"{os.path.basename(f)}: {int(bad.sum())} repaired | area of those {before:.4f} → {after:.4f} ac | now valid {gpd.read_file(f).is_valid.all()}")
