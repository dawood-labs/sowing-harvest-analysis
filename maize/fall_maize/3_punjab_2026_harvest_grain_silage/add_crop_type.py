"""crop_type (Silage / Grain) in the harvest polygons, with each district's own cut-off (boss, Dec 2026).
Crop age: harvested = harvest − sowing; standing (not harvested by 30 Nov) = 30 Nov − sowing.
Silage = crop age < cut-off; Grain = crop age >= cut-off.  Also writes crop_cutoff_days (the cut-off used).
    python add_crop_type.py [District ...]     (default: all districts)
"""
import glob, os, warnings
import numpy as np, pandas as pd, geopandas as gpd
warnings.filterwarnings("ignore")
R = "/home/jovyan/Sowing_Harvest_Scripts/Aoi/districts_cropscan"
STANDING_TO = pd.Timestamp("2026-11-30")
CUTOFF = {"Vehari": 100, "Lodhran": 100, "Sahiwal": 100, "Pakpattan": 100, "Bahawalpur": 100, "Khanewal": 95, "Multan": 95,
          "Okara": 100, "Faisalabad": 100, "Bahawalnagar": 100, "Toba_Tek_Singh": 100, "Kasur": 95, "Chiniot": 95,
          "Muzaffargarh": 100, "Jhang": 95, "Sheikhupura": 90, "Lahore": 100, "Nankana_Sahib": 95, "Sargodha": 95,
          "Gujranwala": 90, "Mandi_Bahauddin": 90, "Rahim_Yar_Khan": 100, "Jhelum": 95}

def age(g):
    sow = pd.to_datetime(g.sowing_date, format="%d-%b-%Y"); hv = pd.to_datetime(g.harvest_date, format="%d-%b-%Y")
    a = (hv - sow).dt.days.astype("float64")
    return a.where(hv.notna(), (STANDING_TO - sow).dt.days.where(g.harvest_rule == "standing"))

if __name__ == "__main__":
    import sys
    only = sys.argv[1:]
    for D, X in CUTOFF.items():
        if only and D not in only:
            continue
        f = f"{R}/{D}/fall_maize_2026/output/{D}_fall_maize_grain_silage_2026.gpkg"
        g = gpd.read_file(f); a = age(g)
        g["crop_type"] = np.where(a.isna(), None, np.where(a < X, "Silage", "Grain"))
        g["crop_cutoff_days"] = pd.array([X] * len(g), dtype="Int32")
        g.to_file(f + ".tmp.gpkg", driver="GPKG"); os.replace(f + ".tmp.gpkg", f)
        A = g.area_acres.sum(); s = g.area_acres[g.crop_type == "Silage"].sum(); gr = g.area_acres[g.crop_type == "Grain"].sum()
        print(f"{D}: cut-off {X} d | Silage {s / A * 100:.1f}% | Grain {gr / A * 100:.1f}% | no age {(A - s - gr) / A * 100:.2f}%")
