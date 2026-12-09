"""Every grain/silage polygon gets a class:
 - polygons whose own pixels had no sowing date (noise_fix='nearest') get sowing_date/_month/_year/_week from the
   nearest polygon that has a sowing date (same rule the noise cleaning used for the harvest attributes);
 - ONLY those rows get a class: age from their own dates (harvest − sowing; standing: 30 Nov − sowing), Silage if < cut-off,
   else Grain; crop_age_days updated for them. Every other polygon keeps its class. predicted: Grain = 17, Silage = 18.
Checks: no polygon without class; every polygon that already had a class keeps it."""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import glob, os, warnings
import numpy as np, pandas as pd, geopandas as gpd
warnings.filterwarnings("ignore")
from add_crop_type import CUTOFF
R = "/home/jovyan/Sowing_Harvest_Scripts/Aoi/districts_cropscan"
SOW = ["sowing_date", "sowing_month", "sowing_year", "sowing_week"]
tot = dict(filled=0, before_null=0, changed=0)
for D, X in CUTOFF.items():
    f = f"{R}/{D}/fall_maize_2026/output/{D}_fall_maize_grain_silage_2026.gpkg"
    g = gpd.read_file(f); old = g.crop_type.copy()
    miss = g.sowing_date.isna()
    if miss.any():
        src = g[~miss][SOW + ["geometry"]].to_crs("EPSG:6933")
        tgt = g[miss][["geometry"]].to_crs("EPSG:6933")
        j = gpd.sjoin_nearest(tgt, src, how="left"); j = j[~j.index.duplicated()]
        for c in SOW:
            g.loc[j.index, c] = j[c].values
    # class ONLY for the rows without one; their age from their own (now complete) dates, like every other polygon
    sow = pd.to_datetime(g.sowing_date, format="%d-%b-%Y"); hv = pd.to_datetime(g.harvest_date, format="%d-%b-%Y")
    age = (hv - sow).dt.days.astype("float64").where(hv.notna(), (pd.Timestamp("2026-11-30") - sow).dt.days.where(g.harvest_rule == "standing"))
    need = old.isna()
    assert age[need].notna().all(), f"{D}: still no age for {int(age[need].isna().sum())}"
    g.loc[need, "crop_age_days"] = age[need].round().astype("int64").values
    g.loc[need, "age_basis"] = np.where(g.harvest_date[need].notna(), "harvest", "standing (to 30-Nov-2026)")
    g.loc[need, "crop_type"] = np.where(age[need] < X, "Silage", "Grain")
    g["predicted"] = pd.array(np.where(g.crop_type == "Grain", 17, 18), dtype="Int32")
    g["crop_cutoff_days"] = pd.array([X] * len(g), dtype="Int32")
    changed = (old.notna() & (old != g.crop_type)).sum()
    assert changed == 0, f"{D}: {changed} existing classes changed"
    assert g.crop_type.notna().all() and g.sowing_date.notna().all()
    g.to_file(f + ".tmp.gpkg", driver="GPKG", layer=os.path.basename(f)[:-5]); os.replace(f + ".tmp.gpkg", f)
    c = gpd.read_file(f)
    assert c.crop_type.notna().all() and c.predicted.notna().all() and len(c) == len(g)
    assert ((c.crop_type == "Grain") == (c.predicted == 17)).all()
    tot["filled"] += int(miss.sum()); tot["before_null"] += int(old.isna().sum())
    print(f"{D}: filled sowing {int(miss.sum())} | had no class {int(old.isna().sum())} → 0 | existing classes changed {changed} | "
          f"Silage {g.area_acres[g.crop_type == 'Silage'].sum() / g.area_acres.sum() * 100:.1f}%")
print(tot)
