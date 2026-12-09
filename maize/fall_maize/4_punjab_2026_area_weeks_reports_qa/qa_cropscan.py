"""QA for fall maize 2026 SOWING v2 (Crop-Scan districts). Only the v2 district folder is used:
Aoi/districts_cropscan_v2/<D>/fall_maize_2026/{output/…sowing_2026.gpkg, …_pixels.gpkg, …_pixel_index.tif, qa/}
(qa/ links to the NDVI tiles in Aoi/fall_maize_2026_ndvi/jun_dec or /may). Rule per folder (qa/rule.txt); Option D
(plateau start), sowing window 1 Jun – 10 Sep."""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import os
import qc_plots, qc_plotly, sowing_v2 as v2
ROOT = f"{v2.BASE}/districts_cropscan"      # FINAL: Option D (18 districts NDVI from 1 Jun, 5 from 12 May; rule per folder in qa/rule.txt)

OPTION_D = ROOT

MAY = f"{v2.BASE}/districts_cropscan_optionD_may"   # (no longer used: May districts now live in ROOT)      # Option D with NDVI from 12 May (Sheikhupura, Lahore, Gujranwala, Mandi Bahauddin)

def load(dist, root=None):
    D = dist.strip().replace(" ", "_")
    if root is None:
        root = MAY if os.path.exists(f"{MAY}/{D}/fall_maize_2026/qa/{D}.shp") else ROOT
    d = f"{root}/{D}/fall_maize_2026"
    print(f"QA folder: {d}")
    poly = f"{d}/output/{D}_fall_maize_sowing_2026.gpkg"
    ok = sorted(x for x in os.listdir(root) if not x.startswith("_")) if os.path.isdir(root) else []
    assert os.path.exists(poly) and os.path.exists(f"{d}/qa/{D}.shp"), f"'{dist}' nahi mila — districts: {', '.join(ok)}"
    qc = v2.load_qc(f"{d}/qa", D, poly=poly)
    qc.dist = D
    return qc

def point(qc, POINT, field=False):
    fid, k = qc_plots.point_to_pixel(qc, POINT)
    qc_plotly.pixel_view(qc, fid, pixels=[k])
    if field:
        qc_plotly.field_view(qc, fid)

def pixel(qc, PIXEL, field=False):
    fid, k = qc_plots.pixel_id_to_pixel(qc, PIXEL)
    qc_plotly.pixel_view(qc, fid, pixels=[k])
    if field:
        qc_plotly.field_view(qc, fid)
