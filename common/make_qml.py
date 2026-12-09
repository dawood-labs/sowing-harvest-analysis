"""QGIS styles (.qml next to each raster, same name → QGIS loads it automatically) for the sowing/harvest rasters.

    python make_qml.py <folder>        # every run folder under it (sowing_<crop>_<YEAR> / harvest_<crop>_<YEAR>)

ndvi_tiles / ndvi_extra  → NDVI colours (red = bare, green = crop) on the band of the crop's key date
s2_raw / s2_raw_extra    → false colour (NIR, red, red): crops = red/pink, bare soil = grey/blue
cane class / start date / start rule, rice sowing / harvest date rasters → classes with labels (dates by month)
"""
import glob, json, os, re, sys
import pandas as pd
import rasterio

HEAD = "<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n<qgis version=\"3.28\" styleCategories=\"AllStyleCategories\">\n <pipe>\n"
TAIL = "  <brightnesscontrast brightness=\"0\" contrast=\"0\" gamma=\"1\"/>\n  <huesaturation saturation=\"0\" grayscaleMode=\"0\" colorizeOn=\"0\" invertColors=\"0\"/>\n  <rasterresampler maxOversampling=\"2\"/>\n </pipe>\n <blendMode>0</blendMode>\n</qgis>\n"
NDVI_RAMP = [(-0.1, "#8c510a", "≤ -0.1 water"), (0.1, "#bf812d", "0.1 bare soil"), (0.2, "#dfc27d", "0.2"), (0.3, "#f6e8c3", "0.3"),
             (0.4, "#c7eae5", "0.4"), (0.5, "#a6d96a", "0.5"), (0.6, "#66bd63", "0.6"), (0.7, "#1a9850", "0.7"), (0.85, "#006837", "≥ 0.85 dense crop")]
# key date per run type (MM-DD, year offset) → band shown first (any band can be chosen in Symbology)
KEY_DATE = {("cane", "sowing"): ("12-31", 0), ("cane", "harvest"): ("01-31", 1), ("rice", "sowing"): ("09-30", 0),
            ("rice", "harvest"): ("11-15", 0), ("maize", "sowing"): ("04-20", 0), ("maize", "harvest"): ("06-15", 0)}
MONTH_COLORS = ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725",
                "#fdae61", "#f46d43", "#d73027", "#a50026", "#7f0000", "#4d0000", "#999999", "#666666", "#333333", "#000000"]


def write(path, renderer):
    with open(os.path.splitext(path)[0] + ".qml", "w") as f:
        f.write(HEAD + renderer + TAIL)
    print("  ", os.path.basename(os.path.splitext(path)[0] + ".qml"))


def band_for(path, mmdd, yoff):
    with rasterio.open(path) as s:
        d = [re.findall(r"(\d{4})_(\d{2})_(\d{2})", x or "") for x in s.descriptions]
    dates = [pd.Timestamp("-".join(x[0])) if x else None for x in d]
    years = sorted({t.year for t in dates if t is not None})
    target = pd.Timestamp(f"{years[0] + yoff if yoff else years[-1]}-{mmdd}")
    ok = [(abs((t - target).days), k) for k, t in enumerate(dates) if t is not None]
    return min(ok)[1] + 1, dates


def ndvi(path, crop, stage):
    b, dates = band_for(path, *KEY_DATE[(crop, stage)])
    items = "\n".join(f'       <item value="{v}" label="{l}" color="{c}" alpha="255"/>' for v, c, l in NDVI_RAMP)
    write(path, f'''  <rasterrenderer type="singlebandpseudocolor" band="{b}" opacity="1" alphaBand="-1" classificationMin="-0.1" classificationMax="0.85" nodataColor="">
   <rastershader>
    <colorrampshader colorRampType="INTERPOLATED" classificationMode="1" clip="0" minimumValue="-0.1" maximumValue="0.85" labelPrecision="2">
{items}
    </colorrampshader>
   </rastershader>
  </rasterrenderer>
''')
    return dates[b - 1]


def s2(path, day):
    with rasterio.open(path) as s:
        d = list(s.descriptions)
    tag = f"{day:%Y_%m_%d}" if day is not None else None
    reds = [k for k, x in enumerate(d) if x and x.startswith("red_")]
    r = next((k for k in reds if tag and d[k].endswith(tag)), reds[len(reds) // 2])
    n = d.index("nir_" + d[r][4:])
    ce = lambda tag_, b, mx: f"   <{tag_}><minValue>0</minValue><maxValue>{mx}</maxValue><algorithm>StretchToMinimumMaximum</algorithm></{tag_}>\n"
    write(path, f'''  <rasterrenderer type="multibandcolor" redBand="{n + 1}" greenBand="{r + 1}" blueBand="{r + 1}" opacity="1" alphaBand="-1">
{ce("redContrastEnhancement", n + 1, 4500)}{ce("greenContrastEnhancement", r + 1, 2500)}{ce("blueContrastEnhancement", r + 1, 2500)}  </rasterrenderer>
''')


def paletted(path, entries, nodata="#00000000"):
    items = "\n".join(f'    <paletteEntry value="{v}" color="{c}" alpha="255" label="{l}"/>' for v, c, l in entries)
    write(path, f'''  <rasterrenderer type="paletted" band="1" opacity="1" alphaBand="-1" nodataColor="">
   <colorPalette>
{items}
   </colorPalette>
  </rasterrenderer>
''')


def date_classes(path, to_date, codes=(), lo=None, hi=None):
    """Discrete classes per month. to_date(value) → Timestamp; codes = [(value, colour, label)] for negative codes."""
    with rasterio.open(path) as s:
        a = s.read(1); nod = s.nodata
    v = a[(a != nod) & (a > 0)] if nod is not None else a[a > 0]
    lo, hi = (int(v.min()), int(v.max())) if lo is None else (lo, hi)
    days = pd.Series(range(lo, hi + 1)); dts = days.map(to_date)
    items = [f'       <item value="{c}" label="{l}" color="{col}" alpha="255"/>' for c, col, l in codes]
    months = dts.dt.to_period("M")
    order = sorted(months.unique(), key=lambda m: days[months == m].min())       # ascending pixel value
    for k, m in enumerate(order):
        top = int(days[months == m].max())
        items.append(f'       <item value="{top}" label="{m.strftime("%b-%Y")}" color="{MONTH_COLORS[k % len(MONTH_COLORS)]}" alpha="255"/>')
    write(path, f'''  <rasterrenderer type="singlebandpseudocolor" band="1" opacity="1" alphaBand="-1" classificationMin="{min([lo] + [c for c, _, _ in codes])}" classificationMax="{hi}" nodataColor="">
   <rastershader>
    <colorrampshader colorRampType="DISCRETE" classificationMode="1" clip="1" minimumValue="{min([lo] + [c for c, _, _ in codes])}" maximumValue="{hi}">
''' + "\n".join(items) + '''
    </colorrampshader>
   </rastershader>
  </rasterrenderer>
''')


def run_folder(w):
    m = re.match(r"(sowing|harvest)_(cane|rice|maize)_(\d{4})$", os.path.basename(w))
    if not m:
        return
    stage, crop, year = m.group(1), m.group(2), int(m.group(3))
    print(w)
    day = None
    for t in sorted(glob.glob(f"{w}/ndvi_tiles/*.tif")) + sorted(glob.glob(f"{w}/ndvi_extra/*.tif")):
        day = ndvi(t, crop, stage)
    for t in sorted(glob.glob(f"{w}/s2_raw/*.tif")) + sorted(glob.glob(f"{w}/s2_raw_extra/*.tif")):
        s2(t, day)
    out = f"{w}/outputs"
    cfg = json.load(open(f"{out}/execution_metrics.json"))["machine_info"]["pipeline_config"] if os.path.exists(f"{out}/execution_metrics.json") else {}
    if crop == "cane" and stage == "sowing":
        for t in glob.glob(f"{out}/mosaic_cane_age_*.tif"):
            paletted(t, [(1, "#2ca02c", "New Sowing"), (2, "#ff7f0e", "Ratoon 1"), (3, "#d62728", "Ratoon 2")])
        cut = pd.Timestamp(cfg["age_params"]["cutoff_date_str"])
        for t in glob.glob(f"{out}/start_days_*.tif"):              # value = days before the cutoff
            date_classes(t, lambda d: cut - pd.Timedelta(days=d))
        for t in glob.glob(f"{out}/start_rule.tif"):
            paletted(t, [(1, "#1f77b4", "offset (sowing)"), (2, "#9467bd", "bare_start (sowing)"), (3, "#ff7f0e", "ratoon_trough"),
                         (4, "#7f7f7f", "filled_nearest"), (5, "#d62728", "latest_dip")])
    if crop == "rice":
        p = cfg.get("sowing_params") or cfg.get("phenology_params")
        s0 = pd.Timestamp(p["season_start_date"])
        codes = [(-5, "#bdbdbd", "-5 rise too short"), (-4, "#969696", "-4 trough too high"), (-3, "#737373", "-3 no peak"), (-2, "#525252", "-2 not rice")]
        for t in glob.glob(f"{out}/mosaic_{stage}_*.tif"):         # value = days since season start
            date_classes(t, lambda d: s0 + pd.Timedelta(days=d), codes)


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    for w in sorted(glob.glob(os.path.join(root, "**", "*_20[0-9][0-9]"), recursive=True)):
        if os.path.isdir(w):
            run_folder(w)
