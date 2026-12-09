"""QC plots for the 6 final notebooks — the same graphs in every QA notebook and in the boss report.

    qc = load(crop, stage, YEAR, AOI_PATH)      # crop: cane | rice | maize, stage: sowing | harvest
    field_view(qc, i)                           # all pixels of field i + median + pixel-date histogram
    pixel_view(qc, i, n=4)                      # n pixels of field i with every rule step marked
    overview(qc)                                # date histogram + field map

i = row index in the final GPKG (QGIS fid − 1).  AOI_PATH / YEAR = the same values as the main notebook.
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import glob
import importlib
import json
import os
import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import shapely
from matplotlib.lines import Line2D
from rasterio import features
from rasterio.windows import from_bounds

warnings.filterwarnings("ignore")
T = lambda d: pd.Timestamp(int(d), unit="D")          # day number (days since 1970) → Timestamp
CLASS_COLORS = {"New Sowing": "#2ca02c", "Ratoon 1": "#ff7f0e", "Ratoon 2": "#d62728"}


def _work(aoi_path, year, crop, stage):
    """Work folders as in the main notebooks (harvest input may be the sowing GPKG)."""
    d = os.path.dirname(os.path.abspath(aoi_path))
    while os.path.basename(d) == "outputs" or os.path.basename(d).startswith(f"sowing_{crop}_"):
        d = os.path.dirname(d)
    return d, os.path.join(d, f"sowing_{crop}_{year}"), os.path.join(d, f"harvest_{crop}_{year}")


def _date_col(s):
    return pd.to_datetime(s, format="%d-%b-%Y", errors="coerce").fillna(pd.to_datetime(s, errors="coerce"))


# ------------------------------------------------------------------ data access
def _setup_pixels(self, work, aoi_path, date_col, rule):
    """Pixel GPKG of the run (one row per pixel, its own date) + the fields file (only for the field outlines)."""
    found = [GPKG_OVERRIDE] if GPKG_OVERRIDE else sorted(glob.glob(os.path.join(work, "*_pixels.gpkg")))
    assert found, f"no *_pixels.gpkg in {work} — run the main notebook first (pixel version)"
    self.gpkg = found[0]
    px = gpd.read_file(self.gpkg, ignore_geometry=True, use_arrow=True)
    px["_date"] = pd.to_datetime(px[date_col], format="%d-%b-%Y", errors="coerce")
    px["_rule"] = rule(px).astype(str)
    if "sowing_date" in px and date_col != "sowing_date":
        px["_sow"] = pd.to_datetime(px["sowing_date"], format="%d-%b-%Y", errors="coerce")
    self.px = px
    poly = self.gpkg.replace("_pixels.gpkg", "_polygons.gpkg")       # smoothed polygons (the map output), if made
    self.poly = gpd.read_file(poly, use_arrow=True) if os.path.exists(poly) else None
    if self.poly is not None:
        self.poly["_date"] = pd.to_datetime(self.poly[date_col], format="%d-%b-%Y", errors="coerce")
    fields_file = aoi_path
    if "pixel_id" in gpd.read_file(aoi_path, rows=1).columns:     # a pixel GPKG was given → the fields copy of the run
        fields_file = sorted(glob.glob(os.path.join(os.path.dirname(self.gpkg), "aoi", "*.shp")))[0]
    self.fields = gpd.read_file(fields_file, use_arrow=True)
    self.fields["date"] = pd.NaT; self.fields["rule"] = ""
    # per-field summary of the pixel dates (shown in titles; NOT a field date)
    g = px.groupby("field_id")._date
    self.field_px = pd.DataFrame({"n": px.groupby("field_id").size(), "dated": g.count(), "first": g.min(), "last": g.max()})



class _TileQC:
    """Crops whose QC reads the NDVI tiles directly (maize sowing/harvest, cane harvest)."""
    def _tile_setup(self, tile_dir):
        self.tiles = sorted(glob.glob(os.path.join(tile_dir, "*.tif")))
        assert self.tiles, f"no NDVI tiles in {tile_dir} — run the main notebook first"
        self.bounds = {t: rasterio.open(t).bounds for t in self.tiles}
        self.f4326 = self.fields.to_crs(4326)

    def pixels(self, i):
        """Smoothed NDVI [n_pix, n_t], raw NDVI, dates, day numbers of field i (tile with the biggest overlap)."""
        from shapely.geometry import box
        g = self.f4326.geometry[i]
        best = max(self.tiles, key=lambda t: g.intersection(box(*self.bounds[t])).area)
        xy = getattr(self, "_xy", None)                  # a QC point / pixel was asked for: read the tile that contains it
        if xy is not None:                               # (a field across two tiles: the pixel may not be in the biggest-overlap tile)
            hit = [t for t in self.tiles if self.bounds[t].left <= xy[0] <= self.bounds[t].right and self.bounds[t].bottom <= xy[1] <= self.bounds[t].top
                   and g.intersects(box(*self.bounds[t]))]
            if hit:
                best = hit[0]
        with rasterio.open(best) as src:
            win = from_bounds(*g.bounds, transform=src.transform).round_offsets().round_lengths()
            win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            arr, desc, tr = src.read(window=win).astype("float32"), src.descriptions, src.window_transform(win)
        m = features.rasterize([(g, 1)], out_shape=arr.shape[1:], transform=tr, fill=0, dtype="uint8", all_touched=False).astype(bool)
        if not m.any():
            m = features.rasterize([(g, 1)], out_shape=arr.shape[1:], transform=tr, fill=0, dtype="uint8", all_touched=True).astype(bool)
        dates = pd.to_datetime([d[5:].replace("_", "-") for d in desc]); o = np.argsort(dates.values)
        raw = arr[o][:, m].T; dates = dates[o]
        rr, cc = np.nonzero(m); self.last_xy = (*rasterio.transform.xy(tr, rr, cc), src.crs)
        return self.lib.whittaker(raw), raw, dates, dates.values.astype("datetime64[D]").astype(int)


class _ChunkQC:
    """Crops whose QC reads the pipeline's own grid chunks (cane sowing, rice sowing, rice harvest)."""
    def _chunk_setup(self, work, result_name):
        os.environ["OUTPUT_ROOT"] = work
        self.qa_dir = os.path.join(work, "temp", "qa"); os.makedirs(self.qa_dir, exist_ok=True)
        self.grids = self.lib.list_ndvi_tiles(os.path.join(work, "ndvi_tiles")).grid_id.astype(int).tolist()
        self.result_name, self._cache = result_name, {}
        self.params = json.load(open(os.path.join(work, "outputs", "execution_metrics.json")))["machine_info"]["pipeline_config"]

    def _grid(self, g):
        if g not in self._cache:
            f = {"npz": f"data_grid_{g}.npz", "idx": f"index_grid_{g}.tif", "res": self.result_name.format(g=g)}
            for v in f.values():
                self.lib.load_output(f"chunks/grid_{g}/{v}", os.path.join(self.qa_dir, v))
            npz = np.load(os.path.join(self.qa_dir, f["npz"]), allow_pickle=True)
            with rasterio.open(os.path.join(self.qa_dir, f["idx"])) as s:
                idx, tr, crs, b = s.read(1), s.transform, s.crs, s.bounds
            with rasterio.open(os.path.join(self.qa_dir, f["res"])) as s:
                res = s.read(1)
            self._cache[g] = dict(curves=npz["data"], dates=self.parse_dates(npz["dates"]), idx=idx, tr=tr, crs=crs, bounds=b, res=res)
        return self._cache[g]

    def pixels(self, i):
        """Smoothed NDVI [n_pix, n_t], None, dates, day numbers, pixel result values of field i."""
        from shapely.geometry import box
        best, area = None, 0
        for g in self.grids:
            with rasterio.open(os.path.join(self.work, "ndvi_tiles", f"ndvi_grid_{g}.tif")) as s:
                geom = self.fields.to_crs(s.crs).geometry[i]; a = geom.intersection(box(*s.bounds)).area
            if a > area:
                best, area = g, a
        G = self._grid(best)
        geom = self.fields.to_crs(G["crs"]).geometry[i]
        m = features.rasterize([(geom, 1)], out_shape=G["idx"].shape, transform=G["tr"], fill=0, dtype="uint8").astype(bool)
        m &= G["idx"] >= 0
        k = np.round((G["idx"][m] - best) * 1_000_000).astype(int)
        rr, cc = np.nonzero(m); self.last_xy = (*rasterio.transform.xy(G["tr"], rr, cc), G["crs"])
        dates = G["dates"]
        return G["curves"][k].astype("float32"), None, dates, dates.values.astype("datetime64[D]").astype(int), G["res"][m]


# ------------------------------------------------------------------ the 6 notebooks
class MaizeSowing(_TileQC):
    title, label = "Maize sowing", "sowing"

    def __init__(self, year, aoi_path):
        base, sw, _ = _work(aoi_path, year, "maize", "sowing")
        name = os.path.splitext(os.path.basename(aoi_path))[0]
        import maize_sowing as lib
        self.lib, self.year = importlib.reload(lib), year
        _setup_pixels(self, sw, aoi_path, "sowing_date", lambda p: p.date_rule)
        self._tile_setup(os.path.join(sw, "ndvi_tiles"))
        self.xlim = (pd.Timestamp(f"{year - 1}-12-01"), pd.Timestamp(f"{year}-07-20"))

    def pixel_info(self, y, dates, day):
        e = self.lib.explain_pixel(y, day, self.year)
        return dict(date=T(e["sow"]) if not np.isnan(e["sow"]) else None, rule=self.lib.RULES[e["rule"]], e=e)

    def draw(self, ax, y, dates, day, info):
        L, e = self.lib, info["e"]
        ax.axvspan(pd.Timestamp(f"{self.year}-{L.PEAK_WINDOW[0]}"), pd.Timestamp(f"{self.year}-{L.PEAK_WINDOW[1]}"), color="gold", alpha=0.12)
        ax.axhline(L.TROUGH_MAX_NDVI, color="gray", ls=":", lw=0.8)
        if e["peak"] is not None:
            ax.scatter(dates[e["peak"]], y[e["peak"]], marker="^", color="red", s=60, zorder=5)
        if e["trough"] is not None:
            ax.scatter(dates[e["trough"]], y[e["trough"]], marker="o", color="blue", s=40, zorder=5)
            if e["offset"]:
                off = dates[e["trough"]] - pd.Timedelta(days=e["offset"])
                ax.annotate("", xy=(off, y[e["trough"]]), xytext=(dates[e["trough"]], y[e["trough"]]),
                            arrowprops=dict(arrowstyle="->", color="blue", lw=1))
                ax.text(off, y[e["trough"]] + 0.05, f"−{e['offset']} d", color="blue", fontsize=7)
        if e["bare"] is not None:
            ax.scatter(dates[e["bare"]], y[e["bare"]], marker="s", color="purple", s=40, zorder=5)
        return [Line2D([], [], marker="^", ls="", color="red", label="peak"), Line2D([], [], marker="o", ls="", color="blue", label="green-up (15 %)"),
                Line2D([], [], marker="s", ls="", color="purple", label="lowest point (valley_min)")]


class MaizeHarvest(MaizeSowing):
    title, label = "Maize harvest", "harvest"

    def __init__(self, year, aoi_path):
        base, sw, hw = _work(aoi_path, year, "maize", "harvest")
        name = os.path.splitext(os.path.basename(aoi_path))[0]
        import maize_harvest_lib as lib
        self.lib, self.year = importlib.reload(lib), year
        _setup_pixels(self, hw, aoi_path, "harvest_date", lambda p: p.crop_type.where(p.harvest_rule == "ok", p.harvest_rule))
        self._tile_setup(os.path.join(hw, "ndvi_tiles") if glob.glob(os.path.join(hw, "ndvi_tiles", "*.tif")) else os.path.join(sw, "ndvi_tiles"))
        self.xlim = (pd.Timestamp(f"{year - 1}-12-01"), pd.Timestamp(f"{year}-08-31"))

    def pixel_info(self, y, dates, day):
        h, r = self.lib.harvest_pixel(y, day, self.year)
        e = self.lib.explain_pixel(y, day, self.year)
        sil = bool(r > 0 and self.lib.is_silage(y, day, self.year, h))
        if r > 0 and e["rule"] > 0 and h < e["sow"] + self.lib.MIN_SOWING_TO_HARVEST_DAYS:      # same check as the main notebooks / pipeline
            return dict(date=None, rule="too_soon_after_sowing", e=e, sow=T(e["sow"]),
                        why=[f"harvest {T(h):%d-%b-%Y} is only {int(h - e['sow'])} d after sowing (needs ≥ {self.lib.MIN_SOWING_TO_HARVEST_DAYS} d) → no harvest date"])
        if not getattr(self.lib, "WITH_CROP_TYPE", True):                                     # autumn: Silage / Grain switched off
            return dict(date=T(h) if r > 0 else None, rule="ok" if r > 0 else self.lib.HARVEST_RULES[r], e=e,
                        sow=T(e["sow"]) if not np.isnan(e["sow"]) else None,
                        why=([f"crop age {int(h - e['sow'])} d (harvest − sowing)"] if r > 0 and e["rule"] > 0 else
                             [f"standing: crop age {int(day[-1] - e['sow'])} d (to the last image {T(day[-1]):%d-%b-%Y})"] if r == -5 and e["rule"] > 0 else None))
        return dict(date=T(h) if r > 0 else None, rule=("Silage" if sil else "Grain") if r > 0 else self.lib.HARVEST_RULES[r], e=e,
                    sow=T(e["sow"]) if not np.isnan(e["sow"]) else None, why=self.silage_why(y, day, h) if r > 0 else None)

    def silage_why(self, y, day, h):
        """The two silage checks of is_silage, with this pixel's numbers (for the QC box)."""
        L = self.lib
        w0 = np.datetime64(f"{self.year}-{L.PEAK_WINDOW[0]}").astype(int); w1 = np.datetime64(f"{self.year}-{L.PEAK_WINDOW[1]}").astype(int)
        win = np.where((day >= w0) & (day <= w1))[0]; pk = win[np.nanargmax(y[win])]
        after = y[(day > h) & (day <= h + 30)]
        amp = (y[pk] - np.nanmin(after)) if after.size else np.nan
        dd, lim_d, lim_l = int(h - day[pk]), L.SILAGE_MAX_DAYS_AFTER_PEAK, L.SILAGE_MAX_PRE_LOSS
        lines = [f"<b>Silage / Grain check</b> — peak {T(day[pk]):%d-%b-%Y} (NDVI {y[pk]:.2f}) → harvest {T(h):%d-%b-%Y}",
                 f"1. harvest {dd} d after the peak (Silage needs ≤ {lim_d} d) {'✔' if dd <= lim_d else '✖'}"]
        if not (amp > 0.1):
            lines.append(f"2. drop after harvest only {amp:.2f} (needs > 0.10) ✖")
            return lines + ["→ <b>Grain</b>"]
        pre = (y[pk] - np.interp(h - 10, day, y)) / amp
        lines.append(f"2. 10 d before harvest NDVI {np.interp(h - 10, day, y):.2f}: {pre * 100:.0f} % of the drop ({amp:.2f}) already lost {'✔' if pre < lim_l else '✖'}")
        lines.append(f"&nbsp;&nbsp;&nbsp;&nbsp;(Silage needs < {lim_l * 100:.0f} % = still green at the cut)")
        sil = dd <= lim_d and pre < lim_l
        return lines + ["→ <b>Silage</b>: cut green soon after the peak" if sil else
                        "→ <b>Grain</b>: " + ("harvested long after the peak" if dd > lim_d else "the crop was already drying before the harvest")]

    def draw(self, ax, y, dates, day, info):
        h = super().draw(ax, y, dates, day, info)
        e = info["e"]
        if e["peak"] is not None:
            ax.axvspan(dates[e["peak"]], dates[e["peak"]] + pd.Timedelta(days=self.lib.HARVEST_SEARCH_WINDOW), color="red", alpha=0.07)
        if info["sow"] is not None:
            ax.axvline(info["sow"], color="green", ls="--", lw=1.2)
        return h + [Line2D([], [], color="green", ls="--", label="pixel sowing")]


class CaneHarvest(_TileQC):
    title, label = "Cane harvest", "harvest"

    def __init__(self, year, aoi_path):
        base, sw, hw = _work(aoi_path, year, "cane", "harvest")
        import cane_harvest_lib as lib
        self.lib, self.year = importlib.reload(lib), year
        _setup_pixels(self, hw, aoi_path, "harvest_date", lambda p: p.harvest_status)
        self._tile_setup(os.path.join(hw, "ndvi_tiles"))
        self.s0 = np.datetime64(f"{year}-{lib.HARVEST_SEASON_START}").astype("datetime64[D]").astype(int)
        self.s1 = np.datetime64(f"{year + 1}-{lib.HARVEST_SEASON_END}").astype("datetime64[D]").astype(int)
        self.xlim = (pd.Timestamp(f"{year - 1}-09-01"), pd.Timestamp(f"{year + 1}-03-31"))

    def pixel_info(self, y, dates, day):
        h, s = self.lib.harvest_pixel(y, day, self.s0, self.s1)
        return dict(date=T(h) if not np.isnan(h) else None, rule=s)

    def draw(self, ax, y, dates, day, info):
        ax.axvspan(T(self.s0), T(self.s1), color="gold", alpha=0.12)
        ax.axhline(self.lib.MATURE_MIN_NDVI, color="orange", ls=":", lw=1)
        ax.axhline(self.lib.HARVESTED_MAX_NDVI, color="royalblue", ls=":", lw=1)
        return [Line2D([], [], color="orange", ls=":", label=f"mature ≥ {self.lib.MATURE_MIN_NDVI}"),
                Line2D([], [], color="royalblue", ls=":", label=f"harvested ≤ {self.lib.HARVESTED_MAX_NDVI}")]


class CaneSowing(_ChunkQC):
    title, label = "Cane sowing / ratoon start", "start"
    parse_dates = None

    def __init__(self, year, aoi_path):
        base, sw, _ = _work(aoi_path, year, "cane", "sowing")
        self.work, self.year = sw, year
        os.environ["OUTPUT_ROOT"] = sw
        import cane_processing_lib as lib
        self.lib = importlib.reload(lib)
        self.parse_dates = lambda d: pd.to_datetime(self.lib.extract_dates(tuple(d)))
        self._chunk_setup(sw, "sowing_grid_{g}_final.tif")
        _setup_pixels(self, sw, aoi_path, "start_date", lambda p: p.cane_class)
        self.ap = self.params["age_params"]; self.cut = pd.Timestamp(self.ap["cutoff_date_str"])
        self.names = {v: k for k, v in self.lib.CLASS_MAP.items()}
        self.xlim = (None, None)

    def pixel_info(self, y, dates, day, res=None):
        sd = self.lib.start_date_for_curve(y, dates, self.ap)
        cls = self.names.get(int(res), "?") if res is not None else self.names.get(sd["class"], "?")
        return dict(date=sd["date"], rule=cls, sd=sd)

    def draw(self, ax, y, dates, day, info):
        ap, sd = self.ap, info["sd"]
        ev = self.lib.extract_paired_features(y, dates, self.cut, ap["rate_threshold"], ap["max_val_threshold"], ap["min_distance"],
                                              intra_crop_window_days=ap["intra_crop_window_days"], intra_crop_min_drop=ap["intra_crop_min_drop"])
        for e in ev:
            rise = "Rise" in e[3]
            ax.scatter(e[0], e[2], marker="^" if rise else "v", s=50, zorder=5, edgecolors="green" if rise else "brown",
                       facecolors=("green" if "Intra" in e[3] else "none") if rise else "brown")
        if sd["trough"] is not None:
            ax.axvline(sd["trough"], color="#1f77b4", lw=0.9, alpha=0.6)
        ax.axvline(self.cut - pd.Timedelta(days=ap["exclusion_days"]), color="gray", ls=":", lw=1)
        ax.axvline(self.cut, color="gray", ls="--", lw=1)
        return [Line2D([], [], marker="^", ls="", color="green", markerfacecolor="none", label="rise"),
                Line2D([], [], marker="v", ls="", color="brown", label="dip (harvest)"),
                Line2D([], [], color="#1f77b4", label="trough"), Line2D([], [], color="gray", ls="--", label="cutoff")]


class RiceSowing(_ChunkQC):
    title, label = "Rice sowing", "sowing"
    lib_name, result_name, stage_dir = "rice_processing_lib", "sowing_grid_{g}_final.tif", "sowing"

    def __init__(self, year, aoi_path):
        base, sw, hw = _work(aoi_path, year, "rice", self.stage_dir)
        self.year = year
        self.work = sw if self.stage_dir == "sowing" else hw
        os.environ["OUTPUT_ROOT"] = self.work
        self.lib = importlib.reload(importlib.import_module(self.lib_name))
        self.parse_dates = lambda d: pd.to_datetime(["-".join(x.split("_")[1:4]) for x in d])
        self._chunk_setup(self.work, self.result_name)
        _setup_pixels(self, self.work, aoi_path, f"{self.stage_dir}_date", lambda p: p[f"{'date' if self.stage_dir == 'sowing' else 'harvest'}_rule"])
        self.p = self.params["sowing_params"] if "sowing_params" in self.params else self.params["phenology_params"]
        self.s0 = pd.Timestamp(self.p["season_start_date"])
        self.xlim = (pd.Timestamp(f"{year}-05-15"), pd.Timestamp(f"{year}-12-31"))

    def _peak(self, y, dates):
        pm = np.where((dates > pd.Timestamp(self.p["peak_threshold_date"])) & (dates <= pd.Timestamp(self.p["peak_end_date"])))[0]
        return pm[np.nanargmax(y[pm])]

    def pixel_info(self, y, dates, day, res=None):
        ok = res is not None and res >= 0
        return dict(date=self.s0 + pd.Timedelta(days=int(res)) if ok else None, rule="ok" if ok else {-2: "not rice (low)", -3: "no peak"}.get(int(res), str(res)))

    def draw(self, ax, y, dates, day, info):
        p = self.p
        ax.axvspan(pd.Timestamp(p["peak_threshold_date"]), pd.Timestamp(p["peak_end_date"]), color="gold", alpha=0.12)
        ax.axhline(p["outlier_ndvi_ceiling"], color="gray", ls=":", lw=0.8)
        pk = self._peak(y, dates)
        ax.scatter(dates[pk], y[pk], marker="^", color="red", s=60, zorder=5)
        h = [Line2D([], [], marker="^", ls="", color="red", label="peak")]
        if "greenup_fraction" in p:                          # green-up point of the sowing rule
            v = pk
            while v > 0 and day[pk] - day[v - 1] <= p["max_days_trough_to_peak"] and y[v - 1] <= y[v] + p["valley_noise"]:
                v -= 1
            b = np.arange(v, pk + 1); lo = np.nanmin(y[b])
            g = b[np.where(y[b] <= lo + p["greenup_fraction"] * (y[pk] - lo))[0][-1]]
            ax.scatter(dates[g], y[g], marker="o", color="blue", s=40, zorder=5)
            ax.annotate("", xy=(dates[g] - pd.Timedelta(days=p["sowing_offset_days"]), y[g]), xytext=(dates[g], y[g]),
                        arrowprops=dict(arrowstyle="->", color="blue", lw=1))
            h.append(Line2D([], [], marker="o", ls="", color="blue", label=f"green-up (−{p['sowing_offset_days']} d)"))
        return h


class RiceHarvest(RiceSowing):
    title, label = "Rice harvest", "harvest"
    lib_name, result_name, stage_dir = "rice_harvest_lib", "harvest_grid_{g}_final.tif", "harvest"

    def __init__(self, year, aoi_path):
        super().__init__(year, aoi_path)
        self.xlim = (pd.Timestamp(f"{year}-05-15"), pd.Timestamp(f"{year}-12-31"))

    def draw(self, ax, y, dates, day, info):
        h = super().draw(ax, y, dates, day, info)
        pk = self._peak(y, dates)
        ax.axvspan(dates[pk], dates[pk] + pd.Timedelta(days=self.p["harvest_search_window"]), color="red", alpha=0.07)
        return h + [Line2D([], [], color="red", lw=6, alpha=0.2, label="harvest search window")]


class FallMaizeSowing(MaizeSowing):
    """Autumn (kharif) maize: folders sowing_fallmaize_<YEAR>/, lib fall_maize_sowing.py (written by sowing_fall_maize_final)."""
    title = "Autumn maize sowing"

    def __init__(self, year, aoi_path):
        base, sw, _ = _work(aoi_path, year, "fallmaize", "sowing")
        import fall_maize_sowing as lib
        self.lib, self.year = importlib.reload(lib), year
        _setup_pixels(self, sw, aoi_path, "sowing_date", lambda p: p.date_rule)
        self._tile_setup(os.path.join(sw, "ndvi_tiles"))
        self.xlim = (pd.Timestamp(f"{year}-06-01"), pd.Timestamp(f"{year}-11-20"))


class FallMaizeHarvest(MaizeHarvest):
    """Autumn (kharif) maize: folders harvest_fallmaize_<YEAR>/, lib fall_maize_harvest_lib.py (written by harvest_fall_maize_final)."""
    title = "Autumn maize harvest"

    def __init__(self, year, aoi_path):
        base, sw, hw = _work(aoi_path, year, "fallmaize", "harvest")
        import fall_maize_harvest_lib as lib
        self.lib, self.year = importlib.reload(lib), year
        _setup_pixels(self, hw, aoi_path, "harvest_date",
                      lambda p: p.crop_type.where(p.harvest_rule == "ok", p.harvest_rule) if "crop_type" in p else p.harvest_rule)
        self._tile_setup(os.path.join(hw, "ndvi_tiles") if glob.glob(os.path.join(hw, "ndvi_tiles", "*.tif")) else os.path.join(sw, "ndvi_tiles"))
        self.xlim = (pd.Timestamp(f"{year}-06-01"), pd.Timestamp(f"{year}-12-31"))


QC = {("maize", "sowing"): MaizeSowing, ("maize", "harvest"): MaizeHarvest,
      ("fallmaize", "sowing"): FallMaizeSowing, ("fallmaize", "harvest"): FallMaizeHarvest, ("cane", "sowing"): CaneSowing,
      ("cane", "harvest"): CaneHarvest, ("rice", "sowing"): RiceSowing, ("rice", "harvest"): RiceHarvest}


GPKG_OVERRIDE = None     # set by load(..., gpkg=) to QC a test pixel GPKG instead of the run's own (its _polygons.gpkg next to it)


def load(crop, stage, year, aoi_path, gpkg=None, poly=None):
    """poly = polygons file shown as "Polygon date (map)" (e.g. the delivered clean polygons); default: <pixels>_polygons.gpkg."""
    global GPKG_OVERRIDE
    GPKG_OVERRIDE = gpkg
    try:
        qc = QC[(crop, stage)](year, aoi_path)
    finally:
        GPKG_OVERRIDE = None
    if poly:
        qc.poly = gpd.read_file(poly, use_arrow=True)
        qc.poly["_date"] = pd.to_datetime(qc.poly[f"{stage}_date"], format="%d-%b-%Y", errors="coerce")
    qc.crop, qc.stage = ("maize" if crop == "fallmaize" else crop), stage      # autumn maize plots exactly like maize
    print(f"{qc.title} {year} | {len(qc.px):,} pixels in {qc.px.field_id.nunique():,} fields | {qc.gpkg}")
    return qc


# ------------------------------------------------------------------ plots
def _field(qc, i, only=None):
    """Curves + per-pixel info of field i. only = pixel numbers to fill (pixel view); None = all pixels (field view)."""
    out = qc.pixels(i)
    Y, raw, dates, day = out[:4]
    res = out[4] if len(out) > 4 else [None] * len(Y)
    ks = range(len(Y)) if only is None else [k for k in only if 0 <= k < len(Y)]
    info = [dict(date=None, rule="") for _ in range(len(Y))]
    for k in ks:
        info[k] = qc.pixel_info(Y[k], dates, day) if res[k] is None else qc.pixel_info(Y[k], dates, day, res[k])
    p = qc.px[qc.px.field_id == i]
    x, y_, crs = qc.last_xy
    ks = list(ks)
    if ks:
        c = gpd.GeoSeries(gpd.points_from_xy(np.asarray(x)[ks], np.asarray(y_)[ks]), crs=crs).to_crs(4326)
    pp = qc.poly[qc.poly.field_id == i] if qc.poly is not None else None
    for n, k in enumerate(ks):
        if not len(p):
            info[k].update(date=None, rule="not in pixel GPKG"); continue
        j = int(np.argmin((p.lon.values - c.x.iloc[n]) ** 2 + (p.lat.values - c.y.iloc[n]) ** 2))
        row = p.iloc[j]
        info[k]["date"] = row._date if pd.notna(row._date) else None
        info[k]["rule"] = row._rule
        info[k]["pixel_id"] = int(row.pixel_id)
        if pp is not None:                                              # smoothed polygon that contains this pixel
            hit = pp[pp.contains(shapely.geometry.Point(row.lon, row.lat))] if len(pp) else pp
            info[k]["poly_date"] = hit._date.iloc[0] if len(hit) and pd.notna(hit._date.iloc[0]) else None
        if "_sow" in p:
            info[k]["sow"] = row._sow if pd.notna(row._sow) else None
    return Y, raw, dates, day, info


def _gt(qc, f):
    """Ground-truth sowing date (column date_str of the GT shapefiles) — sowing notebooks only."""
    if qc.stage != "sowing" or "date_str" not in f or pd.isna(f.get("date_str")):
        return None
    gt = pd.to_datetime(f.date_str, errors="coerce")
    return None if pd.isna(gt) else gt


def _fdate(v):
    return "—" if pd.isna(v) else f"{v:%d-%b-%Y}"


def _ftitle(qc, i):
    f = qc.fields.loc[i]
    t = f"{qc.title} | field {i} (QGIS fid {i + 1}) | field {qc.label} {_fdate(f.date)}"
    if f.get("rule", "") not in ("", None):
        t += f" [{f.rule}]"
    if "sow" in f and pd.notna(f.sow):
        t += f" | sowing {_fdate(f.sow)}"
    gt = _gt(qc, f)
    if gt is not None and pd.notna(f.date):
        t += f" | GT {gt:%d-%b-%Y} → diff {(f.date - gt).days:+d} d"
    return t


def field_view(qc, i, save=None):
    """Left: every pixel curve (thin) + field median (thick) + field date. Right: the pixel dates (field date = majority)."""
    Y, raw, dates, day, info = _field(qc, i)
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 3.6), gridspec_kw={"width_ratios": [3, 1.2]})
    a.plot(dates, Y.T, color="green", alpha=max(0.05, min(0.4, 6 / max(len(Y), 1))), lw=0.8)
    a.plot(dates, np.nanmedian(Y, axis=0), color="black", lw=2.2)
    f = qc.fields.loc[i]
    if pd.notna(f.date):
        a.axvline(f.date, color="red", ls="--", lw=1.8)
    if "sow" in f and pd.notna(f.sow):
        a.axvline(f.sow, color="green", ls="--", lw=1.4)
    gt = _gt(qc, f)
    if gt is not None:
        a.axvline(gt, color="blue", ls="-.", lw=1.6)
    a.set_ylim(-0.05, 1); a.set_xlim(*qc.xlim); a.set_ylabel("NDVI")
    a.legend(handles=[Line2D([], [], color="green", alpha=0.5, label=f"{len(Y)} pixels (smoothed)"), Line2D([], [], color="black", lw=2, label="field median"),
                      Line2D([], [], color="red", ls="--", label=f"field {qc.label}")]
             + ([Line2D([], [], color="green", ls="--", label="field sowing")] if "sow" in f and pd.notna(f.sow) else [])
             + ([Line2D([], [], color="blue", ls="-.", label="GT")] if gt is not None else []),
             loc="upper left", fontsize=7.5, framealpha=0.9)
    a.set_title(_ftitle(qc, i), fontsize=9, loc="left")
    pdates = pd.Series([x["date"] for x in info]).dropna()
    if len(pdates):
        vc = pd.to_datetime(pdates).dt.normalize().value_counts().sort_index()
        far = 0
        if pd.notna(f.date):                                   # long tails (old cane cycles) → show ±60 days around the field date
            near = (vc.index - f.date.normalize()).days.to_series().abs().values <= 60
            far, vc = int(vc[~near].sum()), vc[near]
        gap = getattr(qc.lib, "MIN_SOWING_TO_HARVEST_DAYS", None) if qc.crop == "maize" and qc.stage == "harvest" else None
        cut = f.sow + pd.Timedelta(days=gap) if gap and "sow" in f and pd.notna(f.sow) else None   # maize: pixels before this are not counted
        col = ["red" if pd.notna(f.date) and d == f.date.normalize() else ("#dddddd" if cut is not None and d < cut else "gray") for d in vc.index]
        b.bar(vc.index, vc.values, width=4, color=col, edgecolor=["#999999" if c == "#dddddd" else c for c in col])
        if cut is not None and (vc.index < cut).any():
            b.text(0.02, 0.97, f"light = < {gap} d after sowing\n(not counted)", transform=b.transAxes, fontsize=7, va="top")
        import matplotlib.dates as mdates
        b.set_xlim(vc.index.min() - pd.Timedelta(days=10), vc.index.max() + pd.Timedelta(days=10))
        b.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b")); b.set_ylabel("pixels")
        b.tick_params(axis="x", rotation=40, labelsize=7)
    rules = pd.Series([x["rule"] for x in info]).value_counts()
    extra = f" | {far} pixels > 60 d away" if len(pdates) and far else ""
    b.set_title(f"pixel {qc.label} dates (red = majority = field date)\n" + ", ".join(f"{k} {v}" for k, v in rules.items()) + extra, fontsize=8)
    plt.tight_layout()
    if save: fig.savefig(save, dpi=110); plt.close(fig)
    else: plt.show()


def pixel_view(qc, i, n=4, seed=0, pixels=None, save=None):
    """n random pixels (or the given pixel numbers) of field i: smoothed (line) + raw (dots) NDVI, every rule step, pixel date (purple) and field date (black)."""
    Y, raw, dates, day, info = _field(qc, i)
    rng = np.random.default_rng(seed)
    ok = [k for k in range(len(Y)) if not np.isnan(Y[k]).all()]
    pick = [k for k in pixels if k in ok] if pixels else sorted(rng.choice(ok, min(n, len(ok)), replace=False))
    fig, axes = plt.subplots(len(pick), 1, figsize=(15, 2.5 * len(pick)), squeeze=False)
    f = qc.fields.loc[i]
    for ax, k in zip(axes[:, 0], pick):
        y, x = Y[k], info[k]
        color = CLASS_COLORS.get(x["rule"], "green")
        if raw is not None:
            ax.scatter(dates, raw[k], s=6, color="gray", alpha=0.6)
        ax.plot(dates, y, color=color, lw=1.6)
        h = qc.draw(ax, y, dates, day, x)
        if x["date"] is not None:
            ax.axvline(x["date"], color="purple", ls="--", lw=1.6)
        if pd.notna(f.date):
            ax.axvline(f.date, color="black", ls=":", lw=1.4)
        ax.set_ylim(-0.05, 1); ax.set_xlim(*qc.xlim)
        ax.set_title(f"field {i} pixel {k} | pixel {qc.label} {_fdate(x['date'])} [{x['rule']}] | field {qc.label} {_fdate(f.date)}", fontsize=8.5, loc="left")
        ax.legend(handles=h + [Line2D([], [], color="purple", ls="--", label=f"pixel {qc.label}"), Line2D([], [], color="black", ls=":", label=f"field {qc.label}")],
                  loc="upper left", fontsize=7, framealpha=0.9, ncol=2)
    plt.tight_layout()
    if save: fig.savefig(save, dpi=110); plt.close(fig)
    else: plt.show()


def overview(qc, save=None):
    """Pixel dates per 5 days (acres) and a map of the pixels coloured by month — from the pixel GPKG."""
    d = qc.px
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.6))
    x = d[d._date.notna()]
    if len(x):
        a.hist(x._date, bins=pd.date_range(x._date.min().floor("D") - pd.Timedelta(days=5), x._date.max() + pd.Timedelta(days=10), freq="5D"),
               weights=x.area_acres, color="seagreen")
    a.set_title(f"{qc.title}: acres per 5 days ({len(x):,} of {len(d):,} pixels dated)", fontsize=10); a.tick_params(axis="x", rotation=30)
    m = d._date.dt.strftime("%Y-%m").fillna("no date")
    for k, (mo, g) in enumerate(sorted(m.groupby(m).groups.items())):
        b.scatter(d.lon[g], d.lat[g], s=0.3, color="lightgrey" if mo == "no date" else plt.cm.viridis(k / max(1, m.nunique() - 1)), label=mo)
    b.legend(markerscale=20, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1)); b.set_aspect("equal"); b.set_axis_off()
    b.set_title("pixel month", fontsize=10)
    plt.tight_layout()
    if save: fig.savefig(save, dpi=110); plt.close(fig)
    else: plt.show()


def pixel_table(qc, i):
    """Pixel number → pixel date and rule for field i (use these numbers in pixel_view(..., pixels=[...]))."""
    Y, raw, dates, day, info = _field(qc, i)
    t = pd.DataFrame({"pixel": range(len(Y)), f"pixel_{qc.label}": [_fdate(x["date"]) if x["date"] is not None else "—" for x in info],
                      "rule": [x["rule"] for x in info]})
    t["gpkg_pixel_id"] = [x.get("pixel_id") for x in info]
    return t


def pixel_id_to_pixel(qc, pixel_id):
    """pixel number (pixel GPKG column / <name>_pixel_index.tif in QGIS) → (field row i, pixel number), as point_to_pixel."""
    r = qc.px[qc.px.pixel_id == int(pixel_id)]
    if r.empty:
        raise ValueError(f"pixel_id {pixel_id} is not in {os.path.basename(qc.gpkg)}")
    return point_to_pixel(qc, (float(r.lon.iloc[0]), float(r.lat.iloc[0])))


def point_to_pixel(qc, point, crs="EPSG:4326"):
    """QGIS point → (field row i, pixel number). point = "lon,lat" text (QGIS: right-click → Copy Coordinate → WGS 84) or (x, y)."""
    from shapely.geometry import Point
    x, y = [float(v) for v in point.replace(" ", "").split(",")[:2]] if isinstance(point, str) else point
    p = gpd.GeoSeries([Point(x, y)], crs=crs)
    def nearest_pixel(x, y):                                  # the pixel square that contains the point (pixel GPKG)
        q = gpd.GeoSeries([Point(x, y)], crs=crs).to_crs(4326).iloc[0]
        d2 = (qc.px.lon.values - q.x) ** 2 + (qc.px.lat.values - q.y) ** 2
        j = int(np.argmin(d2))
        return (int(qc.px.field_id.values[j]) if np.sqrt(d2[j]) < 9e-5 else None), q
    i, q = nearest_pixel(x, y)
    if i is None and crs == "EPSG:4326":                      # lat,lon pasted the other way round
        i, q2 = nearest_pixel(y, x)
        if i is not None:
            x, y, q = y, x, q2
    if i is None:
        f = qc.fields.to_crs(32600 + int((q.x + 180) // 6) + 1)
        dd = f.distance(gpd.GeoSeries([q], crs=4326).to_crs(f.crs).iloc[0])
        raise ValueError(f"point {x}, {y} is not on any pixel of {os.path.basename(qc.gpkg)} — nearest field_id {dd.idxmin()} is {dd.min():.0f} m away "
                         "(QGIS: right-click → Copy Coordinate → WGS 84)")
    p = gpd.GeoSeries([Point(x, y)], crs=crs)
    q4326 = p.to_crs(4326).iloc[0]
    qc._xy = (q4326.x, q4326.y)                                  # pixels() reads the tile that contains this point
    qc.pixels(i)
    px, py, pcrs = qc.last_xy
    q = p.to_crs(pcrs).iloc[0]
    k = int(np.argmin((np.asarray(px) - q.x) ** 2 + (np.asarray(py) - q.y) ** 2))
    print(f"point {x:.6f}, {y:.6f} → field_id {i}, pixel {k} of {len(px)}")
    return i, k
