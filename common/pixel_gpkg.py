"""Pixel-level output for the 6 notebooks: one row per 10 m pixel (a square polygon) inside the fields, with that pixel's
own date — no field majority.

Every row has: field_id (row number in the fields file, from 0; for a shapefile = its QGIS fid), pixel_id, lon, lat, area_acres + the crop's columns.
"""
import glob
import os
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio import features

DATE_FMT = "%d-%b-%Y"                                   # e.g. 04-Feb-2026 (as the field outputs)


def _inside(polys, shape, transform, crs):
    """field row index (or -1) of every pixel whose centre is inside a field."""
    sub = polys.to_crs(crs)
    sub = sub[sub.geometry.notna() & ~sub.geometry.is_empty]           # row numbers (field_id) stay as in the fields file
    return features.rasterize(zip(sub.geometry, sub.index + 1), out_shape=shape, transform=transform, fill=0, dtype="int32") - 1


def _squares(rows, cols, transform, crs, data):
    """GeoDataFrame of pixel squares + lon/lat of the centres + acres."""
    rows, cols = np.asarray(rows), np.asarray(cols)
    x0, y0 = rasterio.transform.xy(transform, rows, cols, offset="ul")
    x1, y1 = rasterio.transform.xy(transform, rows, cols, offset="lr")
    geom = shapely.box(np.asarray(x0), np.asarray(y1), np.asarray(x1), np.asarray(y0))
    g = gpd.GeoDataFrame(data, geometry=geom, crs=crs)
    xc, yc = rasterio.transform.xy(transform, rows, cols, offset="center")      # pixel centre straight from the grid (no centroid warning)
    c = gpd.GeoSeries(gpd.points_from_xy(np.asarray(xc), np.asarray(yc)), crs=crs)
    c = c.to_crs(4326) if g.crs.to_epsg() != 4326 else c
    g["lon"], g["lat"] = c.x.round(6).values, c.y.round(6).values
    if len(g):
        g["area_acres"] = (g.to_crs(g.estimate_utm_crs()).area / 4046.8564224).round(4).values
    return g


def tile_pixels(tile_dir, polys, read_ndvi, whittaker, pixel_fn):
    """NDVI tiles → pixels inside the fields. pixel_fn(Y [n, t], dates, day) → DataFrame (one row per pixel)."""
    polys = polys[polys.geometry.notna() & ~polys.geometry.is_empty]
    out = []
    for t in sorted(glob.glob(os.path.join(tile_dir, "*.tif"))):
        ndvi, dates, prof = read_ndvi(t)
        H, W = ndvi.shape[1:]; tr = prof["transform"]
        sub = polys.to_crs(prof["crs"]).cx[tr.c: tr.c + W * tr.a, tr.f + H * tr.e: tr.f]
        if sub.empty:
            continue
        fid = _inside(sub, (H, W), tr, prof["crs"])
        r, c = np.nonzero(fid >= 0)
        try:                                                     # 1 BLAS thread: many tiny solves are much faster (8 threads: ~15× slower)
            from threadpoolctl import threadpool_limits
            with threadpool_limits(1):
                Y = whittaker(ndvi[:, r, c].T)
        except ImportError:
            Y = whittaker(ndvi[:, r, c].T)
        day = dates.values.astype("datetime64[D]").astype(int)
        d = pixel_fn(Y, dates, day).reset_index(drop=True)
        d.insert(0, "field_id", fid[r, c])
        out.append(_squares(r, c, tr, prof["crs"], d))
    return _finish(out)


def raster_pixels(polys, rasters):
    """Result rasters (same grid) → pixels inside the fields. rasters = {column: path}; first raster = grid."""
    paths = list(rasters.values())
    with rasterio.open(paths[0]) as s:
        shape, tr, crs = (s.height, s.width), s.transform, s.crs
    fid = _inside(polys, shape, tr, crs)
    r, c = np.nonzero(fid >= 0)
    d = pd.DataFrame({"field_id": fid[r, c]})
    for col, p in rasters.items():
        with rasterio.open(p) as s:
            assert (s.height, s.width) == shape and s.transform == tr, f"{p} is not on the grid of {paths[0]}"
            d[col] = s.read(1)[r, c]
    return _finish([_squares(r, c, tr, crs, d)])


def sample(path, gdf):
    """Value of raster `path` at the pixel centres of gdf (nan when outside / missing)."""
    if not path or not os.path.exists(path):
        return np.full(len(gdf), np.nan)
    with rasterio.open(path) as s:
        pts = gpd.GeoSeries(gpd.points_from_xy(gdf.lon, gdf.lat), crs=4326).to_crs(s.crs)
        v = np.array([x[0] for x in s.sample(zip(pts.x, pts.y))], dtype="float64")
        if s.nodata is not None:
            v[v == s.nodata] = np.nan
    return v


def _finish(parts):
    parts = [p for p in parts if len(p)]
    if not parts:
        return gpd.GeoDataFrame(columns=["field_id", "pixel_id", "geometry"], geometry="geometry", crs=4326)
    g = pd.concat(parts, ignore_index=True)
    g = gpd.GeoDataFrame(g, geometry="geometry", crs=parts[0].crs).to_crs(4326)
    g.insert(1, "pixel_id", np.arange(len(g)))
    return g


def fmt(s):
    """Timestamps → 'dd-Mon-yyyy' text (NaT → None)."""
    s = pd.to_datetime(s)
    return s.dt.strftime(DATE_FMT).where(s.notna(), None)


def summary(g, date_col, by=None):
    """Acres and % per month (and per `by` column) for the results step."""
    a, d = g.area_acres, pd.to_datetime(g[date_col], format=DATE_FMT, errors="coerce")
    print(f"Pixels {len(g):,} | {a.sum():,.0f} acres | {g.field_id.nunique():,} fields | dated {a[d.notna()].sum() / a.sum() * 100:.1f}% | median {d.median():%d-%b-%Y}")
    m = (a[d.notna()].groupby(d[d.notna()].dt.to_period("M").astype(str)).sum() / a[d.notna()].sum() * 100).round(1).to_frame("% acres by month")
    b = None if by is None else (a.groupby(g[by].fillna("none")).sum() / a.sum() * 100).round(1).to_frame(f"% acres by {by}")
    return m, b


def with_fields(g, polys):
    """Attach the field's own columns (e.g. GT date_str) to its pixels; same names get the suffix _field."""
    f = pd.DataFrame(polys.drop(columns="geometry")).add_suffix("")
    clash = [c for c in f.columns if c in g.columns or c.lower() == "fid"]      # 'fid' is reserved in a GPKG
    f = f.rename(columns={c: f"{c}_field" for c in clash})
    return add_month_week(g.join(f, on="field_id"))


def results(g, date_col, by=None, title=""):
    """Results step: tables + pixel map coloured by month."""
    import matplotlib.pyplot as plt
    from IPython.display import display
    m, b = summary(g, date_col, by)
    display(m)
    if b is not None:
        display(b)
    d = pd.to_datetime(g[date_col], format=DATE_FMT, errors="coerce")
    fig, ax = plt.subplots(figsize=(9, 9))
    g.assign(month=d.dt.strftime("%Y-%m").fillna("no date")).plot(column="month", categorical=True, legend=True, ax=ax, cmap="viridis", linewidth=0)
    ax.set_title(f"{title} — {date_col.replace('_', ' ')} month per pixel"); ax.set_axis_off(); plt.show()


def _merge_small(L, inside, min_px, rounds=10, conn=8):
    """Every connected piece (8- or 4-neighbours) smaller than min_px takes the label most common on its border (same field)."""
    from scipy import ndimage
    st = np.ones((3, 3), bool) if conn == 8 else ndimage.generate_binary_structure(2, 1)
    for _ in range(rounds):
        changed = False
        for v in np.unique(L[inside]):
            comp, n = ndimage.label(L == v, structure=st)
            if n == 0:
                continue
            sizes = np.bincount(comp.ravel())[1:]
            for k in np.where(sizes < min_px)[0] + 1:
                m = comp == k
                ring = ndimage.binary_dilation(m, structure=st) & ~m & inside & (L != v)
                if ring.any():
                    vals, cnt = np.unique(L[ring], return_counts=True)
                    L[m] = vals[np.argmax(cnt)]; changed = True
        if not changed:
            break
    return L


def _small_pieces(L, inside, acres, drop_acres):
    """Pixels of 4-connected pieces (same label) whose area is < drop_acres."""
    from scipy import ndimage
    out = np.zeros_like(inside)
    for v in np.unique(L[inside]):
        comp, n = ndimage.label(L == v)                                   # 4-neighbours
        if n == 0:
            continue
        a = np.bincount(comp.ravel(), weights=acres.ravel())[1:]
        small = np.flatnonzero(a < drop_acres) + 1
        if len(small):
            out |= np.isin(comp, small)
    return out


def polygons(px, date_col, cat_col=None, tol_days=5, passes=3, min_acres=0.5, sieve=False, drop_acres=0.0, same_cat_only=False, min_dated_share=0.0):
    """Pixel GPKG → polygons inside each field, no field majority:
    1. date smoothing: a pixel takes the median date of its 5×5 neighbours (same field) that are within ±tol_days of it (3 passes) —
       removes the 5-day noise, keeps real differences (e.g. two sowings two weeks apart);
    2. neighbouring pixels with the same date (and the same cat_col, e.g. cane class) → one polygon;
    3. pieces smaller than min_acres are joined to their biggest neighbour in the same field.
       sieve=True: boss's rasterio.features.sieve (4-neighbours, piece → largest neighbour) inside each field — also small fields —
       and polygons are 4-connected (no single pixels hanging on a corner); drop_acres > 0: pieces still smaller than this
       (a tiny field, an isolated piece with no neighbour) are left out of the polygons (they stay in the pixel GPKG).
       same_cat_only=True: a small piece only joins a neighbour of the SAME cat_col value (e.g. Silage only into Silage);
       with no such neighbour it stays as it is, unless it is < drop_acres: then it joins any neighbour.
       min_dated_share > 0: a polygon gets a date only if at least this share of its pixels has a date (else no date; the rule
       columns then say why) — a few low-confidence dates must not date a polygon of undated pixels.
    Columns: field_id, <date_col>, <cat_col>, n_pixels, area_acres, the most common rule, median of other dates/numbers."""
    from affine import Affine
    if not len(px):
        return px
    b = px.geometry.iloc[0].bounds; rx, ry = b[2] - b[0], b[3] - b[1]
    lon0, lat0 = (px.lon - rx / 2).min(), (px.lat + ry / 2).max()
    col = np.round((px.lon.values - rx / 2 - lon0) / rx).astype(int)
    row = np.round((lat0 - (px.lat.values + ry / 2)) / ry).astype(int)
    d = pd.to_datetime(px[date_col], format=DATE_FMT, errors="coerce")
    day = np.where(d.notna(), d.values.astype("datetime64[D]").astype("float64"), np.nan)
    cat = px[cat_col].fillna("—").astype(str).values if cat_col else np.full(len(px), "")
    rule_cols = [c for c in px.columns if (c.endswith("rule") or c in ("confidence",)) and not c.endswith("_field")]
    min_px = max(1, int(round(min_acres / px.area_acres.median())))
    new_day = day.copy(); lab = np.zeros(len(px), dtype="int64"); geoms, keys = [], []
    nxt, offset = 1, {}
    for f, idx in px.groupby("field_id").indices.items():
        r, c = row[idx] - row[idx].min(), col[idx] - col[idx].min()
        H, W = r.max() + 1, c.max() + 1
        g = np.full((H + 4, W + 4), np.nan); g[r + 2, c + 2] = day[idx]
        for _ in range(passes):                                          # 1. constrained median smoothing
            win = np.stack([g[i:i + H, j:j + W] for i in range(5) for j in range(5)])
            ctr = g[2:H + 2, 2:W + 2]
            ok = np.abs(win - ctr) <= tol_days
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = np.nanmedian(np.where(ok, win, np.nan), axis=0)
            g[2:H + 2, 2:W + 2] = np.where(np.isnan(ctr), ctr, np.round(med))
        sd = g[r + 2, c + 2]; new_day[idx] = sd
        key = pd.Series(list(zip(np.nan_to_num(sd, nan=-1).astype(int), cat[idx])))   # 2. same date (+ class) → one label
        codes, uniq = pd.factorize(key)
        L = np.zeros((H, W), dtype="int32"); L[r, c] = codes + 1
        inside = np.zeros((H, W), dtype=bool); inside[r, c] = True
        if sieve:
            if min_px > 1 and len(uniq) > 1:                            # 3. boss sieve: piece < min_px → its largest neighbour (same field)
                p = int(np.ceil(np.sqrt(min_px))) + 1                     # masked border: sieve needs an image bigger than size
                if same_cat_only:                                         # sieve each class on its own: neighbours of other classes are masked out
                    C = np.full((H, W), "", dtype=object); C[r, c] = cat[idx]
                    groups = [inside & (C == v) for v in np.unique(cat[idx])]
                else:
                    groups = [inside]
                for m in groups:
                    if len(np.unique(L[m])) < 2:
                        continue
                    L = np.where(m, features.sieve(np.pad(L, p), size=min_px, connectivity=4, mask=np.pad(m, p).astype("uint8"))[p:-p, p:-p], L)
                    if len(np.unique(L[m])) > 1:                           # pieces whose neighbours are all small too → border majority
                        L = _merge_small(L, m, min_px, conn=4)
                if same_cat_only and drop_acres > 0 and len(np.unique(L[inside])) > 1:
                    # a piece < drop_acres with no neighbour of its own class joins any neighbour (instead of being left out)
                    L = _merge_small(L, inside, max(2, int(np.ceil(drop_acres / px.area_acres.median()))), conn=4)
            if drop_acres > 0:                                          # 4. what is still < drop_acres is left out
                A = np.zeros((H, W)); A[r, c] = px.area_acres.values[idx]
                gone = _small_pieces(L, inside, A, drop_acres)
                L[gone] = 0; inside = inside & ~gone
        elif min_px > 1 and len(uniq) > 1 and len(idx) > min_px:        # 3. small pieces → neighbour with the longest border
            L = _merge_small(L, inside, min_px)
        tr = Affine(rx, 0, lon0 + col[idx].min() * rx, 0, -ry, lat0 - row[idx].min() * ry)
        for geom, v in features.shapes(L, mask=inside, transform=tr, connectivity=4 if sieve else 8):
            geoms.append(shapely.geometry.shape(geom)); keys.append((f, int(v)))
        offset[f] = nxt
        lab[idx] = L[r, c].astype("int64") + nxt; nxt += len(uniq) + 1
    # labels per polygon: (field, local label) → attributes from its pixels
    px2 = pd.DataFrame({"field_id": px.field_id.values, "lab": lab, "day": new_day, "cat": cat, "acres": px.area_acres.values})
    for c_ in rule_cols:
        px2[c_] = px[c_].values
    other_dates = [c_ for c_ in px.columns if c_.endswith("_date") and c_ != date_col and not c_.endswith("_field")]
    for c_ in other_dates:
        t = pd.to_datetime(px[c_], format=DATE_FMT, errors="coerce")
        px2[c_] = np.where(t.notna(), t.values.astype("datetime64[D]").astype("float64"), np.nan)
    nums = [c_ for c_ in ("sowing_to_harvest_days", "crop_age_at_harvest_days") if c_ in px]
    for c_ in nums:
        px2[c_] = px[c_].values
    agg = {"day": "median", "cat": lambda s: s.mode().iloc[0], "acres": "sum", "field_id": "first"}
    agg.update({c_: (lambda s: s.mode().iloc[0] if s.notna().any() else None) for c_ in rule_cols})
    agg.update({c_: "median" for c_ in other_dates + nums})
    attrs = px2.groupby("lab").agg(agg)
    attrs["n_pixels"] = px2.groupby("lab").size()
    if min_dated_share > 0:
        share = px2.day.notna().groupby(px2.lab).mean()
        attrs.loc[share.reindex(attrs.index) < min_dated_share, "day"] = np.nan
        undated = px2[px2.day.isna()]
        for c_ in rule_cols:                                   # undated polygon: its rule = the most common rule of its undated pixels
            why = undated.groupby("lab")[c_].agg(lambda s: s.mode().iloc[0] if s.notna().any() else None)
            m = attrs.day.isna() & attrs.index.isin(why.index)
            attrs.loc[m, c_] = why.reindex(attrs.index[m]).values
    # map shapes (field, local label) → global label
    out = gpd.GeoDataFrame({"field_id": [k[0] for k in keys], "lab": [offset[k[0]] + k[1] for k in keys]}, geometry=geoms, crs=4326)
    out = out.dissolve("lab", as_index=False).merge(attrs.drop(columns="field_id"), left_on="lab", right_index=True)
    res = gpd.GeoDataFrame({"field_id": out.field_id.values}, geometry=out.geometry.values, crs=4326)
    def days(v):
        """day numbers (median may end in .5) → dates; numpy instead of pd.to_datetime(unit="D"), which overflows here once geopandas is loaded"""
        a = np.array(v, dtype="float64"); out = np.full(len(a), np.datetime64("NaT"), dtype="datetime64[ns]"); m = ~np.isnan(a)
        out[m] = np.floor(a[m]).astype("int64").astype("datetime64[D]")
        return pd.Series(out)
    res[date_col] = fmt(days(out.day)).values
    if cat_col:
        res[cat_col] = out.cat.replace("—", None).values
    for c_ in rule_cols:
        res[c_] = out[c_].values
    for c_ in other_dates:
        res[c_] = fmt(days(out[c_])).values
    for c_ in nums:
        res[c_] = out[c_].round(0).values
    res["n_pixels"] = out.n_pixels.values
    res["area_acres"] = out.acres.round(3).values
    # one feature per separate piece (a click in QGIS selects only that piece); pixels / acres split by piece area
    with warnings.catch_warnings():                       # area in degrees is fine here: only the ratio piece / feature is used
        warnings.simplefilter("ignore")
        tot = res.geometry.area
        res = res.explode(index_parts=False)
        share = (res.geometry.area / tot.reindex(res.index)).values
    res["n_pixels"] = np.round(res.n_pixels.values * share).astype(int)
    res["area_acres"] = (res.area_acres.values * share).round(3)
    return add_month_week(res.sort_values(["field_id", date_col], na_position="last").reset_index(drop=True))


def index_raster(px, out_tif):
    """Pixel GPKG → GeoTIFF whose value is the pixel_id of each pixel (-1 outside), on the same 10 m grid:
    in QGIS the Identify tool on this raster gives the pixel number for QA (qc.pixel(id))."""
    from rasterio.transform import from_origin
    b = px.geometry.iloc[0].bounds; rx, ry = b[2] - b[0], b[3] - b[1]
    lon0, lat0 = (px.lon - rx / 2).min(), (px.lat + ry / 2).max()
    col = np.round((px.lon.values - rx / 2 - lon0) / rx).astype(int)
    row = np.round((lat0 - (px.lat.values + ry / 2)) / ry).astype(int)
    a = np.full((row.max() + 1, col.max() + 1), -1, dtype="int32"); a[row, col] = px.pixel_id.values
    with rasterio.open(out_tif, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype="int32", nodata=-1,
                       crs=px.crs, transform=from_origin(lon0, lat0, rx, ry), compress="lzw", tiled=True) as dst:
        dst.write(a, 1)
        dst.set_band_description(1, "pixel_id")
    return out_tif


def add_month_week(g):
    """For every *_date column (sowing / start / harvest; not greenup): <name>_month = '2024-12 Dec' (year-month first: sorts in time order across years),
    <name>_year, <name>_week = '2026 Week 05 (29 Jan 2026 - 04 Feb 2026)' (as the GT + year: week 1 starts on 1 Jan, 7-day weeks)."""
    for col in [c for c in g.columns if c.endswith("_date") and not c.startswith("greenup") and not c.endswith("_field")]:
        p = col[:-5]
        d = pd.to_datetime(g[col], format=DATE_FMT, errors="coerce")
        wk = (d.dt.dayofyear - 1) // 7 + 1
        ws = pd.to_datetime(d.dt.year.astype("Int64").astype(str) + "-01-01", format="%Y-%m-%d", errors="coerce") + pd.to_timedelta((wk - 1) * 7, unit="D")
        we = ws + pd.Timedelta(days=6)
        cols = {f"{p}_month": d.dt.strftime("%Y-%m %b"), f"{p}_year": d.dt.year.astype("Int64"),
                f"{p}_week": d.dt.year.astype("Int64").astype(str) + " Week " + wk.astype("Int64").astype(str).str.zfill(2)
                             + " (" + ws.dt.strftime("%d %b %Y") + " - " + we.dt.strftime("%d %b %Y") + ")"}
        pos = g.columns.get_loc(col) + 1
        for k, (name, v) in enumerate(cols.items()):
            if name in g:
                g = g.drop(columns=name)
            g.insert(min(pos + k, len(g.columns)), name, v.where(d.notna(), None))
    return g
