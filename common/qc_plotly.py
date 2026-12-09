"""Interactive (plotly) QC graphs for the 6 notebooks — zoomed on the period that matters, every rule step labelled.

    import qc_plots, qc_plotly
    qc = qc_plots.load(crop, stage, YEAR, AOI_PATH)
    qc_plotly.field_view(qc, i)                  # all pixels + median + dates + pixel-date bars
    qc_plotly.pixel_view(qc, i, pixels=[k])      # one graph per pixel with every rule step
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import qc_plots as qp

F = lambda d: "—" if d is None or pd.isna(d) else f"{pd.Timestamp(d):%d-%b-%Y}"
DAYS = pd.Timedelta(days=1)
# period shown around the field date: (days before, days after)
ROI = {("maize", "sowing"): (45, 100), ("maize", "harvest"): (90, 45), ("rice", "sowing"): (40, 100),
       ("rice", "harvest"): (100, 30), ("cane", "sowing"): None, ("cane", "harvest"): (150, 60)}      # None = whole series
C = dict(peak="#d62728", greenup="#1f77b4", low="#9467bd", pixel="#9467bd", field="#111111", sow="#2ca02c", gt="#1f77b4",
         harvest="#d62728", win="rgba(255,193,7,0.15)", hwin="rgba(214,39,40,0.08)")


def _roi(qc, center, extra=()):
    """x-range: the crop's window around `center` (a pixel date, or the middle pixel date of a field) + extra dates."""
    if ROI[(qc.crop, qc.stage)] is None:
        return qc.xlim
    a, b = ROI[(qc.crop, qc.stage)]
    if center is None or pd.isna(center):
        lo, hi = qc.xlim
        return lo, hi
    lo, hi = center - a * DAYS, center + b * DAYS
    for d in extra:
        if d is not None and pd.notna(d):
            lo, hi = min(lo, d - 15 * DAYS), max(hi, d + 15 * DAYS)
    return lo, hi


def _marks(qc, y, dates, day, info):
    """Rule steps for one pixel → points, vlines, spans, hlines, arrows (each with a label)."""
    P, V, S, H, A = [], [], [], [], []
    L = getattr(qc, "lib", None)
    if qc.crop == "maize":
        e = info["e"]; yr = qc.year
        S.append((pd.Timestamp(f"{yr}-{L.PEAK_WINDOW[0]}"), pd.Timestamp(f"{yr}-{L.PEAK_WINDOW[1]}"), "peak search window", C["win"]))
        H.append((L.TROUGH_MAX_NDVI, f"trough max {L.TROUGH_MAX_NDVI}"))
        if e["peak"] is not None:
            P.append((dates[e["peak"]], y[e["peak"]], f"Peak {F(dates[e['peak']])} (NDVI {y[e['peak']]:.2f})", "triangle-up", C["peak"]))
        if e["trough"] is not None:
            t = e["trough"]
            P.append((dates[t], y[t], f"Green-up 15 % {F(dates[t])} (NDVI {y[t]:.2f})", "circle", C["greenup"]))
            if e["offset"]:
                A.append((dates[t], y[t], dates[t] - e["offset"] * DAYS, f"− {e['offset']} d offset ({dates[t]:%b} green-up)"))
        if e["bare"] is not None:
            P.append((dates[e["bare"]], y[e["bare"]], f"Lowest point {F(dates[e['bare']])} (valley_min)", "square", C["low"]))
        if qc.stage == "harvest" and e["peak"] is not None:
            S.append((dates[e["peak"]], dates[e["peak"]] + L.HARVEST_SEARCH_WINDOW * DAYS, f"harvest search (peak + {L.HARVEST_SEARCH_WINDOW} d)", C["hwin"]))
            if info.get("sow") is not None:
                V.append((info["sow"], f"pixel sowing {F(info['sow'])}", C["sow"], "dash"))
    elif qc.crop == "rice":
        p = qc.p
        S.append((pd.Timestamp(p["peak_threshold_date"]), pd.Timestamp(p["peak_end_date"]), "peak search window", C["win"]))
        H.append((p["outlier_ndvi_ceiling"], f"rice check {p['outlier_ndvi_ceiling']}"))
        pk = qc._peak(y, dates)
        P.append((dates[pk], y[pk], f"Peak {F(dates[pk])} (NDVI {y[pk]:.2f})", "triangle-up", C["peak"]))
        if qc.stage == "sowing":
            v = pk
            while v > 0 and day[pk] - day[v - 1] <= p["max_days_trough_to_peak"] and y[v - 1] <= y[v] + p["valley_noise"]:
                v -= 1
            b = np.arange(v, pk + 1); lo = np.nanmin(y[b])
            g = b[np.where(y[b] <= lo + p["greenup_fraction"] * (y[pk] - lo))[0][-1]]
            P.append((dates[g], y[g], f"Green-up 15 % {F(dates[g])} (NDVI {y[g]:.2f})", "circle", C["greenup"]))
            A.append((dates[g], y[g], dates[g] - p["sowing_offset_days"] * DAYS, f"− {p['sowing_offset_days']} d offset"))
        else:
            S.append((dates[pk], dates[pk] + p["harvest_search_window"] * DAYS, f"harvest search (peak + {p['harvest_search_window']} d)", C["hwin"]))
    elif qc.crop == "cane" and qc.stage == "harvest":
        S.append((qp.T(qc.s0), qp.T(qc.s1), "harvest season (10 Nov – 15 Mar)", C["win"]))
        H.append((L.MATURE_MIN_NDVI, f"mature ≥ {L.MATURE_MIN_NDVI}")); H.append((L.HARVESTED_MAX_NDVI, f"harvested ≤ {L.HARVESTED_MAX_NDVI}"))
    else:                                                     # cane sowing: rises / dips of the classification
        ap, sd = qc.ap, info["sd"]
        ev = qc.lib.extract_paired_features(y, dates, qc.cut, ap["rate_threshold"], ap["max_val_threshold"], ap["min_distance"],
                                            intra_crop_window_days=ap["intra_crop_window_days"], intra_crop_min_drop=ap["intra_crop_min_drop"])
        for e in ev:
            rise = "Rise" in e[3]
            P.append((pd.Timestamp(e[0]), e[2], f"{'Rise' if rise else 'Dip (harvest)'} {F(e[0])}" + (" (intercrop)" if "Intra" in e[3] else ""),
                      "triangle-up" if rise else "triangle-down", "#2ca02c" if rise else "#8c564b"))
        if sd["trough"] is not None:
            V.append((sd["trough"], f"trough {F(sd['trough'])}", C["greenup"], "dot"))
        H.append((ap["max_val_threshold"], f"rise/dip below {ap['max_val_threshold']}"))
    return P, V, S, H, A


def _vline(fig, d, text, color, dash, row=None, col=None, y=1.0):
    """Vertical date line (its date is written in the info box and the legend)."""
    kw = {} if row is None else dict(row=row, col=col)
    fig.add_vline(x=d, line=dict(color=color, dash=dash, width=2.5), **kw)


def _box(fig, lines, xref="x domain", yref="y domain"):
    """Big info box (top-left inside the graph) with the dates."""
    fig.add_annotation(x=0.01, y=0.98, xref=xref, yref=yref, xanchor="left", yanchor="top", align="left", showarrow=False,
                       text="<br>".join(lines), font=dict(size=14), bgcolor="rgba(255,255,255,0.92)", bordercolor="#444", borderwidth=1, borderpad=6)


def _legend_line(fig, name, color, dash, **kw):
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=color, dash=dash, width=2.5), name=name), **kw)


def _layout(fig, title, x0, x1, h):
    fig.update_layout(title=dict(text=title, font=dict(size=13)), height=h, template="plotly_white", hovermode="closest",
                      legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=10)), margin=dict(l=55, r=20, t=70, b=40))
    fig.update_xaxes(type="date", range=[x0, x1], tickformat="%d-%b<br>%Y", dtick="M1", showgrid=True)
    fig.layout.yaxis.update(range=[-0.02, 1.0], title_text="NDVI", showgrid=True)


def _header(qc, i, f):
    t = f"<b>{qc.title}</b> · field_id {i}"
    if i in qc.field_px.index:
        r = qc.field_px.loc[i]
        t += f" · {int(r.n)} pixels, {int(r.dated)} with a {qc.label} date" + (f" · pixel dates {F(r['first'])} → {F(r['last'])}" if r.dated else "")
    return t


def field_view(qc, i, show=True):
    Y, raw, dates, day, info = qp._field(qc, i)
    f = qc.fields.loc[i]; gt = qp._gt(qc, f)
    pdates = pd.Series([x["date"] for x in info]).dropna()
    mid = pd.to_datetime(pdates).sort_values().iloc[len(pdates) // 2] if len(pdates) else None
    x0, x1 = _roi(qc, mid, [gt, pd.to_datetime(pdates).min() if len(pdates) else None, pd.to_datetime(pdates).max() if len(pdates) else None])
    fig = make_subplots(rows=1, cols=2, column_widths=[0.72, 0.28], horizontal_spacing=0.07,
                        subplot_titles=(f"{len(Y)} pixels (smoothed NDVI) + median curve", f"pixel {qc.label} dates (every pixel keeps its own date)"))
    for k, y in enumerate(Y):
        fig.add_trace(go.Scatter(x=dates, y=y, mode="lines", line=dict(color="rgba(44,160,44,0.18)", width=1), showlegend=k == 0,
                                 name="pixels", legendgroup="px", hovertemplate=f"pixel {k}<br>%{{x|%d-%b-%Y}}<br>NDVI %{{y:.3f}}<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=dates, y=np.nanmedian(Y, axis=0), mode="lines+markers", line=dict(color="black", width=3), marker=dict(size=4),
                             name="median curve (only for viewing)", hovertemplate="median<br>%{x|%d-%b-%Y}<br>NDVI %{y:.3f}<extra></extra>"), 1, 1)
    if gt is not None:
        _vline(fig, gt, f"GT {F(gt)}", C["gt"], "dashdot", 1, 1)
        _legend_line(fig, f"GT: {F(gt)}", C["gt"], "dashdot", row=1, col=1)
    if len(pdates):
        vc = pd.to_datetime(pdates).dt.normalize().value_counts().sort_index()
        fig.add_trace(go.Bar(x=vc.index, y=vc.values, marker_color="#7f7f7f", width=3.5 * 86400000, name="pixels per date", showlegend=False,
                             hovertemplate="%{x|%d-%b-%Y}: %{y} pixels<extra></extra>"), 1, 2)
        bar_range = [vc.index.min() - 8 * DAYS, vc.index.max() + 8 * DAYS]
        fig.update_yaxes(title_text="pixels", row=1, col=2)
    rules = pd.Series([x["rule"] for x in info]).value_counts()
    box = [f"<b>Field_id {i}: {len(Y)} pixels, {len(pdates)} with a {qc.label} date</b>"]
    if len(pdates):
        box.append(f"Pixel {qc.label} dates: {F(pd.to_datetime(pdates).min())} → {F(pd.to_datetime(pdates).max())}")
    if gt is not None:
        box.append(f"GT sowing date (field): {F(gt)}")
    if qc.poly is not None:
        pp = qc.poly[qc.poly.field_id == i].sort_values("_date")
        box.append(f"<b>Smoothed polygons (map): {len(pp)}</b>")
        box += [f"  • {F(r_._date)}: {r_.area_acres:.2f} ac ({int(r_.n_pixels)} px)" for _, r_ in pp.head(5).iterrows()]
    box.append("Each pixel / polygon keeps its own date (no field date)")
    _box(fig, box)
    _layout(fig, _header(qc, i, f) + "<br><sub>pixel rules: " + ", ".join(f"{k} {v}" for k, v in rules.items()) + "</sub>", x0, x1, 460)
    fig.update_xaxes(range=[x0, x1], row=1, col=1)
    if len(pdates):
        fig.update_xaxes(range=bar_range, tickformat="%d-%b" if (bar_range[1] - bar_range[0]).days <= 120 else "%b-%Y", dtick=7 * 86400000 if (bar_range[1] - bar_range[0]).days <= 120 else "M1", row=1, col=2)
    if show: fig.show()
    return fig


def pixel_view(qc, i, n=3, seed=0, pixels=None, show=True):
    Y, raw, dates, day, info = qp._field(qc, i, only=list(pixels) if pixels else [])    # only the shown pixels are worked out
    f = qc.fields.loc[i]
    ok = [k for k in range(len(Y)) if not np.isnan(Y[k]).all()]
    pick = [k for k in pixels if k in ok] if pixels else sorted(np.random.default_rng(seed).choice(ok, min(n, len(ok)), replace=False))
    if not pixels:
        Y, raw, dates, day, info = qp._field(qc, i, only=pick)
    figs = []
    if qc.crop == "cane" and qc.stage == "sowing":                     # whole 3.75 years with every classification step
        return [cane_pixel_view(qc, i, k, Y, dates, info, show=show) for k in pick]
    for k in pick:
        y, x = Y[k], info[k]
        P, V, S, H, A = _marks(qc, y, dates, day, x)
        x0, x1 = _roi(qc, x["date"], [p[0] for p in P if p[3] in ("triangle-up", "circle", "square") and qc.crop != "cane"])
        fig = go.Figure()
        for a, b, name, color in S:
            fig.add_vrect(x0=a, x1=b, fillcolor=color, line_width=0, layer="below")
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(symbol="square", size=12, color=color.replace("0.15", "0.5").replace("0.08", "0.35")), name=name))
        for v, name in H:
            fig.add_hline(y=v, line=dict(color="gray", dash="dot", width=1))
            fig.add_annotation(x=1, xref="x domain", y=v, text=name, showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=9, color="gray"))
        if raw is not None:
            fig.add_trace(go.Scatter(x=dates, y=raw[k], mode="markers", marker=dict(size=6, color="rgba(120,120,120,0.6)"), name="raw NDVI (5-day)",
                                     hovertemplate="raw<br>%{x|%d-%b-%Y}<br>NDVI %{y:.3f}<extra></extra>"))
        color = qp.CLASS_COLORS.get(x["rule"], "#2ca02c")
        fig.add_trace(go.Scatter(x=dates, y=y, mode="lines", line=dict(color=color, width=3), name="smoothed NDVI",
                                 hovertemplate="smooth<br>%{x|%d-%b-%Y}<br>NDVI %{y:.3f}<extra></extra>"))
        for d, v, name, sym, c in P:
            if x0 <= d <= x1:
                fig.add_trace(go.Scatter(x=[d], y=[v], mode="markers", marker=dict(symbol=sym, size=14, color=c, line=dict(color="white", width=1)),
                                         name=name, hovertemplate=f"{name}<extra></extra>"))
        for d0, v, d1, text in A:                       # offset arrow: green-up → sowing
            fig.add_trace(go.Scatter(x=[d0, d1], y=[v, v], mode="lines+markers", line=dict(color=C["greenup"], width=2),
                                     marker=dict(symbol=["circle-open", "triangle-left"], size=[1, 12], color=C["greenup"]),
                                     name=text, hoverinfo="skip"))
            fig.add_annotation(x=d1 + (d0 - d1) / 2, y=v + 0.05, text=text, showarrow=False, font=dict(size=10, color=C["greenup"]))
        for d, text, c, dash in V:
            _vline(fig, d, text, c, dash); _legend_line(fig, text, c, dash)
        if x["date"] is not None:
            _vline(fig, x["date"], f"<b>pixel {qc.label} {F(x['date'])}</b>", C["pixel"], "dash")
        _legend_line(fig, f"Pixel {qc.label} date: {F(x['date'])}", C["pixel"], "dash")
        box = [f"<b style='color:{C['pixel']}'>Pixel {qc.label} date: {F(x['date'])}</b>  ({x['rule']})",
               f"field_id {i} · pixel {k} of {len(Y)}" + (f" · GPKG pixel_id {x['pixel_id']}" if x.get("pixel_id") is not None else "")]
        if x.get("sow") is not None and qc.stage == "harvest":
            box.append(f"Pixel sowing date: {F(x['sow'])}  ({(pd.Timestamp(x['date']) - pd.Timestamp(x['sow'])).days if x['date'] is not None else '—'} days to harvest)")
        if qc.poly is not None:
            box.append(f"<b>Polygon {qc.label} date (smoothed, map): {F(x.get('poly_date'))}</b>")
            if x.get("poly_date") is not None:
                _vline(fig, x["poly_date"], "", "#ff7f0e", "dot"); _legend_line(fig, f"Polygon date (smoothed): {F(x['poly_date'])}", "#ff7f0e", "dot")
        if x.get("why"):
            box += x["why"]
        gt = qp._gt(qc, f)
        if gt is not None:
            box.append(f"GT sowing date (field): {F(gt)}" + (f"  →  pixel {(pd.Timestamp(x['date']) - gt).days:+d} d" if x["date"] is not None else ""))
        _box(fig, box)
        title = f"<b>{qc.title}</b> · field_id {i} · <b>pixel {k}</b> of {len(Y)} · pixel {qc.label} <b>{F(x['date'])}</b> [{x['rule']}]"
        _layout(fig, title, x0, x1, 680)
        fig.layout.annotations[-1].update(x=1.01, xanchor="left", y=1.0, yanchor="top")     # info box outside, right of the plot
        fig.update_layout(width=1850, margin=dict(r=640))
        figs.append(fig)
        if show: fig.show()
    return figs


# ------------------------------------------------------------------ cane sowing: the whole 3.75-year story of one pixel
def _cane_steps(qc, y, dates):
    """Same steps as the cane classification (boss v2.7) for one smoothed curve: every rise/dip, the paired chain,
    the events that count (older than cutoff − exclusion_days), the ratoon-cycle checks and the class."""
    from dateutil.relativedelta import relativedelta
    L, hp = qc.lib, dict(qc.ap)
    hp.pop("nodata_value", None)
    dt = pd.to_datetime(list(dates)); cut = pd.Timestamp(hp.pop("cutoff_date_str"))
    win = hp.get("intra_crop_window_days", L.INTRA_DEFAULT_WINDOW_DAYS); drop = hp.get("intra_crop_min_drop", L.INTRA_DEFAULT_MIN_DROP)
    day = dt.values.astype("datetime64[D]").astype(np.int64); cut_day = int(np.datetime64(cut.normalize(), "D").astype(np.int64))
    win_end = np.searchsorted(day, day + win, side="right") - 1
    msm = hp["min_season_months"]; im = int(msm); fd = int(round((msm - im) * 30.436875))
    season_thr = np.array([int(np.datetime64((d + relativedelta(months=im, days=fd)).normalize(), "D").astype(np.int64)) for d in dt])
    rgl = np.array([L.RAPID_GROWTH_DAYS_BY_HARVEST_MONTH.get(int(m), hp["rapid_growth_days"]) for m in dt.month])
    y = np.asarray(y, dtype=np.float32); dy = np.gradient(y)
    dip = (dy < -hp["rate_threshold"]) & (y <= hp["max_val_threshold"]); rise = (dy > hp["rate_threshold"]) & (y <= hp["max_val_threshold"])
    ev = {}; max_dur = hp["max_season_years"] * 365.25
    cls = int(L._classify_pixel(y, dip, rise, day, win_end, season_thr, cut_day, hp["min_distance"], drop, hp["exclusion_days"], rgl, max_dur, out=ev))
    # every onset (also the ones the chain skips), with the intercrop flag
    allev = [(day[i], i, False, False) for i in L._onsets(dip, hp["min_distance"])]
    for i in L._onsets(rise, hp["min_distance"]):
        e = win_end[i]; intra = False
        if e > i:
            w = y[i + 1:e + 1]; m = np.argmax(w); intra = (w[m] - np.min(w[m:])) >= drop
        allev.append((day[i], i, True, bool(intra)))
    valid = ev.get("valid", [])
    s = 0
    while s < len(valid) and not valid[s][2]:
        s += 1
    seq = valid[s:]
    T_ = lambda d: pd.Timestamp(int(d), unit="D")
    checks = []

    def cycle(n, r_new, d_prev, r_prev):
        regrow, limit = r_new[0] - d_prev[0], int(rgl[d_prev[1]])
        length, need = d_prev[0] - r_prev[0], season_thr[r_prev[1]] - r_prev[0]
        ok = [regrow < limit, d_prev[0] > season_thr[r_prev[1]], length <= max_dur]
        checks.append(f"<b>Cycle {n}</b>: regrowth after harvest H{n} {F(T_(d_prev[0]))} = {regrow} d (limit {limit} d for a {T_(d_prev[0]):%b} harvest) {'✔' if ok[0] else '✖'}")
        checks.append(f"   crop R{n} → H{n} = {length} d (need > {need} d = {msm} months {'✔' if ok[1] else '✖'}, ≤ {max_dur:.0f} d {'✔' if ok[2] else '✖'})")
        return all(ok)

    names = {v: k for k, v in L.CLASS_MAP.items()}
    why = ""
    if not valid:
        why = "no rise/dip older than the ignored last months → New Sowing"
    elif len(seq) < 3:
        why = f"only {len(seq)} counted event(s) from the latest rise (need rise–dip–rise) → New Sowing"
    elif seq[0][3]:
        why = "latest rise is an intercrop (short crop) rise → New Sowing"
    elif cut_day - seq[0][0] > max_dur:
        why = f"latest rise R0 is older than {max_dur:.0f} d → New Sowing"
    else:
        c1 = cycle(1, seq[0], seq[1], seq[2])
        if not c1:
            why = "cycle 1 fails → New Sowing"
        elif len(seq) >= 5 and not seq[2][3]:
            why = "cycle 1 ✔ and cycle 2 ✔ → Ratoon 2" if cycle(2, seq[2], seq[3], seq[4]) else "cycle 1 ✔, cycle 2 ✖ → Ratoon 1"
        else:
            why = "cycle 1 ✔ (no second full cycle) → Ratoon 1"
    return dict(cls=names.get(cls, str(cls)), allev=allev, valid=valid, seq=seq, cut=cut, excl=cut - pd.Timedelta(days=hp["exclusion_days"]),
                checks=checks, why=why, thr=hp["max_val_threshold"])


def cane_pixel_view(qc, i, k, Y, dates, info, show=True):
    y, x = Y[k], info[k]
    st = _cane_steps(qc, y, dates)
    sd = x.get("sd") or {}
    color = qp.CLASS_COLORS.get(st["cls"], "#2ca02c")
    fig = go.Figure()
    fig.add_vrect(x0=st["excl"], x1=st["cut"], fillcolor="rgba(150,150,150,0.18)", line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(symbol="square", size=12, color="rgba(150,150,150,0.5)"),
                             name=f"last {(st['cut'] - st['excl']).days} d before cutoff: events not counted"))
    if sd.get("bare") is not None and sd.get("trough") is not None and sd["bare"] != sd["trough"]:
        fig.add_vrect(x0=sd["bare"], x1=sd["trough"], fillcolor="rgba(31,119,180,0.10)", line_width=0, layer="below")
    fig.add_hline(y=st["thr"], line=dict(color="gray", dash="dot", width=1))
    fig.add_annotation(x=0, xref="x domain", y=st["thr"], text=f"rise / dip only counted below NDVI {st['thr']}", showarrow=False, xanchor="left",
                       yanchor="bottom", font=dict(size=9, color="gray"))
    fig.add_trace(go.Scatter(x=dates, y=y, mode="lines", line=dict(color=color, width=3), name=f"smoothed NDVI ({st['cls']})",
                             hovertemplate="%{x|%d-%b-%Y}<br>NDVI %{y:.3f}<extra></extra>"))
    T_ = lambda d: pd.Timestamp(int(d), unit="D")
    used = {e[1] for e in st["valid"]}
    for is_rise, intra, name, sym, col in [(True, False, "rise (not in the chain)", "triangle-up-open", "#2ca02c"), (True, True, "intercrop rise (short crop)", "triangle-up", "#ff7f0e"),
                                           (False, False, "dip (not in the chain)", "triangle-down-open", "#8c564b")]:
        pts = [e for e in st["allev"] if e[2] == is_rise and e[3] == intra and (e[1] not in used or intra)]
        if pts:
            fig.add_trace(go.Scatter(x=[T_(e[0]) for e in pts], y=[y[e[1]] for e in pts], mode="markers", name=name,
                                     marker=dict(symbol=sym, size=11, color=col, line=dict(width=1.5, color=col)),
                                     hovertemplate=f"{name}<br>%{{x|%d-%b-%Y}}<extra></extra>"))
    # counted chain, newest first: R0 (current crop), H1 (latest harvest), R1, H2, R2 …
    lab, r_n, h_n = [], 0, 1
    for e in st["seq"]:
        if e[2]:
            lab.append((e, f"R{r_n}", "rise", "#2ca02c")); r_n += 1
        else:
            lab.append((e, f"H{h_n}", "harvest (dip)", "#8c564b")); h_n += 1
    for e, tag, kind, col in lab:
        fig.add_trace(go.Scatter(x=[T_(e[0])], y=[y[e[1]]], mode="markers+text", text=[f"<b>{tag}</b>"], textposition="top center",
                                 marker=dict(symbol="triangle-up" if e[2] else "triangle-down", size=16, color=col, line=dict(color="white", width=1)),
                                 name=f"{tag} {kind} {F(T_(e[0]))}" + (" (intercrop)" if e[3] else ""), hovertemplate=f"{tag} {kind}<br>%{{x|%d-%b-%Y}}<extra></extra>"))
    fig.add_vline(x=st["cut"], line=dict(color="black", dash="dash", width=1.5))
    _legend_line(fig, f"cutoff {F(st['cut'])} (class describes the field on this date)", "black", "dash")
    if sd.get("trough") is not None:
        fig.add_vline(x=sd["trough"], line=dict(color="#1f77b4", dash="dot", width=1.5)); _legend_line(fig, f"trough {F(sd['trough'])} (lowest NDVI before the rise)", "#1f77b4", "dot")
    if x["date"] is not None:
        fig.add_vline(x=x["date"], line=dict(color=C["pixel"], dash="dash", width=2.5))
        _legend_line(fig, f"Pixel start date: {F(x['date'])}", C["pixel"], "dash")
    if x.get("poly_date") is not None:
        fig.add_vline(x=x["poly_date"], line=dict(color="#ff7f0e", dash="dot", width=2)); _legend_line(fig, f"Polygon date (smoothed): {F(x['poly_date'])}", "#ff7f0e", "dot")
    kind = "sowing date" if st["cls"] == "New Sowing" else "ratoon start"
    box = [f"<b style='color:{color}'>Class: {x['rule']}</b>   ·   <b style='color:{C['pixel']}'>{kind}: {F(x['date'])}</b> ({sd.get('rule') or '—'})",
           f"field_id {i} · pixel {k} of {len(Y)}" + (f" · GPKG pixel_id {x['pixel_id']}" if x.get("pixel_id") is not None else "")
           + (f" · polygon (smoothed): {F(x['poly_date'])}" if x.get("poly_date") is not None else ""),
           f"Counted events (before {F(st['excl'])}), newest first:"] + \
          ["   " + ", ".join(t for _, t, _, _ in lab[j:j + 8]) for j in range(0, len(lab), 8)] + (["   none"] if not lab else []) + \
          st["checks"] + [f"<b>→ {st['why']}</b>", "R = rise (crop starts), H = harvest dip; R0 = current crop"]
    if st["cls"] != x["rule"]:
        box.append(f"(pixel curve alone gives {st['cls']}; GPKG class {x['rule']} is after the 5×5 class filter)")
    fig.add_annotation(x=1.01, y=1.0, xref="paper", yref="paper", xanchor="left", yanchor="top", align="left", showarrow=False,
                       text="<br>".join(box), font=dict(size=12), bgcolor="rgba(255,255,255,0.95)", bordercolor="#444", borderwidth=1, borderpad=6)
    title = f"<b>{qc.title}</b> · field_id {i} · <b>pixel {k}</b> · {x['rule']} · {kind} <b>{F(x['date'])}</b> · cutoff {F(st['cut'])}"
    _layout(fig, title, dates.min() - pd.Timedelta(days=10), dates.max() + pd.Timedelta(days=10), 560)
    fig.update_xaxes(dtick="M3", tickformat="%b<br>%Y")
    fig.update_layout(legend=dict(y=-0.14), margin=dict(r=560), width=1700)
    if show: fig.show()
    return fig
