"""EXPERIMENT (not in the pipeline yet): cane sowing with an adaptive rise/dip level.

Boss v2.7 counts a rise / dip only where NDVI ≤ 0.35 (max_val_threshold). A real harvest whose bottom stays above 0.35
(e.g. trash / weeds / mixed pixel: 0.80 → 0.37) is then missed. Adaptive version: 0.35 stays, and in addition every
DEEP valley (drop ≥ VALLEY_MIN_DROP, bottom ≤ VALLEY_MAX_BOTTOM) gets its own level = bottom + VALLEY_LEVEL_FRACTION × drop
(≈ 0.35 for a normal 0.80 → 0.15 harvest), applied only to the run of bands around the bottom. Everything else
(pairing, intercrop, ratoon-cycle checks, start date) is the boss / pipeline code unchanged.
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import json
import os

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from scipy.signal import find_peaks

VALLEY_MIN_DROP = 0.30          # only deep valleys (harvest-like) get their own level — used when VALLEY_DROP_MODE = "fixed"
VALLEY_DROP_MODE = "relative"   # "relative": needed drop = VALLEY_DROP_FRACTION × the pixel's own range (p95 − p5), within VALLEY_DROP_LIMITS
VALLEY_DROP_FRACTION = 0.40     # e.g. range 0.15 → 0.78: 0.4 × 0.63 = 0.25
VALLEY_DROP_LIMITS = (0.25, 0.35)       # floor 0.20 changed more (Ratoon 2 15 → 8.5 %) for the same fixes
VALLEY_LEVEL_FRACTION = 0.30    # level = bottom + 0.30 × drop  (0.80 → 0.15 gives ≈ 0.35, the boss value)
VALLEY_MAX_BOTTOM = 0.50        # a valley whose bottom is above this is not a harvest
VALLEY_MIN_BOTTOM = 0.30        # own level only for valleys the boss level (0.35) misses or barely touches; deeper ones stay exactly as boss
ONE_CROP_CHECK = True           # a ratoon cycle R→H must be ONE crop: no valley inside it with drop ≥ INNER_VALLEY_DROP and bottom ≤ VALLEY_MAX_BOTTOM
CLOUD_VALLEY_CHECK = True       # FINAL (Oct 2026): a valley the valley rule would add that recovers 75 % within 30 days is cloud → no own level
REPLANT_AFTER_RATOON_2 = True   # FINAL (Oct 2026): a 3rd valid cane cycle behind Ratoon 2 (plant + R1 + R2 done) → replanted → New Sowing
BARE_WIGGLE_CHECK = True        # FINAL (Oct 2026): a rise that starts ≤ 0.35, never takes NDVI above 0.35 and is followed by a dip within 90 days
BARE_WIGGLE_DAYS = 90           #       is a wiggle on a bare field, not a new crop → not counted
DIP_AFTER_RISE = True           # FINAL (Oct 2026): a dip within 90 days after a rise that falls < 0.15 from the highest NDVI since that rise is a wobble of the growing crop, not a harvest
BARE_GAP_CHECK = True           # FINAL (Oct 2026): regrowth is counted from the FIRST dip of a bare period (field stayed ≤ 0.35 between that dip and H),
                                #       i.e. how long the land really stayed empty; too long → the cycle fails (new planting)
INTERCROP_RATOON = True         # FINAL (Oct 2026): latest rise R0 is an "intercrop" rise but the crop came back fast after the harvest (regrowth < limit)
                                #       → it is a ratoon with a short crop / dip inside, not a new planting: the normal cycle checks decide
NEW_SOWING_2 = True             # FINAL (Oct 2026): class 4 "New Sowing 2" = New Sowing whose previous crop R1→H1 was a full cane cycle
                                #       (length 6.75 months–1.5 years, green ≥ GREEN_MIN_DAYS, one crop) or replanted after Ratoon 2
CLASS_NAMES = {1: "New Sowing", 2: "Ratoon 1", 3: "Ratoon 2", 4: "New Sowing 2"}
GREEN_CYCLE_CHECK = True        # FINAL (Oct 2026): a ratoon cycle R→H must stay green (NDVI ≥ 0.35) at least GREEN_MIN_DAYS — a shorter green crop is another crop, not cane
GREEN_MIN_DAYS = 150            #       (real ratoon cycles: 1 % < 135 d, median 265 d; field 1124 maize/other crop = 80 d)
GREEN_LEVEL = 0.35
EXCLUDE_BEFORE_PAIRING = True   # boss drops the last exclusion_days events AFTER the rise–dip pairing, so an ignored late rise can still
                                # push a valid one out of the chain (e.g. a Dec rise makes the chain skip a Mar rise) → drop them BEFORE pairing
INNER_VALLEY_DROP = 0.25        # (kharif + rabi = two humps → not a cane cycle)  — used when INNER_MODE = "fixed"
INNER_MODE = "relative"         # "relative": inner valley = second crop if it falls INNER_FRACTION of the way down the cycle's own height
INNER_FRACTION = 0.75           # peak − valley bottom ≥ 0.75 × (peak − cycle bottom): the field was nearly empty again (0.5 / 0.65 also caught cane winter dips)
INNER_MIN_DROP = 0.10           # ignore tiny wiggles (noise)
SECOND_CROP_MIN_DAYS = 90       # a second crop needs time: valley → harvest ≥ 90 days (rabi ~100–150 d); a shorter gap is a cane winter dip
BAND_DAYS = 5


def bare_wiggles(y, dip, rise, max_val, step_days=5):
    """Drop rise runs that start ≤ max_val, keep NDVI ≤ max_val up to the next dip, and meet that dip within BARE_WIGGLE_DAYS."""
    rise = rise.copy()
    d = np.diff(np.r_[0, rise.astype(int), 0])
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        nd = np.where(dip[b:])[0]
        if y[a] > max_val or not len(nd):
            continue
        end = b + nd[0]
        if (end - a) * step_days < BARE_WIGGLE_DAYS and np.nanmax(y[a:end + 1]) <= max_val:
            rise[a:b] = False
    return rise


def dip_after_rise(y, dip, rise, days=90, drop=0.15, step_days=5):
    """Drop a dip run that comes ≤ `days` after a rise (no other event between) and falls < `drop` from the highest NDVI since that rise."""
    dip = dip.copy(); n = len(y)
    re_ = np.where(np.diff(np.r_[0, rise.astype(int), 0]) == -1)[0]
    de_ = np.where(np.diff(np.r_[0, dip.astype(int), 0]) == -1)[0]
    d = np.diff(np.r_[0, dip.astype(int), 0])
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        pr = re_[re_ <= a]; pd_ = de_[de_ <= a]
        if not len(pr) or (len(pd_) and pd_[-1] > pr[-1]):
            continue
        r_end = pr[-1]
        if (a - r_end) * step_days > days:
            continue
        nr = np.where(rise[b:])[0]; stop = min(n, a + 18, b + nr[0] + 1 if len(nr) else n)
        if np.nanmax(y[r_end:a + 1]) - np.nanmin(y[a:stop]) < drop:
            dip[a:b] = False
    return dip


def level_mask(y, max_val, adaptive=True):
    """Bands where a rise / dip may start + the valleys that got their own level [(band, bottom, drop, level)]."""
    lvl = y <= max_val
    valleys = []
    if not adaptive:
        return lvl, valleys
    D = VALLEY_MIN_DROP
    if VALLEY_DROP_MODE == "relative":
        D = float(np.clip(VALLEY_DROP_FRACTION * (np.nanpercentile(y, 95) - np.nanpercentile(y, 5)), *VALLEY_DROP_LIMITS))
    m, p = find_peaks(-y, prominence=D)
    for i, pr, a, b in zip(m, p["prominences"], p["left_bases"], p["right_bases"]):
        if y[i] > VALLEY_MAX_BOTTOM or y[i] <= VALLEY_MIN_BOTTOM:
            continue
        if CLOUD_VALLEY_CHECK:                                   # fast recovery = cloud / shadow, not a harvest
            back = y[i] + 0.75 * pr
            j = np.where(y[i:b + 1] >= back)[0]
            if len(j) and j[0] * 5 <= 30:
                continue
        t = max(max_val, y[i] + VALLEY_LEVEL_FRACTION * pr)
        lo, hi = i, i                                   # only the run around the bottom (later wiggles are not a new harvest)
        while lo > a and y[lo - 1] <= t:
            lo -= 1
        while hi < b and y[hi + 1] <= t:
            hi += 1
        lvl[lo:hi + 1] = True
        valleys.append((int(i), float(y[i]), float(pr), float(t)))
    return lvl, valleys


class Setup:
    """Everything the classification needs for one set of band dates (as ndvi_to_sugarcane_age_raster)."""
    def __init__(self, lib, age_params, dates):
        hp = dict(age_params); hp.pop("nodata_value", None)
        self.L, self.hp = lib, hp
        self.dt = pd.to_datetime(list(dates))
        self.cut = pd.Timestamp(hp["cutoff_date_str"])
        self.day = self.dt.values.astype("datetime64[D]").astype(np.int64)
        self.cut_day = int(np.datetime64(self.cut.date()).astype("datetime64[D]").astype(np.int64))
        self.win_end = np.searchsorted(self.day, self.day + hp.get("intra_crop_window_days", lib.INTRA_DEFAULT_WINDOW_DAYS), side="right") - 1
        msm = hp["min_season_months"]; im = int(msm); fd = int(round((msm - im) * 30.436875))
        self.season_thr = np.array([int(np.datetime64((d + relativedelta(months=im, days=fd)).normalize(), "D").astype(np.int64)) for d in self.dt])
        self.rgl = np.array([lib.RAPID_GROWTH_DAYS_BY_HARVEST_MONTH.get(int(m), hp["rapid_growth_days"]) for m in self.dt.month])
        self._rgl_base = self.rgl.copy()
        self.max_dur = hp["max_season_years"] * 365.25
        self.drop = hp.get("intra_crop_min_drop", lib.INTRA_DEFAULT_MIN_DROP)
        self.bm = np.asarray(self.dt.month)

    def classify(self, y, adaptive=True):
        """class (1/2/3), start day number or nan, start rule, valid events, valleys, start dict."""
        L, hp = self.L, self.hp
        y = np.asarray(y, dtype=np.float32)
        lvl, valleys = level_mask(y, hp["max_val_threshold"], bool(adaptive))
        dy = np.gradient(y)
        dip = (dy < -hp["rate_threshold"]) & lvl
        rise = (dy > hp["rate_threshold"]) & lvl
        if adaptive and EXCLUDE_BEFORE_PAIRING:
            late = self.day > self.cut_day - hp["exclusion_days"]
            dip, rise = dip & ~late, rise & ~late
        if adaptive and BARE_WIGGLE_CHECK:
            rise = bare_wiggles(y, dip, rise, hp["max_val_threshold"])
        if adaptive and DIP_AFTER_RISE:
            dip = dip_after_rise(y, dip, rise)
        ev = {}
        c = int(L._classify_pixel(y, dip, rise, self.day, self.win_end, self.season_thr, self.cut_day, hp["min_distance"], self.drop,
                                  hp["exclusion_days"], self.rgl, self.max_dur, out=ev))
        ic = False
        if adaptive and INTERCROP_RATOON and c == 1:
            c, ic = self.intercrop_ratoon(ev.get("valid", []), c)
        inner = None
        if adaptive and ONE_CROP_CHECK and c in (2, 3):
            c, inner = self.one_crop(y, ev.get("valid", []), c)
        bare = None
        if adaptive and BARE_GAP_CHECK and c in (2, 3):
            c, bare = self.bare_gap(y, dip, ev.get("valid", []), c)
        short = None
        if adaptive and GREEN_CYCLE_CHECK and c in (2, 3):
            c, short = self.green_check(y, ev.get("valid", []), c)
        self.replanted = False
        if adaptive and REPLANT_AFTER_RATOON_2 and c == 3 and self.third_cycle(y, ev.get("valid", [])):
            c, self.replanted = 1, True
        if adaptive and NEW_SOWING_2 and c == 1 and (self.replanted or self.prev_cane(y, ev.get("valid", []))):
            c = 4
        st = L._start_date_pixel(y, self.day, ev.get("valid", []), 1 if c == 4 else c, self.bm, self.cut_day, hp["exclusion_days"])
        return dict(y=y, ic=ic, inner=inner, short=short, bare=bare, cls=c, start=(st["date"] if st else np.nan), rule=(st["rule"] if st else 0), valid=ev.get("valid", []),
                    valleys=valleys, dip=dip, rise=rise, st=st)


def _inner_valleys(y, a, b):
    """Valleys strictly inside bands a (rise) .. b (harvest dip) that mean a second crop.
    fixed: drop ≥ INNER_VALLEY_DROP and bottom ≤ VALLEY_MAX_BOTTOM.
    relative: the valley falls into the lower part of THIS cycle: peak − bottom ≥ INNER_FRACTION × (peak − cycle bottom)."""
    if b - a < 3:
        return []
    seg = y[a:b + 1]
    if INNER_MODE == "fixed":
        m, p = find_peaks(-seg, prominence=INNER_VALLEY_DROP)
        return [(a + i, float(seg[i]), float(pr)) for i, pr in zip(m, p["prominences"]) if seg[i] <= VALLEY_MAX_BOTTOM]
    base = min(float(y[a]), float(np.min(y[b:min(len(y), b + 13)])))     # cycle bottom: rise start / bottom of the harvest valley
    m, p = find_peaks(-seg, prominence=INNER_MIN_DROP)
    out = []
    for i, pr in zip(m, p["prominences"]):
        peak = float(np.max(seg[:i + 1]))                    # crop peak before the valley
        h = peak - base
        if h > 0 and (peak - seg[i]) >= INNER_FRACTION * h and (b - (a + i)) * BAND_DAYS >= SECOND_CROP_MIN_DAYS:
            out.append((a + i, float(seg[i]), float(peak - seg[i])))
    return out


def _one_crop(self, y, valid, c):
    """Ratoon cycles must be one crop each; a cycle with an inner valley (two crops) fails → class steps down."""
    k = 0
    while k < len(valid) and not valid[k][2]:
        k += 1
    seq = valid[k:]
    v1 = _inner_valleys(y, seq[2][1], seq[1][1]) if len(seq) >= 3 else []      # R1 → H1
    if v1:
        return 1, ("cycle 1", v1)
    if c == 3:
        v2 = _inner_valleys(y, seq[4][1], seq[3][1]) if len(seq) >= 5 else []  # R2 → H2
        if v2:
            return 2, ("cycle 2", v2)
    return c, None


Setup.one_crop = _one_crop


def green_days(y, a, b):
    """Days between bands a (rise) .. b (harvest dip) with NDVI ≥ GREEN_LEVEL."""
    return int((np.asarray(y[a:b + 1]) >= GREEN_LEVEL).sum() * BAND_DAYS)


def _green_check(self, y, valid, c):
    """Each ratoon cycle must be green as long as cane; a short green crop fails the cycle → class steps down."""
    k = 0
    while k < len(valid) and not valid[k][2]:
        k += 1
    seq = valid[k:]
    g1 = green_days(y, seq[2][1], seq[1][1]) if len(seq) >= 3 else GREEN_MIN_DAYS
    if g1 < GREEN_MIN_DAYS:
        return 1, ("cycle 1", g1)
    if c == 3 and len(seq) >= 5:
        g2 = green_days(y, seq[4][1], seq[3][1])
        if g2 < GREEN_MIN_DAYS:
            return 2, ("cycle 2", g2)
    return c, None


Setup.green_check = _green_check


def _intercrop_ratoon(self, valid, c):
    """R0 flagged intercrop but regrowth after H1 within the ratoon limit → classify with the boss cycle checks, R0 counted as a ratoon rise."""
    k = 0
    while k < len(valid) and not valid[k][2]:
        k += 1
    q = valid[k:]
    if len(q) < 3 or not q[0][3] or (q[0][0] - q[1][0]) >= self.rgl[q[1][1]] or self.cut_day - q[0][0] > self.max_dur:
        return c, False
    ok = lambda r_new, d_prev, r_prev: ((r_new[0] - d_prev[0]) < self.rgl[d_prev[1]] and d_prev[0] > self.season_thr[r_prev[1]]
                                        and (d_prev[0] - r_prev[0]) <= self.max_dur)
    if not ok(q[0], q[1], q[2]):
        return c, False
    if len(q) >= 5 and not q[2][3]:
        return (3 if ok(q[2], q[3], q[4]) else 2), True
    return 2, True


Setup.intercrop_ratoon = _intercrop_ratoon


def _prev_cane(self, y, valid):
    """True if the crop before the latest one (R1 → H1) was a full cane cycle: length, green days, one crop."""
    k = 0
    while k < len(valid) and not valid[k][2]:
        k += 1
    q = valid[k:]
    if len(q) < 3 or self.cut_day - q[0][0] > self.max_dur:
        return False
    h1, r1 = q[1], q[2]
    ok = h1[0] > self.season_thr[r1[1]] and (h1[0] - r1[0]) <= self.max_dur and green_days(y, r1[1], h1[1]) >= GREEN_MIN_DAYS
    return bool(ok and not (ONE_CROP_CHECK and _inner_valleys(y, r1[1], h1[1])))


Setup.prev_cane = _prev_cane


def _bare_gap(self, y, dip, valid, c):
    """Regrowth from the first dip of the bare period before each harvest H (NDVI never above max_val from that dip to H)."""
    k = 0
    while k < len(valid) and not valid[k][2]:
        k += 1
    seq = valid[k:]
    mv = self.hp["max_val_threshold"]
    onsets = np.flatnonzero(np.diff(dip.view(np.int8), prepend=0) == 1)
    for n, (i_new, i_h) in enumerate(((0, 1), (2, 3))):
        if len(seq) <= i_h + 1 or (n == 1 and c != 3):
            break
        r_new, h = seq[i_new], seq[i_h]
        first = h[1]
        for o in onsets[::-1]:
            if o < h[1] and o > seq[i_h + 1][1] and np.nanmax(y[o:h[1] + 1]) <= mv:
                first = int(o)
        if first < h[1] and (r_new[0] - self.day[first]) >= self.rgl[first]:
            return (1 if n == 0 else 2), (f"cycle {n + 1}", int(self.day[first]), int(r_new[0] - self.day[first]), int(self.rgl[first]))
    return c, None


Setup.bare_gap = _bare_gap


def _third_cycle(self, y, valid):
    """True if behind Ratoon 2 a 3rd full cane cycle (R2 ← H3 ← R3) also passes the boss checks and the one-crop check."""
    k = 0
    while k < len(valid) and not valid[k][2]:
        k += 1
    seq = valid[k:]
    if len(seq) < 7 or seq[4][3]:
        return False
    r_new, d_prev, r_prev = seq[4], seq[5], seq[6]
    ok = ((r_new[0] - d_prev[0]) < self.rgl[d_prev[1]] and d_prev[0] > self.season_thr[r_prev[1]]
          and (d_prev[0] - r_prev[0]) <= self.max_dur)
    ok = ok and not (GREEN_CYCLE_CHECK and green_days(y, r_prev[1], d_prev[1]) < GREEN_MIN_DAYS)
    return bool(ok and not (ONE_CROP_CHECK and _inner_valleys(y, r_prev[1], d_prev[1])))


Setup.third_cycle = _third_cycle




def age_params(work_dir):
    return json.load(open(os.path.join(work_dir, "outputs", "execution_metrics.json")))["machine_info"]["pipeline_config"]["age_params"]


# ------------------------------------------------------------------ QC: the whole 3.75 years, every step, old vs new
def explain(s, r):
    """Cycle checks and the reason for the class (same rules as _classify_pixel)."""
    T = lambda d: pd.Timestamp(int(d), unit="D")
    F = lambda d: f"{T(d):%d-%b-%Y}"
    valid, y = r["valid"], r["y"]; k = 0
    while k < len(valid) and not valid[k][2]:
        k += 1
    seq = valid[k:]; lines = []

    def cycle(n, r_new, d_prev, r_prev):
        """Adds the check line; returns None if the cycle is a cane ratoon cycle, else the reason it is not."""
        regrow, limit = r_new[0] - d_prev[0], int(s.rgl[d_prev[1]])
        length, need = d_prev[0] - r_prev[0], int(s.season_thr[r_prev[1]] - r_prev[0])
        ok = [regrow < limit, d_prev[0] > s.season_thr[r_prev[1]], length <= s.max_dur]
        g = green_days(y, r_prev[1], d_prev[1]) if GREEN_CYCLE_CHECK else None
        line = (f"<b>Cycle {n}</b>: regrowth after H{n} {F(d_prev[0])} = {regrow} d (limit {limit} d) {'✔' if ok[0] else '✖'}; "
                f"crop R{n}→H{n} = {length} d (need > {need} d {'✔' if ok[1] else '✖'}, ≤ {s.max_dur:.0f} d {'✔' if ok[2] else '✖'})")
        if g is not None:
            line += f"; green ≥ {GREEN_LEVEL} = {g} d (need ≥ {GREEN_MIN_DAYS} d {'✔' if g >= GREEN_MIN_DAYS else '✖'})"
        lines.append(line)
        if not ok[0]:
            return f"after harvest H{n} {F(d_prev[0])} the crop started growing only after {regrow} d (a ratoon regrows within {limit} d) → new planting"
        if not ok[1]:
            return f"the crop R{n}→H{n} lasted only {length} d (cane needs > {need} d) → it was not cane"
        if not ok[2]:
            return f"the crop R{n}→H{n} lasted {length} d (more than {s.max_dur:.0f} d) → not one cane cycle"
        if g is not None and g < GREEN_MIN_DAYS:
            return f"the crop R{n}→H{n} was green (NDVI ≥ {GREEN_LEVEL}) only {g} d (cane ≥ {GREEN_MIN_DAYS} d) → another crop, not cane"
        return None
    if len(seq) < 3:
        why = f"only {len(seq)} counted event(s) from the latest rise → New Sowing"
    elif seq[0][3] and not r.get("ic"):
        why = "latest rise R0 is an intercrop rise → New Sowing"
    elif s.cut_day - seq[0][0] > s.max_dur:
        why = f"latest rise R0 older than {s.max_dur:.0f} d → New Sowing"
    elif (f1 := cycle(1, seq[0], seq[1], seq[2])):
        why = f"cycle 1: {f1} → New Sowing"
    elif len(seq) >= 5 and not seq[2][3]:
        f2 = cycle(2, seq[2], seq[3], seq[4])
        why = f"cycle 1 ✔; cycle 2: {f2} → Ratoon 1" if f2 else "cycle 1 ✔, cycle 2 ✔ → Ratoon 2"
    else:
        why = "cycle 1 ✔ (no second full cycle) → Ratoon 1"
    if r.get("ic") and r["cls"] in (2, 3):
        why = "R0 has a short crop / dip on top (intercrop rise) but the crop came back fast after H1 → ratoon; " + why
    if getattr(s, "replanted", False) and r["cls"] in (1, 4):
        why = "3 cane cycles before (plant + Ratoon 1 + Ratoon 2) → field replanted → New Sowing"
    if r.get("bare"):
        cyc, d0, gap, lim = r["bare"]
        why = (f"{cyc}: the field became empty on {F(d0)} (first harvest dip) and the crop started growing only {gap} d later "
               f"(a ratoon regrows within {lim} d) → new planting → " + ("New Sowing" if cyc == "cycle 1" else "Ratoon 1"))
    if r.get("inner") and r["cls"] in ((1, 4) if r["inner"][0] == "cycle 1" else (2,)):
        cyc, vv = r["inner"]; T2 = lambda i: f"{s.dt[i]:%d-%b-%Y}"
        why = (f"{cyc} has a second crop inside: valley {T2(vv[0][0])} (bottom {vv[0][1]:.2f}, drop {vv[0][2]:.2f}) → not one cane crop → "
               + ("New Sowing" if cyc == "cycle 1" else "Ratoon 1"))
    if r["cls"] == 4:
        why += " · the crop before (R1→H1) was cane → <b>New Sowing 2</b> (cane replanted after cane)"
    return seq, lines, why


def plot(s, y, dates, r, title, show=True):
    import plotly.graph_objects as go
    L, hp = s.L, s.hp
    T = lambda d: pd.Timestamp(int(d), unit="D")
    F = lambda d: "—" if d is None or (isinstance(d, float) and np.isnan(d)) else f"{T(d):%d-%b-%Y}"
    names = CLASS_NAMES
    col = {1: "#2ca02c", 2: "#ff7f0e", 3: "#d62728", 4: "#17becf"}.get(r["cls"], "#555")
    seq, checks, why = explain(s, r)
    dates = pd.to_datetime(list(dates)); y = np.asarray(y)
    fig = go.Figure()
    excl = s.cut - pd.Timedelta(days=hp["exclusion_days"])
    fig.add_vrect(x0=excl, x1=s.cut, fillcolor="rgba(150,150,150,0.18)", line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(symbol="square", size=12, color="rgba(150,150,150,0.5)"),
                             name=f"last {hp['exclusion_days']} d before cutoff: not counted"))
    fig.add_hline(y=hp["max_val_threshold"], line=dict(color="gray", dash="dot", width=1))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="gray", dash="dot"), name=f"boss level {hp['max_val_threshold']}"))
    for k, (i, bottom, drop, lev) in enumerate(r["valleys"]):          # adaptive: own level of each deep valley
        if lev > hp["max_val_threshold"] + 1e-6:
            lo, hi = max(0, i - 6), min(len(y) - 1, i + 6)
            fig.add_trace(go.Scatter(x=[dates[lo], dates[hi]], y=[lev, lev], mode="lines", line=dict(color="#9467bd", width=3),
                                     name=f"valley {dates[i]:%b-%Y}: bottom {bottom:.2f}, drop {drop:.2f} → own level {lev:.2f}", showlegend=True))
    fig.add_trace(go.Scatter(x=dates, y=y, mode="lines", line=dict(color=col, width=3), name=f"smoothed NDVI ({names.get(r['cls'], r['cls'])})",
                             hovertemplate="%{x|%d-%b-%Y}<br>NDVI %{y:.3f}<extra></extra>"))
    used = {e[1] for e in r["valid"]}
    for mask, is_rise, name, sym, c in [(r["rise"], True, "rise onset (not in chain)", "triangle-up-open", "#2ca02c"), (r["dip"], False, "dip onset (not in chain)", "triangle-down-open", "#8c564b")]:
        on = [i for i in L._onsets(mask, hp["min_distance"]) if i not in used]
        if on:
            fig.add_trace(go.Scatter(x=dates[on], y=y[on], mode="markers", marker=dict(symbol=sym, size=10, color=c, line=dict(width=1.5, color=c)), name=name))
    rn, hn = 0, 1
    for e in seq:
        tag = f"R{rn}" if e[2] else f"H{hn}"
        if e[2]: rn += 1
        else: hn += 1
        c = "#ff7f0e" if e[3] else ("#2ca02c" if e[2] else "#8c564b")
        fig.add_trace(go.Scatter(x=[T(e[0])], y=[y[e[1]]], mode="markers+text", text=[f"<b>{tag}</b>"], textposition="top center",
                                 marker=dict(symbol="triangle-up" if e[2] else "triangle-down", size=16, color=c, line=dict(color="white", width=1)),
                                 name=f"{tag} {'rise' if e[2] else 'harvest dip'} {F(e[0])}" + (" (intercrop)" if e[3] else "")))
    fig.add_vline(x=s.cut, line=dict(color="black", dash="dash", width=1.5))
    st = r["st"] or {}
    if st.get("trough") is not None:
        fig.add_vline(x=T(st["trough"]), line=dict(color="#1f77b4", dash="dot", width=1.5))
    if not np.isnan(r["start"]):
        fig.add_vline(x=T(r["start"]), line=dict(color="#9467bd", dash="dash", width=2.5))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color="#9467bd", dash="dash"), name=f"start date {F(r['start'])}"))
    kind = "sowing date" if r["cls"] in (1, 4) else "ratoon start"
    box = [f"<b style='color:{col}'>Class: {names.get(r['cls'], r['cls'])}</b> · <b style='color:#9467bd'>{kind}: {F(r['start'])}</b> ({L.DATE_RULES.get(r['rule'], '—')})"]
    box += checks + [f"<b>→ {why}</b>"]
    fig.add_annotation(x=1.01, y=1.0, xref="paper", yref="paper", xanchor="left", yanchor="top", align="left", showarrow=False, text="<br>".join(box),
                       font=dict(size=12), bgcolor="rgba(255,255,255,0.95)", bordercolor="#444", borderwidth=1, borderpad=6)
    fig.update_layout(title=dict(text=title, font=dict(size=13)), height=520, width=1750, template="plotly_white", margin=dict(r=620, t=60, b=40),
                      legend=dict(orientation="h", y=-0.15, font=dict(size=10)))
    fig.update_xaxes(type="date", dtick="M3", tickformat="%b<br>%Y")
    fig.update_yaxes(range=[-0.02, 1.0], title_text="NDVI")
    if show: fig.show()
    return fig


class QC:
    """Pixels of the adaptive experiment GPKG + their smoothed curves (from the sowing run's grid chunks).
    Fast start: only the needed GPKG columns are read, and a grid's NDVI curves are loaded only when one of its pixels is shown."""
    COLS = ["field_id", "pixel_id", "lon", "lat", "area_acres", "cane_class", "start_date", "start_week", "date_rule",
            "old_class", "old_start_date", "change"]

    def __init__(self, work_dir, gpkg, poly=None, params=None):
        import glob, importlib, pyogrio, geopandas as gpd, rasterio
        os.environ["OUTPUT_ROOT"] = work_dir
        import cane_processing_lib as L
        self.L, self.work = importlib.reload(L), work_dir
        self.params = params or {}                                   # e.g. {"exclusion_days": 140} — overrides the run's age_params
        have = set(pyogrio.read_info(gpkg)["fields"])
        self.px = gpd.read_file(gpkg, ignore_geometry=True, columns=[c for c in self.COLS if c in have], use_arrow=True)
        pf = poly or gpkg.replace("_pixels_adaptive.gpkg", "_polygons_adaptive.gpkg").replace("_pixels.gpkg", "_polygons.gpkg").replace("_pixels_test.gpkg", "_polygons_test.gpkg").replace("_pixels_v07.gpkg", "_polygons_v07.gpkg")
        self.poly = gpd.read_file(pf, use_arrow=True) if pf != gpkg and os.path.exists(pf) else None     # smoothed polygons (the map output)
        self.files, self.bounds, self.grids, self.setup = {}, {}, {}, {}
        for f in sorted(glob.glob(os.path.join(work_dir, "chunks", "grid_*", "data_grid_*.npz"))):
            g = int(os.path.basename(f).split("_")[-1].split(".")[0])
            idx = os.path.join(work_dir, "chunks", f"grid_{g}", f"index_grid_{g}.tif")
            self.files[g] = (f, idx)
            with rasterio.open(idx) as src:
                self.bounds[g] = src.bounds
        print(f"{len(self.px):,} pixels | {len(self.files)} grid(s) | {gpkg}")

    def _grid(self, g):
        """NDVI curves + index raster + Setup of grid g (loaded once, on first use)."""
        if g not in self.grids:
            import rasterio
            f, idx = self.files[g]
            npz = np.load(f, allow_pickle=True)
            self.grids[g] = (npz["data"].astype("float32"), rasterio.open(idx))
            self.setup[g] = Setup(self.L, {**age_params(self.work), **self.params}, self.L.extract_dates(tuple(npz["dates"])))
        return self.grids[g], self.setup[g]

    def find(self, point=None, pixel_id=None):
        if pixel_id is not None:
            return self.px.index[self.px.pixel_id == pixel_id][0]
        x, y = [float(v) for v in str(point).replace(" ", "").split(",")[:2]]
        d = (self.px.lon - x) ** 2 + (self.px.lat - y) ** 2
        if d.min() > (9e-5) ** 2:                                       # lat,lon pasted the other way round
            d2 = (self.px.lon - y) ** 2 + (self.px.lat - x) ** 2
            if d2.min() < d.min():
                d = d2
        assert d.min() < (9e-5) ** 2, f"point {point} is not on a cane pixel (nearest {np.sqrt(d.min()) * 111000:.0f} m)"
        return d.idxmin()

    def curve(self, row):
        p = self.px.loc[row]
        for g, b in self.bounds.items():                       # only grids whose box contains the pixel
            if not (b.left <= p.lon <= b.right and b.bottom <= p.lat <= b.top):
                continue
            (C, src), s = self._grid(g)
            v = next(src.sample([(p.lon, p.lat)]))[0]
            if v >= 0:
                return C[int(round((v - g) * 1e6))], s
        raise ValueError("pixel not in the grid chunks")

    def compare(self, row, show=True):
        y, s = self.curve(row)
        p = self.px.loc[row]
        head = f"field_id {p.field_id} · pixel_id {p.pixel_id} · {p.lon:.6f}, {p.lat:.6f}"
        o, n = s.classify(y, adaptive=False), s.classify(y, adaptive=True)
        f1 = plot(s, y, s.dt, o, f"<b>OLD (boss level 0.35)</b> · {head}", show)
        f2 = plot(s, y, s.dt, n, f"<b>NEW (adaptive valley level)</b> · {head} · change: {p.change}", show)
        return f1, f2


def _qc_show(self, row, show=True):
    """Current (adaptive) result only: the whole 3.75 years with every step."""
    y, s = self.curve(row)
    p = self.px.loc[row]
    n = s.classify(y, adaptive=True)
    title = f"<b>Cane sowing / ratoon start</b> · field_id {p.field_id} · pixel_id {p.pixel_id} · {p.lon:.6f}, {p.lat:.6f}"
    if self.poly is not None:                                   # the polygon (map) this pixel belongs to
        from shapely.geometry import Point
        pp = self.poly[self.poly.field_id == p.field_id]
        hit = pp[pp.contains(Point(p.lon, p.lat))]
        if len(hit):
            h = hit.iloc[0]
            title += (f"<br><b>POLYGON (map): {h.cane_class} · {h.start_date}</b> · {h.area_acres:.2f} ac · {int(h.n_pixels)} px"
                      + ("" if (h.cane_class == p.cane_class and h.start_date == p.start_date) else "  (pixel differs: smoothing / small piece merged)"))
    fig = plot(s, y, s.dt, n, title, show=False)
    fig.update_layout(margin=dict(t=80))
    if show: fig.show()
    return fig


QC.show = _qc_show


def _qc_point(self, point, show=True):
    """QGIS coordinate → that pixel's graph (current rules)."""
    return self.show(self.find(point=point), show=show)


QC.point = _qc_point


def _qc_pixel(self, pixel_id, show=True):
    """pixel number (from the pixel GPKG or the <name>_pixel_index.tif raster in QGIS) → that pixel's graph."""
    return self.show(self.find(pixel_id=int(pixel_id)), show=show)


QC.pixel = _qc_pixel
