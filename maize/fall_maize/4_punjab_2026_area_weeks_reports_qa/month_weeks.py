"""Sowing week = week of the MONTH: W1 = 1–7, W2 = 8–14, W3 = 15–21, W4 = 22–end of month (9 days in 30-day months, 10 in 31-day).
Label: '2026-08 Week 2 (08 Aug - 14 Aug)'. Updates the <col> column in place (SQL UPDATE on the GPKG table, nothing else changes).
    python month_weeks.py <gpkg> [<gpkg> ...]
"""
import sqlite3, sys, calendar, datetime

def label(date_text, year_ok=True):
    if not date_text:
        return None
    d = datetime.datetime.strptime(date_text, "%d-%b-%Y")
    w = min(4, (d.day - 1) // 7 + 1)
    first = 1 + (w - 1) * 7
    last = first + 6 if w < 4 else calendar.monthrange(d.year, d.month)[1]
    m = d.strftime("%b")
    return f"{d.year}-{d.month:02d} Week {w} ({first:02d} {m} - {last:02d} {m})"

def sql_label(c):
    """Same label as label() written in SQL (for an in-place UPDATE through GDAL / SpatiaLite)."""
    day = f"CAST(substr({c},1,2) AS INTEGER)"; mon = f"substr({c},4,3)"; yr = f"substr({c},8,4)"
    mm = "CASE " + " ".join(f"WHEN {mon}='{calendar.month_abbr[i]}' THEN '{i:02d}'" for i in range(1, 13)) + " END"
    w = f"(CASE WHEN {day}<=7 THEN 1 WHEN {day}<=14 THEN 2 WHEN {day}<=21 THEN 3 ELSE 4 END)"
    first = f"((({w})-1)*7+1)"
    feb = f"(CASE WHEN (CAST({yr} AS INTEGER)%4=0 AND CAST({yr} AS INTEGER)%100<>0) OR CAST({yr} AS INTEGER)%400=0 THEN 29 ELSE 28 END)"
    mlen = f"(CASE WHEN {mon} IN ('Apr','Jun','Sep','Nov') THEN 30 WHEN {mon}='Feb' THEN {feb} ELSE 31 END)"
    last = f"(CASE WHEN {w}<4 THEN {first}+6 ELSE {mlen} END)"
    return (f"CASE WHEN {c} IS NULL OR {c}='' THEN NULL ELSE {yr}||'-'||{mm}||' Week '||{w}||' ('||printf('%02d',{first})||' '||{mon}"
            f"||' - '||printf('%02d',{last})||' '||{mon}||')' END")

def update(gpkg, date_col="sowing_date", week_col="sowing_week"):
    from osgeo import ogr
    ds = ogr.Open(gpkg, 1); lyr = ds.GetLayer(0); tab = lyr.GetName()
    ds.ExecuteSQL(f'UPDATE "{tab}" SET "{week_col}" = {sql_label(date_col)}')
    n = ds.GetLayer(0).GetFeatureCount(); ds = None
    return n

if __name__ == "__main__":
    for g in sys.argv[1:]:
        print(g.split("/")[-1], update(g), "rows")
