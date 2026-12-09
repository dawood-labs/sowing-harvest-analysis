"""Fall maize 2026 SOWING report with month-weeks (Week 1 = 1–7, Week 2 = 8–14, Week 3 = 15–21, Week 4 = 22–end of month), from the final sowing
polygons Aoi/districts_cropscan/<D>/fall_maize_2026/output/<D>_fall_maize_sowing_2026.gpkg (sowing_week column).
Writes Sowing_Harvest_Scripts/Fall_Maize_2026_Sowing_Report_MonthWeeks.docx (+ .csv).
"""
import glob
import pandas as pd, pyogrio
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

R = "/home/jovyan/Sowing_Harvest_Scripts/Aoi/districts_cropscan"
OUT = "/home/jovyan/Sowing_Harvest_Scripts/Fall_Maize_2026_Sowing_Report.docx"
MAY5 = {"Sheikhupura", "Lahore", "Gujranwala", "Mandi_Bahauddin", "Nankana_Sahib"}

parts = []
for f in sorted(glob.glob(f"{R}/*/fall_maize_2026/output/*_fall_maize_sowing_2026.gpkg")):
    d = pyogrio.read_dataframe(f, columns=["sowing_date", "sowing_week", "confidence", "area_acres"], read_geometry=False)
    d["D"] = f.split("/")[-4]; parts.append(d)
p = pd.concat(parts, ignore_index=True)
p["date"] = pd.to_datetime(p.sowing_date, format="%d-%b-%Y")
p["week"] = p.sowing_week.fillna("No date"); p["month"] = p.date.dt.strftime("%B").fillna("No date")
weeks = sorted(w for w in p.week.unique() if w != "No date")
months = [m for m in ["May", "June", "July", "August", "September", "October"] if m in set(p.month)]
dist = p.groupby("D").area_acres.sum().sort_values(ascending=False).index.tolist()
A_all = p.area_acres.sum()
p.groupby(["D", "week"]).area_acres.sum().unstack(fill_value=0).round(1).to_csv(OUT.replace(".docx", ".csv"))

doc = Document(); s = doc.sections[0]
s.page_width, s.page_height = Cm(29.7), Cm(21)
for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"): setattr(s, m, Cm(1.5))
st = doc.styles["Normal"]; st.font.name = "Arial"; st.font.size = Pt(10); st.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
for name, size in (("Title", 18), ("Heading 1", 14), ("Heading 2", 11)):
    h = doc.styles[name]; h.font.name = "Arial"; h.font.size = Pt(size); h.font.bold = True; h.font.color.rgb = RGBColor.from_string("1F3864")
    h.element.rPr.rFonts.set(qn("w:ascii"), "Arial"); h.element.rPr.rFonts.set(qn("w:hAnsi"), "Arial"); h.paragraph_format.keep_with_next = True

def shade(c, fill):
    pr = c._tc.get_or_add_tcPr(); e = OxmlElement("w:shd"); e.set(qn("w:val"), "clear"); e.set(qn("w:color"), "auto"); e.set(qn("w:fill"), fill); pr.append(e)
def table(headers, widths, body, num_from=1, size=9):
    tb = doc.add_table(rows=1, cols=len(headers)); tb.style = "Table Grid"; tb.alignment = WD_TABLE_ALIGNMENT.CENTER; tb.autofit = False
    for i, h in enumerate(headers):
        c = tb.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size); shade(c, "D9E2F3")
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER if i >= num_from else WD_ALIGN_PARAGRAPH.LEFT
    tr = tb.rows[0]._tr.get_or_add_trPr(); e = OxmlElement("w:tblHeader"); e.set(qn("w:val"), "true"); tr.append(e)
    for cells, bold, fills in body:
        rc = tb.add_row().cells
        for i, v in enumerate(cells):
            rc[i].text = ""; r = rc[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size); r.bold = bold
            if i >= num_from: rc[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
            f = fills.get(i) if isinstance(fills, dict) else fills
            if f: shade(rc[i], f)
    for i, w in enumerate(widths):
        tb.columns[i].width = Cm(w)
        for row in tb.rows: row.cells[i].width = Cm(w)
nm = lambda D: D.replace("_", " ") + (" *" if D in MAY5 else "")
pct = lambda a, b: f"{a / b * 100:.1f}%" if b else "—"
short = lambda w: w.split(" (")[0].replace("2026-", "") if w != "No date" else w          # '08 W2'
span = lambda w: w.split("(")[1].rstrip(")") if "(" in w else ""

doc.add_paragraph("Fall Maize 2026 — Sowing Report (mahine ke hafte)", style="Title")
doc.add_paragraph().add_run(f"{len(dist)} districts (Crop-Scan boundary) · {A_all:,.0f} acres · final sowing polygons").italic = True
doc.add_paragraph("Hafte kaise bane", style="Heading 1")
table(["Hafta", "Din", "30 din wala mahina", "31 din wala mahina"], [3, 5, 5, 5],
      [(["Week 1", "1 – 7", "7 din", "7 din"], False, None), (["Week 2", "8 – 14", "7 din", "7 din"], False, None),
       (["Week 3", "15 – 21", "7 din", "7 din"], False, None), (["Week 4", "22 – mahine ka aakhir", "22–30 = 9 din", "22–31 = 10 din"], False, None)], 1)
doc.add_paragraph().add_run("Label: '2026-08 Week 2 (08 Aug - 14 Aug)'.  * = NDVI 12 May se (Sheikhupura, Lahore, Gujranwala, Mandi Bahauddin, Nankana Sahib).").italic = True

# ---- Punjab by week
doc.add_paragraph("Punjab — hafte ke hisaab se", style="Heading 1")
pw = p.groupby("week").area_acres.sum()
top = pw.drop("No date", errors="ignore").max()
body = [([short(w), span(w), f"{pw[w]:,.0f}", pct(pw[w], A_all)], False, "FFF2CC" if pw[w] == top else None) for w in weeks]
if "No date" in pw: body.append((["No date", "", f"{pw['No date']:,.0f}", pct(pw['No date'], A_all)], False, None))
body.append((["Kul", "", f"{A_all:,.0f}", "100%"], True, "EDEDED"))
table(["Hafta", "Tareekhein", "Acres", "%"], [3, 5, 4, 3], body, 2)

# ---- District × month
doc.add_paragraph("District — mahine ke hisaab se (% area)", style="Heading 1")
dm = p.groupby(["D", "month"]).area_acres.sum().unstack(fill_value=0)
body = []
for i, D in enumerate(dist):
    A = dm.loc[D].sum(); mx = max(dm.loc[D].get(m, 0) for m in months)
    body.append(([i + 1, nm(D), f"{A:,.0f}"] + [pct(dm.loc[D].get(m, 0), A) if dm.loc[D].get(m, 0) else "—" for m in months], False,
                 {3 + k: "FFF2CC" for k, m in enumerate(months) if dm.loc[D].get(m, 0) == mx and mx > 0}))
tm = dm.sum()
body.append((["", "Kul", f"{A_all:,.0f}"] + [pct(tm.get(m, 0), A_all) for m in months], True, "EDEDED"))
table(["#", "District", "Acres"] + months, [0.8, 4.2, 2.6] + [2.6] * len(months), body, 2)

# ---- District × week (% area) — wide table
doc.add_paragraph("District — hafte ke hisaab se (% area)", style="Heading 1")
dw = p.groupby(["D", "week"]).area_acres.sum().unstack(fill_value=0)
wk = [w for w in weeks if dw[w].sum() / A_all >= 0.001]           # hide weeks < 0.1 % of Punjab
body = []
for i, D in enumerate(dist):
    A = dw.loc[D].sum(); mx = dw.loc[D][wk].max()
    body.append(([nm(D)] + [f"{dw.loc[D][w] / A * 100:.1f}" if dw.loc[D][w] else "" for w in wk], False,
                 {1 + k: "FFF2CC" for k, w in enumerate(wk) if dw.loc[D][w] == mx and mx > 0}))
body.append((["Kul"] + [f"{dw[w].sum() / A_all * 100:.1f}" for w in wk], True, "EDEDED"))
cw = (29.7 - 3.0 - 3.8) / len(wk)
table(["District"] + [short(w) for w in wk], [3.8] + [cw] * len(wk), body, 1, size=7)
doc.add_paragraph().add_run("Har cell = us district ke area ka %. Peela = district ka sab se bada hafta. Column naam: '08 Week 2' = August Week 2.").italic = True

# ---- per district pages
for D in dist:
    doc.add_page_break()
    d = p[p.D == D]; A = d.area_acres.sum()
    doc.add_paragraph(nm(D), style="Heading 1")
    doc.add_paragraph(f"Kul {A:,.0f} acres · {len(d):,} polygons · median sowing {d.date.median():%d-%b} · low confidence {pct(d.area_acres[d.confidence == 'low'].sum(), A)}")
    doc.add_paragraph("Hafte ke hisaab se", style="Heading 2")
    g = d.groupby("week").area_acres.agg(["sum", "count", "mean", "max"])
    mx = g["sum"].drop("No date", errors="ignore").max()
    body = [([short(w), span(w), f"{r['sum']:,.0f}", pct(r['sum'], A), f"{int(r['count']):,}", f"{r['mean']:.2f}", f"{r['max']:.1f}"], False,
             "FFF2CC" if r["sum"] == mx else None) for w, r in g.iterrows()]
    body.append((["Kul", "", f"{A:,.0f}", "100%", f"{len(d):,}", f"{d.area_acres.mean():.2f}", f"{d.area_acres.max():.1f}"], True, "EDEDED"))
    table(["Hafta", "Tareekhein", "Acres", "%", "Polygons", "Avg (ac)", "Max (ac)"], [2.5, 4.5, 3, 2.5, 2.8, 2.5, 2.5], body, 2)
    doc.add_paragraph("Mahine ke hisaab se", style="Heading 2")
    g = d.groupby("month").area_acres.agg(["sum", "count"]); g = g.loc[[m for m in months + ["No date"] if m in g.index]]
    mx = g["sum"].max()
    body = [([m, f"{r['sum']:,.0f}", pct(r['sum'], A), f"{int(r['count']):,}"], False, "FFF2CC" if r["sum"] == mx else None) for m, r in g.iterrows()]
    table(["Mahina", "Acres", "%", "Polygons"], [3.5, 3, 2.5, 2.8], body, 1)
doc.save(OUT); print("saved", OUT)
print((pw / A_all * 100).round(1).to_string())
