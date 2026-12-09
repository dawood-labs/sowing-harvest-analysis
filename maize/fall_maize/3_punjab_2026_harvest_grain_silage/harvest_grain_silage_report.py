"""Fall maize 2026 — Grain / Silage on the TOTAL area for 5 crop-age cut-offs (80, 85, 90, 95, 100 days).
Per harvest POLYGON (output/<D>_fall_maize_harvest_2026.gpkg): harvested = harvest − sowing; standing = 30 Nov − sowing.
Silage = crop age < cut-off, Grain = crop age >= cut-off. Pixels without a crop age (no sowing date / too soon) = "No date".
Writes Fall_Maize_2026_Grain_Silage_Report.docx (+ .csv) in Sowing_Harvest_Scripts/.
"""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import glob
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

R = "/home/jovyan/Sowing_Harvest_Scripts/Aoi/districts_cropscan"
OUT = "/home/jovyan/Sowing_Harvest_Scripts/Fall_Maize_2026_Grain_Silage_Report.docx"
CUTS = [80, 85, 90, 95, 100, 105, 110]

import pyogrio
from multiprocessing import Pool
STANDING_TO = pd.Timestamp("2026-11-30")      # standing crop: age = 30 Nov − sowing

def load(f):
    """Per HARVEST POLYGON (the delivered output gpkg): harvested = harvest − sowing; standing = 30 Nov − sowing."""
    D = f.split("/")[-3]
    a = pyogrio.read_dataframe(f"{R}/{D}/fall_maize_2026/output/{D}_fall_maize_grain_silage_2026.gpkg",
                               columns=["area_acres", "sowing_date", "harvest_date", "harvest_rule"], read_geometry=False, use_arrow=True)
    sow = pd.to_datetime(a.sowing_date, format="%d-%b-%Y"); hv = pd.to_datetime(a.harvest_date, format="%d-%b-%Y")
    age = (hv - sow).dt.days.astype("float64")
    age = age.where(hv.notna(), (STANDING_TO - sow).dt.days.where(a.harvest_rule == "standing"))
    return D, pd.DataFrame({"area_acres": a.area_acres.values, "rule": a.harvest_rule.values, "age": age.values})

with Pool(12) as pool:
    data = pool.map(load, sorted(glob.glob(f"{R}/*/fall_maize_2026/harvest_age.parquet")))
rows = []
for D, a in data:
    A = a.area_acres.sum()
    ok = a.age.notna()
    r = dict(District=D.replace("_", " "), Acres=A, NoDate=a.area_acres[~ok].sum())
    for X in CUTS:
        r[f"Silage_{X}"] = a.area_acres[ok & (a.age < X)].sum()
        r[f"Grain_{X}"] = a.area_acres[ok & (a.age >= X)].sum()
    rows.append(r)
t = pd.DataFrame(rows).sort_values("Acres", ascending=False).reset_index(drop=True)
tot = t.drop(columns="District").sum()
csv = t.copy()
for X in CUTS:
    csv[f"Silage_{X}_%"] = (csv[f"Silage_{X}"] / csv.Acres * 100).round(1); csv[f"Grain_{X}_%"] = (csv[f"Grain_{X}"] / csv.Acres * 100).round(1)
csv["NoDate_%"] = (csv.NoDate / csv.Acres * 100).round(1)
csv.round(0).to_csv(OUT.replace(".docx", ".csv"), index=False)

doc = Document(); s = doc.sections[0]
s.page_width, s.page_height = Cm(29.7), Cm(21)
for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"): setattr(s, m, Cm(1.5))
st = doc.styles["Normal"]; st.font.name = "Arial"; st.font.size = Pt(10); st.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
for name, size in (("Title", 18), ("Heading 1", 13)):
    h = doc.styles[name]; h.font.name = "Arial"; h.font.size = Pt(size); h.font.bold = True; h.font.color.rgb = RGBColor.from_string("1F3864")
    h.element.rPr.rFonts.set(qn("w:ascii"), "Arial"); h.element.rPr.rFonts.set(qn("w:hAnsi"), "Arial"); h.paragraph_format.keep_with_next = True

def shade(c, fill):
    p = c._tc.get_or_add_tcPr(); e = OxmlElement("w:shd"); e.set(qn("w:val"), "clear"); e.set(qn("w:color"), "auto"); e.set(qn("w:fill"), fill); p.append(e)
def table(head1, head2, widths, body):
    n = len(widths); tb = doc.add_table(rows=2, cols=n); tb.style = "Table Grid"; tb.alignment = WD_TABLE_ALIGNMENT.CENTER; tb.autofit = False
    for row, heads in ((0, head1), (1, head2)):
        for i, h in enumerate(heads):
            c = tb.rows[row].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(8); shade(c, "D9E2F3")
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for k in range(len(CUTS)):                                    # merge the cut-off header over its Silage / Grain columns
        a, b = tb.rows[0].cells[3 + 2 * k], tb.rows[0].cells[4 + 2 * k]; m = a.merge(b); m.text = ""
        r = m.paragraphs[0].add_run(head1[3 + 2 * k]); r.bold = True; r.font.size = Pt(8); m.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for i in (0, 1, 2):
        a, b = tb.rows[0].cells[i], tb.rows[1].cells[i]; m = a.merge(b); m.text = ""
        r = m.paragraphs[0].add_run(head1[i]); r.bold = True; r.font.size = Pt(8)
    for cells, bold, fill in body:
        rc = tb.add_row().cells
        for i, v in enumerate(cells):
            rc[i].text = ""; r = rc[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(8); r.bold = bold
            if i >= 2: rc[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if isinstance(fill, dict) and i in fill: shade(rc[i], fill[i])
            elif fill and not isinstance(fill, dict): shade(rc[i], fill)
            elif i >= 3 and (i - 3) % 2 == 0: shade(rc[i], "FFF2CC")
    for i, w in enumerate(widths):
        tb.columns[i].width = Cm(w)
        for row in tb.rows: row.cells[i].width = Cm(w)

doc.add_paragraph("Fall Maize 2026 — Silage / Grain (poore area par)", style="Title")
p = doc.add_paragraph()
p.add_run("Crop age = ").bold = True
p.add_run("kati hui fasal: harvest − sowing;  30 Nov tak khadi (standing) fasal: 30 Nov − sowing.   ")
p.add_run("Silage = ").bold = True; p.add_run("crop age cut-off se kam;  ")
p.add_run("Grain = ").bold = True; p.add_run("cut-off ya zyada.   % = district ke kul maize area ka.")

doc.add_paragraph("Har district — Silage % / Grain %", style="Heading 1")
h1 = ["#", "District", "Kul acres"] + [x for X in CUTS for x in (f"{X} din", "")]
h2 = ["", "", ""] + ["Silage", "Grain"] * len(CUTS)
pc = lambda a, b: f"{a / b * 100:.1f}%"
from add_crop_type import CUTOFF
def green(D):
    k = CUTS.index(CUTOFF[D.replace(" ", "_")]); return {3 + 2 * k: "00E000", 4 + 2 * k: "00E000"}
body = [([i + 1, r.District, f"{r.Acres:,.0f}"] + [v for X in CUTS for v in (pc(r[f"Silage_{X}"], r.Acres), pc(r[f"Grain_{X}"], r.Acres))], False, green(r.District))
        for i, r in t.iterrows()]
body.append((["", "PUNJAB (kul)", f"{tot.Acres:,.0f}"] + [v for X in CUTS for v in (pc(tot[f"Silage_{X}"], tot.Acres), pc(tot[f"Grain_{X}"], tot.Acres))], True, "EDEDED"))
table(h1, h2, [0.7, 3.3, 2.1] + [(29.7 - 3.0 - 6.1) / (2 * len(CUTS))] * (2 * len(CUTS)), body)
doc.add_paragraph().add_run(f"Harvest polygons (deliver hone wali file) se. Silage % + Grain % = 100%, sirf {tot.NoDate / tot.Acres * 100:.2f}% "
                            f"({tot.NoDate:,.0f} acres) ke chhote polygons mein sowing date nahi.").italic = True

doc.add_paragraph("Final — har district ka chuna hua cut-off (green)", style="Heading 1")
fin = []                                         # FINAL numbers straight from the delivered crop_type column
for i, r in t.iterrows():
    Dk = r.District.replace(" ", "_"); X = CUTOFF[Dk]
    ct = pyogrio.read_dataframe(f"{R}/{Dk}/fall_maize_2026/output/{Dk}_fall_maize_grain_silage_2026.gpkg", columns=["crop_type", "area_acres"], read_geometry=False)
    fin.append((r.District, X, ct.area_acres.sum(), ct.area_acres[ct.crop_type == "Silage"].sum(), ct.area_acres[ct.crop_type == "Grain"].sum()))
fin = pd.DataFrame(fin, columns=["D", "X", "A", "S", "G"])
tb = doc.add_table(rows=1, cols=7); tb.style = "Table Grid"; tb.alignment = WD_TABLE_ALIGNMENT.CENTER
for i, h in enumerate(["#", "District", "Cut-off (din)", "Silage acres", "Silage %", "Grain acres", "Grain %"]):
    c = tb.rows[0].cells[i]; c.text = ""; r_ = c.paragraphs[0].add_run(h); r_.bold = True; r_.font.size = Pt(9); shade(c, "D9E2F3")
for i, r in fin.iterrows():
    rc = tb.add_row().cells
    for j, v in enumerate([i + 1, r.D, r.X, f"{r.S:,.0f}", pc(r.S, r.A), f"{r.G:,.0f}", pc(r.G, r.A)]):
        rc[j].text = ""; r_ = rc[j].paragraphs[0].add_run(str(v)); r_.font.size = Pt(9)
rc = tb.add_row().cells
for j, v in enumerate(["", "PUNJAB (kul)", "", f"{fin.S.sum():,.0f}", pc(fin.S.sum(), fin.A.sum()), f"{fin.G.sum():,.0f}", pc(fin.G.sum(), fin.A.sum())]):
    rc[j].text = ""; r_ = rc[j].paragraphs[0].add_run(str(v)); r_.bold = True; r_.font.size = Pt(9); shade(rc[j], "EDEDED")
doc.add_paragraph().add_run("Yahi cut-off harvest gpkg ke crop_type (Silage/Grain) column mein laga hai.").italic = True

doc.add_paragraph("Punjab — Silage / Grain acres", style="Heading 1")
tb = doc.add_table(rows=1, cols=5); tb.style = "Table Grid"; tb.alignment = WD_TABLE_ALIGNMENT.CENTER
for i, h in enumerate(["Cut-off", "Silage acres", "Silage %", "Grain acres", "Grain %"]):
    c = tb.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; shade(c, "D9E2F3")
for X in CUTS:
    rc = tb.add_row().cells
    for i, v in enumerate([f"{X} din", f"{tot[f'Silage_{X}']:,.0f}", pc(tot[f'Silage_{X}'], tot.Acres), f"{tot[f'Grain_{X}']:,.0f}", pc(tot[f'Grain_{X}'], tot.Acres)]):
        rc[i].text = str(v)
doc.save(OUT); print("saved", OUT)
for X in CUTS:
    print(f"{X} din: Silage {tot[f'Silage_{X}'] / tot.Acres * 100:.1f}% ({tot[f'Silage_{X}']:,.0f} ac) | Grain {tot[f'Grain_{X}'] / tot.Acres * 100:.1f}% ({tot[f'Grain_{X}']:,.0f} ac)")
print(f"No date {tot.NoDate / tot.Acres * 100:.1f}% | total {tot.Acres:,.0f}")
print(f"FINAL chosen cut-offs: Silage {fin.S.sum():,.0f} ac ({fin.S.sum() / fin.A.sum() * 100:.1f}%) | Grain {fin.G.sum():,.0f} ac ({fin.G.sum() / fin.A.sum() * 100:.1f}%)")
fin.to_csv(OUT.replace(".docx", "_final.csv"), index=False)
allp = pd.concat([a for _, a in data]); st = allp[allp.rule == "standing"]
print(f"standing {st.area_acres.sum():,.0f} ac, age (30 Nov − sowing) median {st.age.median():.0f}")
