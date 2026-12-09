# Sowing & Harvest Analysis

Crop sowing / harvest date detection from Sentinel-2 NDVI (STAC), Pakistan.
**Code only.** Data (GPKG, TIF, NDVI tiles, reports) is not stored here. Notebook outputs are cleared and all
credentials are removed (`<REDACTED>`); give AWS credentials through environment variables / `aws configure`.

## Folders
| Folder | What |
|---|---|
| `common/` | Shared by all crops: STAC NDVI download (`stac_ndvi`), pixels → polygons (`pixel_gpkg`), QC plots, QGIS styles, `QC_final.ipynb` |
| `maize/spring_maize/` | Spring maize sowing + harvest (final notebooks + QA) |
| `maize/spring_maize/early_versions/` | Older spring maize loop / harvest v2.0 notebooks |
| `maize/fall_maize/1_base_pipeline/` | Fall (autumn) maize base sowing/harvest pipeline + notebooks |
| `maize/fall_maize/2_punjab_2026_sowing_option_d/` | Punjab 2026 (23 districts, Crop-Scan boundary): Option D peak rule, May / Dec NDVI extension, district re-split |
| `maize/fall_maize/3_punjab_2026_harvest_grain_silage/` | Punjab 2026 harvest from the same peak, Grain/Silage by district cut-off (predicted 17/18), report |
| `maize/fall_maize/4_punjab_2026_area_weeks_reports_qa/` | Exact-area fix, geometry repair, month-weeks (Week 1–4) + predicted codes, sowing report, Crop-Scan QA |
| `rice/final_pipeline/` | Rice sowing + harvest (final notebooks + QA) |
| `rice/corteva_rice_sowing_versions/` | Corteva rice sowing logic versions (v6 → v8.6) |
| `sugarcane/pakistan_sowing_harvest/` | Cane sowing + harvest for Pakistan (final notebooks, QA, NDVI fetch) |
| `sugarcane/pakistan_sowing_harvest/experiment_adaptive_threshold/` | Experiment: adaptive rise/dip threshold (not in pipeline) |
| `sugarcane/safina_sowing_first_attempt/` | First cane sowing attempt on Safina test data |
| `sugarcane/almoiz_ratoon/` | Almoiz ratoon classification versions + curve visualisation |
| `sugarcane/saraye_ratoon/ratoon_classification/` | Saraye ratoon classification versions + curve visualisation |
| `sugarcane/saraye_ratoon/sowing_date/` | Saraye cane sowing-date logic + assigning sowing attribute |
| `legacy/farmdar_old_sowing_script/` | Original Farmdar sowing script |

## Imports
Modules import each other across folders through `pathsetup.py` (repo root). Every script/notebook that needs it
already starts with a small block that finds the repo root and imports `pathsetup` — run them from anywhere inside the repo.
