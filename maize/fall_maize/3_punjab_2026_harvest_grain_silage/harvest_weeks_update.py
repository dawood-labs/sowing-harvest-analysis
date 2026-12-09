"""Month-weeks (Week 1 = 1–7 … Week 4 = 22–end) in the harvest GPKGs: harvest_week from harvest_date, sowing_week from sowing_date."""
import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_r, "pathsetup.py")): _r = _os.path.dirname(_r)
_sys.path.insert(0, _r); import pathsetup  # noqa: E402,F401  (repo folders on sys.path)
import sys, warnings
warnings.filterwarnings("ignore")
import month_weeks as m
f = sys.argv[1]
print(f.split("/")[-1], m.update(f, "harvest_date", "harvest_week"), m.update(f, "sowing_date", "sowing_week"))
