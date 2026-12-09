"""Puts every code folder of this repo on sys.path, so modules import each other from any folder.

Notebooks / scripts call it like this (already added in the code):
    import os, sys
    _r = os.getcwd()
    while not os.path.exists(os.path.join(_r, "pathsetup.py")): _r = os.path.dirname(_r)
    sys.path.insert(0, _r); import pathsetup
"""
import os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
for _d, _sub, _files in os.walk(ROOT):
    _sub[:] = [s for s in _sub if not s.startswith((".", "__"))]
    if any(f.endswith(".py") for f in _files) and _d not in sys.path:
        sys.path.append(_d)
