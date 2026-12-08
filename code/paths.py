"""Directory layout shared by all scripts.

ROOT is the repository root (the parent of code/) unless BGV2_ROOT is set.
  ROOT/data     canonical record table and its derivatives (released here)
  ROOT/ext      external inputs; the small derived extraction tables are released,
                the large third-party products are downloaded as described in README.md
  ROOT/results  result files written by the scripts (released here)
SRC holds the original BAWLD-CH4 and BAWLD files and the WorldClim and WetCH4 rasters
(default ROOT/ext/source; override with BGV2_SRC).
"""
import os

ROOT = os.environ.get("BGV2_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE = os.path.join(ROOT, "code")
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
EXT = os.path.join(ROOT, "ext")
SRC = os.environ.get("BGV2_SRC", os.path.join(EXT, "source"))
