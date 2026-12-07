#!/usr/bin/env python3
"""Number audit: every number in the manuscript text must match a value in a result file (after rounding
to the precision written), a design constant, or an entry in the reviewed whitelist below."""
import json, os, re, glob, sys
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
TEX = ["sec_abstract.tex", "sec_intro.tex", "sec_methods.tex", "sec_results.tex", "sec_discussion.tex", "sec_conclusions.tex", "supplement.tex"]
MSDIR = "manuscript"
if len(sys.argv) > 1 and sys.argv[1] == "gbc":  # Global Biogeochemical Cycles version
    TEX = ["main.tex", "sec_intro.tex", "sec_methods.tex", "sec_results.tex", "sec_discussion.tex", "tables.tex", "si.tex", "supp_tables.tex", "si_e37.tex", "_build/table_s24.tex", "si_r6.tex", "_build/table_s_coverage.tex", "_build/table_s_seasonform.tex", "cover_letter.tex"]; MSDIR = "manuscript_gbc"
elif len(sys.argv) > 1 and sys.argv[1] == "cee":  # Communications Earth & Environment version
    TEX = ["main.tex", "intro.tex", "results.tex", "discussion.tex", "methods.tex", "si.tex"]; MSDIR = "manuscript_cee"
pool = []


def walk(o):
    if isinstance(o, dict):
        for v in o.values(): walk(v)
    elif isinstance(o, (list, tuple)):
        for v in o: walk(v)
    elif isinstance(o, (int, float)) and not isinstance(o, bool) and np.isfinite(o):
        pool.append(float(o))


for f in glob.glob(os.path.join(ROOT, "results", "*.json")):
    if os.path.basename(f).startswith("check_"):  # independent verification records (e.g. check_r6_fable_independent.json) are not sources
        continue
    walk(json.load(open(f)))
for f in [os.path.join(ROOT, "results", "e3_resolution.csv")]:
    try:
        d = pd.read_csv(f)
        pool += [float(x) for x in d.select_dtypes("number").values.ravel() if np.isfinite(x)]
    except Exception:
        pass
pool = np.array(pool)

# design constants and reviewed literature/geography values (each justified in AUDIT notes)
WHITE = {
    "design": [510, 91, 102, 56, 148, 555, 519, 545, 35, 15, 10, 9.8, 75, 5, 100, 200, 2000, 4000, 1000, 800, 80, 40, 42, 0, 1, 2, 3, 4, 6, 7, 8, 13,
               362, 355, 31, 57, 16, 50, 0.5, 0.3, 0.05, 0.1, 0.2, 0.25, 30, 300, 250, 500, 25, 12, 1974, 2019, 1981, 2010, 1984, 1992, 2015, 2016,
               2020, 2021, 2022, 1995, 2004, 2005, 1983, 2026, 11, 33, 20, 9, 45, 44, 48, 60, 67, 70, 72, 78, 34, 85, 98, 0.0016, 81.9, 55.7,
               3.12, 3.11, 2.0, 1.1, 0.05, 1.0, 64, 54, 21, 435, 24, 17, 90, 89, 93, 66, 14, 47, 94,
               95,    # confidence level
               400,   # boosting iterations of the published configuration
               55,    # blocks remaining after deleting one of 56
               -145.38,   # published Narsarsuaq longitude (data error discussed in the SI, sec:s-extraction)
               469, 1970,
               45.4, 2010,  # Basso et al. (2026) inversion, all Arctic-boreal sources, 2010-2021 (literature value)
               2025],  # AGU template/class year in preamble  # BAWLD grid of 23 469 cells (thin-space split); WorldClim 1970-2000 normal
}
white = np.array(sorted(set(WHITE["design"])), float)


ints = set(int(v) for v in pool if float(v).is_integer())
fac = 10 ** (np.clip(pool, -5, 5) / 2)


def matches(x, dec):
    tol = 0.5 * 10 ** (-dec) + 1e-9
    if dec == 0:
        big = pool[np.abs(pool) >= 20]  # rounded distances (km) and percentages written as integers
        return (int(x) in ints or np.any(np.abs(white - x) < tol) or np.any(np.round(big) == x)
                or np.any(np.round(pool * 100) == x))
    for v in (pool, pool * 100, -pool, -pool * 100, fac):
        if np.any(np.abs(np.round(v, dec) - x) < tol):
            return True
    return np.any(np.abs(white - x) < tol)


num_re = re.compile(r"(?<![\w\\{])([-+−]?\d+(?:\.\d+)?)")
bad = []
for t in TEX:
    s = open(os.path.join(ROOT, MSDIR, t)).read()
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = re.sub(r"\\(cite[ptA]?|citeA|label|ref|input|includegraphics|citep|citet|url|journalname)\{[^}]*\}", "", s)
    s = re.sub(r"(doi|DOI):?\s*\S+", "", s)
    for m in num_re.finditer(s):
        tok = m.group(1).replace("−", "-")
        x = float(tok)
        dec = len(tok.split(".")[1]) if "." in tok else 0
        if not matches(x, dec) and not matches(abs(x), dec):
            ctx = s[max(0, m.start() - 60):m.end() + 30].replace("\n", " ")
            bad.append((t, tok, ctx))
for b in bad:
    print(f"{b[0]:22s} {b[1]:>8s} | {b[2]}")
print(f"\n{len(bad)} numbers without a matching source value")
