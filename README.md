# Class-conditional methane rates from boreal–Arctic chamber data

Code, derived data and result files for the analysis of the static-chamber subset of BAWLD-CH4: validation of point prediction from gridded predictors against class-conditional rates, level transfer of class rates, a boreal–Arctic wetland CH4 budget from BAWLD class areas, retransformation of log-scale rate models, held-out and independent checks, tests of the season term against monthly ABCFlux v2 tower fluxes, and interval coverage in simulation.

This repository accompanies the manuscript "Agreement between northern wetland methane budgets conceals offsetting differences in their components" (Liu and Jang, submitted to Global Biogeochemical Cycles).

## Layout
- `code/`: one script per experiment (`e0`–`e39`, `s1`), plus `e23_lme4_check.R`, the lme4 refit used as a cross-check; `core.py` holds data loading, fold construction, learners and bootstrap helpers; `features.py` the feature-set registry; `figs.py` and `make_supp_tables.py` build every figure and supplementary table from the result files; `audit_numbers.py` checks that numbers in the manuscript text match the result files; `check_r4_independent.py` recomputes the main budget numbers from the tables with separate code.
- `results/`: JSON/CSV result files written by the scripts; each JSON carries a fingerprint of the canonical record table.
- `data_mirror/`: the canonical record table with study–site blocks and the extraction tables used by the scripts; `data_mirror/towers_tc/` holds the TerraClimate monthly air temperature at the ABCFlux v2 towers (written by `code/e39_tc_towers.py`).

## Data sources (not redistributed here unless derived)
- BAWLD-CH4 (Kuhn et al., 2021, ESSD, doi:10.5194/essd-13-5151-2021; data doi:10.18739/A2DN3ZX1R) and BAWLD land cover (Olefeldt et al., 2021, ESSD, doi:10.5194/essd-13-5127-2021).
- Gridded wetland and lake CH4 emissions of Kuhn et al. (2025), Zenodo doi:10.5281/zenodo.14991411, and the input tables of their scaling code (github.com/kenziekuhn4/bawldCH4_scaling).
- Growing-season, non-growing-season and annual CH4 fluxes of Treat et al. (2018), PANGAEA doi:10.1594/PANGAEA.886976.
- Northern peatland maps of Hugelius et al. (2020), Bolin Centre doi:10.17043/hugelius-2020-peatland-2.
- FLUXNET-CH4 site table (Delwiche et al., 2021, Appendix B), Zenodo doi:10.5281/zenodo.4672601, CC BY 4.0; sheet B3 is mirrored in `data_mirror/fluxnetch4/`.
- ABCFlux v2 monthly fluxes (Virkkala et al., ORNL DAAC). Only records with Tier 1 data usage enter the scripts' results and the files here; Tier 2 appears only as counts and identifiers of excluded units.
- WorldClim 2.1, TerraClimate, ESA WorldCover, ESA CCI Land Cover, GLWD v2, JRC Global Surface Water, PEATMAP, Copernicus GLO-30, SoilGrids 2.0, Obu et al. (2019) permafrost, MODIS, ALOS PALSAR and Sentinel-1/2 (see the manuscript's data availability section).

## Running
Scripts read and write under the root set in `code/core.py` (`ROOT`); external rasters and tables are expected under `ROOT/ext/`. Python 3.12 with scikit-learn 1.4.2, NumPy 2.2.6, pandas, statsmodels, rasterio, geopandas. The cross-check in `e23_lme4_check.R` was run with R 4.1.2 and lme4 2.1-0.
