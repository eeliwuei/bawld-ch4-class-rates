# Class-conditional methane rates from boreal–Arctic chamber data

Code, derived data and result files for the manuscript "Agreement between northern wetland methane budgets conceals offsetting differences in their components" (W. Liu and S. Jang, submitted to Global Biogeochemical Cycles). The release cited by the manuscript is tag `v1.0`.

The analysis uses the static-chamber subset of BAWLD-CH4: validation of point prediction from gridded predictors against class-conditional rates, level transfer of class rates, a boreal–Arctic wetland CH4 budget from BAWLD class areas, retransformation of log-scale rate models, held-out and independent checks, tests of the season term against monthly ABCFlux v2 tower fluxes, and interval coverage in simulation.

## Layout

| Path | Content | In this repository |
|---|---|---|
| `code/` | one script per experiment (`e0`–`e39`, `s1`); `paths.py` sets the directory layout; `core.py` data loading, fold designs, learners and bootstrap helpers; `features.py` the feature-set registry; `figs_gbc.py` the figures; `e23_lme4_check.R` the lme4 refit used as a cross-check; `audit_numbers_gbc.py` and `check_r4_independent.py` number checks | yes |
| `data/` | canonical record table with study–site blocks (`canonical_records.csv`), coordinates, sampled months | yes |
| `ext/landcover/`, `ext/terrain_rs/`, `ext/climate/` | per-coordinate and per-record extraction tables of the gridded predictors, TerraClimate climate at the records and at the ABCFlux v2 towers (`ext/climate/towers_tc/`) | yes |
| `ext/fluxnetch4/` | FLUXNET-CH4 site table (Delwiche et al., 2021, Appendix B, sheet B3; CC BY 4.0) | yes |
| `results/` | JSON/CSV result files written by the scripts; every number in the manuscript is read from them | yes |
| `ext/source/`, other `ext/` folders | third-party inputs listed below | no, download |

Every path is resolved in `code/paths.py` relative to the repository root. Set `BGV2_ROOT` to use another root and `BGV2_SRC` to point to another folder for the original BAWLD files.

## External inputs (not redistributed)

Place these files at the paths shown (relative to the repository root).

| Path | Source |
|---|---|
| `ext/source/data/bawld_terrestrial.csv` | BAWLD-CH4 terrestrial flux table, Kuhn et al. (2021), NSF Arctic Data Center, doi:10.18739/A2DN3ZX1R |
| `ext/source/data/bawld_lc/BAWLD_V1.dbf` | BAWLD land cover, Olefeldt et al. (2021), NSF Arctic Data Center, doi:10.18739/A2C824F9X |
| `ext/source/data/worldclim/wc2.1_10m_bio_1.tif`, `wc2.1_10m_bio_12.tif`; `ext/worldclim_tavg/wc2.1_10m_tavg_01.tif` … `_12.tif` | WorldClim 2.1 bioclimatic variables and monthly mean temperature, 10 arc-minutes (Fick and Hijmans, 2017), worldclim.org |
| `ext/source/data/wetch4/fch4_intensity.nc` | WetCH4 (Ying et al., 2024), Zenodo doi:10.5281/zenodo.10802153; used only by `s1_wetch4.py` |
| `ext/kuhn2025/` (`bawld_full.csv`, `BAWLD_Wetland_Cover_Monthly_Temps.csv`, `wetland_coefs.csv`, `kuhn2025_SI.xlsx`, `Kuhn_BAWLD_CH4_Map.*`) | scaling code inputs, coefficient draws and gridded emissions of Kuhn et al. (2025): Kuhn (2025a), Zenodo doi:10.5281/zenodo.15636337, and Kuhn (2025b), Zenodo doi:10.5281/zenodo.14991411; supplement of Kuhn et al. (2025) |
| `ext/treat2018/Annual CH4 estimates_v6a2.txt` | Treat et al. (2018), PANGAEA doi:10.1594/PANGAEA.886976 |
| `ext/hugelius2020v2/Northern_peatland_maps_Hugeliusetal2020/` | Hugelius et al. (2020), Bolin Centre Database doi:10.17043/hugelius-2020-peatland-2 |
| `ext/abcflux_v2/data/Arctic_Boreal_CO2_Flux_V2_Terrestrial.csv`, `…_Aquatic.csv` | ABCFlux v2, Virkkala et al., ORNL DAAC doi:10.3334/ORNLDAAC/2448. Only records with Tier 1 data usage enter the results; `e37_tier1.py` enforces this. |
| `ext/basemap/ne_50m_land/` | Natural Earth 1:50m land polygons (public domain); figures only |

The gridded predictor products behind the extraction tables (WorldCover, ESA CCI Land Cover, GLWD v2, JRC Global Surface Water, PEATMAP, Copernicus GLO-30 and HAND, SoilGrids 2.0, permafrost zonation, MODIS, Sentinel-1/2, ALOS-2 PALSAR-2, WAD2M, ESA CCI soil moisture, TerraClimate) are listed with citations in the manuscript's Open Research section and Table S2. Their extraction scripts are not needed to reproduce the results, because the extraction tables are included. `e39_tc_towers.py` re-reads TerraClimate from the Climatology Lab THREDDS server.

`code/build_canonical.py` rebuilds `data/canonical_records.csv` from the BAWLD files and a legacy proxy cache (`ext/source/data/proxies_cache.csv`, not released); the released table makes this step unnecessary, and each result file carries a fingerprint of it.

## Running

Requirements are listed in `requirements.txt` (Python 3.12). From the repository root:

```bash
python -m pip install -r requirements.txt
cd code
python e19_budget.py
```

Each script reads `data/`, `ext/` and earlier result files and writes its own file in `results/`. The scripts were run in numerical order; `figs_gbc.py` draws the figures from the result files. The R cross-check needs R 4.1 with lme4 and is run from the repository root with `Rscript code/e23_lme4_check.R`. Intervals from bootstraps and Monte Carlo draws depend on the random-number order and library versions, so a rerun can move their last digit.

## License

Code: MIT License (`LICENSE`). Derived data and result files in `data/`, `ext/` and `results/`: CC BY 4.0. Third-party data keep their own licences (see the sources above); the FLUXNET-CH4 site table is redistributed under CC BY 4.0.
