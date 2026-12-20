# wrf-scheme-eval-cechina

Paper data repository

## Data

`/data` stores the data required for the results, calculated from the raw WRF output:

- `all_comparison.csv`: data for 27 experiments in 2005.
- `add_extension_comparison.csv`: data for the top two configurations by composite score in 2005, 2020, and 2022.

Both files share the same columns:

- `exp`: experiment combination; the three parts are the MP-CU-PBL scheme codes. Schemes: MP: 6 (WSM6), 8 (Thompson), 10 (Morrison); CU: 3 (GF), 11 (MSKF), 14 (KSAS); PBL: YSU (1), MYNN (5), ACM2 (7).
- `dom`: domain name; `d02` is the inner domain.
- `var`: evaluation variable abbreviation.
- `ds`: dataset abbreviation.
- `mean_sim`: simulated regional mean.
- `mean_obs`: mean of each dataset.
- `std_sim`: simulated regional standard deviation.
- `std_obs`: standard deviation of each dataset.
- `corr`: correlation coefficient between the simulation region and each dataset.
- `kge_gamma`: KGE component, ratio of standard deviations.
- `kge_beta`: KGE component, ratio of means.
- `kge`: KGE score.
- `cost_min`: runtime per experiment; all experiments use exactly the same hardware configuration, so runtime depends almost only on the scheme combination.
- `tss_e`, `tss_gamma`, `tss`: Taylor skill score related; not used in this study.

## Code

The code corresponding to the figures in the Results section is located in `scripts/`. The input is one of the two CSV files, as hardcoded in each script. Script names correspond to the figures in the paper:

- `fig3_multidataset_uncertainty.py`
- `fig4_bias_portrait.py`
- `fig5_6_composite_interaction_calc.py`
- `fig5_6_composite_interaction_plot.py`
- `fig7_extreme_years.py`

The raw WRF output is approximately 4.5 TB and is not uploaded.

## Access to reference datasets used in the paper

| Abbreviation | Full name/description | Resolution | Validation variables | Access link/DOI |
|---|---|---:|---|---|
| CHM_PRE | CHM_PRE V2: An upgraded high-precision gridded precipitation dataset for the Chinese mainland considering spatial autocorrelation and covariates | 0.1° | PR |  http://data.tpdc.ac.cn |
| GPM | GPM IMERG Final Precipitation L3 1 month 0.1 degree x 0.1 degree V07 (GPM_​3IMERGM) | 0.1° | PR | https://www.earthdata.nasa.gov/data/catalog/ges-disc-gpm-3imergm-07 |
| CRU-D | 1-km monthly precipitation dataset for China (1901-2025)/1-km monthly mean temperature dataset for china (1901-2025) | 1 km | PR, T2M | http://data.tpdc.ac.cn |
| CMFD | China meteorological forcing dataset v2.0 (1951-2024) | 0.1° | PR, T2M, WIND | http://data.tpdc.ac.cn |
| ChinaMet | China Meteorological multi-source fused dataset | 1 km | PR, T2M, WIND | [URL/DOI] |
| CN05.1 | CN05.1 gridded observation dataset | 0.25° | PR, T2M, WIND | [URL/DOI] |
| GLDAS | GLDAS Noah Land Surface Model L4 monthly 0.25 x 0.25 degree V2.1 (GLDAS_NOAH025_M) | 0.25° | T2M, E, H, SM, WIND, SWUP, SWDN, LWUP, LWDN | https://disc.gsfc.nasa.gov/datasets/GLDAS_NOAH025_M_2.1/summary?keywords=GLDAS_NOAH025_M_2.1 |
| GLEAM | Global Land Evaporation Amsterdam Model 4.3a | 0.1° | E, H, SM | https://www.gleam.eu/ |
| AML-ET | Multi-source evapotranspiration fusion product | 0.1° | E | [URL/DOI] |
| CoSEB | CoSEB-based surface energy balance fusion product | 0.05° | H, SWUP, SWDN, LWUP, LWDN | [URL/DOI] |
| SMCI | 1 km soil moisture fusion product | 1 km | SM | [URL/DOI] |
| CERES | CERES satellite radiation product | 1° | SWUP, SWDN, LWUP, LWDN | [URL/DOI] |

Input data: ERA5 https://cds.climate.copernicus.eu/datasets; MODIS MCD12Q1 V061 https://www.earthdata.nasa.gov/data/catalog/lpcloud-mcd12q1-061; GLASS01D01 V60 https://glass.hku.hk/download.html; GLASS0E0V40 https://glass.hku.hk/download.html.
