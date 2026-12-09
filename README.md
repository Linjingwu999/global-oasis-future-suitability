# Future oasis suitability across global drylands

Python scripts for fitted-model evaluation, geographic screening and spatial summaries. The principal analysis uses HGB, RF and GLM, followed by terrain, hydrological, oasis-proximity and land-cover constraints.

## Source data

| Dataset | Study input | Download |
|---|---|---|
| UNEP-WCMC World Dryland Areas | 2007, four dryland classes | [Source page](https://resources.unep-wcmc.org/products/789fcac8959943ab9ed7a225e5316f08) · [ZIP](https://datadownload-production.s3.us-east-1.amazonaws.com/Drylands_dataset_2007.zip) |
| Global Oasis Vector Dataset | 2020 oasis polygons and patch attributes | [Science Data Bank](https://doi.org/10.57760/sciencedb.36955) |
| WorldClim v2.1 climate | 1970–2000, 30 arcsec, BIO1–BIO19 | [Source page](https://www.worldclim.org/data/worldclim21.html) · [BIO ZIP](https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_30s_bio.zip) |
| WorldClim v2.1 elevation | 30 arcsec elevation; source for slope | [Elevation ZIP](https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_30s_elev.zip) |
| WorldClim downscaled CMIP6 | 30 arcsec `bc` stacks for ACCESS-CM2, MPI-ESM1-2-HR and MRI-ESM2-0, four SSPs and four periods | [Downloads](https://www.worldclim.org/data/cmip6/cmip6_clim30s.html) |
| HydroRIVERS | v1.0 global vector river network | [Source page](https://www.hydrosheds.org/products/hydrorivers) · [Global Shapefile ZIP](https://data.hydrosheds.org/file/HydroRIVERS/HydroRIVERS_v10_shp.zip) |
| Global groundwater model ensemble | v0.1, mean natural water-table depth | [Zenodo](https://doi.org/10.5281/zenodo.7538161) |
| Global Area Equipped for Irrigation | v1.0, 2020 GMIA-based layer | [Zenodo](https://doi.org/10.5281/zenodo.17766364) |
| ESA WorldCereal | 2021 v100, 10 m seasonal irrigation | [Product downloads](https://esa-worldcereal.org/en/products/global-maps) · [Version record](https://doi.org/10.5281/zenodo.7875105) |
| ESA WorldCover | 2020 v100, 10 m land-cover classes | [Zenodo](https://doi.org/10.5281/zenodo.5571936) |

Public inventories used alongside the study's present-day reference observations are available from the [FAO Geospatial Data Catalog](https://data.apps.fao.org/catalog/dataset/83d6baed-a9a8-45b2-b139-19e2f84ec68e) and the [PeerJ supplementary material](https://doi.org/10.7717/peerj.18884).

The [present-day reference grid list](data/reference_points.csv) lists 7,442 cells used to compare the screening stages. The row and column fields index the global 30-arcsecond grid. The label `non_oasis` identifies cells outside the oasis inventory used for comparison. `tile_id` identifies the 10° × 10° block, with coordinates ordered west, south, east and north. `crossfit_fold` records the held-out fold (1–5) used to evaluate the screening rules.

## Environment and execution

Use Python 3.11 or later and install `requirements.txt`. Run the commands from the repository root.

1. `python scripts/train_models.py samples.csv validation_roster.csv model_settings.json model_results`. Provide a sample table with unique `SampleID`, binary `Response`, `SpatialBlockID`, the WorldClim predictor columns `wc_bio01`–`wc_bio19`, and `wc_elev_m`. The validation roster has the same sample identifiers and order, with one column per spatial fold or held-out region. In each column, 0 identifies the outer test set and 1–3 identify the inner splits. The script runs fitting-set VIF screening, estimates thresholds from inner held-out scores, and reports outer-fold discrimination and calibration. `model_settings.json` gives the selected estimator hyperparameters by partition.
2. `python scripts/spatial_screening.py spatial_tiles.csv scenario_areas.csv`. The manifest has `model,ssp,period,raster`. Each raster is a prealigned 30-arcsec WGS84 tile. Use matching nonoverlapping footprints for all scenarios. The input band definitions are below.
3. `python scripts/summarize_spatial_suitability.py main_tiles.csv ranked_blocks.csv score_classes.csv`. The manifest has `score,stage,cover` paths for aligned 10-degree tiles from one projection. Supply the continuous relative suitability score, the combined climate, terrain, hydrology and oasis-proximity pass flag, and the compatible land-cover count on a 0–10,000 scale. The script applies the 10% land-cover threshold, ranks blocks by area and reports class areas for high-score cutoffs of 0.80, 0.85 and 0.90.

The calculations can also be run individually with the same input formats:

| Calculation | Command |
|---|---|
| Five-fold spatial validation | `python scripts/validate_spatial_folds.py samples.csv validation_roster.csv model_settings.json model_results` |
| Leave-one-region-out validation | `python scripts/validate_leave_one_region_out.py samples.csv validation_roster.csv model_settings.json model_results` |
| Hydrological screening and flow thresholds | `python scripts/hydrological_screening.py spatial_tiles.csv hydrology.csv` |
| Land-cover thresholds and final area | `python scripts/land_cover_screening.py spatial_tiles.csv land_cover.csv` |
| Block ranking and cumulative share | `python scripts/rank_suitable_blocks.py main_tiles.csv ranked_blocks.csv` |
| Score classes and high-score thresholds | `python scripts/summarize_score_classes.py main_tiles.csv score_classes.csv` |

The validation commands write to `model_results/spatial/` and `model_results/loro/`, respectively. The hydrology-only command uses the water-source and shared screening bands. The land-cover command uses the main river-flow threshold, the three supplementary water-source flags, and WorldCover counts.

## Spatial screening inputs

The screening raster has named bands `dryland`, `climate`, `elevation_m`, `slope_deg`, `oasis_distance_km`, `river_q1`, `river_q10`, `river_q25`, `gmia`, `groundwater`, `worldcereal` and `wc_10,wc_30,wc_40,wc_50,wc_80,wc_90`. Prepare these bands on the same grid as the projected scores. The dryland indicator uses 1 for the study domain. The criterion states use 1 for pass, 0 for fail and 254 for unknown. Use the raster's NoData value for missing continuous inputs and the counts specified by the data-preparation procedure for land cover.

Each river flag refers to a 100 km reach-distance buffer after filtering by the stated discharge threshold and upstream drainage area of at least 1,000 km². The other water flags indicate positive area equipped for irrigation, water-table depth at most 10 m, or detected seasonal irrigation, respectively. The WorldCover bands count native cells in each of the six compatible classes within each 30-arcsec cell. Reported final area is the sum of geodesic grid-cell areas multiplied by the compatible fractions among retained cells.
