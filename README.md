# global-oasis-future-suitability

Core analysis code accompanying the manuscript "Hydrological constraints and
land-cover filtering reshape the future oasis-suitability envelope across
global drylands".

## Code

- `scripts/01_core_pipeline/` contains sampling, model preparation, training,
  future projection, and environmental-constraint analysis.
- `scripts/02_validation_sensitivity/` contains the validation and sensitivity
  analyses used for the main conclusions.

## Inputs

Data are not included. Obtain WorldClim, HydroRIVERS/HydroSHEDS, and ESA
WorldCover from their original providers. The sampling scripts expect the
3,437-feature oasis source root
`data/全球绿洲几何_最终版_3437_20260727` by default, or accept another location
through `--oasis-root`. They exclude OasisID values `ASTR08004`, `ASTR08020`,
`ASTJ10032`, `ASTR04013`, `ASTR08029`, and `ASTR08036`.

## Use

Install `requirements.txt`, place inputs under `data/` or pass the corresponding
command-line paths, and run the numbered scripts in order. Large rasters,
model objects, derived results, figures, tables, notebooks, and manuscript files
are intentionally excluded.

## Citation

Cite this repository through the manuscript Code Availability statement.
