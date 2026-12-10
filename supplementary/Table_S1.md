# Table S1. Datasets used for oasis suitability modelling and spatial screening.

| Dataset and source | Variable or attribute | Native resolution or geometry | Period or reference year | Unit | Use in this study |
| --- | --- | --- | --- | --- | --- |
| Global dryland boundaries (UNEP-WCMC, 2007) | Hyperarid, arid, semiarid and dry subhumid zones | Vector polygons | Fixed boundary | — | Delineation of the study area and background sampling domain |
| Global vector dataset of oases (Lin et al., 2026) | Boundaries of 3,437 oasis patches | Vector polygons | 2020 (reference year) | — | Presence sampling and screening for proximity to existing oases |
| WorldClim v2.1 baseline climate | 19 candidate bioclimatic variables (BIO1–BIO19) | 30 arcsec | 1970–2000 | See table note | Model fitting and present-day projections |
| WorldClim downscaled CMIP6 projections | BIO1–BIO19 for three climate models and four SSPs | 30 arcsec | 2021–2040, 2041–2060, 2061–2080, 2081–2100 | See table note | Future climate projections |
| WorldClim v2.1 elevation | Elevation and slope derived from elevation | 30 arcsec (elevation grid) | Static | m (elevation), ° (slope) | Elevation for model fitting, elevation and slope for terrain screening |
| HydroRIVERS v1.0 (Lehner et al., 2008; Lehner and Grill, 2013) | River reach geometry, long-term mean discharge and upstream catchment area | Vector lines derived from a 15-arcsec grid | 1971–2000 (mean discharge) | m³ s⁻¹ (discharge), km² (area) | Hydrological screening |
| Global natural groundwater depth v0.1 (Reinecke, 2023) | Ensemble mean water table depth from four global groundwater models | 5 arcmin | Long-term steady-state estimate | m | Hydrological screening |
| Global Area Equipped for Irrigation v1.0 (GMIA-based layer, Kebede et al., 2025) | Area equipped for irrigation | 5 arcmin | 2020 | ha | Hydrological screening |
| ESA WorldCereal v100 (Van Tricht et al., 2023) | Seasonal irrigation class | 10 m | 2021 | — | Hydrological screening |
| ESA WorldCover v100 (Zanaga et al., 2021) | Land-cover class | 10 m | 2020 | — | Land-cover screening and area weighting |

*Note.* The baseline climate and elevation layers are from WorldClim v2.1 (Fick and Hijmans, 2017). BIO1–BIO2 and BIO5–BIO11 are expressed in °C, and BIO12–BIO14 and BIO16–BIO19 in mm. BIO3 and BIO15 are dimensionless. BIO4 is expressed in °C scaled by a factor of 100. An em dash indicates that no unit applies.
