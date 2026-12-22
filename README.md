# Mapping Allegheny County, Pennsylvania

I developed this project to explore how building patterns, transportation and waterways can inform a synthetic household income surface. It covers 402 census tracts, including 388 with modeled estimates. The remaining 14 are unestimated.

[View the printable map](household-income/output/allegheny_household_income_map.pdf) · [Open the methods](household-income/docs/METHODOLOGY.md) · [Rebuild the analysis](household-income/README.md)

![Map of simulated household incomes in Allegheny County](household-income/output/allegheny_household_income_map_300dpi.png)

## Reading the map

The tract geometry and built-environment data come from geographic sources. I modeled household income using regression kriging and calibrated distributions. Income values and the community groupings used for labels are simulated. Do not use them to assess a neighborhood, determine eligibility or make policy decisions.

| Component | What you can inspect |
| --- | --- |
| [Feature engineering](household-income/src/aci/features.py) | Building footprints, housing and distance measures |
| [Estimation](household-income/src/aci/model.py) | Regression, residual structure and calibration |
| [Model summary](household-income/output/summary_statistics.json) | Coverage, class breaks, fit and spatial statistics |
| [GeoPackage](household-income/output/allegheny_household_income.gpkg) | Processed layers and attribution |
| [Editable QGIS project](household-income/output/allegheny_household_income.qgz) | Map layout and styling |

Keep the output files together so QGIS can resolve relative paths. For a quick check from a fresh clone, run `python verify_summary.py` from this directory. It uses the Python standard library to check the saved results. The full build and tests live under [household-income](household-income/).

For a separate operations research example, see [hospital access and capacity planning](https://github.com/csinga/hospital-access-planning).

Author · Cedric Singa
