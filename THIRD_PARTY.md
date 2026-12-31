# Third-party work

**`exofinder/lightcurve.py`** follows the folding steps and settings of `pipeline.py` in [ilfamcc/exoplanet-finder](https://github.com/ilfamcc/exoplanet-finder). That repository had no license file in December 2026.

**`data/`** was built by this project from public NASA data: the KOI cumulative table of the NASA Exoplanet Archive, and Kepler light curves from MAST.

**`tests/data/*.fits`** are three public NASA Kepler light curve files for Kepler-90 (KIC 11442793), taken from the test data of [google-research/exoplanet-ml](https://github.com/google-research/exoplanet-ml), which is under the Apache License 2.0.

**`scripts/outside_check.py`** reads a sample of light curves from [d3v-shailu/exoplanett-finder](https://github.com/d3v-shailu/exoplanett-finder) (MIT license). They are not copied into this repository.
