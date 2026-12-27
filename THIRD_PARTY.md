# Third-party work

**`exofinder/lightcurve.py`** follows the folding steps and settings of `pipeline.py` in [ilfamcc/exoplanet-finder](https://github.com/ilfamcc/exoplanet-finder), and `models/ensemble.pt` was trained on the views published there. That repository had no license file in December 2026.

**`tests/data/*.fits`** are three public NASA Kepler light curve files for Kepler-90 (KIC 11442793), taken from the test data of [google-research/exoplanet-ml](https://github.com/google-research/exoplanet-ml), which is under the Apache License 2.0.

**`web/signals.js`** holds folded curves for 12 signals. The Kepler-90 curves were made by this project from the files above. The other seven were re-binned from [d3v-shailu/exoplanett-finder](https://github.com/d3v-shailu/exoplanett-finder), under this license:

> MIT License
>
> Copyright (c) 2025 Shailesh Gond (d3v-shailu)
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
