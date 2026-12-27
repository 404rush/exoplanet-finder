# Exoplanet Finder

When a planet crosses in front of its star, the star dims by a tiny amount. So does a star that is being eclipsed by another star. This project trains a 1D convolutional network on real NASA Kepler light curves to tell the two apart.

![The star lab, with a planet crossing a star and the network's answer](docs/star-lab.png)

`web/index.html` is a working demo. You slide a planet or a second star across a sun, the page works out what Kepler would record, and the trained networks score it in the browser. It also has real Kepler signals, with the parts of the curve that swayed the answer shaded.

## Results

The test set is 1,144 signals on 1,009 stars that were never used in training. 403 of them are confirmed planets.

| Measure | Value | 95% range |
| --- | --- | --- |
| Area under the ROC curve | 0.979 | 0.971 to 0.986 |
| Average precision | 0.955 | 0.931 to 0.974 |
| All calls that are right | 93.9% | 92.4% to 95.2% |
| Planets found | 92.3% | 89.6% to 94.8% |
| Impostors caught | 94.7% | 93.1% to 96.3% |
| Planet calls that are real planets | 90.5% | 87.6% to 93.2% |

NASA records why it rejected each false positive, so the mistakes can be split by cause. These are impostors with exactly one reason on file.

| Why NASA rejected it | Caught |
| --- | --- |
| Eclipsing stars | 179 of 182 (98%) |
| Not shaped like a transit | 72 of 75 (96%) |
| Copy of another star's signal | 11 of 12 (92%) |
| Light from a neighbouring star | 54 of 67 (81%) |

The last row is the weak spot. If a faint pair of eclipsing stars sits next to the target, its light leaks into the same pixels and the dip can look just like a planet's. NASA spots these by checking whether the light shifts sideways in the images. This network only reads brightness over time, so it never sees that.

Other models were trained on the same stars and scored on the same test set.

| Model | Area under the ROC curve | Average precision |
| --- | --- | --- |
| Random forest on period, duration and depth | 0.913 | 0.811 |
| Only the whole orbit | 0.936 | 0.877 |
| Only the zoom | 0.965 | 0.939 |
| Random forest on the same views | 0.971 | 0.947 |
| Both views, no depth | 0.976 | 0.953 |
| Gradient boosting on the same views | 0.978 | 0.956 |
| **This network, both views and depth** | 0.979 | 0.955 |

Gradient boosting on the same views does as well as the network. The gap between them is 0.001 with a 95% range of -0.003 to 0.005, so this test cannot separate them. The choice of model matters less here than the views it is given. The zoom on the dip carries most of the information, the whole orbit adds to it, and the depth of the dip makes little difference.

### Kepler-90

Kepler-90 has eight known planets. In 2017 Google researchers found the eighth, Kepler-90 i, with a network of this kind. The star was kept out of training here, and `tests/data` holds three of its 17 quarters of raw data. From those three quarters the network gets planets d, e, g and h right and misses b, c and f. Planets b and c are too faint in so little data. Planet f crosses only once, and part of that crossing falls in a gap. An earlier version missed g and scored h just above its cutoff, which exposed a flaw in how short dips were binned. Fixing that flaw changed both scores, so this is no longer a blind check for those two. Kepler-90 i has not been scored, because it needs all 17 quarters.

## Run it

```bash
git clone https://github.com/404rush/exoplanet-finder
cd exoplanet-finder
pip install -e ".[dev]"
pytest
```

Open `web/index.html` in a browser for the demo. The `web` folder is a plain static site and `vercel.json` points Vercel at it.

Score one signal straight from NASA's archive (downloads that star's files, about 7 MB):

```bash
exofinder score K00351.03
exofinder score "Kepler-90 i" --kic 11442793
```

Rebuild everything from NASA:

```bash
exofinder build --limit 200   # try 200 stars first, leave out --limit for all 6,641
exofinder train
exofinder evaluate
exofinder compare
exofinder export              # updates the web page
```

Training replaces the starter model and its results. `git checkout models results web` brings them back.

`exofinder export` leaves out any result that belongs to an older model, and stops if the test report does. `scripts/outside_check.py` redoes the Kepler-90 chart, the example signals and their shading. Its first lines say what it needs.

The full set is about 50 GB of downloads. Raw files are deleted once a star is folded, and a stopped run carries on where it left off. The workflow `train from NASA data` in the Actions tab does the same job on GitHub's machines, split into 20 parts.

## How it works

1. The [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html) gives the list of Kepler signals, each marked as a confirmed planet or a false positive, with its period and timing.
2. [MAST](https://archive.stsci.edu/kepler/publiclightcurves.html) gives the brightness of each star every 30 minutes for up to four years.
3. A running median follows the star's own slow changes and divides them out. The dip is masked first, so it is not smoothed away. Dips from the star's other known signals are cut out.
4. All orbits are stacked on top of each other and reduced to two views, the whole orbit (201 steps) and a zoom on the dip (101 steps). A second dip in the first view means two stars. The zoom shows whether the dip is a flat-bottomed U, as planets make, or a V, as grazing stars make. On long orbits the dip can be narrower than one step of the first view, where the median would drop it, so it is put back from the zoom.
5. Each network has one branch of convolutions per view. The branches meet in a small decision layer together with the depth of the dip. Five networks, each trained on a different four fifths of the training stars, vote by average.

Two rules keep the test fair. The split is by star, so two planets of one star never land on both sides. The cutoff between planet and impostor (0.495) was picked on training stars only.

The design follows [Shallue and Vanderburg (2018)](https://arxiv.org/abs/1712.05044), with smaller networks and shorter views so that it runs in a browser.

| File | What it does |
| --- | --- |
| `exofinder/catalog.py` | Signal list and labels from the NASA Exoplanet Archive |
| `exofinder/download.py` | Light curve files from MAST |
| `exofinder/lightcurve.py` | Cleaning, folding and binning |
| `exofinder/dataset.py` | Builds the training set and splits it by star |
| `exofinder/model.py`, `train.py` | The network and its training |
| `exofinder/evaluate.py`, `compare.py` | Test scores and simpler models |
| `exofinder/score.py`, `cli.py` | Scoring one signal, and the command line |
| `exofinder/explain.py` | Which parts of a curve moved the answer |
| `web/net.js`, `web/lab.js` | The networks and the star physics in JavaScript |

## Where the starter model comes from

The model in `models/` was trained on 7,549 folded views of real Kepler light curves that [ilfamcc/exoplanet-finder](https://github.com/ilfamcc/exoplanet-finder) prepared from MAST and published on GitHub. The reasons for each false positive come from NASA's [kepler-robovetter](https://github.com/nasa/kepler-robovetter). `scripts/starter_data.py` repeats that step in about a minute. That repository had no license file in December 2026, so its views are not copied here.

`exofinder build` makes its own views from the raw files. Its folding steps and settings follow the pipeline in that same repository, so that new views match the ones the starter model learned from. The step that puts very short dips back was added here. The code has been tested on three real Kepler-90 files and the downloader on a local copy of MAST's folder layout. A full build from NASA's servers has not been run yet, so the results above belong to the starter model.

## Limits

**Does it find new planets?** No. It judges dips that someone has already found. Searching a raw light curve for repeating dips is a separate step.

**Is a high score a discovery?** No. Confirming a planet takes follow-up observations. Among its planet calls on the test set, about 1 in 10 was an impostor. The test set is 35% planets. Among fresh signals with fewer planets, that share would be worse.

**What about signals NASA has not settled?** They were left out of training and testing, since there is no right answer to check against. They are probably harder than the settled ones, so expect lower scores on them.

**Does it work on light curves made with other code?** Less well. On 75 signals from another project, on stars not used in training, the area under the ROC curve was 0.94. That sample has only 18 planets, so the number is rough. `scripts/outside_check.py` repeats the check.

**What about long orbits?** A planet that crosses its star once or twice in the data gives the network little to work with. A second dip that is narrower than one step of the whole-orbit view is still lost, since the zoom only covers the first one.

**Could it be used on TESS data?** Not as it is. TESS takes different measurements with different noise, so it would need retraining.

## Credits

Data from the NASA Exoplanet Archive ([KOI cumulative table](https://doi.org/10.26133/NEA4)) and the Kepler mission archive at MAST. Details of third-party files are in `THIRD_PARTY.md`. The code is under the MIT license.

﹏𓊝﹏
