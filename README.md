# Exoplanet Finder

When a planet crosses in front of its star, the star dims by a tiny amount. So does a star that is being eclipsed by another star. This project trains a 1D convolutional network on real NASA Kepler light curves to tell the two apart.

![The star lab, with a planet crossing a star and the network's answer](docs/star-lab.png)

`web/index.html` is a working demo. You slide a planet or a second star across a sun, the page works out what Kepler would record, and the trained networks score it in the browser. It also has real Kepler signals, with the parts of the curve that swayed the answer shaded.

## Results

The test set is 1,144 signals on 1,009 stars that were never used in training. 403 of them are confirmed planets.

| Measure | Value | 95% range |
| --- | --- | --- |
| Area under the ROC curve | 0.982 | 0.974 to 0.989 |
| Average precision | 0.965 | 0.947 to 0.980 |
| All calls that are right | 94.8% | 93.5% to 96.0% |
| Planets found | 95.0% | 92.9% to 97.1% |
| Impostors caught | 94.6% | 93.0% to 96.2% |
| Planet calls that are real planets | 90.5% | 87.6% to 93.3% |

NASA records why it rejected each false positive, so the mistakes can be split by cause. These are impostors with exactly one reason on file.

| Why NASA rejected it | Caught |
| --- | --- |
| Eclipsing stars | 224 of 226 (99%) |
| Not shaped like a transit | 152 of 155 (98%) |
| Copy of another star's signal | 12 of 15 (80%) |
| Light from a neighbouring star | 68 of 86 (79%) |

The last two rows are the weak spot, and both are about light that comes from somewhere else. If a faint pair of eclipsing stars sits next to the target, its light leaks into the same pixels and the dip can look just like a planet's. NASA spots these by checking whether the light shifts sideways in the images. The included network only reads brightness over time, so it never sees that. Of the 40 impostors it wrongly called planets, 31 carry NASA's flag for this shift.

Other models were trained on the same stars and scored on the same test set.

| Model | Area under the ROC curve | Average precision |
| --- | --- | --- |
| Random forest on period, duration and depth | 0.913 | 0.809 |
| Only the whole orbit | 0.955 | 0.911 |
| Only the zoom | 0.968 | 0.942 |
| Random forest on the same views | 0.974 | 0.951 |
| Gradient boosting on the same views | 0.980 | 0.958 |
| Both views, no depth | 0.981 | 0.963 |
| **This network** | 0.982 | 0.965 |

Gradient boosting on the same views does about as well as the network. The network is ahead by 0.003, with a 95% range of -0.002 to 0.007, so this test cannot separate them. The choice of model matters less here than the views it is given. The zoom on the dip carries most of the information, the whole orbit adds to it, and the depth of the dip makes little difference.

### Kepler-90

Kepler-90 has eight known planets. The star was kept out of training, and the network gives all seven planets in NASA's signal list a planet score (the cutoff is 0.42).

| Planet | Orbit | Dip | Score |
| --- | --- | --- | --- |
| Kepler-90 b | 7.0 days | 114 ppm | 0.91 |
| Kepler-90 c | 8.7 days | 124 ppm | 0.94 |
| Kepler-90 d | 59.7 days | 502 ppm | 0.99 |
| Kepler-90 e | 91.9 days | 457 ppm | 0.99 |
| Kepler-90 f | 124.9 days | 571 ppm | 0.90 |
| Kepler-90 g | 210.6 days | 3,994 ppm | 0.80 |
| Kepler-90 h | 331.6 days | 8,208 ppm | 0.90 |

Google researchers found the eighth, Kepler-90 i, in 2017 with a network of this kind. It is not in the signal list, so it has not been scored yet. The workflow `score one signal` in the Actions tab downloads the star's files and scores it.

While this project was being built, planets g and h showed up a flaw in how short dips were binned, and that was fixed. So the star is outside training, but it is not a fully blind check.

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
exofinder score "my signal" --kic 11442793 --period 59.737 --t0 158.96 --duration 8
```

The training data is in `data/`, so the networks can be retrained without any downloads:

```bash
exofinder train
exofinder evaluate
exofinder compare
exofinder export     # updates the web page
```

Rebuild the training data from NASA:

```bash
exofinder build --limit 200   # try 200 stars first, leave out --limit for all of them
exofinder rank                # after training: score the signals NASA has not settled
```

The full set, with the undecided candidates, is about 60 GB of downloads. Raw files are deleted once a star is folded, and a stopped run carries on where it left off. The workflow `train from NASA data` in the Actions tab does the whole job on GitHub's machines, split into 20 parts. These steps replace the files in `data`, `models`, `results` and `web`, and `git checkout data models results web` brings the committed ones back.

`exofinder export` stops if the test report belongs to an older model and leaves out other results that do. `scripts/outside_check.py` redoes the check on outside data, and its first lines say what it needs.

## How it works

1. The [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html) gives the list of Kepler signals, each marked as a confirmed planet or a false positive, with its period and timing.
2. [MAST](https://archive.stsci.edu/kepler/publiclightcurves.html) gives the brightness of each star every 30 minutes for up to four years.
3. A running median follows the star's own slow changes and divides them out. The dip is masked first, so it is not smoothed away. Dips from the star's other known signals are cut out.
4. All orbits are stacked on top of each other and reduced to two views, the whole orbit (201 steps) and a zoom on the dip (101 steps). A second dip in the first view means two stars. The zoom shows whether the dip is a flat-bottomed U, as planets make, or a V, as grazing stars make. On long orbits the dip can be narrower than one step of the first view, where the median would drop it, so it is put back from the zoom.
5. Each network has one branch of convolutions per view. The branches meet in a small decision layer together with the depth of the dip. Five networks, each trained on a different four fifths of the training stars, vote by average.

The build also measures three clues that the brightness views miss:

- **Where the light is.** If a neighbour in the same pixels dims, the centre of the light swings away from it. The raw files record that position for every measurement. The size of the swing gives the distance to the star that dims. Fake neighbours planted 2 and 6 arcseconds away in real Kepler-90 data come back within 5% of the right distance.
- **Odd and even dips.** Two unlike stars circling each other can pass for one planet with half the orbit. Their dips take turns being deeper and shallower.
- **The deepest other dip.** The whole orbit is searched for a second eclipse, which gets a zoom of its own, so it cannot be too short to see.

The included model was trained before these were added, so it does not use them and neither do the results above. `exofinder train` uses them as soon as the data in `data/` was made by the current `exofinder build`.

Undecided candidates are never used for training. When one shares its star with a settled signal, `exofinder rank` only asks the networks that never saw that star.

Two rules keep the test fair. The split is by star, so two planets of one star never land on both sides. The cutoff between planet and impostor (0.42) was picked on training stars only.

The design follows [Shallue and Vanderburg (2018)](https://arxiv.org/abs/1712.05044), with smaller networks and shorter views so that it runs in a browser.

| File | What it does |
| --- | --- |
| `exofinder/catalog.py` | Signal list and labels from the NASA Exoplanet Archive |
| `exofinder/download.py` | Light curve files from MAST |
| `exofinder/lightcurve.py` | Cleaning, folding and binning |
| `exofinder/dataset.py` | Builds the training set and splits it by star |
| `exofinder/model.py`, `train.py` | The network and its training |
| `exofinder/evaluate.py`, `compare.py` | Test scores and other models |
| `exofinder/rank.py` | Scores for the undecided candidates |
| `exofinder/score.py`, `cli.py` | Scoring one signal, and the command line |
| `exofinder/explain.py` | Which parts of a curve moved the answer |
| `web/net.js`, `web/lab.js` | The networks and the star physics in JavaScript |

## Where the model comes from

The training data was built in December 2026 by the `train from NASA data` workflow in this repository. It tried to download all 6,641 stars with settled signals and folded 7,558 of their 7,587 signals. The other 29 are missing because the download failed or there was too little data. The same run trained the networks and produced the results above.

The folding steps and their settings follow [ilfamcc/exoplanet-finder](https://github.com/ilfamcc/exoplanet-finder). The step that puts very short dips back was added here.

## Limits

**Does it find new planets?** No. It judges dips that someone has already found. Searching a raw light curve for repeating dips is a separate step.

**Is a high score a discovery?** No. Confirming a planet takes follow-up observations. Among its planet calls on the test set, about 1 in 10 was an impostor. The test set is 35% planets. Among fresh signals with fewer planets, that share would be worse.

**What about signals NASA has not settled?** They are left out of training and testing, since there is no right answer to check against. They are probably harder than the settled ones, so expect lower scores and more mistakes on them. A high score is a reason to look closer.

**Does it work on light curves made with other code?** Less well. On 75 signals from another project, on stars not used in training, the area under the ROC curve was 0.93. That sample has only 18 planets, so the number is rough. `scripts/outside_check.py` repeats the check.

**What about long orbits?** A planet that crosses its star once or twice in the data gives the network little to work with. A second dip that is narrower than one step of the whole-orbit view is lost to the included model.

**What if a planet does not keep perfect time?** It can be missed. Kepler-9 b and c pull on each other, so their transits come early or late. Stacking the orbits then smears the dip. NASA lists the dip of Kepler-9 c as 6,159 ppm, but only 79 ppm is left in the stacked view, and the network misses both planets.

**Could it be used on TESS data?** Not as it is. TESS takes different measurements with different noise, so it would need retraining.

## Credits

Data from the NASA Exoplanet Archive ([KOI cumulative table](https://doi.org/10.26133/NEA4)) and the Kepler mission archive at MAST. Details of third-party files are in `THIRD_PARTY.md`. The code is under the MIT license.

﹏𓊝﹏
