# Exoplanet Finder

When a planet crosses in front of its star, the star dims by a tiny amount. So does a star that is being eclipsed by another star. This project trains a 1D convolutional network on real NASA Kepler light curves to tell the two apart.

![The project page: test results and the folded dips of seven planets of Kepler-90](docs/page.png)

`web/index.html` is the project page. The trained networks run in the browser there. It shows real Kepler signals with everything the network reads about them, a transit simulator, the test results and a searchable list of signals that NASA has not settled.

What changed in each version, including what was tried and left out, is in the [changelog](CHANGELOG.md). What comes next is in the [roadmap](ROADMAP.md).

## Results

The test set is 1,143 signals on 1,008 stars that were never used in training. 403 of them are confirmed planets.

| Measure | Value | 95% range |
| --- | --- | --- |
| Area under the ROC curve | 0.993 | 0.988 to 0.996 |
| Average precision | 0.985 | 0.972 to 0.993 |
| All calls that are right | 96.5% | 95.3% to 97.6% |
| Planets found | 94.3% | 91.9% to 96.6% |
| Impostors caught | 97.7% | 96.6% to 98.8% |
| Planet calls that are real planets | 95.7% | 93.5% to 97.7% |

NASA records why it rejected each false positive, so the mistakes can be split by cause. These are impostors with exactly one reason on file.

| Why NASA rejected it | Caught |
| --- | --- |
| Not shaped like a transit | 154 of 155 (99%) |
| Eclipsing stars | 220 of 226 (97%) |
| Light from a neighbouring star | 81 of 86 (94%) |
| Copy of another star's signal | 11 of 15 (73%) |

The hardest impostors are faint pairs of eclipsing stars next to the target. Their light leaks into the same pixels, and the dip can look just like a planet's. What gives them away is that the centre of the light moves when they dim. NASA's files record that position, so the network reads it too. A copy of the network trained without it has an area under the curve of 0.983 instead of 0.993.

Other models, and copies of the network with something taken away, were trained on the same stars and scored on the same test set.

| Model | Area under the ROC curve | Average precision |
| --- | --- | --- |
| Random forest on period, duration and depth | 0.9128 | 0.8103 |
| Without all three clues | 0.9810 | 0.9595 |
| Without the light's position | 0.9831 | 0.9613 |
| Only the whole orbit | 0.9834 | 0.9685 |
| Only the zoom | 0.9883 | 0.9791 |
| Random forest on the same views | 0.9903 | 0.9785 |
| Without the second dip | 0.9904 | 0.9846 |
| Gradient boosting on the same views | 0.9917 | 0.9827 |
| **This network** | 0.9926 | 0.9848 |
| Without odd and even dips | 0.9934 | 0.9869 |

The three clues are the position of the light, the comparison of odd and even dips, and the zoom on a second dip. Together they add 0.012 (95% range 0.006 to 0.018). Nearly all of that is the position of the light, at 0.009 (0.005 to 0.015). The odd and even comparison did not help.

Gradient boosting on the same views does about as well as the network. The gap is 0.001, with a 95% range of -0.002 to 0.003, so this test cannot separate them. The choice of model matters less here than the views it is given.

### Kepler-90

Kepler-90 has eight known planets. Google researchers found the eighth, Kepler-90 i, in 2017 with a network of this kind. The star was kept out of training, and this network puts all eight above its cutoff of 0.575.

| Planet | Orbit | Dip | Score |
| --- | --- | --- | --- |
| Kepler-90 b | 7.0 days | 114 ppm | 0.999 |
| Kepler-90 c | 8.7 days | 124 ppm | 0.999 |
| Kepler-90 i | 14.4 days | 73 ppm | 0.703 |
| Kepler-90 d | 59.7 days | 502 ppm | 0.999 |
| Kepler-90 e | 91.9 days | 457 ppm | 0.999 |
| Kepler-90 f | 124.9 days | 572 ppm | 0.974 |
| Kepler-90 g | 210.6 days | 3,994 ppm | 0.954 |
| Kepler-90 h | 331.6 days | 8,208 ppm | 0.955 |

![Everything the network reads about Kepler-90 i](docs/kepler-90-i.png)

Kepler-90 i is not in NASA's list of Kepler signals, so it was scored on its own from the raw files, with 74 transits. It has the smallest dip of the eight and the lowest score. Planets g and h helped uncover a flaw in how short dips were binned, so for those two this is not a blind check.

### Signals NASA has not settled

`results/candidates.csv` has a score for 1,958 signals that are still marked as candidates. 709 are above the cutoff. NASA has a score of its own, which says how sure its software is that a signal deserves to be a candidate. The two agree on 60% of the 1,370 signals that have one, and where they differ this network is nearly always the stricter one. It learned from confirmed planets, which are the clearest cases, so a low score does not rule a planet out. A high score is a reason to look closer. It is not a discovery.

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
exofinder rank       # scores the signals NASA has not settled
exofinder export     # updates the web page
```

Rebuild the training data from NASA:

```bash
exofinder build --limit 200   # try 200 stars first, leave out --limit for all of them
```

The full set, with the undecided candidates, is about 60 GB of downloads. Raw files are deleted once a star is folded, and a stopped run carries on where it left off. The workflow `train from NASA data` in the Actions tab does the whole job on GitHub's machines, split into 20 parts. These steps replace the files in `data`, `models`, `results` and `web`, and `git checkout data models results web` brings the committed ones back.

`exofinder export` stops if the test report belongs to an older model and leaves out other results that do. `scripts/outside_check.py` redoes the check on outside data, and its first lines say what it needs.

## How it works

1. The [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html) gives the list of Kepler signals, each marked as a confirmed planet or a false positive, with its period and timing.
2. [MAST](https://archive.stsci.edu/kepler/publiclightcurves.html) gives the brightness of each star every 30 minutes for up to four years.
3. A running median follows the star's own slow changes and divides them out. The dip is masked first, so it is not smoothed away. Dips from the star's other known signals are cut out.
4. All orbits are stacked on top of each other and reduced to two views, the whole orbit (201 steps) and a zoom on the dip (101 steps). A second dip in the first view means two stars. The zoom shows whether the dip is a flat-bottomed U, as planets make, or a V, as grazing stars make. On long orbits the dip can be narrower than one step of the first view, where the median would drop it, so it is put back from the zoom.
5. Three more clues are measured, described below.
6. Each network has one branch of convolutions for the whole orbit and one for the zooms. The branches meet in a small decision layer together with the depth of the dip and the numbers for the movement of the light. Five networks, each trained on a different four fifths of the training stars, vote by average.

The three clues:

- **Where the light is.** If a neighbour in the same pixels dims, the centre of the light swings away from it. The raw files record that position for every measurement. The size of the swing gives the distance to the star that dims. Fake neighbours planted 2 and 6 arcseconds away in real Kepler-90 data come back within 5% of the right distance. In the real data, the light clearly moves for 83% of the signals that NASA rejected as a neighbour's light, and the typical distance among those is 12.4 arcseconds. For confirmed planets it does so in 9% of cases, typically from 0.7 arcseconds, which is right beside the star.
- **Odd and even dips.** Two unlike stars circling each other can pass for one planet with half the orbit. Their dips take turns being deeper and shallower.
- **The deepest other dip.** The whole orbit is searched for a second eclipse, which gets a zoom of its own, so it cannot be too short to see.

Undecided candidates are never used for training. When one shares its star with a settled signal, `exofinder rank` only asks the networks that never saw that star.

Two rules keep the test fair. The split is by star, so two planets of one star never land on both sides. The cutoff between planet and impostor (0.575) was picked on training stars only.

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
| `web/net.js`, `web/lab.js`, `web/plot.js` | The networks, the star physics and the plots in JavaScript |

## Where the model comes from

The training data was built on 31 December 2026 by the `train from NASA data` workflow in this repository. It folded 9,513 of the 9,564 signals in NASA's list, on 8,165 stars. The rest are missing because the download failed or there was too little data. The same run trained the networks and produced the results above.

The folding steps and their settings follow [ilfamcc/exoplanet-finder](https://github.com/ilfamcc/exoplanet-finder). The step that puts very short dips back and the three clues were added here.

## Limits

**Does it find new planets?** No. It judges dips that someone has already found. Searching a raw light curve for repeating dips is a separate step.

**Is a high score a discovery?** No. Confirming a planet takes follow-up observations. Among its planet calls on the test set, about 1 in 23 was an impostor. The test set is 35% planets. Among fresh signals with fewer planets, that share would be worse.

**What about signals NASA has not settled?** They are left out of training and testing, since there is no right answer to check against. They are probably harder than the settled ones, so expect more mistakes on them.

**Does it work on light curves made with other code?** Less well. On 75 signals from another project, on stars not used in training, the area under the ROC curve was 0.94. That sample has only 18 planets, so the number is rough. `scripts/outside_check.py` repeats the check.

**What about long orbits?** A planet that crosses its star only a few times in the data gives the network little to work with. It finds 15 of the 19 test planets with orbits over 100 days.

**What if a planet does not keep perfect time?** It can be missed. Kepler-9 b and c pull on each other, so their transits come early or late. Stacking the orbits then smears the dip. NASA lists the dip of Kepler-9 c as 6,159 ppm, but only 79 ppm is left in the stacked view, and the network misses both planets.

**Can the network be fooled?** Yes. In the page's simulator, a Jupiter-size companion with a faint glow gets a planet score even when its second dip is up to half as deep as the first. A Jupiter-size companion that crosses the star next door can get one too, although the light clearly moves. Real signals like these are caught. The test set has 298 impostors whose light clearly moves from an arcsecond or more away, and none were missed. On held-out training stars, none were missed among those with a second dip at least a tenth as deep as the first and five times the noise.

**Could it be used on TESS data?** Not as it is. TESS takes different measurements with different noise, so it would need retraining.

## Credits

Data from the NASA Exoplanet Archive ([KOI cumulative table](https://doi.org/10.26133/NEA4)) and the Kepler mission archive at MAST. Details of third-party files are in `THIRD_PARTY.md`. The code is under the MIT license.

﹏𓊝﹏