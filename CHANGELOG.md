# Changelog

## 1.2.2 (31 December 2026)

- Training no longer settles for its first pass on a small or easy set. When two versions of a network order the check signals equally well, the one with the smaller loss is kept

## 1.2.0 (31 December 2026)

- The build now measures three more clues for every signal: whether the light moves during the dip and from how far away the dip comes, whether odd and even dips differ, and a zoom on the deepest other dip in the orbit
- The networks read the new clues when the training data holds them. The included model and data are still those of 1.1.0, so the published results have not changed
- `exofinder rank` scores the signals NASA has not settled, using only networks that never trained on their star
- `exofinder score` reports whether the light moves, and draws every clue
- `exofinder compare` measures what each clue is worth
- The page has a star next door in the lab, the new clues for each real signal and a searchable list of candidates. They appear once a model that uses the new clues is exported

## 1.1.0 (31 December 2026)

- The model is now trained on light curves that this project downloaded from NASA and folded itself: 7,558 signals on 6,614 stars. The training data is included in `data/`
- Area under the ROC curve on the test stars is 0.982, against 0.979 before. The difference is within the margin of error. The 1.0.0 model scores the same on the new views, so retraining did not add to it
- Kepler-90 is scored with all of its data. The network finds all seven planets in NASA's signal list
- The examples on the page come from this project's own data
- New workflow that scores one signal from NASA's files, set up for Kepler-90 i. `exofinder score` also takes a period, transit time and duration by hand
- Removed the starter data script and the examples taken from another project

## 1.0.0 (27 December 2026)

- Data pipeline from the NASA Exoplanet Archive and MAST to folded views
- Ensemble of five two-branch 1D convolutional networks
- Test report by NASA's rejection reason, dip depth and orbit length, with simpler models for comparison
- Star lab and real signal viewer that run the networks in the browser
- Workflow that trains from NASA data on GitHub Actions
- Very short dips on long orbits are put back into the whole-orbit view. This was decided on held-out training stars, among signals whose dip fills less than half a step of that view. The share of planets found there rose from 78% to 84%, and the share of impostors caught fell from 95.6% to 94.4%. Overall skill stayed the same
- The test set was scored twice, once before that change (area under the ROC curve 0.977) and once after it (0.979). The difference is well inside the margin of error
