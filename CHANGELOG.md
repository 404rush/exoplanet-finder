# Changelog

This is a running log of what changed, why, and what it did to the results. Newest first. Scores are the area under the ROC curve (AUC) on test stars the networks never trained on.

| Version | AUC | Planets found | Impostors caught | What changed |
| --- | --- | --- | --- | --- |
| 1.3.0 | 0.993 | 94.3% | 97.7% | Sees where the light comes from |
| 1.1.0 | 0.982 | 95.0% | 94.6% | Trained on my own NASA download |
| 1.0.0 | 0.979 | 92.3% | 94.7% | First release |

Versions 1.2.0 to 1.2.2 only changed code, rest follows the 1.1.0 model.

What comes next is in the [roadmap](ROADMAP.md).

## Not released yet

- Wrote a roadmap, after looking for what the current model has not been tested on. The main gap is weak planets. 36% of the undecided candidates have a signal strength under 10, but only 1% of the confirmed planets do.
- Looked into why the network is stricter than NASA's own score on the candidates. Weak signals explain only part of it. Of the 507 signals that NASA's score favours and the network rejects, 320 have a signal strength of 10 or more. The full reason is not known yet.
- Checked whether simple physics rules should overrule the network. On training stars scored by a network that never saw them, four rules together would fix 46 false planet calls and lose 149 real planets. For now they will be shown as evidence and will not change the score. The size rule will be tested on its own, since it would fix 21 and lose 8.

## 1.3.0 (31 December 2026)

This is the biggest jump so far. Ran the full build again, this time on 8,165 stars, and trained on the three new clues from 1.2.0.

- False planet calls on the test stars dropped from 40 to 17. On the signals both versions share, the AUC gain is 0.011 (95% range 0.005 to 0.017), so it is unlikely to be luck.
- Most of that comes from watching whether the light moves during a dip. The network now catches 94% of the impostors caused by a neighbouring star, up from 79%.
- Planets found went from 95.0% to 94.3%. That is three planets, which is within the margin of error. Some groups got a little worse. Eclipsing stars caught went from 224 to 220 of 226, copies of another star's signal from 12 to 11 of 15, and planets with orbits over 100 days from 18 to 15 of 19. These are small counts, so cannot tell yet if that is real.
- The odd and even dip comparison did not help. A copy trained without it scores 0.9934 against 0.9926. Left it in because it does no harm and it is useful to look at.
- Kepler-90 i, the planet Google found with a neural network in 2017, got a score of 0.70. The cutoff is 0.575, so the network called it a planet. All eight known planets of that star are now above the cutoff.
- Scored 1,958 signals that NASA has not settled. The list is in `results/candidates.csv` and on the page.
- Redesigned the page. The old one looked like a game interface. It now has plots with real axes, a ROC curve, 95% ranges and a proper geometry diagram in place of the cartoon star.
- Noticed a 2,000 ppm second dip in the plot of Kepler-90 h, which would normally mean a companion star. It turned out to be planet g, which crossed about a day off its timetable and was not cut out. The page has a note about it.

**Known gap:** the simulator on the page can fool the network. A Jupiter-size companion with a faint glow gets a planet score even when its second dip is up to half as deep as the first, and one that crosses the star next door can get one too. Real signals like these were caught. The page now says when a call in the simulator is wrong.

**Tried and left out:** to close the second dip half of that gap, tried two things. The first was giving the network the size of the second dip as a number. The second was also training on planets with a fake second dip added, which took the simulated case I chased from 0.82 to 0.01. On real held-out training stars, the AUC went from 0.9897 to 0.9902 with the first and to 0.9888 with both, so neither was worth it. I kept the simpler network.

## 1.2.2 (31 December 2026)

- A test failed on GitHub after passing locally. Training kept the version of a network that put the check signals in the best order, and on easy data the first pass already had a perfect order while every score was still close to 0.5. When two versions tie, the one with the smaller loss now wins.

## 1.2.0 (31 December 2026)

- The build measures three more things for every signal: whether the light moves during the dip and how far away the dip comes from, whether odd and even dips differ, and a zoom on the deepest other dip in the orbit.
- To check the first one, planted fake neighbours in real Kepler-90 data. Their distances came back within 5%.
- `exofinder rank` scores the signals NASA has not settled, using only networks that never trained on their star.
- `exofinder compare` shows what each clue is worth.
- The full run saves its data and networks early and retries failed downloads, so a late crash cannot throw the work away.

## 1.1.0 (31 December 2026)

- The model is trained on light curves this project downloaded from NASA and folded itself: 7,558 signals on 6,614 stars. Before this views that another GitHub user had prepared were used.
- AUC went from 0.979 to 0.982, which is within the margin of error. The 1.0.0 model scores the same on the new views, so retraining did not add to it.
- With all of its data, seven of Kepler-90's planets are found. From three quarters of data it was four.
- A workflow scores a single signal straight from NASA's files.

## 1.0.0 (27 December 2026)

- Five two-branch 1D convolutional networks, trained to tell confirmed planets from false positives.
- A test report split by NASA's reason for rejecting a signal, dip depth and orbit length, with other models for comparison.
- A page that runs the networks in the browser.
- Very short dips on long orbits are put back into the whole-orbit view, where binning used to lose them. On held-out training stars that raised the share of these planets found from 78% to 84%. The share of impostors caught among them fell from 95.6% to 94.4%.
- Scored the test set twice for this release, once before that fix (0.977) and once after (0.979).

﹏𓊝﹏