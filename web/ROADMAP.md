# Roadmap

What comes next for Exoplanet Finder, and in what order. The aim is a score that can be trusted on signals nobody has settled yet, not a higher number on the current test. Finished work moves to the [changelog](CHANGELOG.md).

## Where it stands

Version 1.3.0 scores 0.993 on 1,008 stars that were never used in training. That number hides four things.

1. **Weak planets are almost untested.** Only 1% of the confirmed planets in the data have a signal strength (SNR) under 10, against 36% of the undecided candidates. The test set has 3 planets that weak. In training, only 1 in 18 weak signals is a planet, so the network may have learned that weak means impostor.
2. **All the evidence comes from one telescope and one catalog.** Even the check on outside data uses Kepler stars, and 15 of its 47 stars are in this project's test set too.
3. **The test set has been used more than once.** Each release and each model comparison was scored on it, so it slowly stops being a surprise.
4. **A score is not an explanation.** The page shows what the network saw for twelve signals. The 1,958 candidates have no curves and no reasons.

"Held-out training stars" below means that each training star is scored only by the network that never saw it. That gives many more mistakes to learn from without touching the test set.

## 1.4.0: Show the evidence

Needs one small catalog download. No retraining.

- [ ] Report results by signal strength, on the test stars and on held-out training stars, which have 35 weak planets.
- [ ] Study the false planet calls on held-out training stars and write down what they have in common.
- [ ] Add evidence notes to every candidate: size of the companion, odd and even dips, second dip, movement of the light, and whether the dip lasts as long as it should for that star and orbit.
- [ ] Add data quality to every candidate: dips seen, gaps in the data and signal strength.
- [ ] Show how much the five networks disagree, where all five can be used, and say so where only one can.
- [ ] Warn when a signal is unlike anything in the training data.
- [ ] Give each candidate its own view on the page, with its folded curves, its evidence for and against, and a link to NASA's page for it.
- [ ] Let a visitor mark a candidate as worth a look, likely false, known or unresolved. Marks stay in the browser and can be saved as a CSV file.
- [ ] Check every step from raw file to cutoff for anything that leaks from the test stars, and add tests that keep it that way.

**Done when** every candidate has its evidence next to its score, and the README reports results by signal strength.

The notes explain a score. They do not change it. On held-out training stars, letting four simple rules (size, odd and even dips, second dip, movement of the light) overrule the network would fix 46 false planet calls and lose 149 real planets. The size rule alone would fix 21 and lose 8, so that one will be tested separately.

## 1.5.0: Harder tests

Needs a new run on NASA's files. This is the most important step.

- [ ] Write down the rules before running anything: what is measured, on which stars, and with which cutoff.
- [ ] **False alarms.** Take the false signals that NASA's own search found in flipped and scrambled Kepler data, rebuild those light curves, and count how many the network calls planets.
- [ ] **Weak planets.** Plant dips of known size in quiet stars and measure how many are found at each depth and orbit length. This measures sensitivity. It says nothing about real discoveries.
- [ ] **Planted impostors.** Score a few hundred of NASA's simulated eclipsing stars and off-target dips.
- [ ] **Two halves.** Score strong signals with at least three dips in each half of the data on both halves. A miss in one half is a warning, not a verdict.
- [ ] If weak signals turn out to be the problem, add weak examples to the training stars only and train again.

**Done when** the README can say, at each signal strength, how many planted planets are found and how many false alarms get through.

## 1.6.0: K2, a fresh final test

K2 was Kepler's second mission. It used the same telescope, with other stars and shorter observations.

- [ ] Split the K2 stars in two before scoring anything. One part is for development, the other is sealed as the new final test.
- [ ] Use the first part to deal with the roll of the telescope. It moves the light on its own, and the movement of the light is the most useful of the three added clues.
- [ ] Score the sealed part without retraining, once per release. It is never used to choose anything.

**Done when** the README reports a result on stars outside the original Kepler field, good or bad.

## 1.7.0: Search for signals

- [ ] Search light curves for repeating dips, starting with stars that already have known planets and with those planets cut out. This is how Kepler-90 i was found.
- [ ] Blind check first: find Kepler-90 i and Kepler-80 g without being told where they are.
- [ ] Run the same search on flipped and scrambled light curves to measure its own false alarm rate.
- [ ] Compare every find with the known signals, so copies and old finds drop out.
- [ ] Publish what is left as signals to look at, with their evidence.

**Done when** both planets are found again, and every new signal comes with the false alarm rate at its signal strength.

## 1.8.0: Planets that run early or late

Needs a new run and retraining.

- [ ] Line up each dip on its own before stacking, so planets that pull on each other are not smeared out. Build this on training stars with known timing shifts.
- [ ] Check that lining up does not turn noise into dips, using the false alarm test from 1.5.0.
- [ ] Check Kepler-9 b and c once, at the end. Both are missed today.

**Done when** more planets with timing shifts are found on held-out training stars, and no other group drops by more than its 95% range.

## 2.0.0: TESS

- [ ] Download TESS light curves and labels as a separate dataset.
- [ ] Score them with the Kepler network as it is, to see how far it carries over.
- [ ] Train a TESS network on its own, then one that starts from the Kepler network, and compare the three.
- [ ] Adapt the movement of the light, since TESS pixels are about five times wider than Kepler's.

**Done when** there is a separate report for each telescope. The two datasets are never mixed without saying so.

## Maybe later

- **Unusual signals.** Group the curves by shape and look at the ones that fit no group. Most will be instrument faults or variable stars, so this needs the search and the false alarm rate first.
- **Feedback from astronomers.** Once 1.5.0 is done, ask someone who does this for a living where it falls short.

## Left out

- **A bigger network.** Gradient boosting on the same views ties with the current one, so a bigger model is unlikely to be the first thing to fix.
- **Several specialist models blended into one score.** The network already reads the shape, the odd and even dips, the second dip and the movement of the light. A separate summary of the second dip was tried and did not help.
- **Calling a score a chance.** The scores roughly match the share of real planets on the test set, where 35% are planets. Nobody knows that share among the candidates.
- **Calling the 709 candidates above the cutoff discoveries.** They are a list of places to look.
- **Training on visitors' marks.** They are opinions, and the network would learn them as facts.

﹏𓊝﹏