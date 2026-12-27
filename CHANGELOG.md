# Changelog

## 1.0.0 (27 December 2026)

- Data pipeline from the NASA Exoplanet Archive and MAST to folded views
- Ensemble of five two-branch 1D convolutional networks
- Test report by NASA's rejection reason, dip depth and orbit length, with simpler models for comparison
- Star lab and real signal viewer that run the networks in the browser
- Workflow that trains from NASA data on GitHub Actions
- Very short dips on long orbits are put back into the whole-orbit view. This was decided on held-out training stars, among signals whose dip fills less than half a step of that view. The share of planets found there rose from 78% to 84%, and the share of impostors caught fell from 95.6% to 94.4%. Overall skill stayed the same
- The test set was scored twice, once before that change (area under the ROC curve 0.977) and once after it (0.979). The difference is well inside the margin of error
