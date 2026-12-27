"""Two checks on data that did not come from the training set, and the examples on the web page.

1. Seven planets of Kepler-90, folded by this project's own code from the three raw NASA
   files in tests/data (3 of the star's 17 quarters).
2. A sample of light curves that someone else prepared with different code, from the
   MIT-licensed repository d3v-shailu/exoplanett-finder. Stars used in training are left out.

  git clone --depth 1 https://github.com/d3v-shailu/exoplanett-finder  starter/outside
  python scripts/outside_check.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from exofinder.catalog import REASONS, load_catalog
from exofinder.dataset import candidates_of, load, split
from exofinder.explain import explain
from exofinder.export import MARK
from exofinder.lightcurve import depth_ppm, fill_dip
from exofinder.score import as_inputs, score_signal
from exofinder.settings import KEPLER_90, RESULTS
from exofinder.train import Finder, model_id

LETTERS = {"K00351.06": "b", "K00351.05": "c", "K00351.03": "d", "K00351.04": "e",
           "K00351.07": "f", "K00351.02": "g", "K00351.01": "h"}
SHOWN = ["K00351.01", "K00351.03", "K00351.02", "K00941.01", "K02046.01", "K06103.01",
         "K03763.01", "K07740.01", "K03989.01", "K04574.01", "K00351.07", "K00351.05"]


def rebin(view, phase, half, bins):
    """Median in equal steps, to match the sizes this project's networks expect."""
    step = np.floor((phase + half) / (2 * half) * bins).astype(int)
    good = np.isfinite(view)
    filled = [i for i in range(bins) if (good & (step == i)).any()]
    if len(filled) < bins / 2:
        return np.full(bins, np.nan)
    return np.interp(np.arange(bins), filled, [np.median(view[good & (step == i)]) for i in filled])


def outside(folder, finder, catalog):
    trained = load()[0]
    trained = set(trained.kepid[split(trained) == "train"])
    rows = []
    for line in (folder / "data/processed/lc_views/index.jsonl").read_text().splitlines():
        item = json.loads(line)
        kepid = int(item["kepid"])
        if kepid in trained or kepid == KEPLER_90:
            continue
        with np.load(folder / item["array_path"].replace("\\", "/"), allow_pickle=False) as f:
            period, days = float(f["tce_period"]), float(f["tce_duration"]) / 24
            whole = rebin(f["global_flux"], f["global_phase"], period / 2, 201)
            zoom = rebin(f["local_flux"], f["local_phase"], min(2.5 * days, period / 2), 101)
        whole = fill_dip(whole, zoom, period, days * 24)
        if not (np.isfinite(whole).all() and np.isfinite(zoom).all()):
            continue
        near = catalog[(catalog.kepid == kepid) & ((catalog.koi_period / period - 1).abs() < 2e-3)]
        rows.append({
            "kepid": kepid, "period": period, "hours": days * 24, "label": item["label"],
            "koi": near.kepoi_name.iloc[0] if len(near) else None,
            "score": float(finder.score(as_inputs(whole, zoom))[0]), "whole": whole, "zoom": zoom,
        })
    return pd.DataFrame(rows)


def main():
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ask.add_argument("--outside", type=Path, default=Path("starter/outside"))
    folder = ask.parse_args().outside
    finder, catalog = Finder(), load_catalog()

    files = sorted(Path("tests/data").glob("*_llc.fits"))
    orbits = candidates_of(catalog, KEPLER_90)
    planets, shown = [], {}
    for name in LETTERS:
        others = [o for other, o in orbits.items() if other != name]
        result = score_signal(files, *orbits[name], others=others, finder=finder)
        planets.append({"planet": f"Kepler-90 {LETTERS[name]}", "koi": name, "period": round(orbits[name][0], 2),
                        "transits": result["transits"], "depth_ppm": round(result["depth_ppm"]),
                        "score": round(result["score"], 3), "called": "planet" if result["score"] >= finder.cutoff else "impostor"})
        shown[name] = (*result["views"], orbits[name][0], orbits[name][2], result["score"])

    sample = outside(folder, finder, catalog)
    called = sample.score >= finder.cutoff
    report = {
        "model": model_id(),
        "kepler_90_three_quarters": planets,
        "outside_sample": {
            "candidates": len(sample), "stars": int(sample.kepid.nunique()), "planets": int(sample.label.sum()),
            "auc": round(roc_auc_score(sample.label, sample.score), 3),
            "accuracy": round(float((called == (sample.label == 1)).mean()), 3),
        },
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "outside_check.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))

    for r in sample.itertuples():
        if r.koi in SHOWN:
            shown[r.koi] = (r.whole, r.zoom, r.period, r.hours, r.score)
    table = catalog.set_index("kepoi_name")
    signals = []
    # Signals the network gets right come first on the page.
    planet = table.koi_disposition == "CONFIRMED"
    right = {n: (shown[n][4] >= finder.cutoff) == planet[n] for n in SHOWN}
    for name in sorted(SHOWN, key=lambda n: not right[n]):
        whole, zoom, period, hours, score = shown[name]
        moved = explain(finder, as_inputs(whole, zoom))
        row = table.loc[name]
        signals.append({
            "koi": name, "planet": f"Kepler-90 {LETTERS[name]}" if name in LETTERS else None,
            "truth": "planet" if row.koi_disposition == "CONFIRMED" else "impostor",
            "why": [text for flag, text in REASONS.items() if row[flag] == 1] if row.koi_disposition != "CONFIRMED" else [],
            "period": round(float(period), 2), "hours": round(float(hours), 1),
            "depth": round(float(depth_ppm(np.asarray(zoom)))),
            "pull": {k: [round(float(x), 2) for x in v] for k, v in moved.items()},
            "whole": [round(float(v) * 1e6, 1) for v in whole], "zoom": [round(float(v) * 1e6, 1) for v in zoom],
        })
    Path("web/signals.js").write_text(
        f"globalThis.SIGNALS_MODEL = {json.dumps(model_id())};\nglobalThis.SIGNALS = {json.dumps(signals)};\n{MARK}", encoding="utf-8")


if __name__ == "__main__":
    main()

# ﹏𓊝﹏
