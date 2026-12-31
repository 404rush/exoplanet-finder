"""Score light curves that someone else prepared with different code.

The sample comes from the MIT-licensed repository d3v-shailu/exoplanett-finder. Stars used in
training are left out.

  git clone --depth 1 https://github.com/d3v-shailu/exoplanett-finder outside
  python scripts/outside_check.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from exofinder.dataset import load, split
from exofinder.lightcurve import fill_dip
from exofinder.score import as_inputs
from exofinder.settings import KEPLER_90, RESULTS
from exofinder.train import Finder, model_id


def rebin(view, phase, half, bins):
    """Median in equal steps, to match the sizes this project's networks expect."""
    step = np.floor((phase + half) / (2 * half) * bins).astype(int)
    good = np.isfinite(view)
    filled = [i for i in range(bins) if (good & (step == i)).any()]
    if len(filled) < bins / 2:
        return np.full(bins, np.nan)
    return np.interp(np.arange(bins), filled, [np.median(view[good & (step == i)]) for i in filled])


def main():
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ask.add_argument("--folder", type=Path, default=Path("outside"))
    folder = ask.parse_args().folder
    finder, table = Finder(), load()[0]
    skip = set(table.kepid[split(table) == "train"]) | {KEPLER_90}
    stars, labels, scores = [], [], []
    for line in (folder / "data/processed/lc_views/index.jsonl").read_text().splitlines():
        item = json.loads(line)
        if int(item["kepid"]) in skip:
            continue
        with np.load(folder / item["array_path"].replace("\\", "/"), allow_pickle=False) as f:
            period, days = float(f["tce_period"]), float(f["tce_duration"]) / 24
            whole = rebin(f["global_flux"], f["global_phase"], period / 2, 201)
            zoom = rebin(f["local_flux"], f["local_phase"], min(2.5 * days, period / 2), 101)
        whole = fill_dip(whole, zoom, period, days * 24)
        if np.isfinite(whole).all() and np.isfinite(zoom).all():
            stars.append(item["kepid"])
            labels.append(item["label"])
            scores.append(float(finder.score(as_inputs({"whole": whole, "zoom": zoom}))[0]))
    labels, scores = np.array(labels), np.array(scores)
    report = {
        "model": model_id(), "candidates": len(labels), "stars": len(set(stars)), "planets": int(labels.sum()),
        "auc": round(roc_auc_score(labels, scores), 3),
        "accuracy": round(float(((scores >= finder.cutoff) == (labels == 1)).mean()), 3),
    }
    (RESULTS / "outside_check.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()


# ﹏𓊝﹏
