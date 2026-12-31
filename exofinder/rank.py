"""Score the candidates that NASA has not settled, and sort them."""

import json

import numpy as np

from .catalog import load_catalog
from .dataset import load, split
from .settings import DATASET, RESULTS
from .train import Finder, folds, model_id, scores, tensors


CLEAR = 5  # times the error. Chance alone stays below about 3.5


def fair_scores(finder, table, inputs):
    """Scores for undecided candidates from networks that never trained on their star.

    Some of these stars also have a settled signal that was used in training. Four of the five
    networks have then seen the star's light curve, so only the fifth one is asked. Returns
    the scores and how many networks gave each one.
    """
    side, label = split(table), table.label.to_numpy()
    undecided = np.flatnonzero(side == "undecided")
    trained = np.flatnonzero(side == "train")
    each = np.array([scores(net, tensors(inputs, undecided)) for net in finder.nets])
    kepid = table.kepid.to_numpy()
    allowed = np.ones(each.shape, dtype=bool)
    for number, (fitted, _) in enumerate(folds(table, trained)):
        allowed[number] = ~np.isin(kepid[undecided], kepid[fitted])
    assert allowed.any(axis=0).all() and set(label[undecided]) <= {-1}
    return undecided, (each * allowed).sum(0) / allowed.sum(0), allowed.sum(0)


def rank(path=DATASET, out=RESULTS):
    table, inputs = load(path)
    if not (table.label == -1).any():
        raise SystemExit("This dataset has no undecided candidates. Run exofinder build to add them.")
    finder = Finder()
    rows, score, networks = fair_scores(finder, table, inputs)
    found = table.iloc[rows][["name", "kepid", "depth"]].copy()
    catalog = load_catalog().set_index("kepoi_name").reindex(found.name)
    found["period"] = catalog.koi_period.to_numpy().round(4)
    found["depth"] = found.depth.round(1)
    for ours, theirs, places in (("radius_earths", "koi_prad", 2), ("temperature_k", "koi_teq", 0),
                                 ("nasa_score", "koi_score", 3)):
        found[ours] = catalog[theirs].to_numpy(dtype=float).round(places) if theirs in catalog else np.nan
    found["score"], found["networks"] = score.round(4), networks
    if "distance" in table:
        # Without a clear movement the distance is noise, so it is left blank.
        clear = table.certainty.iloc[rows] >= CLEAR
        found["light_distance_arcsec"] = table.distance.iloc[rows].round(2).where(clear)
        found["light_certainty"] = table.certainty.iloc[rows].round(1)
    found = found.sort_values("score", ascending=False)
    out.mkdir(exist_ok=True)
    found.to_csv(out / "candidates.csv", index=False)
    summary = {"model": model_id(), "candidates": len(found), "above_cutoff": int((score >= finder.cutoff).sum())}
    both = found.dropna(subset=["nasa_score"])
    if len(both):
        agree = (both.score >= finder.cutoff) == (both.nasa_score >= 0.5)
        summary["agrees_with_nasa_score"] = {"count": len(both), "share": round(float(agree.mean()), 3),
                                            "nasa_above_half": round(float((both.nasa_score >= 0.5).mean()), 3)}
    (out / "candidates.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    print(found.head(10).to_string(index=False))
    return found


# ﹏𓊝﹏
