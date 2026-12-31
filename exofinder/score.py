"""Score one signal straight from NASA's files."""

import json

import numpy as np

from .catalog import load_catalog, planet_by_name
from .dataset import candidates_of, others_of, prepare
from .download import fetch_star
from .explain import clues
from .lightcurve import depth_ppm, fold, make_views, read_star
from .settings import RESULTS
from .train import Finder, model_id


def as_inputs(views):
    """One candidate's raw views as a batch the networks accept."""
    return prepare({key: np.asarray(value)[None] for key, value in views.items()})


def score_signal(files, period, t0, duration, others=(), finder=None):
    """Score a dip that repeats every `period` days, starting from raw light curve files."""
    time, flux, place, share = read_star(files)
    views = make_views(time, flux, place, period, t0, duration, others, share)
    if views is None:
        raise ValueError("Too little data to fold this signal")
    finder = finder or Finder()
    inputs = as_inputs(views)
    near = np.abs(fold(time, period, t0)) < duration / 48
    return {"score": float(finder.score(inputs)[0]), "cutoff": finder.cutoff, "views": views,
            "clues": clues(finder, inputs), "days": float(period), "depth_ppm": float(depth_ppm(views["zoom"])),
            "transits": int(np.unique(np.round((time[near] - t0) / period)).size)}


def score_koi(name):
    """Score a KOI by name, for example K00351.07."""
    catalog = load_catalog()
    row = catalog[catalog.kepoi_name == name]
    if row.empty:
        raise LookupError(f"{name} is not in the KOI table")
    kepid = int(row.kepid.iloc[0])
    orbits = candidates_of(catalog, kepid)
    return score_signal(fetch_star(kepid), *orbits[name], others=others_of(orbits, name))


def score_planet(name, kepid):
    """Score a confirmed planet that has no KOI entry, for example "Kepler-90 i"."""
    orbit = planet_by_name(name)
    others = list(candidates_of(load_catalog(), kepid).values())
    others = [o for o in others if abs(o[0] / orbit["period"] - 1) > 0.001]
    return score_signal(fetch_star(kepid), orbit["period"], orbit["t0"], orbit["duration"], others)


def score_by_hand(kepid, period, t0, duration):
    """Score any repeating dip. t0 is one transit's middle in Kepler days, duration is in hours."""
    others = [o for o in candidates_of(load_catalog(), kepid).values() if abs(o[0] / period - 1) > 0.001]
    return score_signal(fetch_star(kepid), period, t0, duration, others)


def save(result, title):
    """Keep the numbers next to the picture."""
    distance, certainty, _ = (round(float(v), 2) for v in result["views"]["facts"])
    keep = {"model": model_id(), "name": title, "days": round(result["days"], 1), **{k: round(result[k], 3) for k in ("score", "cutoff", "depth_ppm")},
            "transits": result["transits"], "light_distance_arcsec": distance, "light_certainty": certainty}
    path = RESULTS / f"{title.replace(' ', '-')}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(keep, indent=1) + "\n")
    return path


PANELS = (("whole", "Whole orbit"), ("zoom", "Zoom on the dip"), ("odd", "Odd and even (grey) dips"),
          ("second", "Deepest other dip"), ("shift", "Movement of the light"))


def draw(result, title, path=None):
    """Save a picture of everything the network could read."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(PANELS), figsize=(19, 3.4), layout="constrained")
    for axis, (key, name) in zip(axes, PANELS):
        for part, colour in ((key, "#1f4fd6"), *([("even", "#7f8693")] if key == "odd" else [])):
            values = np.asarray(result["views"][part]) * (1000 if key == "shift" else 1e6)
            axis.plot(np.linspace(-0.5, 0.5, len(values)), values, ".", ms=4, color=colour)
        axis.set_title(name, loc="left")
        axis.set_xlabel("Share of the orbit" if key == "whole" else "Share of the window around the dip")
        axis.set_ylabel("Milliarcseconds" if key == "shift" else "Change in light (ppm)")
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(f"{title}: planet score {result['score']:.2f}", x=0.01, ha="left")
    path = path or RESULTS / f"{title.replace(' ', '-')}.png"
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=140, metadata={"Author": "Arush Giri"})
    plt.close(figure)
    return path


# ﹏𓊝﹏
