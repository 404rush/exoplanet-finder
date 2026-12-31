"""Score one signal straight from NASA's files."""

import numpy as np

from .catalog import load_catalog, planet_by_name
from .dataset import candidates_of, scale_depth
from .download import fetch_star
from .lightcurve import depth_ppm, make_views, normalise, read_star
from .settings import RESULTS
from .train import Finder


def as_inputs(whole, zoom):
    """One pair of raw views as a batch the networks accept."""
    whole, zoom = np.asarray(whole, "f4")[None], np.asarray(zoom, "f4")[None]
    return {"whole": normalise(whole), "zoom": normalise(zoom), "depth": scale_depth(depth_ppm(zoom))}


def score_signal(files, period, t0, duration, others=(), finder=None):
    """Score a dip that repeats every `period` days, starting from raw light curve files."""
    time, flux = read_star(files)
    views = make_views(time, flux, period, t0, duration, others)
    if views is None:
        raise ValueError("Too little data to fold this signal")
    finder = finder or Finder()
    inputs = as_inputs(*views)
    passes = int(np.unique(np.round((time - t0) / period)[
        np.abs((time - t0 + period / 2) % period - period / 2) < duration / 48]).size)
    return {"score": float(finder.score(inputs)[0]), "cutoff": finder.cutoff, "views": views,
            "depth_ppm": float(depth_ppm(np.asarray(views[1]))), "transits": passes}


def score_koi(name):
    """Score a KOI by name, for example K00351.07."""
    catalog = load_catalog()
    row = catalog[catalog.kepoi_name == name]
    if row.empty:
        raise LookupError(f"{name} is not in the KOI table")
    kepid = int(row.kepid.iloc[0])
    orbits = candidates_of(catalog, kepid)
    others = [orbit for other, orbit in orbits.items() if other != name]
    return score_signal(fetch_star(kepid), *orbits[name], others=others)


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


def draw(result, title, path=None):
    """Save the two views the network read."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
    for axis, view, name in zip(axes, result["views"], ("Whole orbit", "Zoom on the dip")):
        axis.plot(np.linspace(-0.5, 0.5, len(view)), np.asarray(view) * 1e6, ".", ms=4, color="#24407a")
        axis.set_title(name, loc="left")
        axis.set_xlabel("Fraction of the view")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Change in light (ppm)")
    figure.suptitle(f"{title}: planet score {result['score']:.2f}", x=0.01, ha="left")
    path = path or RESULTS / f"{title.replace(' ', '-')}.png"
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=140, metadata={"Author": "Arush Giri"})
    plt.close(figure)
    return path

# ﹏𓊝﹏
