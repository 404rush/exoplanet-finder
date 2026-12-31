"""Build and load the training set."""

import shutil

import numpy as np
import pandas as pd

from .catalog import load_catalog, usable
from .download import fetch_many
from .lightcurve import depth_ppm, make_views, normalise, read_star
from .settings import DATASET, FITS_DIR, KEPLER_90


# Views are stored as whole numbers in these units, which keeps the file small.
UNITS = {"whole": 1e-7, "zoom": 1e-7, "odd": 1e-7, "even": 1e-7, "second": 1e-7, "shift": 1e-5}
UNDECIDED = -1


def candidates_of(catalog, kepid):
    """(period, t0, duration) for every known signal on one star, keyed by KOI name."""
    rows = catalog[catalog.kepid == kepid].dropna(
        subset=["koi_period", "koi_time0bk", "koi_duration"]
    )
    return {r.kepoi_name: (r.koi_period, r.koi_time0bk, r.koi_duration) for r in rows.itertuples()}


def others_of(orbits, name):
    """The star's other signals. One with the same period is another view of the same pair of
    stars, so it is left in: cutting it out would hide the second dip that gives them away."""
    period = orbits[name][0]
    return [orbit for other, orbit in orbits.items() if other != name and abs(orbit[0] / period - 1) > 1e-3]


def build(limit=None, shard=0, shards=1, workers=4, keep_fits=False, out=DATASET):
    """Download the stars, fold every signal and save the views.

    Undecided candidates are folded too, so that they can be ranked later. Each finished star
    is written to its own small file, so a stopped run carries on from where it was. shard and
    shards split the stars between machines.
    """
    catalog = load_catalog()
    wanted = usable(catalog)
    stars = np.sort(wanted.kepid.unique())
    if limit:
        picked = np.random.default_rng(0).permutation(stars)[:limit]
        stars = np.union1d(picked, stars[stars == KEPLER_90])  # a trial still gets the final test
    stars = stars[shard::shards]
    parts = out.parent / "parts"
    parts.mkdir(parents=True, exist_ok=True)

    def handle(kepid, files):
        time, flux, place, share = read_star(files)
        orbits = candidates_of(catalog, kepid)
        found = {}
        for name in wanted.loc[wanted.kepid == kepid, "kepoi_name"]:
            views = make_views(time, flux, place, *orbits[name], others=others_of(orbits, name), share=share)
            if views is not None:
                found[name] = views
        columns = {"name": np.array(list(found), dtype="U9")}
        for key in (*UNITS, "facts"):
            values = np.array([views[key] for views in found.values()])
            columns[key] = np.rint(values / UNITS[key]).astype("i4") if key in UNITS else values.astype("f4")
        np.savez_compressed(parts / f"{kepid}.npz", **columns)
        if not keep_fits:
            shutil.rmtree(FITS_DIR / f"{kepid:09d}", ignore_errors=True)

    todo = [k for k in stars if not (parts / f"{k}.npz").exists()]
    failed = fetch_many(todo, workers=workers, handle=handle)
    if failed:  # the archive may have been down for a moment
        print(f"trying {len(failed)} stars again")
        failed = fetch_many(list(failed), workers=workers, handle=handle)
    for kepid, reason in failed.items():
        print(f"KIC {kepid}: {reason}")
    pack(parts, out)
    if len(failed) > max(3, 0.02 * len(stars)):
        raise SystemExit(f"{len(failed)} of {len(stars)} stars are missing. The rest is saved. Run build again to fill the gaps.")
    return out


def pack(parts, out=DATASET):
    """Join the per-star files into one dataset."""
    pieces = {"name": [], **{key: [] for key in UNITS}, "facts": []}
    for path in sorted(parts.glob("*.npz")):
        with np.load(path) as part:
            if part["name"].size:
                for key, piece in pieces.items():
                    piece.append(part[key])
    if not pieces["name"]:
        raise RuntimeError("No views were built. Check the messages above.")
    joined = {key: np.concatenate(piece) for key, piece in pieces.items()}
    rows = usable(load_catalog()).set_index("kepoi_name").loc[joined["name"]]
    np.savez_compressed(out, kepid=rows.kepid.to_numpy(), label=rows.label.to_numpy(), **joined)
    print(f"{len(rows)} signals on {rows.kepid.nunique()} stars saved to {out}")
    return out


def load(path=DATASET):
    """Dataset as (table, inputs). label is 1 for a planet, 0 for an impostor, -1 for undecided."""
    with np.load(path) as f:
        table = pd.DataFrame({k: f[k] for k in ("name", "kepid", "label")})
        raw = {}
        for key in (*UNITS, "facts"):
            if key in f.files:
                raw[key] = f[key] * UNITS[key] if f[key].dtype.kind == "i" else f[key]
    table["depth"] = depth_ppm(raw["zoom"])
    if "facts" in raw:
        table["distance"], table["certainty"] = raw["facts"][:, 0], raw["facts"][:, 1]
    inputs = prepare(raw)
    inputs["rich"] = "shift" in raw
    return table, inputs


def prepare(raw):
    """Turn raw views into what the networks read.

    whole  one row of 201 steps, scaled so the deepest point is -1
    zoom   five rows of 101 steps: the dip, odd dips, even dips, the second dip and the movement
           of the light. The first four share one scale, so their depths can be compared
    facts  depth of the dip, distance of the dimming star, and certainty of the movement, on
           log scales

    A clue that was not measured gets the value that says nothing: odd and even dips alike, no
    second dip and no movement.
    """
    zoom = np.asarray(raw["zoom"], dtype=float)
    level = np.median(zoom, axis=1, keepdims=True)
    depth = -(zoom - level).min(axis=1, keepdims=True)
    depth = np.where(depth > 0, depth, 1.0)
    blank = np.zeros_like(zoom)

    def scaled(key, otherwise):
        view = np.asarray(raw[key], dtype=float) if key in raw else otherwise
        return (view - np.median(view, axis=1, keepdims=True)) / depth

    shift = np.asarray(raw.get("shift", blank), dtype=float)
    top = np.abs(shift).max(axis=1, keepdims=True)
    rows = [scaled("zoom", zoom), scaled("odd", zoom), scaled("even", zoom),
            np.clip(scaled("second", blank), -5, 5), shift / np.where(top > 0, top, 1.0)]
    facts = np.asarray(raw["facts"], dtype=float) if "facts" in raw else np.zeros((len(zoom), 2))
    return {
        "whole": normalise(np.asarray(raw["whole"], dtype=float)).astype("f4"),
        "zoom": np.stack(rows, axis=1).astype("f4"),
        "facts": np.column_stack([
            (np.log10(depth_ppm(zoom)) - 3.0) / 1.5,
            np.log10(np.clip(facts[:, 0], 0.1, 100)),
            np.log10(1 + np.clip(facts[:, 1], 0, 1000)),
        ]).astype("f4"),
    }


CLUES = ("odd_even", "second", "light")


def without(inputs, *clues):
    """A copy of the inputs with some clues set to the value that says nothing."""
    out = {**inputs, "zoom": inputs["zoom"].copy(), "facts": inputs["facts"].copy()}
    if "odd_even" in clues:
        out["zoom"][:, 1:3] = out["zoom"][:, :1]
    if "second" in clues:
        out["zoom"][:, 3] = 0
    if "light" in clues:
        out["zoom"][:, 4] = 0
        out["facts"][:, 1:] = [-1.0, 0.0]
    return out


def split(table, test_share=0.15):
    """Mark each row "test", "train", "kepler-90" or "undecided".

    The split is by star. Two candidates on one star share the same light curve, so having
    one in training and the other in the test set would make the scores look too good.
    The star's catalog number decides its side, so the split never changes between runs.
    """
    ticket = (table.kepid.to_numpy(dtype=np.uint64) * np.uint64(2654435761) % np.uint64(2**32)) / 2**32
    side = np.where(ticket < test_share, "test", "train").astype(object)
    side[table.kepid.to_numpy() == KEPLER_90] = "kepler-90"
    if "label" in table:
        side[table.label.to_numpy() == UNDECIDED] = "undecided"
    return side

# ﹏𓊝﹏
