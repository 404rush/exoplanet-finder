"""Build and load the training set."""

import shutil

import numpy as np
import pandas as pd

from .catalog import labelled, load_catalog
from .download import fetch_many
from .lightcurve import depth_ppm, make_views, normalise, read_star
from .settings import DATASET, FITS_DIR, KEPLER_90


def candidates_of(catalog, kepid):
    """(period, t0, duration) for every known signal on one star, keyed by KOI name."""
    rows = catalog[catalog.kepid == kepid].dropna(
        subset=["koi_period", "koi_time0bk", "koi_duration"]
    )
    return {r.kepoi_name: (r.koi_period, r.koi_time0bk, r.koi_duration) for r in rows.itertuples()}


def build(limit=None, shard=0, shards=1, workers=4, keep_fits=False, out=DATASET):
    """Download the labelled stars, fold every candidate and save the views.

    Each finished star is written to its own small file, so a stopped run carries on from
    where it was. shard and shards split the stars between machines.
    """
    catalog = load_catalog()
    wanted = labelled(catalog)
    stars = np.sort(wanted.kepid.unique())
    if limit:
        stars = np.random.default_rng(0).permutation(stars)[:limit]
    stars = stars[shard::shards]
    parts = out.parent / "parts"
    parts.mkdir(parents=True, exist_ok=True)

    def handle(kepid, files):
        time, flux = read_star(files)
        orbits = candidates_of(catalog, kepid)
        names, wholes, zooms = [], [], []
        for name in wanted.loc[wanted.kepid == kepid, "kepoi_name"]:
            others = [orbit for other, orbit in orbits.items() if other != name]
            views = make_views(time, flux, *orbits[name], others=others)
            if views is not None:
                names.append(name)
                wholes.append(views[0])
                zooms.append(views[1])
        np.savez_compressed(
            parts / f"{kepid}.npz", name=np.array(names, dtype="U9"),
            whole=np.array(wholes, dtype="f4"), zoom=np.array(zooms, dtype="f4"),
        )
        if not keep_fits:
            shutil.rmtree(FITS_DIR / f"{kepid:09d}", ignore_errors=True)

    todo = [k for k in stars if not (parts / f"{k}.npz").exists()]
    failed = fetch_many(todo, workers=workers, handle=handle)
    for kepid, reason in list(failed.items())[:10]:
        print(f"KIC {kepid}: {reason}")
    return pack(parts, out)


def pack(parts, out=DATASET):
    """Join the per-star files into one dataset."""
    names, wholes, zooms = [], [], []
    for path in sorted(parts.glob("*.npz")):
        with np.load(path) as part:
            if part["name"].size:
                names.append(part["name"])
                wholes.append(part["whole"])
                zooms.append(part["zoom"])
    if not names:
        raise RuntimeError("No views were built. Check the messages above.")
    table = labelled(load_catalog()).set_index("kepoi_name")
    name = np.concatenate(names)
    rows = table.loc[name]
    np.savez_compressed(
        out, name=name, kepid=rows.kepid.to_numpy(), label=rows.label.to_numpy(),
        whole=np.concatenate(wholes), zoom=np.concatenate(zooms),
    )
    print(f"{len(name)} candidates on {rows.kepid.nunique()} stars saved to {out}")
    return out


def load(path=DATASET):
    """Dataset as (table, inputs). inputs holds the normalised views and the dip depth."""
    with np.load(path) as f:
        table = pd.DataFrame({k: f[k] for k in ("name", "kepid", "label")})
        whole, zoom = f["whole"].astype("f4"), f["zoom"].astype("f4")
    table["depth"] = depth_ppm(zoom)
    return table, {"whole": normalise(whole), "zoom": normalise(zoom), "depth": scale_depth(table.depth)}


def scale_depth(ppm):
    """Depth on a log scale, centred so that 1,000 ppm becomes 0."""
    return ((np.log10(np.asarray(ppm, dtype="f4")) - 3.0) / 1.5).astype("f4")


def split(table, test_share=0.15):
    """Mark each row "test", "train" or "kepler-90".

    The split is by star. Two candidates on one star share the same light curve, so having
    one in training and the other in the test set would make the scores look too good.
    The star's catalog number decides its side, so the split never changes between runs.
    """
    ticket = (table.kepid.to_numpy(dtype=np.uint64) * np.uint64(2654435761) % np.uint64(2**32)) / 2**32
    side = np.where(ticket < test_share, "test", "train").astype(object)
    side[table.kepid.to_numpy() == KEPLER_90] = "kepler-90"
    return side

# ﹏𓊝﹏
