"""Candidate list from the NASA Exoplanet Archive.

A "Kepler Object of Interest" (KOI) is a repeating dip that Kepler scientists looked at
closely. The archive says how each one turned out, which gives the training labels.
"""

import io

import pandas as pd
import requests

from .settings import CATALOG

TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

COLUMNS = [
    "kepid", "kepoi_name", "kepler_name", "koi_disposition",
    "koi_period", "koi_time0bk", "koi_duration", "koi_depth", "koi_model_snr",
    "koi_prad", "koi_teq", "koi_score",
    "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec",
]

# Why NASA rejected a false positive. A candidate can carry more than one flag.
REASONS = {
    "koi_fpflag_ss": "Eclipsing stars",
    "koi_fpflag_co": "Light from a neighbouring star",
    "koi_fpflag_ec": "Copy of another star's signal",
    "koi_fpflag_nt": "Not shaped like a transit",
}


def query(sql, timeout=120):
    """Run one query on the archive's public TAP service and return a DataFrame."""
    reply = requests.get(TAP, params={"query": sql, "format": "csv"}, timeout=timeout)
    reply.raise_for_status()
    if reply.text.lstrip().startswith("<"):  # the service reports SQL errors as XML
        raise RuntimeError(f"NASA Exoplanet Archive refused the query: {reply.text[:300]}")
    return pd.read_csv(io.StringIO(reply.text))


def fetch_catalog(path=CATALOG):
    """Download every KOI and save it as CSV."""
    table = query(f"select {','.join(COLUMNS)} from cumulative")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def load_catalog(path=CATALOG):
    if not path.exists():
        return fetch_catalog(path)
    return pd.read_csv(path)


def usable(table):
    """Signals with a known orbit. label is 1 for a planet, 0 for an impostor, -1 for undecided."""
    known = table.dropna(subset=["koi_period", "koi_time0bk", "koi_duration"]).copy()
    known["label"] = known.koi_disposition.map({"CONFIRMED": 1, "FALSE POSITIVE": 0, "CANDIDATE": -1})
    return known.dropna(subset=["label"]).astype({"label": int}).reset_index(drop=True)


def planet_by_name(name):
    """Orbit of a confirmed planet, for planets that are missing from the KOI table (Kepler-90 i)."""
    safe = name.replace("'", "''")
    rows = query(
        "select pl_name,pl_orbper,pl_tranmid,pl_trandur from pscomppars "
        f"where pl_name = '{safe}'"
    )
    if rows.empty:
        raise LookupError(f"No confirmed planet called {name!r}")
    row = rows.iloc[0]
    if row[["pl_orbper", "pl_tranmid", "pl_trandur"]].isna().any():
        raise LookupError(f"The archive has no full transit timing for {name!r}")
    return {
        "period": float(row.pl_orbper),
        "t0": float(row.pl_tranmid) - 2454833.0,  # Kepler counts days from this date
        "duration": float(row.pl_trandur),
    }

# ﹏𓊝﹏
