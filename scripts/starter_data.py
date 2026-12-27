"""Build data/views.npz and data/koi.csv from public GitHub copies, without NASA downloads.

The full download (exofinder build) takes many hours. This shortcut takes a minute and is
how the starter model in models/ was trained. It reads two public repositories:

  ilfamcc/exoplanet-finder   7,549 folded views made from Kepler light curves on MAST, and
                             the matching labels from the NASA Exoplanet Archive
  nasa/kepler-robovetter     NASA's own reason flags for every signal in Kepler DR25

Clone both first:
  git clone --depth 1 https://github.com/ilfamcc/exoplanet-finder  starter/views
  git clone --depth 1 https://github.com/nasa/kepler-robovetter    starter/robovetter
  python scripts/starter_data.py
"""

import argparse
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from exofinder.lightcurve import fill_dip

FLAGS = ["koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec"]


def signals(repo):
    """Star, period and reason flags for every signal that NASA's Robovetter judged."""
    with tarfile.open(repo / "kplr_dr25_obs_robovetter_input.tar.gz") as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith(".txt"))
        lines = tar.extractfile(member).read().decode().splitlines()
    head = next(line for line in lines if line.startswith("|"))
    names = [part.strip() for part in head.strip("|").split("|")]
    a, b = names.index("TCE_ID"), names.index("period")
    rows = [line.split() for line in lines if line and line[0] not in "\\|"]
    period = {row[a]: float(row[b]) for row in rows}
    out = []
    for line in (repo / "kplr_dr25_obs_robovetter_output.txt").read_text().splitlines():
        if re.match(r"\d{9}-\d\d ", line):
            part = line.split()
            out.append([int(part[0][:9]), period[part[0]], *map(int, part[3:7])])
    return pd.DataFrame(out, columns=["kepid", "period", *FLAGS])


def add_flags(koi, found):
    """Match each KOI to the signal on the same star with the same period (within 0.1%)."""
    stars = dict(tuple(found.groupby("kepid")))
    rows = []
    for r in koi.itertuples():
        near = stars.get(r.kepid)
        if near is not None:
            off = (near.period / r.koi_period - 1).abs()
            if off.min() < 1e-3:
                rows.append(near.loc[off.idxmin(), FLAGS].tolist())
                continue
        rows.append([np.nan] * 4)
    koi[FLAGS] = rows
    return koi


def main():
    ask = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ask.add_argument("--views", type=Path, default=Path("starter/views"))
    ask.add_argument("--robovetter", type=Path, default=Path("starter/robovetter"))
    ask.add_argument("--out", type=Path, default=Path("data"))
    args = ask.parse_args()

    koi = pd.read_csv(args.views / "koi_labels.csv")
    koi = add_flags(koi, signals(args.robovetter))
    args.out.mkdir(exist_ok=True)
    koi.to_csv(args.out / "koi.csv", index=False)

    truth = koi.set_index("kepoi_name")
    keep = {"name": [], "kepid": [], "label": [], "whole": [], "zoom": []}
    for path in sorted((args.views / "views").glob("*.npz")):
        with np.load(path, allow_pickle=False) as view:
            row = truth.loc[path.stem]
            label = int(row.koi_disposition == "CONFIRMED")
            if int(view["kepid"]) != row.kepid or int(view["label"]) != label:
                raise ValueError(f"{path.name} does not match the NASA table")
            whole = fill_dip(view["glob"], view["loc"], row.koi_period, row.koi_duration)
            for key, value in zip(keep, (path.stem, int(row.kepid), label, whole, view["loc"])):
                keep[key].append(value)
    np.savez_compressed(
        args.out / "views.npz", name=np.array(keep["name"]), kepid=np.array(keep["kepid"]),
        label=np.array(keep["label"]), whole=np.array(keep["whole"], "f4"), zoom=np.array(keep["zoom"], "f4"),
    )
    rejected = koi[koi.koi_disposition == "FALSE POSITIVE"]
    print(f"{len(keep['name'])} candidates, reason flags for {rejected[FLAGS[0]].notna().sum()} "
          f"of {len(rejected)} false positives")


if __name__ == "__main__":
    main()

# ﹏𓊝﹏
