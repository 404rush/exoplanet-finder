"""Score the test stars, which no network has seen, and look at where the mistakes are."""

import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .catalog import REASONS, load_catalog
from .dataset import load, split
from .settings import DATASET, RESULTS
from .train import Finder, model_id

DEPTHS = [(0, 100), (100, 300), (300, 1000), (1000, 10000), (10000, 1e9)]
PERIODS = [(0, 3), (3, 10), (10, 30), (30, 100), (100, 1e9)]


def measures(label, score, cutoff):
    called = score >= cutoff
    planets, impostors = label == 1, label == 0
    return {
        "auc": roc_auc_score(label, score),
        "average_precision": average_precision_score(label, score),
        "accuracy": (called == planets).mean(),
        "planets_found": called[planets].mean(),
        "impostors_caught": (~called)[impostors].mean(),
        "planet_calls_correct": planets[called].mean(),
    }


def ranges(kepid, label, score, cutoff, repeats=2000):
    """95% ranges from resampling whole stars, since candidates on one star are not independent."""
    rng = np.random.default_rng(0)
    order = np.argsort(kepid, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(kepid[order])) + 1)
    draws = []
    for _ in range(repeats):
        rows = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        draws.append(list(measures(label[rows], score[rows], cutoff).values()))
    return np.percentile(draws, [2.5, 97.5], axis=0).T


def wilson(hits, count):
    """95% range for a share, which stays sensible for small groups."""
    if count == 0:
        return [0.0, 1.0]
    z, p = 1.96, hits / count
    middle = (p + z * z / (2 * count)) / (1 + z * z / count)
    half = z * np.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / (1 + z * z / count)
    return [round(middle - half, 3), round(middle + half, 3)]


def share(mask, called):
    count, hits = int(mask.sum()), int(called[mask].sum())
    return {"count": count, "right": hits, "share": round(hits / count, 3) if count else None,
            "range": wilson(hits, count)}


def evaluate(path=DATASET, out=RESULTS):
    table, inputs = load(path)
    side = split(table)
    test, last = np.flatnonzero(side == "test"), np.flatnonzero(side == "kepler-90")
    finder = Finder()
    everything = load_catalog().set_index("kepoi_name")
    planets = table.iloc[last].assign(score=finder.score({k: v[last] for k, v in inputs.items()}) if len(last) else [])
    table = table.iloc[test].reset_index(drop=True)
    table["score"] = finder.score({k: v[test] for k, v in inputs.items()})
    label, score = table.label.to_numpy(), table.score.to_numpy()
    catalog = everything.loc[table.name]
    planet_call = score >= finder.cutoff

    values = measures(label, score, finder.cutoff)
    spread = ranges(table.kepid.to_numpy(), label, score, finder.cutoff)
    report = {
        "model": model_id(),
        "test_candidates": len(table), "test_stars": int(table.kepid.nunique()),
        "test_planets": int(label.sum()), "cutoff": finder.cutoff,
        "headline": {k: {"value": round(float(v), 4), "range": [round(float(a), 3) for a in r]}
                     for (k, v), r in zip(values.items(), spread)},
    }

    # Impostors with exactly one reason, so each group shows one kind of trap.
    flags = catalog[list(REASONS)].to_numpy(dtype=float)
    single = np.nansum(flags, axis=1) == 1
    report["by_reason"] = {
        name: share((label == 0) & single & (flags[:, i] == 1), ~planet_call)
        for i, name in enumerate(REASONS.values())
    }
    depth = table.depth.to_numpy()
    report["by_depth"] = [
        {"from_ppm": low, "to_ppm": high if high < 1e9 else None,
         "planets": share((label == 1) & (depth >= low) & (depth < high), planet_call),
         "impostors": share((label == 0) & (depth >= low) & (depth < high), ~planet_call)}
        for low, high in DEPTHS
    ]
    period = catalog.koi_period.to_numpy()
    report["by_period"] = [
        {"from_days": low, "to_days": high if high < 1e9 else None,
         "planets": share((label == 1) & (period >= low) & (period < high), planet_call),
         "impostors": share((label == 0) & (period >= low) & (period < high), ~planet_call)}
        for low, high in PERIODS
    ]
    report["calibration"] = [
        {"score_from": round(low, 1), "count": int(m.sum()),
         "mean_score": round(float(score[m].mean()), 3), "planet_share": round(float(label[m].mean()), 3)}
        for low in np.arange(0, 1, 0.1)
        if (m := (score >= low) & (score < low + 0.1 + (low > 0.85))).sum() >= 10
    ]
    report["kepler_90"] = [
        {"planet": everything.kepler_name[r.name], "koi": r.name, "days": round(float(everything.koi_period[r.name]), 1),
         "depth_ppm": round(float(r.depth)), "score": round(float(r.score), 3)}
        for r in planets.itertuples(index=False)
    ]
    report["kepler_90"].sort(key=lambda planet: planet["days"])
    out.mkdir(exist_ok=True)
    (out / "test_report.json").write_text(json.dumps(report, indent=1) + "\n")
    table["disposition"] = np.where(label == 1, "planet", "impostor")
    table["score"], table["depth"] = table.score.round(4), table.depth.round(1)
    table[["name", "kepid", "disposition", "depth", "score"]].to_csv(out / "test_scores.csv", index=False)
    return report


def show(report):
    head = report["headline"]
    print(f"{report['test_candidates']} candidates on {report['test_stars']} unseen stars")
    for name, item in head.items():
        print(f"  {name.replace('_', ' '):22s}{item['value']:.3f}  ({item['range'][0]:.3f} to {item['range'][1]:.3f})")
    print("Impostors caught, by NASA's reason for rejecting them")
    for name, item in report["by_reason"].items():
        print(f"  {name:32s}{item['right']}/{item['count']}")
    print("Planets found, by depth of the dip")
    for item in report["by_depth"]:
        top = f"{item['to_ppm']:,}" if item["to_ppm"] else "more"
        print(f"  {item['from_ppm']:>6,} to {top:>6s} ppm   {item['planets']['right']}/{item['planets']['count']}")
    print("Planets found, by length of the orbit")
    for item in report["by_period"]:
        top = f"{item['to_days']}" if item["to_days"] else "more"
        print(f"  {item['from_days']:>4} to {top:>4s} days     {item['planets']['right']}/{item['planets']['count']}")
    if report["kepler_90"]:
        print("Kepler-90, kept out of training")
        for planet in report["kepler_90"]:
            print(f"  {planet['planet']}  {planet['days']:>6} days   {planet['score']:.3f}")


# ﹏𓊝﹏
