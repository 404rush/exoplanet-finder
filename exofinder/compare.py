"""Check that the network earns its place: simpler models, and the network with parts removed."""

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .catalog import load_catalog
from .dataset import load, split
from .settings import DATASET, RESULTS, SEED
from .train import Finder, fit, folds, model_id, scores, tensors

VARIANTS = {
    "Only the whole orbit": {"use_zoom": False, "use_depth": False},
    "Only the zoom": {"use_whole": False, "use_depth": False},
    "Both views, no depth": {"use_depth": False},
}


def lead(kepid, label, network, other, repeats=2000):
    """How far the network's AUC is ahead of another model, with a 95% range over whole stars."""
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(kepid == star) for star in np.unique(kepid)]
    gaps = []
    for _ in range(repeats):
        rows = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        gaps.append(roc_auc_score(label[rows], network[rows]) - roc_auc_score(label[rows], other[rows]))
    gap = roc_auc_score(label, network) - roc_auc_score(label, other)
    return {"lead": round(float(gap), 4), "range": [round(float(v), 4) for v in np.percentile(gaps, [2.5, 97.5])]}


def compare(path=DATASET, out=RESULTS):
    table, inputs = load(path)
    label, side = table.label.to_numpy(), split(table)
    train, test = np.flatnonzero(side == "train"), np.flatnonzero(side == "test")
    catalog = load_catalog().set_index("kepoi_name").loc[table.name]
    numbers = np.column_stack([
        np.log10(catalog.koi_period), np.log10(catalog.koi_duration), np.log10(table.depth),
    ])
    pixels = np.hstack([inputs["whole"], inputs["zoom"], inputs["depth"][:, None]])
    rows = []

    def add(name, score):
        rows.append({
            "model": name,
            "auc": round(roc_auc_score(label[test], score), 4),
            "average_precision": round(average_precision_score(label[test], score), 4),
        })
        print(rows[-1], flush=True)

    network = Finder().score({k: v[test] for k, v in inputs.items()})
    add("This network, both views and depth", network)

    forest = RandomForestClassifier(500, min_samples_leaf=2, n_jobs=-1, random_state=SEED)
    add("Random forest on period, duration and depth",
        forest.fit(numbers[train], label[train]).predict_proba(numbers[test])[:, 1])
    leads = {}
    for name, model in {
        "Random forest on the same views": forest,
        "Gradient boosting on the same views": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=400, random_state=SEED),
    }.items():
        score = model.fit(pixels[train], label[train]).predict_proba(pixels[test])[:, 1]
        add(name, score)
        leads[name] = lead(table.kepid.to_numpy()[test], label[test], network, score)

    for name, options in VARIANTS.items():
        nets = [fit(inputs, label, a, b, seed=SEED + i, **options)[0]
                for i, (a, b) in enumerate(folds(table, train), 1)]
        add(name, np.mean([scores(net, tensors(inputs, test)) for net in nets], axis=0))

    out.mkdir(exist_ok=True)
    rows.sort(key=lambda row: row["auc"])
    report = {"model": model_id(), "models": rows, "network_ahead_of": leads}
    (out / "comparison.json").write_text(json.dumps(report, indent=1) + "\n")
    return report

# ﹏𓊝﹏
