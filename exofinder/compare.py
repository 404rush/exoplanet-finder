"""Check that the network earns its place: simpler models, and the network with parts removed."""

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .catalog import load_catalog
from .dataset import load, split, without
from .settings import DATASET, RESULTS, SEED
from .train import KEYS, Finder, fit, folds, model_id, scores, size_for, tensors

# Networks with parts of the evidence taken away, to see what each part is worth.
VIEWS = {"Only the whole orbit": {"use_zoom": False}, "Only the zoom": {"use_whole": False}}
FEWER = {
    "Without odd and even dips": ("odd_even",),
    "Without the second dip": ("second",),
    "Without the light's position": ("light",),
    "Without all three clues": ("odd_even", "second", "light"),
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
    stars, shape = table.kepid.to_numpy()[test], size_for(inputs)
    catalog = load_catalog().set_index("kepoi_name").loc[table.name]
    numbers = np.column_stack([
        np.log10(catalog.koi_period), np.log10(catalog.koi_duration), np.log10(table.depth),
    ])
    pixels = np.hstack([inputs["whole"], inputs["zoom"][:, : shape["rows"]].reshape(len(table), -1),
                        inputs["facts"][:, : shape["facts"]]])
    rows, leads = [], {}

    def add(name, score):
        rows.append({
            "model": name,
            "auc": round(roc_auc_score(label[test], score), 4),
            "average_precision": round(average_precision_score(label[test], score), 4),
        })
        print(rows[-1], flush=True)

    network = Finder().score({k: inputs[k][test] for k in KEYS})
    add("This network", network)

    forest = RandomForestClassifier(500, min_samples_leaf=2, n_jobs=-1, random_state=SEED)
    add("Random forest on period, duration and depth",
        forest.fit(numbers[train], label[train]).predict_proba(numbers[test])[:, 1])
    for name, model in {
        "Random forest on the same views": forest,
        "Gradient boosting on the same views": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=400, random_state=SEED),
    }.items():
        score = model.fit(pixels[train], label[train]).predict_proba(pixels[test])[:, 1]
        add(name, score)
        leads[name] = lead(stars, label[test], network, score)

    def ensemble(values, **options):
        nets = [fit(values, label, a, b, seed=SEED + i, **{**shape, **options})[0]
                for i, (a, b) in enumerate(folds(table, train), 1)]
        return np.mean([scores(net, tensors(values, test)) for net in nets], axis=0)

    for name, options in VIEWS.items():
        add(name, ensemble(inputs, **options))
    if inputs["rich"]:
        for name, clues in FEWER.items():
            score = ensemble(without(inputs, *clues))
            add(name, score)
            leads[name] = lead(stars, label[test], network, score)

    out.mkdir(exist_ok=True)
    rows.sort(key=lambda row: row["auc"])
    report = {"model": model_id(), "models": rows, "network_ahead_of": leads}
    (out / "comparison.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


# ﹏𓊝﹏
