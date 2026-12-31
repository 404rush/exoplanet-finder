"""Write the trained model and the test results in a form the web page can load."""

import base64
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve

from .catalog import REASONS, load_catalog
from .dataset import UNITS, load, split
from .explain import clues, explain
from .settings import DATASET, MODELS, RESULTS
from .train import KEYS, Finder, model_id

WEB = MODELS.parent / "web"
MARK = "// ﹏𓊝﹏\n"


# Signals shown on the page, all on stars that were kept out of training.
SHOWN = ["K00351.01", "K00351.06", "K00941.01", "K06103.01", "K03763.01", "K07740.01", "K03989.01",
         "K03099.01", "K00502.01", "K00263.01", "K00862.01", "K00377.02"]
NOTES = {"K00351.01": "The deepest other dip is planet g. It crossed about a day off its timetable, so it was not cut out",
         "K00502.01": "The version that could not see the light move gave this a planet score of 0.98",
         "K03099.01": "The version that could not see the light move gave this a planet score of 0.93",
         "K00377.02": "A neighbouring planet pulls on it, so its transits come early or late and stacking them smears the dip"}


def stored_views(path=DATASET):
    """The views as they are stored, in fractions of light and arcseconds."""
    with np.load(path) as f:
        return {key: f[key] * UNITS[key] if f[key].dtype.kind == "i" else f[key]
                for key in (*UNITS, "facts") if key in f.files}


def compact(views):
    """Views as short numbers: millionths of the light, and thousandths of an arcsecond."""
    out = {key: [round(float(v) * 1e3, 3) if key == "shift" else round(float(v) * 1e6, 1) for v in views[key]]
           for key in UNITS if key in views}
    if "facts" in views:
        out["distance"], out["certainty"] = (round(float(v), 2) for v in views["facts"][:2])
    return out


def signals(finder, path=DATASET):
    """The example signals with their views and what moved the answer."""
    table, inputs = load(path)
    raw = stored_views(path)
    row_of = {name: row for row, name in enumerate(table.name)}
    unseen = split(table) != "train"
    catalog = load_catalog().set_index("kepoi_name")
    out = []
    for name in SHOWN:
        row = row_of.get(name)
        if row is None or not unseen[row]:
            continue  # a smaller build may not have it
        one = {key: inputs[key][[row]] for key in KEYS}
        entry, planet = catalog.loc[name], table.label[row] == 1
        out.append({
            "koi": name, "planet": entry.kepler_name if planet else None, "truth": "planet" if planet else "impostor",
            "why": [] if planet else [text for flag, text in REASONS.items() if entry[flag] == 1],
            "note": NOTES.get(name), "period": round(float(entry.koi_period), 2),
            "hours": round(float(entry.koi_duration), 1), "depth": round(float(table.depth[row])),
            "right": bool((finder.score(one)[0] >= finder.cutoff) == planet),
            "pull": {k: [round(float(x), 2) for x in v] for k, v in explain(finder, one).items()},
            "clues": {k: round(v, 2) for k, v in clues(finder, one).items()},
            **compact({key: value[row] for key, value in raw.items()}),
        })
    return sorted(out, key=lambda signal: not signal["right"])


def curves():
    """The ROC curve and the spread of scores on the test stars."""
    table = pd.read_csv(RESULTS / "test_scores.csv")
    planet = (table.disposition == "planet").to_numpy()
    wrong, found, _ = roc_curve(planet, table.score)
    edges = np.linspace(0, 1, 21)
    return {"roc": [[round(float(x), 4), round(float(y), 4)] for x, y in zip(wrong, found)],
            "spread": {name: np.histogram(table.score[rows], edges)[0].tolist()
                       for name, rows in (("planets", planet), ("impostors", ~planet))}}


def kepler_90(path=DATASET):
    """The folded dip of every Kepler-90 planet in the dataset, for the figure at the top."""
    table, _ = load(path)
    rows = np.flatnonzero(split(table) == "kepler-90")
    zoom, catalog = stored_views(path)["zoom"], load_catalog().set_index("kepoi_name")
    return {table.name[row]: {"hours": round(float(catalog.koi_duration[table.name[row]]), 2),
                              "zoom": [round(float(v) * 1e6, 1) for v in zoom[row]]} for row in rows}


def ranking():
    """The ranked candidates in short form for the page, or None if they belong to another model."""
    summary = RESULTS / "candidates.json"
    if not summary.exists():
        return None
    summary = json.loads(summary.read_text())
    if summary["model"] != model_id():
        print("candidates.csv belongs to another model, so the page leaves it out")
        return None
    table = pd.read_csv(RESULTS / "candidates.csv")
    keep = ["name", "kepid", "score", "period", "depth", "radius_earths", "temperature_k", "nasa_score"]
    keep += [key for key in ("light_distance_arcsec", "light_certainty") if key in table]
    rows = [[None if pd.isna(value) else value for value in row] for row in table[keep].astype(object).to_numpy().tolist()]
    return {"columns": keep, "rows": rows, **summary}


def merged(conv, norm):
    """Fold a batch normalisation layer into the convolution before it. The output is the same."""
    scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
    return conv.weight * scale[:, None, None], norm.bias - norm.running_mean * scale


def branch(sequence):
    layers = []
    for part in sequence:
        for i in (0, 3):
            layers.append(merged(part[i], part[i + 1]))
    return layers


def export(out=WEB):
    report = json.loads((RESULTS / "test_report.json").read_text())
    if report.get("model") != model_id():
        raise SystemExit("results/test_report.json belongs to another model. Run exofinder evaluate first.")
    finder = Finder()
    numbers, shapes = [], None
    for net in finder.nets:
        dense = [(m.weight, m.bias) for m in net.decide if isinstance(m, torch.nn.Linear)]
        groups = {"whole": branch(net.whole), "zoom": branch(net.zoom), "decide": dense}
        shapes = {k: [list(w.shape) for w, _ in v] for k, v in groups.items()}
        for layers in groups.values():
            for weight, bias in layers:
                numbers += [weight.detach().numpy().ravel(), bias.detach().numpy().ravel()]
    packed = np.concatenate(numbers).astype("<f2")  # half precision, checked by tests/test_web.py
    model = {"id": model_id(), "cutoff": finder.cutoff, "count": len(finder.nets), "shapes": shapes,
             "weights": base64.b64encode(packed.tobytes()).decode()}
    out.mkdir(exist_ok=True)
    (out / "model.js").write_text(f"globalThis.MODEL = {json.dumps(model)};\n{MARK}", encoding="utf-8")

    results = {"test": report, **curves(), "kepler_90_views": kepler_90()}
    for key, name in (("comparison", "comparison.json"), ("outside", "outside_check.json"),
                      ("kepler_90_i", "Kepler-90-i.json")):
        found = json.loads((RESULTS / name).read_text()) if (RESULTS / name).exists() else {}
        if isinstance(found, dict) and found.get("model") == model_id():
            results[key] = found
        else:
            print(f"{name} is missing or belongs to another model, so the page leaves it out")
    (out / "results.js").write_text(f"globalThis.RESULTS = {json.dumps(results)};\n{MARK}", encoding="utf-8")
    text = json.dumps(signals(finder))
    (out / "signals.js").write_text(
        f"globalThis.SIGNALS_MODEL = {json.dumps(model_id())};\nglobalThis.SIGNALS = {text};\n{MARK}", encoding="utf-8")
    text = json.dumps(ranking(), separators=(",", ":"))
    (out / "candidates.js").write_text(f"globalThis.CANDIDATES = {text};\n{MARK}", encoding="utf-8")
    print(f"wrote model.js, results.js, signals.js and candidates.js to {out}")

# ﹏𓊝﹏
