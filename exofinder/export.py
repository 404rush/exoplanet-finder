"""Write the trained model and the test results in a form the web page can load."""

import base64
import json

import numpy as np
import torch

from .catalog import REASONS, load_catalog
from .dataset import load, split
from .explain import explain
from .settings import DATASET, MODELS, RESULTS
from .train import Finder, model_id

WEB = MODELS.parent / "web"
MARK = "// ﹏𓊝﹏\n"


# Signals shown on the page, all on stars that were kept out of training.
SHOWN = ["K00351.01", "K00351.06", "K00941.01", "K02046.01", "K06103.01", "K03763.01",
         "K07740.01", "K03989.01", "K00502.01", "K03099.01", "K00377.02"]
NOTES = {"K00377.02": "A neighbouring planet pulls on it, so its transits come early or late and stacking them smears the dip"}


def signals(finder, path=DATASET):
    """The example signals with their views and the stretches that moved the answer."""
    table, inputs = load(path)
    with np.load(path) as f:
        raw = {key: f[key] for key in ("whole", "zoom")}
    row_of = {name: row for row, name in enumerate(table.name)}
    unseen = split(table) != "train"
    catalog = load_catalog().set_index("kepoi_name")
    out = []
    for name in SHOWN:
        row = row_of.get(name)
        if row is None or not unseen[row]:
            continue  # a smaller build may not have it
        one = {key: value[[row]] for key, value in inputs.items()}
        entry, planet = catalog.loc[name], bool(table.label[row])
        out.append({
            "koi": name, "planet": entry.kepler_name if planet else None, "truth": "planet" if planet else "impostor",
            "why": [] if planet else [text for flag, text in REASONS.items() if entry[flag] == 1],
            "note": NOTES.get(name), "period": round(float(entry.koi_period), 2),
            "hours": round(float(entry.koi_duration), 1), "depth": round(float(table.depth[row])),
            "right": bool((finder.score(one)[0] >= finder.cutoff) == planet),
            "pull": {k: [round(float(x), 2) for x in v] for k, v in explain(finder, one).items()},
            **{key: [round(float(v) * 1e6, 1) for v in raw[key][row]] for key in raw},
        })
    return sorted(out, key=lambda signal: not signal["right"])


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

    results = {"test": report}
    for key, name in (("comparison", "comparison.json"), ("outside", "outside_check.json")):
        found = json.loads((RESULTS / name).read_text()) if (RESULTS / name).exists() else {}
        if isinstance(found, dict) and found.get("model") == model_id():
            results[key] = found
        else:
            print(f"{name} is missing or belongs to another model, so the page leaves it out")
    (out / "results.js").write_text(f"globalThis.RESULTS = {json.dumps(results)};\n{MARK}", encoding="utf-8")
    text = json.dumps(signals(finder))
    (out / "signals.js").write_text(
        f"globalThis.SIGNALS_MODEL = {json.dumps(model_id())};\nglobalThis.SIGNALS = {text};\n{MARK}", encoding="utf-8")
    print(f"wrote model.js, results.js and signals.js to {out}")

# ﹏𓊝﹏
