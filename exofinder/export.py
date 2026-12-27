"""Write the trained model and the test results in a form the web page can load."""

import base64
import json

import numpy as np
import torch

from .settings import MODELS, RESULTS
from .train import Finder, model_id

WEB = MODELS.parent / "web"
MARK = "// ﹏𓊝﹏\n"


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
    print(f"wrote {out / 'model.js'} and {out / 'results.js'}")

# ﹏𓊝﹏
