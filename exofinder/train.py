"""Train an ensemble of five networks, each on a different four fifths of the training stars."""

import copy
import hashlib
import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

from .dataset import load, split
from .model import TransitNet, rebuild
from .settings import DATASET, MODELS, SEED

KEYS = ("whole", "zoom", "facts")
loss_of = torch.nn.functional.binary_cross_entropy_with_logits


def tensors(inputs, rows):
    return [torch.from_numpy(np.ascontiguousarray(inputs[k][rows])) for k in KEYS]


def vary(whole, zoom, facts):
    """Fresh variations of a batch that leave the right answer unchanged."""
    flip = torch.rand(len(whole)) < 0.5  # a transit played backwards is still a transit
    whole = torch.where(flip[:, None], whole.flip(1), whole)
    zoom = torch.where(flip[:, None, None], zoom.flip(2), zoom)
    swap = torch.rand(len(whole)) < 0.5  # which transits count as odd is arbitrary
    zoom = torch.where(swap[:, None, None], zoom[:, [0, 2, 1, 3, 4]], zoom)
    zoom = torch.roll(zoom, int(torch.randint(-2, 3, (1,))), 2)  # NASA's timing can be off by minutes
    noise = 0.05 * torch.rand(len(whole), 1)
    return whole + noise * torch.randn_like(whole), zoom + noise[:, None] * torch.randn_like(zoom), facts


@torch.no_grad()
def scores(net, parts):
    net.eval()
    out = [net(*[p[i : i + 1024] for p in parts]) for i in range(0, len(parts[0]), 1024)]
    return torch.sigmoid(torch.cat(out)).numpy()


def fit(inputs, label, fit_rows, check_rows, seed=SEED, epochs=60, patience=10, **options):
    """Train one network and keep the version that did best on the check rows.

    Best means the highest average precision. That only looks at the order of the scores, and on
    a small or easy set the first pass can already get the order perfect while every score is
    still close to 0.5. Between two versions with the same order, the smaller loss wins.
    """
    torch.manual_seed(seed)
    net = TransitNet(**options)
    data, check = tensors(inputs, fit_rows), tensors(inputs, check_rows)
    truth = torch.from_numpy(label[fit_rows].astype("f4"))
    steps = int(np.ceil(len(truth) / 64))
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimiser, 3e-3, total_steps=steps * epochs)
    best, best_state, waited = (-1.0, 0.0), None, 0
    for _ in range(epochs):
        net.train()
        for rows in torch.randperm(len(truth)).split(64):
            loss = loss_of(net(*vary(*[d[rows] for d in data])), truth[rows])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            plan.step()
        score = scores(net, check)
        now = (average_precision_score(label[check_rows], score), -log_loss(label[check_rows], score, labels=[0, 1]))
        if now > best:
            best, best_state, waited = now, copy.deepcopy(net.state_dict()), 0
        else:
            waited += 1
            if waited >= patience:
                break
    net.load_state_dict(best_state)
    return net, best[0]


def folds(table, rows, parts=5):
    """Five train/check splits of the training stars, again without sharing a star."""
    cutter = StratifiedGroupKFold(parts, shuffle=True, random_state=SEED)
    for a, b in cutter.split(rows, table.label.to_numpy()[rows], table.kepid.to_numpy()[rows]):
        yield rows[a], rows[b]


def size_for(inputs):
    """Network size for a dataset. Older datasets hold only the first row of the zoom."""
    return {"rows": 5, "facts": 3} if inputs["rich"] else {"rows": 1, "facts": 1}


def train(path=DATASET, out=MODELS):
    table, inputs = load(path)
    label = table.label.to_numpy()
    rows = np.flatnonzero(split(table) == "train")
    shape = size_for(inputs)
    held = np.full(len(table), np.nan, dtype="f4")
    states = []
    for number, (a, b) in enumerate(folds(table, rows), 1):
        net, best = fit(inputs, label, a, b, seed=SEED + number, **shape)
        held[b] = scores(net, tensors(inputs, b))
        states.append(net.state_dict())
        print(f"network {number}/5: average precision {best:.3f} on its check stars", flush=True)
    cutoff = pick_cutoff(label[rows], held[rows])
    out.mkdir(exist_ok=True)
    torch.save(states, out / "ensemble.pt")
    (out / "cutoff.json").write_text(json.dumps({"cutoff": round(cutoff, 3)}) + "\n")
    print(f"saved {out / 'ensemble.pt'}, cutoff {cutoff:.3f}")


def pick_cutoff(label, score):
    """The score above which a candidate is called a planet: best F1 on the training stars."""
    grid = np.linspace(0.05, 0.95, 181)
    called = score[:, None] >= grid
    hits = (called & (label[:, None] == 1)).sum(0)
    f1 = 2 * hits / (called.sum(0) + (label == 1).sum())
    return float(grid[f1.argmax()])


def model_id():
    """Short fingerprint of the trained networks, to notice results from an older model."""
    return hashlib.sha256((MODELS / "ensemble.pt").read_bytes()).hexdigest()[:12]


class Finder:
    """The trained ensemble, ready to score candidates."""

    def __init__(self, folder=MODELS):
        self.nets = [rebuild(state) for state in torch.load(folder / "ensemble.pt", weights_only=True)]
        self.rich = self.nets[0].rows > 1
        self.cutoff = json.loads((folder / "cutoff.json").read_text())["cutoff"]

    def score(self, inputs):
        parts = tensors(inputs, np.arange(len(inputs["whole"])))
        return np.mean([scores(net, parts) for net in self.nets], axis=0)

# ﹏𓊝﹏
