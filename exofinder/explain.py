"""Which parts of a light curve moved the answer."""

import numpy as np
import torch

from .train import tensors


@torch.no_grad()
def pull(finder, inputs, key, size):
    """Blank out one stretch of a view at a time and see how far the answer moves.

    Positive means the stretch pushed towards "planet", negative towards "impostor". The
    units are log-odds, averaged over the five networks. inputs holds a single candidate.
    """
    length = inputs[key].shape[1]
    starts = range(0, length, size // 2)
    batch = {k: np.repeat(v, len(starts) + 1, axis=0) for k, v in inputs.items()}
    for row, start in enumerate(starts, 1):
        batch[key][row, start : start + size] = 0  # 0 is the level of the star with no dip
    parts = tensors(batch, np.arange(len(starts) + 1))
    answers = torch.stack([net(*parts) for net in finder.nets]).mean(0).numpy()
    total, count = np.zeros(length), np.zeros(length)
    for row, start in enumerate(starts, 1):
        total[start : start + size] += answers[0] - answers[row]
        count[start : start + size] += 1
    return total / count


def explain(finder, inputs):
    return {"whole": pull(finder, inputs, "whole", 17), "zoom": pull(finder, inputs, "zoom", 9)}

# ﹏𓊝﹏
