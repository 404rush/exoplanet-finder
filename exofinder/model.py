"""The network: two 1D convolution branches that meet in a small decision layer."""

import torch
from torch import nn


def block(before, after, kernel):
    """Two convolutions, then keep the strongest response in each pair of steps."""
    pad = kernel // 2
    return nn.Sequential(
        nn.Conv1d(before, after, kernel, padding=pad, bias=False), nn.BatchNorm1d(after), nn.ReLU(),
        nn.Conv1d(after, after, kernel, padding=pad, bias=False), nn.BatchNorm1d(after), nn.ReLU(),
        nn.MaxPool1d(2),
    )


class TransitNet(nn.Module):
    """Scores one candidate. Higher means more like a planet.

    whole: the full orbit, 201 steps. A second dip here means two stars, not a planet.
    zoom:  rows of 101 steps around the dip, described in dataset.prepare(). rows=1 reads only
           the dip itself. rows=5 adds odd dips, even dips, the second dip and the movement of
           the light.
    facts: single numbers. facts=1 reads only the depth, since a planet can block only so much
           light. facts=3 adds how far away the dimming star is and how certain that is.
    """

    def __init__(self, rows=1, facts=1, use_whole=True, use_zoom=True, dropout=0.3):
        super().__init__()
        self.rows, self.count, self.use = rows, facts, (use_whole, use_zoom)
        size = facts
        if use_whole:
            self.whole = nn.Sequential(block(1, 12, 5), block(12, 24, 5), block(24, 32, 5), block(32, 32, 5))
            size += 32 * 12
        if use_zoom:
            self.zoom = nn.Sequential(block(rows, 12, 5), block(12, 24, 5), block(24, 32, 5))
            size += 32 * 12
        self.decide = nn.Sequential(
            nn.Linear(size, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, whole, zoom, facts):
        parts = []
        if self.use[0]:
            parts.append(self.whole(whole.unsqueeze(1)).flatten(1))
        if self.use[1]:
            parts.append(self.zoom(zoom[:, : self.rows]).flatten(1))
        parts.append(facts[:, : self.count])
        return self.decide(torch.cat(parts, 1)).squeeze(1)


def rebuild(state):
    """A network of the right size for saved weights."""
    rows = state["zoom.0.0.weight"].shape[1]
    net = TransitNet(rows, state["decide.0.weight"].shape[1] - 2 * 32 * 12)
    net.load_state_dict(state)
    return net.eval()


# ﹏𓊝﹏
