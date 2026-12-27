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
    zoom:  the dip itself, 101 steps. Planets make a flat-bottomed U, grazing stars a V.
    depth: how deep the dip was before scaling. A planet can only block so much light.
    """

    def __init__(self, use_whole=True, use_zoom=True, use_depth=True, dropout=0.3):
        super().__init__()
        self.use = (use_whole, use_zoom, use_depth)
        size = 0
        if use_whole:
            self.whole = nn.Sequential(block(1, 12, 5), block(12, 24, 5), block(24, 32, 5), block(32, 32, 5))
            size += 32 * 12
        if use_zoom:
            self.zoom = nn.Sequential(block(1, 12, 5), block(12, 24, 5), block(24, 32, 5))
            size += 32 * 12
        size += int(use_depth)
        self.decide = nn.Sequential(
            nn.Linear(size, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, whole, zoom, depth):
        parts = []
        if self.use[0]:
            parts.append(self.whole(whole.unsqueeze(1)).flatten(1))
        if self.use[1]:
            parts.append(self.zoom(zoom.unsqueeze(1)).flatten(1))
        if self.use[2]:
            parts.append(depth.unsqueeze(1))
        return self.decide(torch.cat(parts, 1)).squeeze(1)

# ﹏𓊝﹏
