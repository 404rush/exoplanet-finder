"""Turn raw Kepler files into the two folded views that the network reads.

The folding steps and their settings (running median window, transit mask, outlier limit and
view sizes) follow the pipeline of github.com/ilfamcc/exoplanet-finder, so that views made
here match the ones the starter model was trained on. fill_dip() was added in this project.
"""

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

from .settings import GLOBAL_BINS, LOCAL_BINS, LOCAL_DURATIONS

# Kepler quality flags for measurements that cannot be used: attitude tweak, safe mode,
# coarse point, Earth point, reaction wheel desaturation, manual exclude, detector anomaly,
# no data and thruster firing (Kepler Archive Manual, table 2-3).
BAD_QUALITY = 1 | 2 | 4 | 8 | 32 | 256 | 16384 | 65536 | 1048576


def read_star(files):
    """Join a star's quarterly files into one light curve, each quarter scaled to a median of 1."""
    times, fluxes = [], []
    for path in files:
        with fits.open(path) as hdus:
            data = hdus[1].data
            time = np.asarray(data["TIME"], dtype=float)
            flux = np.asarray(data["PDCSAP_FLUX"], dtype=float)
            quality = np.asarray(data["SAP_QUALITY"], dtype=int)
        good = np.isfinite(time) & np.isfinite(flux) & ((quality & BAD_QUALITY) == 0)
        if good.sum() < 10:
            continue
        times.append(time[good])
        fluxes.append(flux[good] / np.median(flux[good]))
    if not times:
        raise ValueError("no usable measurements")
    time, flux = np.concatenate(times), np.concatenate(fluxes)
    order = np.argsort(time)
    return time[order], flux[order]


def fold(time, period, t0):
    """Days from the nearest transit centre, between -period/2 and +period/2."""
    return (time - t0 + period / 2) % period - period / 2


def in_transit(time, period, t0, duration_days, width=1.5):
    return np.abs(fold(time, period, t0)) < width * duration_days / 2


def flatten(time, flux, transit, window_days):
    """Divide out the star's own slow brightness changes.

    A running median follows the star. Points inside the transit are left out of it and
    bridged with a straight line, so the dip that matters is not smoothed away.
    """
    trend = np.full(flux.size, np.nan)
    gaps = np.flatnonzero(np.diff(time) > 0.5) + 1
    for piece in np.split(np.arange(time.size), gaps):
        quiet = piece[~transit[piece]]
        if quiet.size < 20:
            continue
        step = np.median(np.diff(time[quiet]))
        size = int(np.clip(window_days / step, 3, quiet.size))
        smooth = median_filter(flux[quiet], size=size, mode="nearest")
        trend[piece] = np.interp(time[piece], time[quiet], smooth)
    keep = np.isfinite(trend) & (trend > 0)
    return time[keep], flux[keep] / trend[keep]


def drop_spikes(time, flux, limit=4.0):
    """Remove upward outliers such as flares and cosmic rays. Dips are never touched."""
    middle = np.median(flux)
    spread = 1.4826 * np.median(np.abs(flux - middle))
    keep = flux < middle + limit * spread
    return time[keep], flux[keep]


def bin_median(phase, flux, half_width, bins):
    """Median brightness in equal steps of phase. Returns None if half the steps are empty."""
    step = np.floor((phase + half_width) / (2 * half_width) * bins).astype(int)
    inside = (step >= 0) & (step < bins)
    step, flux = step[inside], flux[inside]
    order = np.argsort(step, kind="stable")
    step, flux = step[order], flux[order]
    filled, starts = np.unique(step, return_index=True)
    if filled.size < bins / 2:
        return None
    middles = [np.median(chunk) for chunk in np.split(flux, starts[1:])]
    return np.interp(np.arange(bins), filled, middles) - 1.0


def fill_dip(whole, zoom, period, duration_hours):
    """Put a very short dip back into the whole-orbit view.

    On a long orbit the dip can be narrower than one step of the view. The median of that step
    then ignores it and the dip disappears. The zoom still holds it, so the middle steps are
    replaced by the average of the zoom over the same stretch of the orbit.
    """
    duration = duration_hours / 24
    step = period / whole.size
    if duration >= 2 * step:
        return whole
    whole = whole.copy()
    half = min(LOCAL_DURATIONS * duration, period / 2)
    fine = 20  # each zoom step is cut into this many slices to share it between whole steps
    at = (np.arange(zoom.size * fine) + 0.5) / (zoom.size * fine) * 2 * half - half
    inside = np.floor((at + period / 2) / step).astype(int)
    slices = np.repeat(zoom, fine)
    width = 2 * half / slices.size
    for i in np.unique(inside):
        here = slices[inside == i]
        covered = min(1.0, here.size * width / step)
        whole[i] = covered * here.mean() + (1 - covered) * whole[i]
    return whole


def make_views(time, flux, period, t0, duration_hours, others=()):
    """Folded views of one candidate, as fractions of the star's light.

    others holds (period, t0, duration_hours) for the star's other known signals. Their
    transits are cut out first, because they would smear across this candidate's orbit.
    Returns (global view, local view), or None when there is too little data.
    """
    for p, t, d in others:
        clear = ~in_transit(time, p, t, d / 24)
        time, flux = time[clear], flux[clear]
    if time.size < 100:
        return None
    duration = duration_hours / 24
    transit = in_transit(time, period, t0, duration)
    time, flux = flatten(time, flux, transit, window_days=max(2.0, 3 * duration))
    if time.size < 100:
        return None
    time, flux = drop_spikes(time, flux)
    phase = fold(time, period, t0)
    whole = bin_median(phase, flux, period / 2, GLOBAL_BINS)
    zoom = bin_median(phase, flux, min(LOCAL_DURATIONS * duration, period / 2), LOCAL_BINS)
    if whole is None or zoom is None:
        return None
    return fill_dip(whole, zoom, period, duration_hours), zoom


def normalise(view):
    """Median at 0 and deepest point at -1, so the network judges the shape of the dip."""
    view = view - np.median(view, axis=-1, keepdims=True)
    depth = -view.min(axis=-1, keepdims=True)
    return view / np.where(depth > 0, depth, 1.0)


def depth_ppm(zoom):
    """Depth of the dip in parts per million, from the middle of the zoomed view."""
    centre = zoom.shape[-1] // 2
    core = zoom[..., centre - 4 : centre + 5]
    return np.clip(-(np.median(core, axis=-1) - np.median(zoom, axis=-1)) * 1e6, 1.0, 1e6)

# ﹏𓊝﹏
