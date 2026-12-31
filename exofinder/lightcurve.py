"""Turn raw Kepler files into the two folded views that the network reads.

The folding steps and their settings (running median window, transit mask, outlier limit and
view sizes) follow the pipeline of github.com/ilfamcc/exoplanet-finder. fill_dip() was added in this project.
"""

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

from .settings import GLOBAL_BINS, LOCAL_BINS, LOCAL_DURATIONS

# Kepler quality flags for measurements that cannot be used: attitude tweak, safe mode,
# coarse point, Earth point, reaction wheel desaturation, manual exclude, detector anomaly,
# no data and thruster firing (Kepler Archive Manual, table 2-3).
BAD_QUALITY = 1 | 2 | 4 | 8 | 32 | 256 | 16384 | 65536 | 1048576


PIXEL = 3.98  # arcseconds of sky across one Kepler pixel


def sky_matrix(header):
    """Turns a shift in pixels (column, row) into a shift on the sky (east, north) in arcseconds."""
    try:
        turn = np.array([[header["PC1_1"], header["PC1_2"]], [header["PC2_1"], header["PC2_2"]]], dtype=float)
        scale = np.array([[header["CDELT1"]], [header["CDELT2"]]], dtype=float) * 3600
        return scale * turn
    except (KeyError, TypeError):
        return np.eye(2) * PIXEL


def read_star(files):
    """Join a star's quarterly files into one light curve.

    Returns time in days, brightness with each quarter scaled to a median of 1, the position
    of the light on the sky (east, north) in arcseconds from its usual place, and the target's
    share of the light in its pixels.
    """
    times, fluxes, places, shares = [], [], [], []
    for path in files:
        with fits.open(path) as hdus:
            data = hdus[1].data
            time = np.asarray(data["TIME"], dtype=float)
            flux = np.asarray(data["PDCSAP_FLUX"], dtype=float)
            quality = np.asarray(data["SAP_QUALITY"], dtype=int)
            # Where the light is centred, minus how far the whole field drifted at that moment.
            pixels = np.array([np.asarray(data[f"MOM_CENTR{i}"], dtype=float)
                               - np.asarray(data[f"POS_CORR{i}"], dtype=float) for i in (1, 2)])
            share = hdus[1].header.get("CROWDSAP")
            matrix = sky_matrix(hdus[2].header if len(hdus) > 2 else {})
        good = np.isfinite(time) & np.isfinite(flux) & ((quality & BAD_QUALITY) == 0)
        if good.sum() < 10:
            continue
        pixels = pixels[:, good]
        if np.isfinite(pixels).all(axis=0).sum() >= 10:
            pixels = pixels - np.nanmedian(pixels, axis=1, keepdims=True)
        times.append(time[good])
        fluxes.append(flux[good] / np.median(flux[good]))
        places.append(matrix @ pixels)
        shares.append(share if isinstance(share, float) and 0 < share <= 1 else 1.0)
    if not times:
        raise ValueError("no usable measurements")
    time, flux, place = np.concatenate(times), np.concatenate(fluxes), np.concatenate(places, axis=1)
    order = np.argsort(time)
    return time[order], flux[order], place[:, order], float(np.median(shares))


def fold(time, period, t0):
    """Days from the nearest transit centre, between -period/2 and +period/2."""
    return (time - t0 + period / 2) % period - period / 2


def in_transit(time, period, t0, duration_days, width=1.5):
    return np.abs(fold(time, period, t0)) < width * duration_days / 2


def follow(time, values, transit, window_days, strict=False):
    """The slow trend in a series of measurements, or NaN where there is too little data.

    A running median follows the star. Points inside the transit are left out of it and
    bridged with a straight line, so the dip that matters is not smoothed away. strict gives up
    on a transit that is cut off by a gap in the data, where there is only one side to go by.
    """
    beyond = np.nan if strict else None
    trend = np.full(values.size, np.nan)
    gaps = np.flatnonzero(np.diff(time) > 0.5) + 1
    for piece in np.split(np.arange(time.size), gaps):
        quiet = piece[~transit[piece]]
        if quiet.size < 20:
            continue
        step = np.median(np.diff(time[quiet]))
        size = int(np.clip(window_days / step, 3, quiet.size))
        smooth = median_filter(values[quiet], size=size, mode="nearest")
        trend[piece] = np.interp(time[piece], time[quiet], smooth, left=beyond, right=beyond)
    return trend


def flatten(time, flux, transit, window_days):
    """Divide out the star's own slow brightness changes."""
    trend = follow(time, flux, transit, window_days)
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


def second_dip(time, flux, period, t0, duration, half):
    """A zoom on the deepest other dip in the orbit, where a companion star would be hidden.

    Every spot in the orbit is tried, away from the main dip, whose points are taken out so that
    they cannot show up at the edge of the view. A planet leaves only noise here.
    Returns the view and how far round the orbit it sits, from 0 to 1.
    """
    clear = ~in_transit(time, period, t0, duration)
    time, flux = time[clear], flux[clear]
    if time.size < 100:
        return np.zeros(LOCAL_BINS), 0.5
    phase = np.mod(time - t0, period)
    order = np.argsort(phase, kind="stable")
    change = flux[order] - 1.0
    limit = 5 * 1.4826 * np.median(np.abs(change))  # so that one stray point cannot pass for a dip
    phase, total = phase[order], np.concatenate([[0.0], np.cumsum(np.clip(change, -limit, limit))])
    centres = np.arange(max(2 * duration, 0.05 * period), period - max(2 * duration, 0.05 * period), duration / 4)
    if centres.size:
        first, last = np.searchsorted(phase, centres - duration / 2), np.searchsorted(phase, centres + duration / 2)
        count = last - first
        # The mean over a box, in units of its own noise, so that a box with few points cannot win.
        signal = np.where(count >= 3, (total[last] - total[first]) / np.sqrt(np.maximum(count, 1)), 0.0)
        best = float(centres[signal.argmin()])
    else:
        best = period / 2
    view = bin_median(fold(time, period, t0 + best), flux, half, LOCAL_BINS)
    return (np.zeros(LOCAL_BINS) if view is None else view), best / period


def light_shift(time, place, period, t0, duration, half, depth, window_days, share=1.0):
    """Does the light move during the dip, and from how far away does the dip come?

    If the target star dims, its light stays where it is. If a neighbour in the same pixels
    dims, the centre of the light swings away from that neighbour.

    share is the target's part of the light. NASA has already taken the neighbours' light out of
    the brightness, but not out of the position, so the depth is put back on the same footing.

    Returns the movement along its own direction as a folded view (arcseconds), the distance
    between the dimming star and the centre of the light (arcseconds), and how many times
    larger than its error the movement is.
    """
    nothing = np.zeros(LOCAL_BINS), 0.0, 0.0
    good = np.isfinite(place).all(axis=0)
    time, place = time[good], place[:, good]
    if time.size < 100:
        return nothing
    transit = in_transit(time, period, t0, duration)
    level = np.array([row - follow(time, row, transit, window_days, strict=True) for row in place])
    good = np.isfinite(level).all(axis=0)
    time, level = time[good], level[:, good]
    away = np.abs(fold(time, period, t0))
    inside, outside = away < 0.4 * duration, (away > 0.75 * duration) & (away < 3 * duration)
    if inside.sum() < 3 or outside.sum() < 10:
        return nothing
    middle = np.median(level[:, outside], axis=1)
    move = np.median(level[:, inside], axis=1) - middle
    size = float(np.hypot(*move))
    # The telescope drifts slowly, so neighbouring points are wrong together. The error is taken
    # from how much whole stretches as long as a transit differ from each other.
    passes = np.unique(np.round((time[inside] - t0) / period)).size
    quiet = away > 0.75 * duration
    block = np.floor(time[quiet] / duration).astype(int)
    starts = np.flatnonzero(np.r_[True, np.diff(block) > 0])
    counts = np.diff(np.r_[starts, block.size])
    full = counts >= max(2, 0.5 * np.median(counts))
    if full.sum() < 10:
        return nothing
    means = np.add.reduceat(level[:, quiet], starts, axis=1)[:, full] / counts[full]
    spread = 1.4826 * np.median(np.abs(means - np.median(means, axis=1, keepdims=True)), axis=1)
    error = 1.2533 * np.sqrt(np.mean(spread**2) / passes)
    # With several transits, they must also agree with each other.
    turn = np.round((time[inside] - t0) / period)
    if passes >= 4:
        each = np.array([level[:, inside][:, turn == n].mean(axis=1) for n in np.unique(turn)])
        apart = 1.4826 * np.median(np.abs(each - np.median(each, axis=0)), axis=0)
        error = max(error, 1.2533 * np.sqrt(np.mean(apart**2) / passes))
    if size == 0 or error == 0:
        return nothing
    along = (move / size) @ (level - middle[:, None])
    view = bin_median(fold(time, period, t0), along + 1.0, half, LOCAL_BINS)
    if view is None:
        return nothing
    depth = float(np.clip(depth * share, 1e-6, 0.95))
    return view, size * (1 - depth) / depth, size / error


def make_views(time, flux, place, period, t0, duration_hours, others=(), share=1.0):
    """Everything the network reads about one candidate, or None when there is too little data.

    whole   the full orbit in 201 steps
    zoom    the dip in 101 steps
    odd     the same zoom from every other transit, and
    even    from the rest. Two stars of different brightness give two different depths
    second  a zoom on the deepest other dip in the orbit
    shift   movement of the light during the dip, in arcseconds
    facts   distance of the dimming star in arcseconds, size of the movement compared with
            its error, position of the second dip in the orbit

    Brightness is in fractions of the star's light. others holds (period, t0, duration_hours)
    for the star's other known signals. Their transits are cut out first, because they would
    smear across this candidate's orbit. share is explained in light_shift().
    """
    for p, t, d in others:
        clear = ~in_transit(time, p, t, d / 24)
        time, flux, place = time[clear], flux[clear], place[:, clear]
    if time.size < 100:
        return None
    duration = duration_hours / 24
    window = max(2.0, 3 * duration)
    half = min(LOCAL_DURATIONS * duration, period / 2)
    when, flat = flatten(time, flux, in_transit(time, period, t0, duration), window)
    if when.size < 100:
        return None
    when, flat = drop_spikes(when, flat)
    phase = fold(when, period, t0)
    whole = bin_median(phase, flat, period / 2, GLOBAL_BINS)
    zoom = bin_median(phase, flat, half, LOCAL_BINS)
    if whole is None or zoom is None:
        return None
    turn = np.round((when - t0) / period).astype(int) % 2
    halves = [bin_median(phase[turn == side], flat[turn == side], half, LOCAL_BINS) for side in (1, 0)]
    if any(view is None for view in halves):  # too few transits to compare
        halves = [zoom, zoom]
    second, where = second_dip(when, flat, period, t0, duration, half)
    depth = depth_ppm(zoom) / 1e6
    shift, distance, certainty = light_shift(time, place, period, t0, duration, half, depth, window, share)
    return {
        "whole": fill_dip(whole, zoom, period, duration_hours), "zoom": zoom, "odd": halves[0], "even": halves[1],
        "second": second, "shift": shift, "facts": np.array([distance, certainty, where]),
    }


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
