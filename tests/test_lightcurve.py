"""Checks on made-up stars with known answers, plus three real files of Kepler-90."""

from pathlib import Path

import numpy as np
import pytest

from exofinder.lightcurve import (bin_median, depth_ppm, drop_spikes, fill_dip, flatten, fold, in_transit,
                                  make_views, normalise, read_star)

FILES = sorted((Path(__file__).parent / "data").glob("*_llc.fits"))


def star(period=5.0, t0=1.3, hours=4.0, depth=0.001, second=0.0, wobble=0.01, noise=1e-4, days=400):
    """A made-up star with box-shaped dips, a slow wobble and a gap in the data."""
    rng = np.random.default_rng(1)
    time = np.arange(0, days, 0.0204)
    time = time[(time < 100) | (time > 110)]
    flux = 1 + wobble * np.sin(2 * np.pi * time / 40) + rng.normal(0, noise, time.size)
    flux[np.abs(fold(time, period, t0)) < hours / 48] -= depth
    flux[np.abs(fold(time, period, t0 + period / 2)) < hours / 48] -= second
    return time, flux


def test_fold_puts_transits_at_zero():
    assert np.allclose(fold(np.array([1.3, 6.3, 101.3]), 5.0, 1.3), 0)
    assert np.isclose(fold(np.array([1.2]), 5.0, 1.3)[0], -0.1)


def test_flatten_removes_the_wobble_and_keeps_the_dip():
    time, flux = star()
    transit = in_transit(time, 5.0, 1.3, 4 / 24)
    time, flat = flatten(time, flux, transit, 2.0)
    quiet = ~in_transit(time, 5.0, 1.3, 4 / 24)
    deep = in_transit(time, 5.0, 1.3, 4 / 24, width=0.8)
    assert np.std(flat[quiet]) < 5e-4
    assert np.median(flat[deep]) - 1 == pytest.approx(-0.001, rel=0.05)


def test_views_have_the_right_size_depth_and_centre():
    whole, zoom = make_views(*star(), 5.0, 1.3, 4.0)
    assert whole.shape == (201,) and zoom.shape == (101,)
    assert depth_ppm(zoom) == pytest.approx(1000, rel=0.05)
    dip = np.flatnonzero(zoom < -0.0005)
    assert abs(dip.mean() - 50) < 1.5
    assert len(dip) == pytest.approx(101 / 5, abs=2)  # the dip fills a fifth of the zoom


def test_second_eclipse_shows_at_the_edges_of_the_whole_orbit():
    whole, _ = make_views(*star(depth=0.02, second=0.01), 5.0, 1.3, 4.0)
    assert min(whole[0], whole[-1]) == pytest.approx(-0.01, rel=0.1)


def test_other_planets_are_cut_out():
    time, flux = star()
    flux[np.abs(fold(time, 3.1, 0.4)) < 3 / 48] -= 0.01
    dirty, _ = make_views(time, flux, 5.0, 1.3, 4.0)
    clean, _ = make_views(time, flux, 5.0, 1.3, 4.0, others=[(3.1, 0.4, 3.0)])
    away = np.r_[0:90, 111:201]
    assert np.std(clean[away]) < np.std(dirty[away])
    assert np.abs(clean[away]).max() < 2e-4


def test_spikes_go_and_dips_stay():
    flux = np.r_[1 + np.random.default_rng(0).normal(0, 1e-4, 500), 1.05, 0.9]
    _, kept = drop_spikes(np.arange(502.0), flux)
    assert kept.max() < 1.01 and kept.min() == 0.9


def test_bin_median_matches_a_direct_count():
    rng = np.random.default_rng(3)
    phase, flux = rng.uniform(-1, 1, 5000), rng.normal(1, 0.1, 5000)
    view = bin_median(phase, flux, 1.0, 20)
    third = (phase >= -0.8) & (phase < -0.7)
    assert view[2] == pytest.approx(np.median(flux[third]) - 1)


def test_too_little_data_gives_none():
    time, flux = star(days=400)
    assert make_views(time[:60], flux[:60], 5.0, 1.3, 4.0) is None
    assert make_views(time[:1500], flux[:1500], 300.0, 1.3, 4.0) is None


def test_normalise():
    view = normalise(np.array([[0.0, 0.0, -0.002, 0.0, 0.001], [0, 0, 0, 0, 0]]))
    assert view[0].min() == -1 and np.median(view[0]) == 0
    assert np.isfinite(view).all()


def test_real_kepler_90_files():
    """Kepler-90 g (K00351.02) crosses once in these three quarters, 0.4% deep."""
    time, flux = read_star(FILES)
    assert len(FILES) == 3 and 9000 < time.size < 10025
    assert np.all(np.diff(time) > 0) and np.median(flux) == pytest.approx(1, abs=1e-4)
    transit = in_transit(time, 210.6013843, 147.056867, 11.9922 / 24)
    time, flat = flatten(time, flux, transit, 2.0)
    deep = in_transit(time, 210.6013843, 147.056867, 11.9922 / 24, width=0.6)
    assert deep.sum() > 5
    assert (1 - np.median(flat[deep])) * 1e6 == pytest.approx(4159, rel=0.15)


def test_a_very_short_dip_survives_in_the_whole_orbit():
    """5 hours out of 300 days is a sixth of one step, so a median alone would lose it."""
    time, flux = star(period=300.0, t0=60.0, hours=5.0, depth=0.004, days=1400)
    whole, zoom = make_views(time, flux, 300.0, 60.0, 5.0)
    assert depth_ppm(zoom) == pytest.approx(4000, rel=0.05)
    assert np.argmin(whole) == 100
    assert -whole[100] == pytest.approx(0.004 * (5 / 24) / (300 / 201), rel=0.2)


def test_a_wide_dip_leaves_the_whole_orbit_alone():
    whole, zoom = np.zeros(201), -np.ones(101)
    assert fill_dip(whole, zoom, 5.0, 4.0) is whole

# ﹏𓊝﹏
