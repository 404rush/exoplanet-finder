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


def views_of(time, flux, *orbit, place=None, others=()):
    place = np.zeros((2, time.size)) if place is None else place
    return make_views(time, flux, place, *orbit, others=others)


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
    views = views_of(*star(), 5.0, 1.3, 4.0)
    whole, zoom = views["whole"], views["zoom"]
    assert whole.shape == (201,) and zoom.shape == (101,)
    assert depth_ppm(zoom) == pytest.approx(1000, rel=0.05)
    dip = np.flatnonzero(zoom < -0.0005)
    assert abs(dip.mean() - 50) < 1.5
    assert len(dip) == pytest.approx(101 / 5, abs=2)  # the dip fills a fifth of the zoom


def test_second_eclipse_shows_at_the_edges_of_the_whole_orbit():
    whole = views_of(*star(depth=0.02, second=0.01), 5.0, 1.3, 4.0)["whole"]
    assert min(whole[0], whole[-1]) == pytest.approx(-0.01, rel=0.1)


def test_other_planets_are_cut_out():
    time, flux = star()
    flux[np.abs(fold(time, 3.1, 0.4)) < 3 / 48] -= 0.01
    dirty = views_of(time, flux, 5.0, 1.3, 4.0)["whole"]
    clean = views_of(time, flux, 5.0, 1.3, 4.0, others=[(3.1, 0.4, 3.0)])["whole"]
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
    assert views_of(time[:60], flux[:60], 5.0, 1.3, 4.0) is None
    assert views_of(time[:1500], flux[:1500], 300.0, 1.3, 4.0) is None


def test_normalise():
    view = normalise(np.array([[0.0, 0.0, -0.002, 0.0, 0.001], [0, 0, 0, 0, 0]]))
    assert view[0].min() == -1 and np.median(view[0]) == 0
    assert np.isfinite(view).all()


def test_real_kepler_90_files():
    """Kepler-90 g (K00351.02) crosses once in these three quarters, 0.4% deep."""
    time, flux, place, share = read_star(FILES)
    assert share == 1.0  # nothing else shines into these pixels
    assert place.shape == (2, time.size) and np.nanstd(place) < 0.05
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
    views = views_of(time, flux, 300.0, 60.0, 5.0)
    whole, zoom = views["whole"], views["zoom"]
    assert depth_ppm(zoom) == pytest.approx(4000, rel=0.05)
    assert np.argmin(whole) == 100
    assert -whole[100] == pytest.approx(0.004 * (5 / 24) / (300 / 201), rel=0.2)


def test_a_wide_dip_leaves_the_whole_orbit_alone():
    whole, zoom = np.zeros(201), -np.ones(101)
    assert fill_dip(whole, zoom, 5.0, 4.0) is whole

def test_different_odd_and_even_dips_are_kept_apart():
    """Two unlike stars circling every 10 days look like one planet every 5 days."""
    time, flux = star(depth=0.0)
    flux[np.abs(fold(time, 10.0, 1.3)) < 4 / 48] -= 0.004
    flux[np.abs(fold(time, 10.0, 6.3)) < 4 / 48] -= 0.002
    views = views_of(time, flux, 5.0, 1.3, 4.0)
    assert sorted([depth_ppm(views["odd"]), depth_ppm(views["even"])]) == pytest.approx([2000, 4000], rel=0.05)


@pytest.mark.parametrize("where", [0.5, 0.31])
def test_second_dip_is_found_wherever_it_is(where):
    time, flux = star(period=20.0, depth=0.01)
    flux[np.abs(fold(time, 20.0, 1.3 + where * 20)) < 4 / 48] -= 0.0005
    flux[1000] -= 0.05  # one stray point must not win
    views = views_of(time, flux, 20.0, 1.3, 4.0)
    assert views["facts"][2] == pytest.approx(where, abs=0.005)
    assert depth_ppm(views["second"]) == pytest.approx(500, rel=0.15)


def test_a_planet_leaves_no_second_dip_and_no_movement():
    time, flux, place, _ = read_star(FILES)
    views = make_views(time, flux, place, 59.7371443, 158.95974, 8.0006)
    assert depth_ppm(views["second"]) < depth_ppm(views["zoom"]) / 2
    assert views["facts"][1] < 5


@pytest.mark.parametrize("distance", [2.0, 6.0])
def test_distance_of_a_star_next_door(distance):
    """A dip planted into real Kepler-90 data as if a neighbour had dimmed, not the target."""
    time, flux, place, _ = read_star(FILES)
    dip = np.abs(fold(time, 3.3, 261.0)) < 3 / 48
    flux[dip] -= 0.002
    place[:, dip] -= np.array([[0.6], [0.8]]) * distance * 0.002 / 0.998
    views = make_views(time, flux, place, 3.3, 261.0, 3.0)
    found, certainty, _ = views["facts"]
    assert found == pytest.approx(distance, rel=0.05) and certainty > 20
    assert np.argmax(views["shift"]) in range(38, 63)


def test_transit_cut_off_by_a_gap_says_nothing_about_position():
    """Kepler-90 f crosses once in these files, and half of it falls in a gap."""
    time, flux, place, _ = read_star(FILES)
    assert make_views(time, flux, place, 124.922516, 129.7295, 11.942)["facts"][1] == 0


def test_distance_when_other_stars_share_the_pixels():
    """NASA corrects the brightness for neighbours' light but not the position."""
    time, flux, place, _ = read_star(FILES)
    dip = np.abs(fold(time, 3.3, 261.0)) < 3 / 48
    flux[dip] -= 0.002 / 0.6  # the target gives 60% of the light, so NASA lists a deeper dip
    place[:, dip] -= np.array([[0.6], [0.8]]) * 5 * 0.002 / 0.998
    views = make_views(time, flux, place, 3.3, 261.0, 3.0, share=0.6)
    assert views["facts"][0] == pytest.approx(5, rel=0.05)


def test_main_dip_never_shows_up_as_the_second_one():
    for period in (0.8, 1.1, 1.5):
        views = views_of(*star(period=period, hours=2.5, depth=0.001), period, 1.3, 2.5)
        assert depth_ppm(views["second"]) < 100 and views["second"].min() > -0.0003


# ﹏𓊝﹏
