import numpy as np
import pandas as pd

from exofinder.catalog import usable
from exofinder.dataset import others_of, prepare, split, without
from exofinder.settings import KEPLER_90


def test_no_star_is_on_both_sides():
    kepid = np.repeat(np.arange(1_000_000, 1_004_000), 2)
    kepid[:2] = KEPLER_90
    side = split(pd.DataFrame({"kepid": kepid}))
    assert set(side) == {"train", "test", "kepler-90"}
    assert (side[::2] == side[1::2]).all()
    assert 0.12 < (side == "test").mean() < 0.18


def test_undecided_candidates_are_marked_and_kept_apart():
    table = pd.DataFrame({
        "koi_disposition": ["CONFIRMED", "FALSE POSITIVE", "CANDIDATE", "CONFIRMED"],
        "koi_period": [1, 2, 3, np.nan], "koi_time0bk": 1, "koi_duration": 1,
    })
    label = usable(table).label
    assert label.tolist() == [1, 0, -1]
    side = split(pd.DataFrame({"kepid": range(300), "label": np.tile(label, 100)}))
    assert set(side[2::3]) == {"undecided"} and "undecided" not in side[::3]


def raw(rows=3):
    rng = np.random.default_rng(0)
    out = {key: rng.normal(0, 1e-5, (rows, 101)) for key in ("zoom", "odd", "even", "second", "shift")}
    for key, depth in (("zoom", 0.003), ("odd", 0.004), ("even", 0.002), ("second", 0.001)):
        out[key][:, 40:61] -= depth
    out["whole"], out["facts"] = rng.normal(0, 1e-5, (rows, 201)), np.array([[5.0, 30.0, 0.5]] * rows)
    return out


def test_dips_share_one_scale():
    zoom = prepare(raw())["zoom"]
    assert zoom.shape == (3, 5, 101)
    assert np.allclose(np.median(zoom[:, :4, 45:56], axis=2), [-1, -4 / 3, -2 / 3, -1 / 3], atol=0.03)


def test_missing_clues_equal_removed_clues():
    full = raw()
    bare = prepare({key: full[key] for key in ("whole", "zoom")})
    removed = without(prepare(full), "odd_even", "second", "light")
    for key in bare:
        assert np.allclose(bare[key], removed[key], atol=1e-6), key


def test_the_other_half_of_a_pair_is_left_in():
    orbits = {"a": (5.0, 1.0, 3.0), "b": (5.0001, 3.5, 3.0), "c": (12.0, 2.0, 3.0)}
    assert others_of(orbits, "a") == [orbits["c"]]


# ﹏𓊝﹏
