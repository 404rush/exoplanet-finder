import numpy as np
import pandas as pd

from exofinder.catalog import labelled
from exofinder.dataset import split
from exofinder.settings import KEPLER_90


def test_no_star_is_on_both_sides():
    kepid = np.repeat(np.arange(1_000_000, 1_004_000), 2)
    kepid[:2] = KEPLER_90
    side = split(pd.DataFrame({"kepid": kepid}))
    assert set(side) == {"train", "test", "kepler-90"}
    assert (side[::2] == side[1::2]).all()
    assert 0.12 < (side == "test").mean() < 0.18


def test_undecided_candidates_are_left_out():
    table = pd.DataFrame({
        "koi_disposition": ["CONFIRMED", "FALSE POSITIVE", "CANDIDATE", "CONFIRMED"],
        "koi_period": [1, 2, 3, np.nan], "koi_time0bk": 1, "koi_duration": 1,
    })
    assert labelled(table).label.tolist() == [1, 0]

# ﹏𓊝﹏
