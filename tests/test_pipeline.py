"""The whole path from raw files to a scored test set, on Kepler-90 and a few made-up stars."""

import numpy as np
import pandas as pd
import pytest

from exofinder import dataset, evaluate, train
from test_lightcurve import FILES


def table():
    rows = [(11442793, "K00351.01", 331.600590, 140.496031, 14.4), (11442793, "K00351.02", 210.6013843, 147.056867, 11.9922)]
    frame = pd.DataFrame(rows, columns=["kepid", "kepoi_name", "koi_period", "koi_time0bk", "koi_duration"])
    return frame.assign(koi_disposition="CONFIRMED", kepler_name="", koi_depth=1.0, koi_model_snr=1.0,
                        koi_fpflag_nt=0, koi_fpflag_ss=0, koi_fpflag_co=0, koi_fpflag_ec=0)


def test_build_from_raw_files(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "load_catalog", table)
    monkeypatch.setattr(dataset, "FITS_DIR", tmp_path / "fits")
    monkeypatch.setattr(dataset, "fetch_many", lambda stars, workers, handle: [handle(k, FILES) for k in stars] and {})
    out = dataset.build(out=tmp_path / "data" / "views.npz")
    found, inputs = dataset.load(out)
    assert found.name.tolist() == ["K00351.01", "K00351.02"] and found.label.tolist() == [1, 1]
    assert 6000 < found.depth[0] < 9500 and 3000 < found.depth[1] < 4600
    assert inputs["zoom"].min() == -1


def test_train_and_evaluate_on_an_easy_set(tmp_path, monkeypatch):
    """Planets without, and impostors with, a second dip. The networks must learn the difference."""
    rng = np.random.default_rng(5)
    count, label = 240, np.tile([0, 1], 120)
    whole, zoom = rng.normal(0, 3e-5, (count, 201)), rng.normal(0, 3e-5, (count, 101))
    whole[:, 99:102] -= 1e-3
    zoom[:, 40:61] -= 1e-3
    whole[label == 0, :2] -= 6e-4
    names = np.array([f"K{i:05d}.01" for i in range(count)])
    np.savez(tmp_path / "views.npz", name=names, kepid=np.arange(count) + 1_000_000, label=label,
             whole=whole.astype("f4"), zoom=zoom.astype("f4"))
    koi = pd.DataFrame({"kepoi_name": names, "koi_period": 5.0, "koi_fpflag_ss": 1 - label,
                        "koi_fpflag_nt": 0, "koi_fpflag_co": 0, "koi_fpflag_ec": 0})
    monkeypatch.setattr(evaluate, "load_catalog", lambda: koi)
    quick = train.fit
    monkeypatch.setattr(train, "fit", lambda *a, **k: quick(*a, **k, epochs=12))
    train.train(tmp_path / "views.npz", tmp_path / "models")
    monkeypatch.setattr(evaluate, "model_id", lambda: "test")
    monkeypatch.setattr(evaluate, "Finder", lambda: train.Finder(tmp_path / "models"))
    report = evaluate.evaluate(tmp_path / "views.npz", tmp_path / "results")
    assert report["headline"]["auc"]["value"] > 0.95
    scores = pd.read_csv(tmp_path / "results/test_scores.csv")
    assert report["by_reason"]["Eclipsing stars"]["count"] == (scores.disposition == "impostor").sum()

def test_every_clue_trains_and_candidates_are_ranked_fairly(tmp_path, monkeypatch):
    """Impostors differ from planets only in where the light is. Undecided signals follow the same rule."""
    from exofinder import rank
    from exofinder.dataset import UNITS

    rng = np.random.default_rng(2)
    count = 330
    label, moving = np.tile([0, 1, -1], 110), np.tile([1, 0, 0, 1, 0, 1], 55).astype(bool)
    raw = {key: rng.normal(0, 3e-5, (count, 201 if key == "whole" else 101)) for key in UNITS}
    raw["whole"][:, 99:102] -= 1e-3
    for key in ("zoom", "odd", "even"):
        raw[key][:, 40:61] -= 1e-3
    raw["shift"][moving, 40:61] += 5e-3
    facts = np.column_stack([np.where(moving, 5, 0.1), np.where(moving, 60, 1), np.full(count, 0.5)])
    names = np.array([f"K{i:05d}.01" for i in range(count)])
    kepid = np.arange(count) // 3 + 1_000_000  # each undecided signal shares its star with two settled ones
    np.savez(tmp_path / "views.npz", name=names, kepid=kepid, label=label, facts=facts.astype("f4"),
             **{key: np.rint(value / UNITS[key]).astype("i4") for key, value in raw.items()})
    koi = pd.DataFrame({"kepoi_name": names, "koi_period": 5.0, "koi_score": np.where(moving, 0.1, 0.9)})
    monkeypatch.setattr(rank, "load_catalog", lambda: koi)
    quick = train.fit
    monkeypatch.setattr(train, "fit", lambda *a, **k: quick(*a, **k, epochs=40, patience=40))
    train.train(tmp_path / "views.npz", tmp_path / "models")
    monkeypatch.setattr(rank, "model_id", lambda: "test")
    monkeypatch.setattr(rank, "Finder", lambda: train.Finder(tmp_path / "models"))
    found = rank.rank(tmp_path / "views.npz", tmp_path / "results").set_index("name")
    assert len(found) == 110 and train.Finder(tmp_path / "models").rich
    truth = pd.Series(moving, names).loc[found.index]
    assert found.score[~truth].min() > 0.8 and found.score[truth].max() < 0.2
    side = pd.Series(dataset.split(pd.DataFrame({"kepid": kepid, "label": 0})), names).loc[found.index]
    assert set(found.networks[side == "train"]) == {1} and set(found.networks[side == "test"]) == {5}


def test_missing_stars_are_retried_and_reported(tmp_path, monkeypatch):
    names = [f"K{i:05d}.01" for i in range(12)]
    koi = pd.DataFrame({"kepid": range(12), "kepoi_name": names, "koi_disposition": "CONFIRMED", "koi_period": 59.737,
                        "koi_time0bk": 158.96, "koi_duration": 8.0})
    calls = []

    def fetch(stars, workers, handle):
        calls.append(list(stars))
        for kepid in stars[:4]:
            handle(int(kepid), FILES)
        return {int(k): "archive down" for k in stars[4:]}

    monkeypatch.setattr(dataset, "load_catalog", lambda: koi)
    monkeypatch.setattr(dataset, "FITS_DIR", tmp_path / "fits")
    monkeypatch.setattr(dataset, "fetch_many", fetch)
    with pytest.raises(SystemExit, match="4 of 12 stars are missing"):
        dataset.build(out=tmp_path / "data" / "views.npz")
    assert [len(c) for c in calls] == [12, 8]
    assert len(dataset.load(tmp_path / "data" / "views.npz")[0]) == 8  # what arrived is kept


# ﹏𓊝﹏
