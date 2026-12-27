"""The whole path from raw files to a scored test set, on Kepler-90 and a few made-up stars."""

import numpy as np
import pandas as pd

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

# ﹏𓊝﹏
