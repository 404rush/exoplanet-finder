"""The browser code must give the same scores as PyTorch, and sensible answers in the lab."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(
    not shutil.which("node") or not (ROOT / "models/ensemble.pt").exists(), reason="needs Node and a trained model")

LOAD = "const fs=require('fs');for(const f of ['model.js','net.js','lab.js'])(0,eval)(fs.readFileSync('web/'+f,'utf8'));"


def node(code, data=None):
    run = subprocess.run(["node", "-e", LOAD + code], input=json.dumps(data), text=True, capture_output=True, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_browser_scores_match_python(monkeypatch):
    monkeypatch.chdir(ROOT)
    from exofinder.score import as_inputs
    from exofinder.train import Finder

    rng = np.random.default_rng(0)
    pairs = []
    for depth in np.geomspace(1e-4, 0.3, 40):
        whole, zoom = rng.normal(0, 2e-5, 201), rng.normal(0, 2e-5, 101)
        half = rng.integers(5, 14)
        zoom[50 - half : 51 + half] -= depth
        whole[100] -= depth
        whole[0] -= depth * rng.choice([0, 0.3])
        pairs.append((whole.tolist(), zoom.tolist()))
    finder = Finder()
    python = [float(finder.score(as_inputs(*pair))[0]) for pair in pairs]
    browser = node("const p=JSON.parse(fs.readFileSync(0,'utf8'));console.log(JSON.stringify(p.map(([w,z])=>NET.score(w,z))))", pairs)
    assert np.std(python) > 0.1
    assert np.abs(np.array(python) - browser).max() < 0.003


def test_lab_physics():
    out = node("""
      const d=(o)=>1-LAB.scene({earths:10.91,height:0,shine:0,days:4,...o}).light(0);
      console.log(JSON.stringify({mid:d({}),half:d({shine:1}),miss:d({height:1.2}),
        edge:LAB.scene({earths:109.1,height:0,shine:0.5,days:4}).light(0.5)}))""")
    # A dark disc a tenth of the Sun's width hides a little over 1%, since the middle is brightest.
    assert 0.0115 < out["mid"] < 0.0135
    assert out["half"] == pytest.approx(out["mid"] / 2)  # a twin star's light dilutes the dip
    assert out["miss"] == 0
    assert out["edge"] == pytest.approx(1 - 0.5 / 1.5, abs=1e-6)  # the companion is fully hidden


def test_lab_tells_a_planet_from_two_stars():
    out = node("""
      const s=(o)=>{const v=LAB.views({height:0.2,grain:80,...o});return NET.score(v.whole,v.zoom)};
      console.log(JSON.stringify([s({earths:2,shine:0,days:10}),s({earths:90,shine:0.5,days:5})]))""")
    assert out[0] > 0.9 and out[1] < 0.05


def test_short_dips_are_restored_the_same_way():
    from exofinder.lightcurve import fill_dip
    whole, zoom = np.zeros(201), np.zeros(101)
    zoom[40:61] = -0.001
    for days, hours in ((300, 5), (120, 9), (40, 6)):
        half = 2.5 * hours / 24
        js = node(f"const p=JSON.parse(fs.readFileSync(0,'utf8'));console.log(JSON.stringify(LAB.fillDip(p[0],p[1],{days},{hours / 24},{half})))",
                  [whole.tolist(), zoom.tolist()])
        assert np.allclose(js, fill_dip(whole, zoom, days, hours), atol=1e-9)

# ﹏𓊝﹏
