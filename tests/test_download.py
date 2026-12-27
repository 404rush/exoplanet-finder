"""The downloader is run against a small local copy of the archive's folder layout."""

import shutil
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from exofinder import catalog, download

FILES = sorted((Path(__file__).parent / "data").glob("*_llc.fits"))


@pytest.fixture
def archive(tmp_path):
    folder = tmp_path / "site" / "0114" / "011442793"
    folder.mkdir(parents=True)
    for path in FILES:
        shutil.copy(path, folder)
    (folder / "kplr011442793-2009350160919_slc.fits").write_bytes(b"short cadence, must be ignored")

    class Handler(SimpleHTTPRequestHandler):
        hits = []

        def do_GET(self):
            self.hits.append(self.path)
            if self.path.endswith(".fits") and self.hits.count(self.path) == 1 and "2010009" in self.path:
                return self.send_error(503)  # the archive is busy the first time
            super().do_GET()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=tmp_path / "site"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", Handler.hits
    server.shutdown()


def test_downloads_long_cadence_files_and_survives_an_error(archive, tmp_path):
    base, hits = archive
    files = download.fetch_star(11442793, tmp_path / "fits", base)
    assert [f.name for f in files] == [f.name for f in FILES]
    assert all(download.is_complete(f) for f in files)
    before = len(hits)
    assert download.fetch_star(11442793, tmp_path / "fits", base) == files
    assert len(hits) == before  # nothing is downloaded twice


def test_cut_off_file_is_noticed(tmp_path):
    broken = tmp_path / "broken.fits"
    broken.write_bytes(FILES[0].read_bytes()[:200_000])
    assert not download.is_complete(broken)
    assert download.is_complete(FILES[0])


def test_missing_star(archive, tmp_path):
    with pytest.raises(FileNotFoundError):
        download.fetch_star(1, tmp_path / "fits", archive[0])


def test_catalog_reply_is_read_and_errors_are_raised(monkeypatch):
    class Reply:
        def __init__(self, text):
            self.text = text

        def raise_for_status(self):
            pass

    monkeypatch.setattr(catalog.requests, "get", lambda *a, **k: Reply("kepid,koi_period\n1,2.5\n"))
    assert catalog.query("select 1").koi_period[0] == 2.5
    monkeypatch.setattr(catalog.requests, "get", lambda *a, **k: Reply("<?xml?><VOTABLE>bad column"))
    with pytest.raises(RuntimeError):
        catalog.query("select nothing")

# ﹏𓊝﹏
