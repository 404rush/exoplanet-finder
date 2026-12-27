"""Light curve files from MAST, the NASA archive at the Space Telescope Science Institute."""

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from astropy.io import fits

from .settings import FITS_DIR

BASE = "https://archive.stsci.edu/pub/kepler/lightcurves"
LINK = re.compile(r'href="(kplr\d{9}-\d{13}_llc\.fits)"')  # llc = long cadence, one point per 30 min


def star_url(kepid, base=BASE):
    kic = f"{int(kepid):09d}"
    return f"{base}/{kic[:4]}/{kic}/"


def _get(session, url, tries=5):
    """GET with retries. The archive slows down or drops connections when it is busy."""
    for attempt in range(tries):
        try:
            reply = session.get(url, timeout=60)
            if reply.status_code == 404:
                raise FileNotFoundError(url)
            reply.raise_for_status()
            return reply
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def is_complete(path):
    """A cut-off download still opens, so check that the light curve table can be read."""
    try:
        with fits.open(path) as hdus:
            return len(hdus[1].data["PDCSAP_FLUX"]) > 0
    except Exception:
        return False


def fetch_star(kepid, folder=FITS_DIR, base=BASE):
    """Download every long cadence file for one star. Files that are already here are skipped."""
    home = folder / f"{int(kepid):09d}"
    done = home / ".complete"
    if done.exists():
        return sorted(home.glob("*_llc.fits"))
    home.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        page = _get(session, star_url(kepid, base)).text
        names = sorted(set(LINK.findall(page)))
        if not names:
            raise FileNotFoundError(f"No long cadence light curves for KIC {kepid}")
        for name in names:
            target = home / name
            if target.exists() and is_complete(target):
                continue
            for _ in range(3):
                part = target.with_suffix(".part")
                part.write_bytes(_get(session, star_url(kepid, base) + name).content)
                if is_complete(part):
                    part.replace(target)
                    break
                part.unlink()
            else:
                raise OSError(f"{name} keeps arriving damaged")
    done.touch()
    return sorted(home.glob("*_llc.fits"))


def fetch_many(kepids, folder=FITS_DIR, workers=4, handle=None):
    """Download many stars. handle(kepid, files) runs as each star arrives."""
    kepids, failed = list(dict.fromkeys(int(k) for k in kepids)), {}
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(fetch_star, k, folder): k for k in kepids}
        for count, job in enumerate(as_completed(jobs), 1):
            kepid = jobs[job]
            try:
                files = job.result()
                if handle:
                    handle(kepid, files)
            except Exception as error:
                failed[kepid] = str(error)
            if count % 50 == 0 or count == len(jobs):
                print(f"{count}/{len(jobs)} stars, {len(failed)} failed", flush=True)
    return failed

# ﹏𓊝﹏
