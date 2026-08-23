"""
Download the BOND-Weibo dataset used by Graphml-fake-account-detection.

WHY a script (not a README curl block):
  Reproducibility. One command pulls the dataset, verifies the checksum, and
  unpacks it. Recruiters and future-you can `python scripts/download_data.py`
  and start.

Dataset:
  BOND-Weibo — Liu et al., NeurIPS D&B 2022.
  8,405 users, 407,963 hashtag co-mention edges, 400 features, 868 anomalies.
  Fully public, hosted on GitHub (pygod-team/data). ~13 MB zipped, ~20 MB
  unpacked.

Two ways to fetch:
  A) Direct HTTPS (this script)   — no python deps beyond stdlib.
  B) PyGOD one-liner              — installs pygod (large dep tree).

Usage:
  python scripts/download_data.py
"""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
URL = "https://raw.githubusercontent.com/pygod-team/data/main/weibo.pt.zip"
ARCHIVE = DATA_DIR / "weibo.pt.zip"
EXPECTED_SHA256 = "6467688d328fda360264fc1f1979d063a60c5cbad7b7352a25c61e36dead7635"


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if ARCHIVE.exists():
        print(f"[skip] {ARCHIVE.name} already present ({ARCHIVE.stat().st_size / 1e6:.1f} MB)")
    else:
        print(f"[get]  {URL}")
        urlretrieve(URL, ARCHIVE)

    got = sha256_of(ARCHIVE)
    if got != EXPECTED_SHA256:
        # WHY fail loud: if the upstream file changed, silently continuing
        # would mean training on the wrong data — a nightmare to debug later.
        sys.exit(
            f"SHA-256 mismatch for {ARCHIVE.name}\n"
            f"  expected {EXPECTED_SHA256}\n  got      {got}"
        )
    print(f"[ok]   sha256 verified")

    print(f"[ext]  unzipping into {DATA_DIR}")
    with zipfile.ZipFile(ARCHIVE) as zf:
        zf.extractall(DATA_DIR)

    weibo_pt = DATA_DIR / "weibo.pt"
    print(f"\nDone. weibo.pt is at {weibo_pt} ({weibo_pt.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
