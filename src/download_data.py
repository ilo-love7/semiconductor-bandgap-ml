"""Download the matbench band-gap data set (no API key required).

    matbench_mp_gap   106,113 DFT band gaps from Materials Project (PBE)
    matbench_expt_gap   4,604 experimental band gaps

Both live on ``ml.materialsproject.org`` and are served as gzipped JSON.  The
server rejects ``HEAD`` requests but honours ``Range``, so the downloader uses
parallel ranged GETs - which is also much faster than a single stream.

The element property table used for the composition descriptors is a separate
small JSON (340 kB) from the public ``Periodic-Table-JSON`` repository; fetch it
with ``--elements`` (``--all`` does both).

Usage
-----
    python src/download_data.py [--dataset matbench_mp_gap] [--dest data/raw]
    python src/download_data.py --elements
    python src/download_data.py --all
"""

from __future__ import annotations

import argparse
import sys
import threading
import urllib.request
from pathlib import Path

BASE = "https://ml.materialsproject.org/projects/{name}.json.gz"
CHUNK = 4 << 20
UA = {"User-Agent": "Mozilla/5.0"}

ELEMENTS_URL = ("https://raw.githubusercontent.com/Bowserinator/"
                "Periodic-Table-JSON/master/PeriodicTableJSON.json")


def _size(url: str) -> int:
    req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-1"})
    with urllib.request.urlopen(req, timeout=40) as resp:
        cr = resp.headers.get("Content-Range", "")
    return int(cr.split("/")[-1])


def _fetch(url: str, start: int, end: int, path: Path, attempts: int = 6) -> None:
    want = end - start + 1
    if path.exists() and path.stat().st_size == want:
        return
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(
                url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) != want:
                raise IOError(f"short read {len(data)} != {want}")
            path.write_bytes(data)
            return
        except Exception as exc:  # noqa: BLE001
            if attempt == attempts - 1:
                raise
            print(f"  retry {attempt + 1} {start}-{end}: {exc}", flush=True)


def download(name: str, dest: Path, connections: int = 10) -> Path:
    url = BASE.format(name=name)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"{name}.json.gz"
    if target.exists() and target.stat().st_size > 1e6:
        print(f"[skip] {target} ({target.stat().st_size / 1e6:.1f} MB)")
        return target

    size = _size(url)
    print(f"[get ] {url}\n       {size / 1e6:.1f} MB", flush=True)
    parts = dest / f"_{name}_parts"
    parts.mkdir(exist_ok=True)
    ranges = [(s, min(s + CHUNK - 1, size - 1)) for s in range(0, size, CHUNK)]
    done = [0]
    lock = threading.Lock()

    def worker(bucket):
        for start, end in bucket:
            _fetch(url, start, end, parts / f"{start:012d}.bin")
            with lock:
                done[0] += 1
                if done[0] % 5 == 0 or done[0] == len(ranges):
                    print(f"       {done[0]}/{len(ranges)} chunks", flush=True)

    buckets = [ranges[i::connections] for i in range(connections)]
    threads = [threading.Thread(target=worker, args=(b,)) for b in buckets if b]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    with target.open("wb") as out:
        for start, _ in ranges:
            out.write((parts / f"{start:012d}.bin").read_bytes())
    for f in parts.glob("*.bin"):
        f.unlink()
    parts.rmdir()
    print(f"[done] {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


def download_elements(dest: Path) -> Path:
    """Fetch the element property table used by ``features.py``."""
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "PeriodicTableJSON.json"
    if target.exists() and target.stat().st_size > 100_000:
        print(f"[skip] {target} already present")
        return target
    req = urllib.request.Request(ELEMENTS_URL, headers=UA)
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = resp.read()
    target.write_bytes(data)
    print(f"[done] {target} ({len(data) / 1e3:.0f} kB)")
    return target


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="matbench_mp_gap")
    ap.add_argument("--dest", default="data/raw")
    ap.add_argument("--connections", type=int, default=10)
    ap.add_argument("--elements", action="store_true",
                    help="also fetch the element property table")
    ap.add_argument("--all", action="store_true",
                    help="fetch the dataset and the element table")
    args = ap.parse_args()

    dest = Path(args.dest)
    print(download(args.dataset, dest, args.connections).resolve())
    if args.elements or args.all:
        print(download_elements(dest).resolve())


if __name__ == "__main__":
    sys.exit(main())
