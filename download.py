"""Fetch only the predeclared public EEG files; keep raw records local."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import urllib.request

BASE = "https://physionet.org/files/eegmmidb/1.0.0/"
SAMPLE = range(1, 11)
RUNS = (1, 2)


def paths():
    return [f"S{s:03d}/S{s:03d}R{r:02d}.edf" for s in SAMPLE for r in RUNS]


def verify_checksums(data: Path) -> str:
    manifest = data / "SHA256SUMS.txt"
    if not manifest.exists():
        with urllib.request.urlopen(BASE + "SHA256SUMS.txt", timeout=90) as response:
            contents = response.read(1_000_001)
        if len(contents) > 1_000_000:
            raise ValueError("Checksum list unexpectedly large")
        manifest.write_bytes(contents)
    raw = manifest.read_bytes()
    expected = {}
    for line in raw.decode("utf-8").splitlines():
        digest, relative = line.split(maxsplit=1)
        expected[relative.lstrip("*").removeprefix("./")] = digest
    for relative in paths():
        actual = hashlib.sha256((data / relative).read_bytes()).hexdigest()
        if expected.get(relative) != actual:
            raise ValueError(f"Official checksum mismatch: {relative}")
    digest = hashlib.sha256(raw).hexdigest()
    print(f"20/20 official SHA256 checksums match; checksum list SHA256 {digest}", flush=True)
    return digest


def download(data: Path) -> None:
    def get(relative: str):
        dest = data / relative
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(BASE + relative, timeout=90) as response:
                content = response.read(4_000_001)
            if len(content) > 4_000_000 or not content.startswith(b"0       "):
                raise ValueError(f"Unexpected EDF content: {relative}")
            temporary = dest.with_suffix(".tmp")
            temporary.write_bytes(content)
            temporary.replace(dest)
        raw = dest.read_bytes()
        print(relative, len(raw), hashlib.sha256(raw).hexdigest(), flush=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(get, paths()))
    verify_checksums(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    download(parser.parse_args().data)
