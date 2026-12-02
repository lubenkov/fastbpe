#!/usr/bin/env python3
"""Download the tokenizer fixtures used by the parity test suite."""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

URLS = {
    "jarvis": "https://raw.githubusercontent.com/lubenkov/jarvis/master/tokenizer.json",
    "gpt2": "https://huggingface.co/gpt2/resolve/main/tokenizer.json",
}

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / ".cache" / "fixtures"


def download(name: str, directory: Path, force: bool = False) -> Path:
    if name not in URLS:
        raise ValueError(f"unknown fixture: {name}")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{name}_tokenizer.json"
    if target.exists() and target.stat().st_size > 0 and not force:
        return target
    request = urllib.request.Request(URLS[name], headers={"User-Agent": "fastbpe"})
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = response.read()
    if not payload:
        raise RuntimeError(f"empty response for {name}")
    target.write_bytes(payload)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("names", nargs="*", default=list(URLS))
    args = parser.parse_args(argv)
    for name in args.names:
        path = download(name, args.dir, args.force)
        print(f"{name}: {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
