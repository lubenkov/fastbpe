from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = Path(os.environ.get("FASTBPE_FIXTURE_DIR", ROOT / ".cache" / "fixtures"))

sys.path.insert(0, str(ROOT / "scripts"))

import fetch_fixtures


@pytest.fixture(scope="session")
def fixture_dir() -> Path:
    return FIXTURE_DIR


@pytest.fixture(scope="session")
def tokenizer_file(fixture_dir: Path):
    def resolve(name: str) -> Path:
        try:
            return fetch_fixtures.download(name, fixture_dir)
        except Exception as error:
            pytest.skip(f"fixture {name} is unavailable: {error}")

    return resolve
