# Copyright (c) ModelScope Contributors. All rights reserved.
# Never hardcode a version here: all distributions read the repository-root VERSION file.
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:
    __version__ = version("twinkle-client")
except PackageNotFoundError:
    # Source checkout without an installed distribution.
    __version__ = (Path(__file__).resolve().parents[4] / "VERSION").read_text().strip()
