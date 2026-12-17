# Copyright (c) ModelScope Contributors. All rights reserved.
# Never write the version here; every distribution reads the root VERSION file.
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:
    __version__ = version('twinkle-server')
except PackageNotFoundError:
    # Source checkout without an installed distribution.
    __version__ = (Path(__file__).resolve().parents[4] / 'VERSION').read_text().strip()
