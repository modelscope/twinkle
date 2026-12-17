# Copyright (c) ModelScope Contributors. All rights reserved.

# Set __release_datetime__ to the release time for official releases; the version is read from the root VERSION file.
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:
    __version__ = version('twinkle-kit')
except PackageNotFoundError:
    # Source checkout without an installed distribution (e.g. tests running from `src/`).
    __version__ = (Path(__file__).resolve().parents[2] / 'VERSION').read_text().strip()

# Development branches use a far-future default release datetime.
__release_datetime__ = '2099-10-13 08:56:12'
