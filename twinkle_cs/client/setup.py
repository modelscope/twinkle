# Copyright (c) ModelScope Contributors. All rights reserved.
"""Version shim: copy the repository-root ``VERSION`` next to the package because
setuptools refuses to read files outside the project directory; the copy is git-ignored."""
from setuptools import setup

from pathlib import Path
from shutil import copyfile

_here = Path(__file__).resolve().parent
_version_file = _here / 'VERSION'
if not _version_file.exists():
    copyfile(_here.parents[1] / 'VERSION', _version_file)
setup(version=_version_file.read_text().strip())
