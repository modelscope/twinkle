# Copyright (c) ModelScope Contributors. All rights reserved.


class FullWeightLoadError(RuntimeError):
    """A checkpoint failed after the engine began replacing base weights."""


class DistributedBackwardError(RuntimeError):
    """A rank failed inside the training schedule while peers may still need it."""
