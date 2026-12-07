# Copyright (c) ModelScope Contributors. All rights reserved.


class FullWeightLoadError(RuntimeError):
    """A checkpoint failed after the engine began replacing base weights."""


class DistributedTrainingError(RuntimeError):
    """A rank failed during training and the distributed replica cannot safely continue."""
