# Copyright (c) ModelScope Contributors. All rights reserved.
from typing import Any

import numpy as np

from twinkle.utils import get_logger
from .random_state import derive_seed, isolated_random_state, split_sample_index

logger = get_logger()


class MapRetryDataset:
    """A map-style dataset that stands in a replacement sample when one fails to load.

    The retry sits in the worker where the sample is read anyway. A failing index is replaced,
    not dropped, so batch width and epoch length are preserved; replacements are drawn from a
    generator seeded by ``(seed, index)``, so they are reproducible and resumable. Transient
    failures are substituted too; warnings name the replaced indices.

    Args:
        dataset: The dataset to read through.
        max_retries: How many replacements to try before giving up on a batch position. 0 substitutes
            nothing and lets the original failure through.
        seed: Seeds the replacement draw, so a given index resolves the same way across runs.
    """

    def __init__(self, dataset, max_retries: int = 20, seed: int = 42):
        self.dataset = dataset
        self.max_retries = int(max_retries)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Any:
        index, epoch = split_sample_index(index)
        if self.max_retries <= 0:
            # Strict: no substitute and no guard, so the caller sees the exception the dataset itself
            # raised rather than a wrapper reporting only that something could not be read.
            with isolated_random_state(self.seed, epoch, int(index), 0):
                data = self.dataset[index]
            if not data:
                raise ValueError(f'Sample {index} read back empty, and substitution is off '
                                 '(max_retries=0), so there is nothing to serve at that position.')
            return data
        data = self._load(index, epoch, index, 0)
        if data is not None:
            return data

        length = len(self.dataset)
        generator = np.random.RandomState(derive_seed(self.seed, epoch, int(index)) % 2**32)
        for attempt in range(1, self.max_retries + 1):
            replacement = int(generator.randint(length))
            data = self._load(replacement, epoch, index, attempt)
            if data is not None:
                logger.warning(f'Sample {index} could not be read; using sample {replacement} in its place.')
                return data
        raise RuntimeError(f'Sample {index} could not be read, and neither could any of {self.max_retries} '
                           f'replacements drawn for it. The dataset is likely unreadable rather than '
                           f'holding a few bad rows.')

    def _load(self, index: int, epoch: int, logical_index: int, attempt: int) -> Any:
        """The sample at ``index``, or None if it is unreadable or empty.

        Empty counts as unreadable: a batch position holding nothing is no more usable than one
        that threw.
        """
        try:
            with isolated_random_state(self.seed, epoch, int(logical_index), attempt):
                data = self.dataset[index]
        except Exception:  # noqa: BLE001
            logger.warning(f'Reading sample {index} failed.', exc_info=True)
            return None
        return data if data else None

    def __getitems__(self, indexes: Any) -> list:
        # torch's batched fetch calls this INSTEAD of __getitem__; forwarding to the wrapped
        # dataset would bypass the SampleIndex unwrap and the retry substitution.
        return [self[index] for index in indexes]

    def __getattr__(self, name: str) -> Any:
        # Anything else the caller reaches for belongs to the dataset being wrapped; `dataset` itself is
        # a real attribute, so this cannot recurse through it.
        return getattr(self.dataset, name)
