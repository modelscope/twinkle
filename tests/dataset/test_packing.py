# Copyright (c) ModelScope Contributors. All rights reserved.
"""Test dataset packing: normal packing, iterable packing (cyclic=True/False)"""
import os
import pytest
from pathlib import Path

try:
    import binpacking  # noqa: F401
    HAS_BINPACKING = True
except ImportError:
    HAS_BINPACKING = False

from twinkle.data_format import Message
from twinkle.dataset import DatasetMeta, IterablePackingDataset, PackingDataset

TEST_DATA_DIR = Path(__file__).parent / 'test_data'
SKIP_MODEL_DOWNLOAD = os.getenv('SKIP_MODEL_DOWNLOAD', 'false').lower() == 'true'


def convert_to_messages(examples):
    """Batched map function: receives dict of lists, returns dict of lists."""
    texts = examples.get('text', None) or examples.get('question', None) or examples.get('title', [])
    messages_batch = []
    for text in texts:
        text = text or ''
        messages_batch.append([Message(role='user', content=str(text)), Message(role='assistant', content='Response')])
    return {'messages': messages_batch}


@pytest.mark.skipif(not HAS_BINPACKING, reason='binpacking not installed')
@pytest.mark.skipif(SKIP_MODEL_DOWNLOAD, reason='Skipping tests that require model download')
class TestPackingDataset:
    """Normal packing"""

    def test_packing_dataset_basic(self):
        """encode -> pack_dataset -> index packed samples"""
        csv_path = str(TEST_DATA_DIR / 'test.csv')
        dataset = PackingDataset(dataset_meta=DatasetMeta(dataset_id=csv_path), packing_num_proc=1)
        dataset.map(convert_to_messages)
        dataset.set_template('Template', model_id='ms://Qwen/Qwen2.5-0.5B-Instruct', max_length=64)
        dataset.encode(batched=True, load_from_cache_file=False)
        dataset.pack_dataset()

        assert len(dataset) >= 1
        sample = dataset[0]
        assert 'input_ids' in sample
        assert len(sample['input_ids']) > 0
        assert len(sample['input_ids']) <= 64  # Each pack <= max_length


@pytest.mark.skipif(not HAS_BINPACKING, reason='binpacking not installed')
@pytest.mark.skipif(SKIP_MODEL_DOWNLOAD, reason='Skipping tests that require model download')
class TestIterablePackingDataset:
    """Iterable packing (cyclic=True/False)"""

    def _iter_take(self, dataset, n: int):
        items = []
        for i, item in enumerate(dataset):
            items.append(item)
            if i >= n - 1:
                break
        return items

    def test_iterable_packing_cyclic_false(self):
        """cyclic=False: stop when dataset exhausted"""
        jsonl_path = str(TEST_DATA_DIR / 'packing_messages.jsonl')
        dataset = IterablePackingDataset(
            dataset_meta=DatasetMeta(dataset_id=jsonl_path),
            packing_interval=8,
            cyclic=False,
            packing_num_proc=1,
        )
        dataset.set_template('Template', model_id='ms://Qwen/Qwen2.5-0.5B-Instruct', max_length=64)
        dataset.pack_dataset()

        items = self._iter_take(dataset, 4)
        assert len(items) >= 1
        assert 'input_ids' in items[0]

    def test_iterable_packing_cyclic_true(self):
        """cyclic=True: cycle from start when exhausted, can yield more than original count"""
        jsonl_path = str(TEST_DATA_DIR / 'packing_messages.jsonl')
        dataset = IterablePackingDataset(
            dataset_meta=DatasetMeta(dataset_id=jsonl_path),
            packing_interval=4,
            cyclic=True,
            packing_num_proc=1,
        )
        dataset.set_template('Template', model_id='ms://Qwen/Qwen2.5-0.5B-Instruct', max_length=64)
        dataset.pack_dataset()

        items = self._iter_take(dataset, 6)
        assert len(items) >= 1
        assert 'input_ids' in items[0]

    def _make_dataset(self, num_proc=2, cyclic=False):
        jsonl_path = str(TEST_DATA_DIR / 'packing_messages.jsonl')
        dataset = IterablePackingDataset(
            dataset_meta=DatasetMeta(dataset_id=jsonl_path),
            packing_interval=8,
            cyclic=cyclic,
            packing_num_proc=num_proc,
        )
        dataset.set_template('Template', model_id='ms://Qwen/Qwen2.5-0.5B-Instruct', max_length=64)
        dataset.pack_dataset()
        return dataset

    def _assert_reaped(self, workers):
        """P4: every packing child must be signalled, joined and reaped -- no live orphan,
        no unreaped zombie. The workers block on queue.get(); before the lifecycle fix they
        stayed alive (py-spy caught them 16 minutes after their test ended)."""
        assert workers, 'pack_dataset must have started workers'
        for worker in workers:
            worker.join(timeout=30)
            assert not worker.is_alive(), f'packing child {worker.pid} leaked (still alive)'
            assert worker.exitcode is not None, f'packing child {worker.pid} was never reaped'

    def test_iterable_packing_workers_reaped_after_drain(self):
        """Draining the dataset to exhaustion reaps every packing child."""
        dataset = self._make_dataset(num_proc=2)
        workers = list(dataset.workers)
        assert all(worker.is_alive() for worker in workers)
        items = []
        for item in dataset:  # not list(dataset): __len__ is NotImplementedError on iterables
            items.append(item)
        assert len(items) >= 1
        self._assert_reaped(workers)

    def test_iterable_packing_workers_reaped_after_early_break(self):
        """Breaking out of iteration early (generator close) reaps every packing child."""
        import gc
        dataset = self._make_dataset(num_proc=2)
        workers = list(dataset.workers)
        for _ in dataset:
            break
        gc.collect()  # drop the suspended generator -> its finally reaps the children
        self._assert_reaped(workers)

    def test_iterable_packing_close_reaps_workers_and_stays_iterable(self):
        """close() reaps the children; a later pass starts a fresh set and still packs."""
        dataset = self._make_dataset(num_proc=2)
        workers = list(dataset.workers)
        dataset.close()
        self._assert_reaped(workers)
        iterator = iter(dataset)
        item = next(iterator)
        assert 'input_ids' in item
        fresh = list(dataset.workers)
        assert fresh and all(worker.is_alive() for worker in fresh)
        iterator.close()
        self._assert_reaped(fresh)
