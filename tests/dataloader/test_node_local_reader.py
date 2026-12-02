# Copyright (c) ModelScope Contributors. All rights reserved.
"""DataLoader(node_local_reader=True): one reader per node scatters each local rank's share (gloo, CPU)."""
import os
import shutil
import socket
import tempfile
import unittest
from unittest import mock

import json


def _free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _reader_worker(rank, world, local_world, port, mode, out_dir, n_rows, drop_last=False, passes=1):
    import numpy as np
    import torch.distributed as dist
    from torch.utils.data import IterableDataset

    from twinkle import DeviceMesh
    from twinkle.dataloader import DataLoader

    os.environ.update({'RANK': str(rank), 'WORLD_SIZE': str(world), 'LOCAL_WORLD_SIZE': str(local_world),
                       'LOCAL_RANK': str(rank % local_world), 'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': str(port)})
    dist.init_process_group('gloo', rank=rank, world_size=world)

    class Rows(IterableDataset):

        def __iter__(self):
            for i in range(n_rows):
                yield {'id': i}

    import twinkle
    mesh = DeviceMesh(device_type='cpu', mesh=np.arange(world), mesh_dim_names=('dp', ))
    twinkle.initialize(mode='local', nproc_per_node=local_world, global_device_mesh=mesh)
    loader = DataLoader(Rows(), batch_size=8, device_mesh=mesh, node_local_reader=(mode == 'node'),
                        collate_fn=lambda rows: [r['id'] for r in rows], num_workers=0, drop_last=drop_last)
    batches = []
    for _ in range(passes):
        batches.append([batch for batch in loader])
        # end-of-pass bookkeeping must match the per-rank path: next epoch, offset reset
        batches.append({'epoch': loader._epoch, 'consumed_in_pass': loader._consumed_in_pass})
    if passes == 1:
        batches = batches[0]
    with open(os.path.join(out_dir, f'{mode}-{rank}.json'), 'w') as f:
        json.dump(batches, f)
    dist.barrier()
    dist.destroy_process_group()


class TestNodeLocalReader(unittest.TestCase):

    def _run(self, mode, world, local_world, n_rows, drop_last=False, passes=1):
        import torch.multiprocessing as mp
        out = tempfile.mkdtemp()
        try:
            mp.spawn(_reader_worker, args=(world, local_world, _free_port(), mode, out, n_rows, drop_last, passes),
                     nprocs=world, join=True)
            return [json.load(open(os.path.join(out, f'{mode}-{r}.json'))) for r in range(world)]
        finally:
            shutil.rmtree(out)

    def test_same_batches_as_per_rank_reading(self):
        for world, local_world in [(2, 2), (4, 2)]:  # one node, and two "nodes" of two ranks
            per_rank = self._run('rank', world, local_world, n_rows=43)
            node = self._run('node', world, local_world, n_rows=43)
            self.assertEqual(node, per_rank, f'world={world} local_world={local_world}')
            self.assertEqual(len({len(b) for b in node}), 1)  # every rank sees the same number of batches
            ids = sorted(i for batches in node for batch in batches for i in batch)
            self.assertEqual(len(ids), len(set(ids)))  # no row delivered twice

    def test_drop_last_and_epochs_match_per_rank_reading(self):
        # 43 rows at width 8 leave a 3-row tail: drop_last drops it on both paths; a second pass must
        # advance the epoch and restart the in-pass offset exactly like the per-rank path
        per_rank = self._run('rank', 2, 2, n_rows=43, drop_last=True, passes=2)
        node = self._run('node', 2, 2, n_rows=43, drop_last=True, passes=2)
        self.assertEqual(node, per_rank)
        self.assertEqual(node[0][1], {'epoch': 1, 'consumed_in_pass': 0})
        self.assertEqual(node[0][3], {'epoch': 2, 'consumed_in_pass': 0})
        self.assertEqual(sum(len(b) for b in node[0][0]) + sum(len(b) for b in node[1][0]), 40)  # tail dropped

    def test_disabled_by_env(self):
        loader = mock.MagicMock()
        from twinkle.dataloader.dataloader import DataLoader
        with mock.patch.dict(os.environ, {'TWINKLE_STREAMING_NODE_READER': '0', 'LOCAL_WORLD_SIZE': '8'}):
            loader.node_local_reader = True
            self.assertFalse(DataLoader._node_reader_active.__wrapped__(loader)
                             if hasattr(DataLoader._node_reader_active, '__wrapped__')
                             else DataLoader._node_reader_active(loader))


if __name__ == '__main__':
    unittest.main()
