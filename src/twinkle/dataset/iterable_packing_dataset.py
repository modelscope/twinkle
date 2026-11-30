# Copyright (c) ModelScope Contributors. All rights reserved.
import multiprocessing as mp
import numpy as np
import os
from typing import Type, TypeVar, Union

from twinkle.infra import remote_class, remote_function
from twinkle.perf import timed
from twinkle.template import Template
from .base import DatasetMeta
from .iterable_dataset import IterableDataset
from .packing_dataset import PackingDataset

_T = TypeVar('_T')


def stop_queue_workers(workers, in_queue, out_queue, new_queue) -> tuple:
    """Signal, join and reap children that block on ``in_queue.get()``; return fresh queues.

    Without this the children outlive their owner as orphaned daemons (and unreaped zombies) for
    as long as the parent process lives. One sentinel per worker lets it finish the rows already
    queued and exit; a worker that does not exit in time is terminated, then killed, and always
    joined so it is reaped. ``new_queue`` builds the replacement ``(in_queue, out_queue)``: a
    terminated worker may leave sentinels/rows behind that would poison the next pass.
    """
    for _ in workers:
        in_queue.put((None, None))
    for worker in workers:
        worker.join(timeout=5)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)
        if worker.is_alive():
            worker.kill()
            worker.join()
    for q in (in_queue, out_queue):
        # cancel first: a feeder still flushing into a pipe nobody reads must never be
        # joined at interpreter exit (it would hang the whole process).
        q.cancel_join_thread()
        q.close()
    return new_queue(), new_queue()


@remote_class(execute='first')
class IterablePackingDataset(IterableDataset):
    """An iterable packing dataset wrapper, this will use binpacking to pack the iterable dataset
        rows to minimum number of batches, whose lengths are almost `max_length`

    Args:
        dataset_meta: The dataset meta
        packing_interval: Packing within `packing_interval` rows
        packing_num_proc: The number of processes to use for packing
        cyclic: cyclic packing will start from the beginning if the dataset has ended, default `False`
    """

    def __init__(self,
                 dataset_meta: DatasetMeta = None,
                 packing_interval: int = 128,
                 packing_num_proc: int = 1,
                 cyclic: bool = False,
                 **kwargs):
        os.environ['TOKENIZERS_PARALLELISM'] = 'true'
        self.packing_num_proc = packing_num_proc
        if dataset_meta is not None:
            kwargs['streaming'] = True
        super().__init__(dataset_meta, **kwargs)
        self.packed_idx = []
        self.packed_length = []
        self.packing_interval = packing_interval
        self._in_queue = mp.Queue()
        self._out_queue = mp.Queue()
        self.workers = []
        self.cyclic = cyclic
        self._packed_called = False

    @remote_function()
    def set_template(self, template_cls: Union[Type[Template], str, Template], **kwargs):
        super().set_template(template_cls, **kwargs)
        assert self.template.truncation_strategy != 'split', ('Iterable packing does not support '
                                                              'truncation_strategy==`split`')

    @remote_function()
    @timed
    def pack_dataset(self):
        """Call to start packing dataset"""
        self._packed_called = True
        self._start_workers()

    def _start_workers(self):
        for _ in range(self.packing_num_proc):
            worker = mp.Process(target=self._processor, daemon=True)
            worker.start()
            self.workers.append(worker)

    def _stop_workers(self):
        """Signal, join and reap the packing children (see ``stop_queue_workers``)."""
        workers, self.workers = self.workers, []
        if workers:
            self._in_queue, self._out_queue = stop_queue_workers(workers, self._in_queue, self._out_queue, mp.Queue)

    def close(self):
        """Stop and reap the packing workers; iterating afterwards starts a fresh set."""
        self._stop_workers()

    def __del__(self):
        # Best-effort backstop for a dataset that was packed but never iterated to the end.
        try:
            self._stop_workers()
        except Exception:
            pass

    def _processor(self):
        while True:
            i, data = self._in_queue.get()
            if i is None:  # sentinel from _stop_workers: finish, don't block on the queue forever
                return
            try:
                encoded = self.template.batch_encode([data])
                data = encoded[0] if encoded else None
            except BaseException as exc:
                # Propagate instead of letting the daemon die with the error swallowed: the parent
                # blocks on _out_queue.get() forever and the whole run hangs with no error output.
                self._out_queue.put((i, exc))
                return
            self._out_queue.put((i, data))

    def _put_data_in_queue(self, iterator) -> int:
        for i in range(self.packing_interval):
            try:
                data = next(iterator)
            except StopIteration:
                return i
            self._in_queue.put((i, data))
        return i + 1

    def _fetch_data_out_queue(self, last_res, num_samples):
        res = [None] * num_samples
        for _ in range(num_samples):
            i, data = self._out_queue.get()
            if isinstance(data, BaseException):
                raise RuntimeError('A packing worker failed to encode a sample') from data
            if not data:
                continue
            res[i] = (data, len(data['input_ids']))
        res = [data for data in res if data]
        last_res += res
        return last_res

    def _write_through_iter(self, iterable):
        """Yields from iterable, meanwhile, save it to disk if needed.
        Saving is needed when you are using several datasets at a time.
        """
        if not self.cyclic:
            for row in iterable:
                self._write_through(row)
                yield row
            return
        else:
            first_pass = True
            while True:
                empty = True
                for row in iterable:
                    empty = False
                    if first_pass:
                        self._write_through(row)
                    yield row
                if empty:
                    return
                first_pass = False

    @remote_function()
    def __iter__(self):
        assert self.template is not None, 'Set template first to do packing.'
        assert self._packed_called, 'Call `pack_dataset()` first before index the sample.'
        try:
            next(iter(self.dataset))
        except StopIteration:
            self._stop_workers()
            return

        # A previous pass reaped its workers at exhaustion (or close()); start a fresh set so
        # the dataset stays re-iterable (e.g. several epochs over the same streaming source).
        if not any(worker.is_alive() for worker in self.workers):
            self.workers = []
            self._start_workers()
        try:
            iterator = self._write_through_iter(self.dataset)
            data = []
            max_length = self.template.max_length or 2048
            while True:
                num_samples = self._put_data_in_queue(iterator)
                finished = num_samples != self.packing_interval
                data = self._fetch_data_out_queue(data, num_samples)
                sequences, data = PackingDataset._calculate_matched_group(data, max_length, is_finished=finished)
                res = []
                for rows in sequences:
                    output = {}
                    # rows: [({'input_ids': [0,1,2,...]}, length), ({'input_ids': [0,1,2,...]}, length)]
                    for key in rows[0][0]:
                        output[key] = [r[0][key] for r in rows]
                        if isinstance(rows[0][0][key],
                                      (list, np.ndarray)) and isinstance(rows[0][0][key][0], (int, float, np.number)):
                            output[key] = [v for lst in output[key] for v in lst]
                    res.append(output)
                yield from res
                if finished:
                    break
        finally:
            # Exhaustion, an early break (generator close) or a worker failure must all reap the
            # children -- they block on queue.get() and would otherwise leak for the whole session.
            self._stop_workers()
