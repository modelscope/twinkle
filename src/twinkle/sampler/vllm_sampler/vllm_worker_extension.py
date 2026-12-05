# Copyright (c) ModelScope Contributors. All rights reserved.
"""vLLM Worker Extension for weight synchronization.

This module provides a Worker extension class that enables weight
synchronization from training to vLLM inference workers via collective_rpc.

The extension class is injected into vLLM workers via the `worker_extension_cls`
parameter and provides methods for:
- Direct weight loading via model.load_weights()
- LoRA adapter loading via add_lora()

Reference: verl's vLLMColocateWorkerExtension implementation.
"""
import ctypes
import gc
import os
import platform
import re
import signal
import torch
from contextlib import contextmanager
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from twinkle import get_logger
from twinkle.patch.vllm_weight_loader import streaming_weight_sync
from twinkle.utils import Platform
from twinkle.utils.framework import Torch
from twinkle.utils.zmq_utils import configure_zmq_socket, get_timeout_s_from_env

# This module is imported by vLLM inside every worker process; apply the platform's
# vLLM fixes there too (each worker imports vllm on its own).
Platform.apply_vllm_patch()

if TYPE_CHECKING:
    from twinkle.checkpoint_engine.delta.config import DeltaWorkerCapabilities, DeltaWorkerMetadata

logger = get_logger()


def set_death_signal():
    """Kill the current process when the parent process exits."""
    if platform.system() != 'Linux':
        return
    libc = ctypes.CDLL('libc.so.6')
    libc.prctl(1, signal.SIGKILL)
    if os.getppid() == 1:
        os.kill(os.getpid(), signal.SIGKILL)


def _cuda_visible_device(device: torch.device) -> str:
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible_devices is None:
        return str(device_index)
    selectors = [value.strip() for value in visible_devices.split(',')]
    if not 0 <= device_index < len(selectors) or not selectors[device_index] or selectors[device_index] == '-1':
        raise ValueError(f'Cannot map CUDA device {device_index} to CUDA_VISIBLE_DEVICES={visible_devices!r}')
    return selectors[device_index]


def _worker_node_address() -> str:
    """Use this process's initialization address; standalone engines discover their local interface."""
    address = os.environ.get('TWINKLE_NODE_IP')
    if address:
        return address
    if os.environ.get('WORKER_NAME'):
        raise RuntimeError('Distributed workers require TWINKLE_NODE_IP from their initialization context.')
    from twinkle.utils import find_node_ip
    return find_node_ip()


# Constants for the RL training LoRA adapter identity.
VLLM_LORA_INT_ID = 111
VLLM_LORA_NAME = 'twinkle_lora'
VLLM_LORA_PATH = 'twinkle_lora_path'


def _rebuild_ipc(handle, device_id: Optional[int] = None) -> torch.Tensor:
    """Rebuild an accelerator tensor from an IPC reducer handle."""
    func, args = handle
    list_args = list(args)
    if device_id is not None:
        list_args[6] = device_id
    return func(*list_args)


def _ipc_handle_signature(handle) -> Optional[tuple]:
    """Derive a stable signature for an accelerator IPC handle.

    ``reduce_tensor`` returns ``(func, args)`` where ``args`` contains the
    IPC storage handle bytes, storage size, ref-counter handle, etc.
    Two handles are equivalent (i.e. map the same device memory region) when
    these inner fields match. We hash only the parts that are picklable and
    comparable to avoid accidental mismatches due to local objects.
    """
    try:
        _, args = handle
    except Exception:
        return None
    sig = []
    for v in args:
        if isinstance(v, (bytes, bytearray)):
            sig.append(('bytes', bytes(v)))
        elif isinstance(v, (int, float, bool, str)) or v is None:
            sig.append(('scalar', v))
        else:
            try:
                sig.append(('repr', repr(v)))
            except Exception:
                return None
    return tuple(sig)


def _rebuild_shared_memory(name: str, size: int):
    """Rebuild tensor from shared memory.  Returns (tensor, shm)."""
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=name)
    tensor = torch.frombuffer(shm.buf[:size], dtype=torch.uint8)
    return tensor, shm


def _fc_weight_sum(model) -> float | None:
    """Sum of the draft head's ``fc.weight``; None when the draft architecture has no such head."""
    weight = next((p for n, p in model.named_parameters() if n.endswith('fc.weight')), None)
    return float(weight.float().sum()) if weight is not None else None


class TwinkleWorkerExtension:
    """Extension class for vLLM workers to support weight synchronization.

    Mixed into vLLM's Worker class via ``worker_extension_cls``.  Methods
    are called from the vLLMSampler Ray actor through
    ``AsyncLLM.collective_rpc()``.

    Usage:
        worker_extension_cls="twinkle.sampler.vllm_sampler.vllm_worker_extension.TwinkleWorkerExtension"
    """

    def __new__(cls, *args, **kwargs):
        from twinkle.patch.vllm_lora_weights import VLLMLoraWeights
        set_death_signal()
        VLLMLoraWeights()(None)
        config = getattr(kwargs.get('vllm_config'), 'weight_transfer_config', None)
        if getattr(config, 'backend', None) == 'twinkle_delta_ipc':
            from .delta.transfer_engine import register_twinkle_delta_weight_transfer_engine
            register_twinkle_delta_weight_transfer_engine()
        elif getattr(config, 'backend', None) == 'twinkle_delta_hccl':
            from .delta.transfer_engine import register_twinkle_delta_hccl_weight_transfer_engine
            register_twinkle_delta_hccl_weight_transfer_engine()

        return super().__new__(cls)

    def validate_delta_worker(self) -> 'DeltaWorkerCapabilities':
        from .delta.transfer_engine import TwinkleDeltaIPCWeightTransferEngine, is_moe_model
        engine = getattr(self, 'weight_transfer_engine', None)
        if not isinstance(engine, TwinkleDeltaIPCWeightTransferEngine):
            raise RuntimeError("Delta sync requires engine_args['weight_transfer_config'] when constructing the "
                               "sampler: {'backend': 'twinkle_delta_ipc'} on CUDA or "
                               "{'backend': 'twinkle_delta_hccl'} on Ascend NPU")
        engine._validate_configuration()
        if is_moe_model(engine.model_config.hf_config):
            raise ValueError('Twinkle FSDP delta export does not yet implement backend-specific MoE HF conversion')
        return {'tp': self.model_runner.parallel_config.tensor_parallel_size, 'device': engine.device.type}

    def delta_ipc_endpoint(self):
        if not hasattr(self, '_delta_ipc_endpoint'):
            import uuid
            self._delta_ipc_endpoint = f'ipc:///tmp/twinkle-delta-{uuid.uuid4().hex}.sock'
        return self._delta_ipc_endpoint

    def delta_receiver_metadata(self) -> 'DeltaWorkerMetadata':
        return {
            'node_ip': _worker_node_address(),
            'device_uuid': str(torch.cuda.get_device_properties(self.device).uuid),
            'cuda_visible_device': _cuda_visible_device(self.device),
            'zmq_handle': self.delta_ipc_endpoint(),
        }

    def _delta_update_info_for_this_worker(self, update_info: List[Dict]) -> Dict:
        """Pick this worker's entry from a per-worker ``update_info`` list.

        Same indexing as vLLM's GPU ``Worker.update_weights``: ``data_parallel_index * world_size + rank``
        (a list indexed by global worker rank across data-parallel replicas). vllm-ascend's
        ``NPUWorker.update_weights`` only accepts a dict, so the entry is selected here instead of relying
        on the worker class to do it.
        """
        parallel_config = getattr(getattr(self, 'vllm_config', None), 'parallel_config', None)
        dp_index = int(getattr(parallel_config, 'data_parallel_index', 0) or 0)
        world_size = int(getattr(parallel_config, 'world_size', 1) or 1)
        index = dp_index * world_size + int(getattr(self, 'rank', 0) or 0)
        if index >= len(update_info):
            raise ValueError(f'delta update_info has {len(update_info)} entries but this worker needs entry {index}')
        return update_info[index]

    def update_twinkle_delta_weights(self, update_info: Optional[List[Dict]] = None):
        """Run one delta weight-update session.

        ``None``: CUDA IPC path, this worker's local zmq endpoint is used. A list of per-worker dicts
        (HCCL path, e.g. ``[{'group_rank': 1}, {'group_rank': 2}]``): this worker's own entry is passed to
        ``update_weights`` as a plain dict, so it works on both the GPU and the vllm-ascend worker.
        """
        if update_info is None:
            self.update_weights({'zmq_handle': self.delta_ipc_endpoint()})
        else:
            self.update_weights(self._delta_update_info_for_this_worker(update_info))

    def shutdown_delta_weight_transfer(self) -> None:
        """Release the delta engine's transport channel (HCCL SUB + communicator); no-op for other engines."""
        from .delta.transfer_engine import TwinkleDeltaIPCWeightTransferEngine
        engine = getattr(self, 'weight_transfer_engine', None)
        if isinstance(engine, TwinkleDeltaIPCWeightTransferEngine):
            engine.shutdown()

    def monkey_patch_model(self):
        from twinkle.patch.vllm_moe_loader import VLLMMoEWeights
        VLLMMoEWeights()(self.model_runner.model)

    # -----------------------------------------------------------------
    # Public API — called via collective_rpc from VLLMEngine
    # -----------------------------------------------------------------

    def weight_sync_metadata(self):
        """One endpoint per physical worker, cached across full-weight publications."""
        if getattr(self, '_weight_sync_target', None) is None:
            import uuid
            device = getattr(self, 'device', None) or torch.device(Torch.get_device(self.local_rank))
            self._weight_sync_target = {
                'device_uuid': Platform.get_vllm_device_uuid(device.index),
                'endpoint': f'ipc:///tmp/twinkle-direct-{uuid.uuid4().hex}.sock',
            }
        return self._weight_sync_target

    def update_weights_direct(self, targets, auth_key='', base_sync_done=False, peft_config=None):
        target = next(row for row in targets
                      if row['device_uuid'] == self.weight_sync_metadata()['device_uuid'])
        return self.update_weights_from_ipc(
            peft_config=peft_config, zmq_handle=target['endpoint'], auth_key=auth_key,
            base_sync_done=base_sync_done, independent=True,
            use_shm=not Platform.get_platform().supports_device_ipc())

    @streaming_weight_sync()
    def update_weights_from_ipc(
        self,
        peft_config: Optional[Dict] = None,
        base_sync_done: bool = False,
        use_shm: bool = False,
        zmq_handle: Optional[str] = None,
        auth_key: str = '',
        independent: bool = False,
    ) -> None:
        """Receive one complete bucketed sync, including expert layout restoration."""
        with self._reload_moe_weights(peft_config, base_sync_done):
            self._receive_weights_from_ipc(
                peft_config=peft_config, base_sync_done=base_sync_done, use_shm=use_shm,
                zmq_handle=zmq_handle, auth_key=auth_key, independent=independent)

    def _receive_weights_from_ipc(
        self,
        peft_config,
        base_sync_done,
        use_shm,
        zmq_handle,
        auth_key,
        independent,
    ) -> None:
        """Receive and load weights via ZMQ + device IPC/SHM.

        Called via ``collective_rpc("update_weights_from_ipc", ...)`` from
        :meth:`VLLMEngine.update_weights`.  The VLLMEngine sends weights
        in buckets over a ZMQ REQ/REP channel backed by device IPC
        (accelerator tensors) or shared memory (CPU tensors).

        In the shared-bucket path, only TP rank 0 communicates with the VLLMEngine over
        ZMQ.  It broadcasts the IPC handle and bucket metadata to other
        ranks via ``torch.distributed``, so every rank can read the shared
        buffer and call ``load_weights`` for its own TP shard. ``independent=True``
        instead connects each worker to its own colocated sender.

        Args:
            peft_config: If provided with base_sync_done, loads as LoRA.
            base_sync_done: If True and peft_config, replaces existing LoRA.
            use_shm: If True, use shared memory instead of device IPC.
            zmq_handle: Optional ZMQ IPC endpoint. If None, uses _get_zmq_handle().
        """
        import torch.distributed as dist
        import zmq

        from twinkle.checkpoint_engine.zmq_auth import recv_auth_pyobj

        if self.device is None:
            # fix: In some worker paths, omitting local_rank can pick the wrong device / trigger get_device arg issues.
            # fix: Pass local_rank when available so each worker binds to the expected local device.
            local_rank = getattr(self, 'local_rank', None)
            device_str = Torch.get_device(local_rank)
            logger.info(f'vLLM worker bind device: local_rank={local_rank}, device={device_str}')
            self.device = torch.device(device_str)

        # Detect TP rank — vLLM sets self.rank on each worker.
        tp_rank = getattr(self, 'rank', 0)
        tp_size = 1
        try:
            tp_size = self.model_runner.parallel_config.tensor_parallel_size
        except Exception:
            pass

        # Per-worker direct senders use local IPC and need no TP control collectives.
        if independent:
            tp_size = 1
        is_driver = independent or (tp_rank == 0)
        # Shared TP receivers also finish loading and barrier before acknowledging reuse.
        borrow_bucket = (not use_shm and not (peft_config and base_sync_done)
                         and getattr(self, '_quant_reload_state', None) is None
                         and not getattr(self, '_moe_reload_active', False))

        if tp_size > 1:
            # Use vLLM's built-in TP cpu group for object broadcasts.
            from vllm.distributed import get_tp_group
            tp_coord = get_tp_group()
            cpu_group = tp_coord.cpu_group
            broadcast_src = tp_coord.ranks[0]  # global rank of TP rank 0
        else:
            cpu_group = None
            broadcast_src = 0

        def _broadcast_obj(obj):
            """Broadcast a picklable object from TP rank 0 to all TP ranks."""
            obj_list = [obj]
            dist.broadcast_object_list(obj_list, src=broadcast_src, group=cpu_group)
            return obj_list[0]

        # ── Step 1: Establish ZMQ connection (driver only) ──
        socket = None
        zmq_timeout_s = get_timeout_s_from_env('TWINKLE_VLLM_IPC_TIMEOUT_S', 300)
        endpoint = zmq_handle or self._get_zmq_handle()
        try:
            if is_driver:
                if not hasattr(self, '_zmq_ctx') or self._zmq_ctx is None:
                    self._zmq_ctx = zmq.Context()
                socket = self._zmq_ctx.socket(zmq.REP)
                configure_zmq_socket(socket, timeout_ms=zmq_timeout_s * 1000, linger=0)
                socket.connect(endpoint)

            # ── Step 2: Receive and broadcast IPC/SHM handle ──
            buffer, shm = None, None

            if not use_shm:
                # Register the platform's tensor reducer before recv_pyobj() unpickles
                # its callable (e.g. torch_npu registers the NPU reducer).
                Platform.get_platform().ensure_ipc_reducer()

            if is_driver:
                try:
                    comm_metadata = recv_auth_pyobj(socket, auth_key)
                except zmq.error.Again as e:
                    raise RuntimeError(f'IPC timeout ({zmq_timeout_s}s) waiting handle on {endpoint}') from e
            else:
                comm_metadata = None

            if tp_size > 1:
                comm_metadata = _broadcast_obj(comm_metadata)

            if isinstance(comm_metadata, dict) and comm_metadata.get('empty') is True:
                if is_driver:
                    socket.send(b'')
                    socket.close()
                return

            if not use_shm:
                handle = comm_metadata
                # All TP ranks rebuild the IPC buffer from the same handle.
                # Device IPC allows any process on the same node to map the memory.
                # Reuse a cached buffer across syncs when the sender reuses the
                # same IPC handle: this avoids creating a fresh device IPC mapping
                # per sync, which the driver releases lazily and is the root
                # cause of the apparent GPU memory growth under frequent syncs.
                handle_signature = _ipc_handle_signature(handle)
                cached_buffer = getattr(self, '_twinkle_ipc_buffer', None)
                cached_signature = getattr(self, '_twinkle_ipc_handle_signature', None)
                if cached_buffer is not None and cached_signature == handle_signature:
                    buffer = cached_buffer
                else:
                    # Drop the previous mapping before creating a new one so the
                    # driver can reclaim the old shared memory region.
                    if cached_buffer is not None:
                        self._twinkle_ipc_buffer = None
                        self._twinkle_ipc_handle_signature = None
                        del cached_buffer
                        gc.collect()
                        Torch.ipc_collect()
                    buffer = _rebuild_ipc(handle, self.device.index)
                    self._twinkle_ipc_buffer = buffer
                    self._twinkle_ipc_handle_signature = handle_signature
            else:
                from multiprocessing import shared_memory
                buffer, shm = _rebuild_shared_memory(
                    comm_metadata['name'],
                    comm_metadata['size'],
                )

            if is_driver:
                socket.send(b'')  # Ready

            # ── Step 3: Receive and process weight buckets ──
            partial_tensors: dict = {}
            lora_bucket_accum: list[tuple[str, torch.Tensor]] = []
            lora_mode = bool(peft_config and base_sync_done)
            while True:
                # Only the driver receives bucket metadata from VLLMEngine.
                if is_driver:
                    try:
                        metadata = recv_auth_pyobj(socket, auth_key)
                    except zmq.error.Again as e:
                        raise RuntimeError(
                            f'IPC timeout ({zmq_timeout_s}s) waiting bucket metadata on {endpoint}') from e
                else:
                    metadata = None

                if tp_size > 1:
                    metadata = _broadcast_obj(metadata)

                weights = []
                bucket_meta = metadata.get('bucket_meta', [])
                if isinstance(bucket_meta, dict):
                    entries = list(bucket_meta.values())
                else:
                    entries = list(bucket_meta)

                # Drop old slice refs before creating new views into shared memory.
                raw_u8 = None
                cpu_u8 = None
                tensor = None
                assembled = None
                state = None
                for meta in entries:
                    name = meta['name']
                    dtype = meta['dtype']
                    shape = meta['shape']
                    shape = shape if isinstance(shape, torch.Size) else torch.Size(shape)
                    if meta.get('handle') is not None:
                        tensor = _rebuild_ipc(meta['handle'], self.device.index)
                        if getattr(self, '_moe_reload_active', False):
                            # Layerwise loaders may retain this tensor across buckets.
                            tensor = tensor.clone()
                        weights.append((name, tensor))
                        continue
                    offset = int(meta['offset'])
                    full_size = int(dtype.itemsize * shape.numel())
                    nbytes = int(meta.get('nbytes', full_size))
                    chunk_offset = int(meta.get('chunk_offset', 0))
                    total_nbytes = int(meta.get('total_nbytes', full_size))

                    raw_u8 = buffer[offset:offset + nbytes]

                    if nbytes == total_nbytes and chunk_offset == 0:
                        if use_shm:
                            cpu_u8 = raw_u8.clone()
                            tensor = cpu_u8.view(dtype=dtype).view(shape)
                        else:
                            tensor = raw_u8.view(dtype=dtype).view(shape)
                            if not borrow_bucket:
                                try:
                                    tensor = tensor.clone()
                                except torch.OutOfMemoryError:
                                    logger.warning(f'cloning received weight {name!r} ({full_size} bytes) '
                                                   'ran out of device memory; staging it on the CPU instead, '
                                                   'which makes this sync slower.')
                                    tensor = tensor.to('cpu', copy=True)
                        weights.append((name, tensor))
                        continue

                    state = partial_tensors.get(name)
                    if state is None:
                        # Colocated low-headroom sync: the full-tensor assembly buffer can exceed the
                        # free GPU memory left after the trainer + engine weights (defect117). Fall back
                        # to CPU so the receive completes instead of crashing the EngineCore; the bucket
                        # copy_ below already crosses devices, and _load_weights stages onto the target.
                        try:
                            assembly = torch.empty(total_nbytes, dtype=torch.uint8, device=buffer.device)
                        except torch.OutOfMemoryError:
                            logger.warning(f'the {total_nbytes}-byte assembly buffer for received weight {name!r} '
                                           'does not fit in free device memory; assembling it on the CPU instead, '
                                           'which makes this sync slower.')
                            assembly = torch.empty(total_nbytes, dtype=torch.uint8, device='cpu')
                        state = {
                            'buffer': assembly,
                            'dtype': dtype,
                            'shape': shape,
                            'total': total_nbytes,
                            'received': 0,
                        }
                        partial_tensors[name] = state
                    else:
                        if state['total'] != total_nbytes or state['dtype'] != dtype or state['shape'] != shape:
                            raise RuntimeError(
                                f'Inconsistent chunk metadata for {name}: '
                                f'expected(total={state["total"]}, dtype={state["dtype"]}, shape={state["shape"]}), '
                                f'got(total={total_nbytes}, dtype={dtype}, shape={shape})')

                    if nbytes > 0:
                        state['buffer'][chunk_offset:chunk_offset + nbytes].copy_(raw_u8)
                    state['received'] += nbytes

                    if state['received'] > state['total']:
                        raise RuntimeError(
                            f'Chunk overrun for {name}: received={state["received"]}, total={state["total"]}')

                    if state['received'] == state['total']:
                        assembled = state['buffer'].view(dtype=state['dtype']).view(state['shape'])
                        if use_shm:
                            tensor = assembled
                        elif borrow_bucket:
                            tensor = assembled
                        else:
                            try:
                                tensor = assembled.clone()
                            except torch.OutOfMemoryError:
                                logger.warning(f'cloning assembled weight {name!r} ({state["total"]} bytes) '
                                               'ran out of device memory; staging it on the CPU instead, '
                                               'which makes this sync slower.')
                                tensor = assembled.to('cpu', copy=True)
                        weights.append((name, tensor))
                        del partial_tensors[name]

                if borrow_bucket:
                    # The sender may overwrite its bucket as soon as it gets the ACK.
                    # Finish loading views (including asynchronous copies) BEFORE that ACK.
                    self._load_weights(weights, peft_config=peft_config, base_sync_done=base_sync_done)

                # Wait for this worker's own clones out of the shared buffer. Pass the device
                # explicitly: TP workers inherit the actor's LOCAL_RANK, so the default would
                # point at the wrong card.
                Torch.synchronize(self.device)
                if borrow_bucket:
                    # Keep direct IPC mappings alive until queued device copies finish.
                    weights.clear()
                    tensor = assembled = raw_u8 = state = None

                # Every rank must finish reading before the driver acks: the ack lets the
                # sender overwrite the buffer with the next bucket.
                if tp_size > 1:
                    dist.barrier(group=cpu_group)

                if is_driver:
                    socket.send(b'')

                if lora_mode:
                    lora_bucket_accum.extend(weights)
                elif not borrow_bucket:
                    self._load_weights(weights, peft_config=peft_config, base_sync_done=base_sync_done)
                    if independent:
                        # Quantized loaders may enqueue reads of direct IPC tensors.
                        # Keep those mappings alive until their reads have completed.
                        Torch.synchronize(self.device)
                del weights

                if metadata['is_last']:
                    if partial_tensors:
                        pending = ', '.join(sorted(partial_tensors.keys())[:8])
                        raise RuntimeError(
                            f'Incomplete chunked weights at stream end: pending {len(partial_tensors)} ({pending})')
                    if lora_mode:
                        self._load_weights(
                            lora_bucket_accum,
                            peft_config=peft_config,
                            base_sync_done=base_sync_done,
                        )
                        if independent:
                            Torch.synchronize(self.device)
                    break

            partial_tensors.clear()
            lora_bucket_accum.clear()
            metadata = None
            raw_u8 = None
            cpu_u8 = None
            tensor = None
            assembled = None
            state = None
        finally:
            # Close the REP socket on EVERY exit (timeout/metadata raises and the
            # empty-sync return included): a leaked open socket makes a later GC of
            # the cached context block forever in __del__ -> destroy -> term().
            if is_driver and socket is not None:
                socket.close()
        del buffer
        if shm is not None:
            try:
                shm.close()
            except BufferError:
                # Best effort: some temporary views may still be held by runtime internals.
                gc.collect()
                try:
                    shm.close()
                except BufferError as e:
                    logger.warning(f'SharedMemory close skipped due to exported pointers: {e}')
            del shm
        if not independent and not borrow_bucket:
            gc.collect()
            Torch.empty_cache()
        Torch.ipc_collect()

    def load_synced_weights(
        self,
        weights: Dict[str, torch.Tensor],
        peft_config: Optional[Dict] = None,
        base_sync_done: bool = False,
    ) -> None:
        """Load weights received from the checkpoint engine.

        Called via ``collective_rpc("load_synced_weights", kwargs=...)``
        from :meth:`VLLMEngine.update_weights`.

        Two modes:
        - **Base model** (``base_sync_done=False``):
          Strips PEFT prefixes and loads via ``model.load_weights()``.
        - **LoRA adapter** (``base_sync_done=True`` + ``peft_config``):
          Converts names to vLLM LoRA format and loads via ``add_lora()``.

        Args:
            weights: Dict mapping weight names to tensors.
            peft_config: PEFT config dict for LoRA adapter loading.
            base_sync_done: If True with peft_config, load as LoRA adapter.
        """
        if self.device is None:
            # fix: Keep device resolution consistent with update_weights_from_ipc to avoid path divergence.
            self.device = torch.device(Torch.get_device(getattr(self, 'local_rank', None)))

        weight_list = list(weights.items())
        with self._reload_moe_weights(peft_config, base_sync_done):
            self._load_weights(weight_list, peft_config=peft_config, base_sync_done=base_sync_done)

        gc.collect()
        Torch.empty_cache()

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    @contextmanager
    def _reload_moe_weights(self, peft_config, base_sync_done):
        """Reload Ascend experts in checkpoint layout, then restore their live kernel storage."""
        device = getattr(self, 'device', None)
        device_type = device.type if device is not None else Platform.device_prefix()
        if (device_type != 'npu' or (peft_config and base_sync_done)
                or getattr(self, '_quant_reload_state', None) is not None):
            yield
            return

        # Ascend transposes even unquantized experts after the initial load. Feeding HF
        # tensors directly to those parameters makes the TP loader slice the wrong axes.
        experts = [module for module in self.model_runner.model.modules()
                   if 'w13_weight' in module._parameters and 'w2_weight' in module._parameters]
        if not experts:
            yield
            return

        from vllm.config import set_current_vllm_config
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
        from vllm.model_executor.model_loader.reload import finalize_layerwise_reload, initialize_layerwise_reload

        experts = [module for module in experts
                   if isinstance(getattr(module, 'quant_method', None), UnquantizedFusedMoEMethod)]
        self._moe_reload_active = bool(experts)
        try:
            with set_current_vllm_config(self.model_runner.vllm_config):
                for module in experts:
                    initialize_layerwise_reload(module)
                yield
                for module in experts:
                    finalize_layerwise_reload(module, self.model_runner.model_config)
                if experts:
                    Torch.synchronize(self.device)
        finally:
            self._moe_reload_active = False

    @staticmethod
    def _convert_peft_to_vllm_lora_name(name: str) -> str:
        """Convert PEFT LoRA weight name to vLLM format.

        PEFT names look like:
            base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight
        vLLM expects:
            base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight

        Only the adapter-name segment (e.g. ``.default.``) between
        ``lora_A``/``lora_B`` and ``weight`` needs to be removed.
        """
        name = re.sub(r'\.lora_A\.[^.]+\.', '.lora_A.', name)
        name = re.sub(r'\.lora_B\.[^.]+\.', '.lora_B.', name)
        return name

    # Stacked parameter mapping matching vLLM Qwen2 model:
    # (stacked_param_name, source_shard_name, shard_id)
    def _load_weights(
        self,
        weights: List[Tuple[str, torch.Tensor]],
        peft_config: Optional[Dict],
        base_sync_done: bool,
    ) -> None:
        """Load a batch of weights into vLLM.

        Two modes:

        * **LoRA mode** (``peft_config`` set and ``base_sync_done=True``):
          loads weights as a tensor-based LoRA adapter via ``add_lora()``.
        * **Base model mode** (all other cases): delegates to
          ``model.load_weights()`` which handles stacked-parameter merging
          (q/k/v → qkv, gate/up → gate_up) and prefix mapping internally.

        Weight names are expected to arrive **already normalised** by the
        sender (``TransformersModel.send_weights`` /
        ``MegatronModel.send_weights``), so no name transformation is done
        here.
        """
        # The last point before these tensors become vLLM's own weights. Every transport (device IPC,
        # shared memory, chunked reassembly) and every call site (borrowed bucket, cloned bucket, LoRA
        # accumulation, the collective_rpc path) funnels through here, so one record covers them all.
        # Tagged with this worker's rank because each TP worker loads its own shard. Recorded before
        # the LoRA name conversion below so the names pair with the sender's.
        from twinkle.checkpoint_engine.weight_keys import record_weight_fingerprint
        for _seq, (_name, _tensor) in enumerate(weights):
            record_weight_fingerprint('vllm_worker', 'recv', _seq, _name, _tensor,
                                      tag=f'rank{getattr(self, "local_rank", 0)}')

        if peft_config and base_sync_done:
            from twinkle.patch.vllm_lora_weights import TensorLoRARequest, infer_is_3d_lora_weight

            converted = {self._convert_peft_to_vllm_lora_name(n): t for n, t in weights}
            is_3d_lora_weight = infer_is_3d_lora_weight(peft_config=peft_config, lora_tensors=converted)
            lora_request = TensorLoRARequest(
                lora_name=VLLM_LORA_NAME,
                lora_int_id=VLLM_LORA_INT_ID,
                lora_path=VLLM_LORA_PATH,
                peft_config=peft_config,
                lora_tensors=converted,
                load_inplace=True,
                is_3d_lora_weight=is_3d_lora_weight,
            )
            self.add_lora(lora_request)
        else:
            # Base model mode — weights arrive in canonical HF format
            converted = [(n, t) for n, t in weights
                         if 'lora_A' not in n and 'lora_B' not in n and 'lora_embedding' not in n]

            if not converted:
                return

            # vLLM's LoRA MoE wrapper (FusedMoEWithLoRA) exposes no load_weights, so the
            # model-level AutoWeightsLoader cannot resolve expert tensors against it.
            # Dispatch that slice straight to the wrapped runner's fused/per-expert loader.
            remaining = self._load_lora_wrapped_moe_experts(converted)
            self.model_runner.model.load_weights(remaining)
            self._load_drafter_weights(converted)
            self._repack_derived_weights(self.model_runner.model)
            logger.info(f'Loaded {len(converted)} base weights')

    def _load_lora_wrapped_moe_experts(self, weights: List[Tuple[str, torch.Tensor]]) -> List[Tuple[str, torch.Tensor]]:
        """Load expert tensors of LoRA-wrapped MoE layers via the wrapped runner.

        vLLM 0.27.1 wraps ``experts`` as ``FusedMoEWithLoRA`` when ``enable_lora`` is on.
        The wrapper has no ``load_weights``, so ``AutoWeightsLoader`` recurses into its
        children and rejects every expert name (fused HF ``experts.gate_up_proj`` /
        ``experts.down_proj`` 3-D tensors from transformers>=5 fused-MoE checkpoints, or
        per-expert ``experts.{i}.gate_proj.weight`` from Megatron) with ValueError — the
        only child is ``base_layer``. The wrapped ``MoERunner`` DOES carry the proper
        loader (``RoutedExperts.load_weights``: fused-3D orientation, per-expert mapping,
        TP/EP sharding), so route the expert slice of the stream to it directly.

        ``routed_experts.lora_base_layer_prefix`` ('base_layer.', set by the wrapper)
        targets the legacy full-checkpoint-name mapping; in this runner-relative dispatch
        it would bake 'base_layer.' into the resolved param attribute and break the
        getattr lookup, so it is cleared for the load and restored afterwards.

        Returns the weights NOT consumed here (everything outside the wrapped experts),
        which continue through the normal model-level loader. Non-LoRA engines and
        non-MoE models are untouched (no wrapped modules -> identity).
        """
        try:
            from vllm.lora.layers.fused_moe import FusedMoEWithLoRA
        except ImportError:
            return weights
        wrapped = {
            name: module
            for name, module in self.model_runner.model.named_modules()
            if isinstance(module, FusedMoEWithLoRA)
        }
        if not wrapped:
            return weights
        groups: Dict[str, List[Tuple[str, torch.Tensor]]] = {}
        remaining: List[Tuple[str, torch.Tensor]] = []
        for name, tensor in weights:
            for prefix in wrapped:
                if name.startswith(prefix + '.'):
                    groups.setdefault(prefix, []).append((name[len(prefix) + 1:], tensor))
                    break
            else:
                remaining.append((name, tensor))
        for prefix, items in groups.items():
            routed_experts = wrapped[prefix].base_layer.routed_experts
            saved_prefix = routed_experts.lora_base_layer_prefix
            routed_experts.lora_base_layer_prefix = ''
            try:
                list(wrapped[prefix].base_layer.load_weights(items))
            finally:
                routed_experts.lora_base_layer_prefix = saved_prefix
        return remaining

    @staticmethod
    def _repack_derived_weights(root: torch.nn.Module) -> int:
        """Recompute parameters that a backend derives from a *source* weight at load time.

        ``load_weights`` only writes the tensors the training side sends; whatever the model
        computed from them during ``process_weights_after_loading`` keeps the values it saw when
        the model was built. On Ascend that is not a rounding detail: vllm-ascend's GDN kernel
        reads ``conv1d.ascend_conv1d_weight``, a kernel-layout copy of ``conv1d.weight`` that only
        a repack refreshes ("Register the packed weight and repack it after every source load" --
        ``vllm_ascend/ops/gdn.py``), and its own repack is wired to ``process_weights_after_loading``.
        A full-sync therefore leaves every hybrid layer convolving with its initial random weights
        while all other tensors match the trainer bit for bit. CUDA models expose no such hook, so
        the walk finds nothing there and costs one pass over ``modules()``.

        Two passes, on purpose. The hook is backend-private and optional, so a backend that renames
        or drops it would be repaired silently by the second pass, which keys off the packed
        *parameter* (``refresh_derived_weights``, already used by the delta path) and validates the
        layout instead of silently skipping modules it does not recognise. Neither pass hides a
        failure: a sync that cannot repack must fail, because the alternative is a rollout that
        looks healthy and emits garbage.
        """
        from twinkle.sampler.vllm_sampler.delta.weight_update_utils import refresh_derived_weights

        repacked = 0
        for module in root.modules():
            pack = getattr(module, '_pack_conv_weights', None)
            if not callable(pack):
                continue
            # Deliberately unguarded: a hook that raises leaves the kernel reading its build-time
            # copy, and only this exception can tell the trainer the sync did not take effect.
            pack()
            repacked += 1
        refreshed = refresh_derived_weights(root)
        if repacked or refreshed:
            logger.info(f'Repacked derived weights for {max(repacked, refreshed)} modules')
        return max(repacked, refreshed)

    def _drafter_model(self):
        """The speculative-decoding draft model, or None when there is no weight-bearing drafter.

        vLLM keeps the drafter as a *separate* ``nn.Module`` (``EagleProposer.model`` and friends,
        built by its own ``get_model()``), and the target model's ``load_weights`` deliberately skips
        the MTP / draft keys -- ``deepseek_v2`` bails out on ``get_spec_layer_idx_from_weight_name``,
        ``qwen3_next`` on a ``mtp.`` prefix. So MTP weights arrive, are dropped by the target, and the
        drafter is never touched by anything vLLM exposes: there is no ``update_weights`` for it.
        Left alone, an RL run keeps rolling out with the draft head it started with, and the
        acceptance rate quietly decays as the target moves away from it.

        n-gram and suffix-decoding proposers have no model at all; those return None legitimately.
        """
        # The v2 runner (vLLM >= 0.29) keeps the proposer on ``speculator``; older releases use
        # ``drafter``. Reading only ``drafter`` made this handoff a silent no-op on 0.33.
        drafter = getattr(self.model_runner, 'drafter', None)
        if drafter is None:
            drafter = getattr(self.model_runner, 'speculator', None)
        if drafter is None:
            return None
        model = getattr(drafter, 'model', None)
        if model is None or not hasattr(model, 'load_weights'):
            if not getattr(self, '_warned_drafter_unsyncable', False):
                self._warned_drafter_unsyncable = True
                logger.warning(f'Speculative decoding is enabled with {type(drafter).__name__}, which exposes no '
                               'loadable model, so its draft weights will NOT follow the trained model. This is '
                               'expected for n-gram/suffix proposers and a bug for any model-based one.')
            return None
        return model

    @classmethod
    def feed_drafter(cls, drafter_model, weights: list[tuple[str, torch.Tensor]]) -> None:
        """The drafter handoff, shared by the plain and the quantized loader: the drafter keeps only what
        it owns from ``weights``, then gets the same post-load hooks as the main model."""
        if drafter_model is None:
            return
        drafter_model.load_weights(weights)
        cls._repack_derived_weights(drafter_model)

    def _load_drafter_weights(self, weights: list[tuple[str, torch.Tensor]]) -> None:
        """Feed the same weight stream to the drafter, which keeps only what it owns.

        The whole stream is handed over (not a filtered subset) because the key -> draft-parameter
        mapping belongs to the drafter: ``Qwen3NextMTP`` rewrites ``mtp.`` to ``model.``,
        ``DeepSeekMTP`` filters by spec-layer index, and both also need the shared embedding under
        main-model names.

        Logged because a name mismatch here is invisible: vLLM's target loader drops the draft keys
        silently, so the draft would keep its launch-time head until the acceptance rate collapses.
        """
        drafter_model = self._drafter_model()
        if drafter_model is None:
            return
        mtp_tensors = [name for name, _ in weights if 'mtp.' in name]
        has_head = any(name.endswith('fc.weight') for name, _ in weights)
        before = _fc_weight_sum(drafter_model) if has_head else None
        self.feed_drafter(drafter_model, weights)
        after = None
        if has_head:
            # ``load_weights`` only queues its copies; without draining them this reads the old values.
            Torch.synchronize(self.device)
            after = _fc_weight_sum(drafter_model)
        # One call per bucket: most buckets carry no MTP tensors, so keep those off the info level.
        log = logger.info if (mtp_tensors or has_head) else logger.debug
        detail = f', fc.weight {before:.4f} -> {after:.4f}' if after is not None else ''
        log(f'Drafter sync: {len(mtp_tensors)} MTP tensors{detail}')

    def get_state_keys(self):
        """Return internal parameter names; each loader adapts its own input names."""
        keys = list(self.model_runner.model.state_dict().keys())
        drafter_model = self._drafter_model()
        if drafter_model is not None:
            # The union, because callers use these keys to decide how to *name* what they send
            # (e.g. whether a LoRA base layer keeps its ``.base_layer`` suffix). Reporting only the
            # target's keys would make those decisions wrong for every MTP weight.
            keys.extend(drafter_model.state_dict().keys())
        return keys

    def _get_zmq_handle(self) -> str:
        """Get ZMQ handle for IPC communication."""
        if not hasattr(self, '_device_uuid') or not self._device_uuid:
            # fix: Always use platform fallback to avoid worker-side crashes when NPU get_device_uuid is unimplemented.
            self._device_uuid = Platform.get_vllm_device_uuid(self.device.index)
        return f'ipc:///tmp/twinkle-ipc-{self._device_uuid}.sock'
