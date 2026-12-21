# Copyright (c) ModelScope Contributors. All rights reserved.
"""vLLM worker extension for weight synchronization via collective_rpc (direct ``load_weights`` and
LoRA ``add_lora``), injected through ``worker_extension_cls``.
Reference: verl's vLLMColocateWorkerExtension implementation."""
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
    """Derive a stable signature for an accelerator IPC handle: two handles map the same device
    memory region when their inner fields match; only picklable/comparable parts are hashed."""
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
    """Extension mixed into vLLM's Worker via ``worker_extension_cls``; methods are called from the
    vLLMSampler Ray actor through ``AsyncLLM.collective_rpc()``."""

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
        """Pick this worker's entry from a per-worker ``update_info`` list, indexed by
        ``data_parallel_index * world_size + rank`` (vllm-ascend's worker only accepts a dict)."""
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

    # Public API — called via collective_rpc from VLLMEngine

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
        target = next(row for row in targets if row['device_uuid'] == self.weight_sync_metadata()['device_uuid'])
        return self.update_weights_from_ipc(
            peft_config=peft_config,
            zmq_handle=target['endpoint'],
            auth_key=auth_key,
            base_sync_done=base_sync_done,
            independent=True,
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
                peft_config=peft_config,
                base_sync_done=base_sync_done,
                use_shm=use_shm,
                zmq_handle=zmq_handle,
                auth_key=auth_key,
                independent=independent)

    def _ipc_map_device(self, handle) -> Optional[int]:
        """The device to map an IPC handle onto, or None to keep the exporter's.

        CUDA IPC needs P2P between the two devices; a PCIe-only host has none, so mapping onto the
        receiver fails with cudaErrorPeerAccessUnsupported. Copies then stage through the host.
        """
        index = self.device.index
        # The bucket protocol also passes a sentinel marker where a handle would go.
        args = handle[1] if isinstance(handle, tuple) and len(handle) == 2 else ()
        source = args[6] if len(args) > 6 else None
        if (self.device.type == 'cuda' and isinstance(source, int) and source != index
                and not torch.cuda.can_device_access_peer(index, source)):
            return None
        return index

    def _receive_weights_from_ipc(
        self,
        peft_config,
        base_sync_done,
        use_shm,
        zmq_handle,
        auth_key,
        independent,
    ) -> None:
        """Receive and load weights via ZMQ + device IPC/SHM, in buckets.

        In the shared-bucket path only TP rank 0 talks to the sender; it broadcasts the IPC handle and
        bucket metadata to the other ranks, which load their own TP shard. ``independent=True`` instead
        connects each worker to its own colocated sender.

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
            # Pass local_rank when available so each worker binds to the expected local device.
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
                # All TP ranks rebuild the IPC buffer from the same handle. Reuse the cached buffer
                # when the sender reuses the handle: fresh per-sync mappings grow GPU memory.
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
                    buffer = _rebuild_ipc(handle, self._ipc_map_device(handle))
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
                        tensor = _rebuild_ipc(meta['handle'], self._ipc_map_device(meta['handle']))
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
                        # Colocated low-headroom sync: the assembly buffer may exceed free GPU memory;
                        # fall back to CPU so the receive completes (the copy_ below crosses devices).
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

                # Wait for this worker's own clones out of the shared buffer; pass the device explicitly
                # (TP workers inherit the actor's LOCAL_RANK, so the default would point at the wrong card).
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
            # Close the REP socket on EVERY exit: a leaked open socket makes a later GC of the
            # cached context block forever in __del__ -> destroy -> term().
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
        """Load weights received from the checkpoint engine: base model via ``model.load_weights()``,
        or LoRA (``base_sync_done=True`` + ``peft_config``) via ``add_lora()``.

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

    # Internal helpers

    @contextmanager
    def _reload_moe_weights(self, peft_config, base_sync_done):
        """Reload fused MoE experts in checkpoint layout, then restore their live kernel storage."""
        if (peft_config and base_sync_done) or getattr(self, '_quant_reload_state', None) is not None:
            yield
            return

        # process_weights_after_loading rewrites the expert layout after the initial load (Ascend
        # transposes, FlashInfer permutes into its block layout in place), so feeding HF tensors
        # directly to those parameters writes them into the wrong layout.
        experts = [
            module for module in self.model_runner.model.modules()
            if 'w13_weight' in module._parameters and 'w2_weight' in module._parameters
        ]
        if not experts:
            yield
            return

        from vllm.config import set_current_vllm_config
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
        from vllm.model_executor.model_loader.reload import finalize_layerwise_reload, initialize_layerwise_reload

        experts = [
            module for module in experts
            if isinstance(getattr(module, 'quant_method', None), UnquantizedFusedMoEMethod)
        ]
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
        """Convert PEFT LoRA weight names to vLLM format: remove the adapter-name segment
        (e.g. ``.default.``) between ``lora_A``/``lora_B`` and ``weight``."""
        name = re.sub(r'\.lora_A\.[^.]+\.', '.lora_A.', name)
        name = re.sub(r'\.lora_B\.[^.]+\.', '.lora_B.', name)
        return name

    def _load_weights(
        self,
        weights: List[Tuple[str, torch.Tensor]],
        peft_config: Optional[Dict],
        base_sync_done: bool,
    ) -> None:
        """Load a batch of weights into vLLM: LoRA mode (``peft_config`` + ``base_sync_done=True``)
        via ``add_lora()``, otherwise ``model.load_weights()`` (which handles stacked-parameter
        merging and prefix mapping). Names must arrive already normalised by the sender.
        """
        # The last point before these tensors become vLLM's own weights: every transport and call
        # site funnels through here. Recorded before the LoRA name conversion, tagged with the rank.
        from twinkle.checkpoint_engine.weight_keys import record_weight_fingerprint
        for _seq, (_name, _tensor) in enumerate(weights):
            record_weight_fingerprint(
                'vllm_worker', 'recv', _seq, _name, _tensor, tag=f'rank{getattr(self, "local_rank", 0)}')

        if peft_config and base_sync_done:
            from twinkle.patch.vllm_lora_weights import make_tensor_lora_request

            converted = {self._convert_peft_to_vllm_lora_name(n): t for n, t in weights}
            lora_request = make_tensor_lora_request(
                lora_name=VLLM_LORA_NAME,
                lora_int_id=VLLM_LORA_INT_ID,
                lora_path=VLLM_LORA_PATH,
                peft_config=peft_config,
                lora_tensors=converted,
                load_inplace=True,
            )
            if not getattr(self.__class__, '_lora_names_logged', False):
                self.__class__._lora_names_logged = True
                logger.info('vLLM LoRA request: n=%d target_modules=%s sample=%s', len(converted),
                            peft_config.get('target_modules'),
                            list(converted)[:2])
            added = self.add_lora(lora_request)
            if added is False:
                logger.error('vLLM rejected LoRA adapter (%d tensors)', len(converted))
            else:
                logger.info('vLLM loaded LoRA adapter (%d tensors)', len(converted))
        else:
            # Base model mode — weights arrive in canonical HF format
            converted = [(n, t) for n, t in weights
                         if 'lora_A' not in n and 'lora_B' not in n and 'lora_embedding' not in n]

            if not converted:
                return

            # FusedMoEWithLoRA exposes no load_weights, so dispatch the expert slice straight to
            # the wrapped runner's fused/per-expert loader.
            remaining = self._load_lora_wrapped_moe_experts(converted)
            try:
                self.model_runner.model.load_weights(remaining)
            except Exception:
                # A refit whose per-tensor layout disagrees with the engine fails inside a batch
                # load, where the traceback names neither the tensor nor the shapes. Replay one
                # tensor at a time so the console carries the exact key the loader rejected.
                self._probe_weight_load(converted)
                raise
            self._load_drafter_weights(converted)
            self._repack_derived_weights(self.model_runner.model)
            logger.debug(f'Loaded {len(converted)} base weights')

    def _probe_weight_load(self, weights: List[Tuple[str, torch.Tensor]]) -> None:
        """Replay the refit stream one tensor at a time and log the first key the engine rejects."""
        for name, tensor in weights:
            try:
                self.model_runner.model.load_weights([(name, tensor)])
            except Exception as exc:
                logger.error('refit load rejected %s shape=%s dtype=%s: %s', name, tuple(tensor.shape), tensor.dtype,
                             exc)
                return

    def _load_lora_wrapped_moe_experts(self, weights: List[Tuple[str, torch.Tensor]]) -> List[Tuple[str, torch.Tensor]]:
        """Load expert tensors of LoRA-wrapped MoE layers via the wrapped runner (the wrapper has no
        ``load_weights``). ``lora_base_layer_prefix`` is cleared for the load and restored afterwards,
        or it would break the runner-relative getattr lookup. Returns the weights NOT consumed here;
        non-LoRA engines and non-MoE models pass through untouched."""
        try:
            from vllm.lora.layers.fused_moe import FusedMoEWithLoRA
        except ImportError:
            return weights
        wrapped = {
            name: module
            for name, module in self.model_runner.model.named_modules() if isinstance(module, FusedMoEWithLoRA)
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
        """Recompute parameters that a backend derives from a *source* weight at load time (e.g.
        vllm-ascend's packed conv1d copy), which ``load_weights`` alone does not refresh.

        Two passes: the backend-private ``_pack_conv_weights`` hook, then ``refresh_derived_weights``
        keyed off the packed parameter. A sync that cannot repack must fail, not roll out garbage.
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

        The drafter is a separate ``nn.Module`` and the target's ``load_weights`` skips draft keys,
        so it must be fed explicitly. n-gram/suffix proposers have no model and return None.
        """
        # The v2 runner keeps the proposer on ``speculator``; older releases use ``drafter``.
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

        The whole stream is handed over (not a filtered subset): the key -> draft-parameter mapping
        belongs to the drafter. Logged because a name mismatch here would otherwise be invisible.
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
            # The union: callers use these keys to decide how to name what they send, so reporting
            # only the target's keys would be wrong for every MTP weight.
            keys.extend(drafter_model.state_dict().keys())
        return keys

    def _get_zmq_handle(self) -> str:
        """Get ZMQ handle for IPC communication."""
        if not hasattr(self, '_device_uuid') or not self._device_uuid:
            # fix: Always use platform fallback to avoid worker-side crashes when NPU get_device_uuid is unimplemented.
            self._device_uuid = Platform.get_vllm_device_uuid(self.device.index)
        return f'ipc:///tmp/twinkle-ipc-{self._device_uuid}.sock'
