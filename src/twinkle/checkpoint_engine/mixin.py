# Copyright (c) ModelScope Contributors. All rights reserved.
import asyncio
import os
import threading
import uuid
from typing import List

from twinkle import Platform, get_logger, remote_function
from twinkle.checkpoint_engine.base import CheckpointEngine
from twinkle.perf import timed
from twinkle.utils.framework import Torch

logger = get_logger()


class CheckpointEngineMixin:

    _checkpoint_engine: CheckpointEngine = None
    _checkpoint_engines = None
    _checkpoint_engine_key = None
    _bucket_size: int = 3072 << 20  # 2 GB
    # Set by CheckpointEngineManager when the roles share a GPU; see set_checkpoint_engine_backend.
    _checkpoint_engine_backend: str = None
    # Per-channel HMAC keys, delivered by the manager over the (trusted) Ray control path.
    _checkpoint_engine_auth_keys = None

    @remote_function(dispatch='all', collect='first', lazy_collect=True)
    def checkpoint_transfer_capabilities(self) -> dict:
        """Domain facts only: the device this role runs on, and whether it supports direct
        in-process weight streaming. Where the answer EXECUTES is infra's channel -- with
        lazy collect the call answers with the plain dict only when it ran in the caller's
        process, and with a pending handle otherwise; the manager reads that shape for the
        co-execution gate, so no process or actor identity ever enters the declaration.
        """
        return {'direct_stream': True, 'device_type': Platform.get_platform().__name__}

    def _select_checkpoint_engine(self, backend: str, channel: str, auth_key: str = '') -> None:
        if not isinstance(channel, str) or not channel:
            raise ValueError(f'checkpoint channel must be a non-empty string, got {channel!r}.')
        # xccl is a first-class backend here, not just the XPU platform default: _get_or_create
        # below has an xccl branch, so refusing it in the explicit selector made the documented
        # `activate_checkpoint_engine(backend='xccl')` path a 422 while the platform-default
        # route reached the same engine.
        if backend not in {'ipc', 'nccl', 'hccl', 'xccl'}:
            raise ValueError(f'checkpoint backend must be ipc/nccl/hccl/xccl, got {backend!r}.')
        self._checkpoint_engine_backend = backend
        self._checkpoint_engine_key = (backend, channel)
        if auth_key:
            if self._checkpoint_engine_auth_keys is None:
                self._checkpoint_engine_auth_keys = {}
            self._checkpoint_engine_auth_keys[(backend, channel)] = auth_key
        engines = getattr(self, '_checkpoint_engines', None)
        self._checkpoint_engine = engines.get(self._checkpoint_engine_key) if engines else None

    @remote_function(dispatch='all', lazy_collect=False)
    def activate_checkpoint_engine(self, backend: str, channel: str = 'default', auth_key: str = '') -> str:
        """Select one persistent transport channel without discarding the other channels.

        ``auth_key`` signs the engine's control frames (IPC) over the unauthenticated socket path;
        it travels through the Ray control path, which the deployment already trusts.

        Returns an id of this object, fixed for its lifetime: the manager compares the ids it gets
        back to tell whether the set of receivers changed since it built the channel.
        """
        self._select_checkpoint_engine(backend, channel, auth_key)
        return self.__dict__.setdefault('_checkpoint_receiver_id', uuid.uuid4().hex)

    @remote_function(dispatch='all', lazy_collect=False)
    def set_checkpoint_engine_backend(self, backend: str):
        """Choose the default transport channel for backward-compatible callers."""
        self._select_checkpoint_engine(backend, 'default')

    def _resolve_bucket_size(self) -> int:
        """Transport bucket bytes; ``TWINKLE_CHECKPOINT_BUCKET_MB`` overrides the class default.

        The NCCL/HCCL/XCCL engines assert a single weight fits one bucket, so a model whose largest
        tensor exceeds the 3 GB default (e.g. a 9B fp32 embedding ≈ 4 GB) needs a larger bucket. The
        assertion tells the user to increase bucket_size; this env knob is how they do so.
        """
        env = os.environ.get('TWINKLE_CHECKPOINT_BUCKET_MB')
        if env:
            mb = int(env)
            if mb <= 0:
                raise ValueError(f'TWINKLE_CHECKPOINT_BUCKET_MB must be > 0, got {mb}')
            return mb << 20
        return self._bucket_size

    def _get_or_create_checkpoint_engine(self) -> 'CheckpointEngine':
        """Get or create the engine for the currently active transport channel."""
        backend = self._checkpoint_engine_backend
        if backend is None:
            # The platform picks its default transport (NCCL / HCCL / XCCL); the
            # string keys the persistent channel, the class resolves below.
            backend = Platform.get_platform().checkpoint_engine()[0].backend_name
        key = self._checkpoint_engine_key or (backend, 'default')
        engines = getattr(self, '_checkpoint_engines', None)
        if engines is None:
            engines = {}
            self._checkpoint_engines = engines
        engine = engines.get(key)
        if engine is None:
            bucket_size = self._resolve_bucket_size()
            if backend == 'ipc':
                # Colocated: the sampler is on this GPU, so weights are mapped, not broadcast. NCCL
                # is not an option here -- it refuses two ranks on one device. The channel reaches
                # the engine so the endpoint separates colocate managers sharing a GPU pair; the
                # bucket only passes when the class default was overridden or the env knob is set,
                # because the IPC default (512 MB) is deliberately smaller than this mixin's
                # NCCL-tuned 3 GB.
                from twinkle.checkpoint_engine import IPCCheckpointEngine
                overridden = (type(self)._bucket_size != CheckpointEngineMixin._bucket_size
                              or bool(os.environ.get('TWINKLE_CHECKPOINT_BUCKET_MB')))
                bucket = bucket_size if overridden else None
                auth_keys = self._checkpoint_engine_auth_keys or {}
                engine = IPCCheckpointEngine(bucket, channel=key[1], auth_key=auth_keys.get(key, ''))
            elif backend == 'nccl':
                from twinkle.checkpoint_engine import NCCLCheckpointEngine
                engine = NCCLCheckpointEngine(bucket_size)
            elif backend == 'xccl':
                from twinkle.checkpoint_engine import XCCLCheckpointEngine
                engine = XCCLCheckpointEngine(bucket_size)
            elif backend == 'hccl':
                from twinkle.checkpoint_engine import HCCLCheckpointEngine

                # Reusing HCCL communicator across sync steps avoids frequent
                # stream/channel allocation and reduces resource exhaustion risk.
                engine = HCCLCheckpointEngine(
                    bucket_size,
                    rebuild_group=False,
                )
            engines[key] = engine
        self._checkpoint_engine_key = key
        self._checkpoint_engine = engine
        return engine

    @remote_function(collect='first', lazy_collect=False)
    def prepare_checkpoint_engine(self, is_master):
        engine = self._get_or_create_checkpoint_engine()
        engine.is_master = is_master
        return engine.prepare()

    @remote_function(dispatch='slice', lazy_collect=True)
    def init_checkpoint_process_group(self, rank: int, world_size: int, master_metadata):
        """Initialize process group for weight synchronization."""
        if isinstance(rank, list):
            assert len(rank) == 1
            rank = rank[0]
        if isinstance(world_size, list):
            assert len(world_size) == 1
            world_size = world_size[0]
        if isinstance(master_metadata, list):
            assert len(master_metadata) == 1
            master_metadata = master_metadata[0]
        engine = self._get_or_create_checkpoint_engine()
        # The group init ends in a barrier broadcast, so a participant that never arrives leaves the
        # source blocked with nothing on the console to say who was missing. Record each arrival.
        logger.info(f'init_checkpoint_process_group: {type(self).__name__} rank={rank} '
                    f'world_size={world_size} engine={type(engine).__name__}')
        engine.init_process_group(
            rank=rank,
            world_size=world_size,
            master_metadata=master_metadata,
        )

    @remote_function(dispatch='all', lazy_collect=False)
    def finalize_checkpoint_engine(self):
        """Finalize the active engine while retaining a reusable communication group."""
        engine = self._get_or_create_checkpoint_engine()
        engine.finalize()

    @remote_function(dispatch='all', lazy_collect=False)
    def reset_checkpoint_engine(self, channel: str = 'default', backend: str = None):
        """Destroy selected persistent channels when their remote peer is retired."""
        engines = getattr(self, '_checkpoint_engines', None) or {}
        keys = [key for key in engines if key[1] == channel and (backend is None or key[0] == backend)]
        for key in keys:
            engines.pop(key).close()
        if self._checkpoint_engine_key in keys:
            self._checkpoint_engine = None
            self._checkpoint_engine_key = None
        if backend in (None, 'ipc'):
            (getattr(self, '_direct_vllm_senders', None) or {}).pop(channel, None)

    def _get_weight_generator(self, adapter_name=None, base_sync_done=False, merge_and_sync=False,
                              model_keys=None, **kwargs):
        """Yield (name, tensor) of the weights to broadcast to a receiver.

        Implemented by weight SENDERS (the training models). Declared here so a host
        missing it fails with this message, not a bare AttributeError at the send site.
        """
        raise NotImplementedError(
            f'{type(self).__name__} is not a weight sender: implement _get_weight_generator on the '
            'training-model class (see TransformersModel / MegatronModel).')

    def _get_local_weight_generator(self):
        """Yield (name, local_tensor) of this rank's shard, without cross-rank gathering.

        Serves paired EMA (``send_weights(local=True)``); the receiver holds the SAME
        shard layout (identical parallel_spec), so names and shapes match one-to-one.
        """
        raise NotImplementedError(
            f'{type(self).__name__} is not a weight sender: implement _get_local_weight_generator on the '
            'training-model class (see TransformersModel / MegatronModel).')

    def _get_local_state_dict(self):
        """Return {name: param} of this rank's local shard (EMA receiver side).

        Values are the live parameters (or param.data) that ``receive_weights_ema``
        blends in place; a received name missing from this dict raises KeyError.
        """
        raise NotImplementedError(
            f'{type(self).__name__} does not hold local weight shards: implement _get_local_state_dict '
            'on the class that receives EMA updates (see TransformersModel / MegatronModel).')

    def _get_local_ema_source_state(self):
        """Return {name: tensor} this rank's POLICY blends into the reference on the in-process EMA path.

        The names must be the bare reference's. The default is the raw local state, which holds
        for a plain policy; a policy that spells its tensors differently from a bare model (a PEFT
        model: ``base_model.model.`` prefix, adapter tensors) overrides this and yields the merged
        state instead, so blending cannot KeyError on the reference's first weight.
        """
        return self._get_local_state_dict()

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def direct_weight_sync_device(self):
        """Physical identity used to pair a colocated sender with a vLLM receiver."""
        platform = Platform.get_platform()
        if platform.device_prefix() not in ('cuda', 'npu') or platform.device_module() is None:
            return None
        return Platform.get_vllm_device_uuid(Torch.get_current_device())

    @remote_function(dispatch='all', lazy_collect=True)
    @timed
    def send_weights_to_vllm(self, targets, *, channel='default', auth_key='',
                             base_sync_done=False, merge_and_sync=True,
                             peft_config=None, model_keys=None):
        """Stream weights straight to vLLM, bypassing the sampler's data plane.

        Full transfers send merged weights; a LoRA-only sync (``base_sync_done`` with
        ``peft_config``) sends just the adapter. Every rank must consume the export
        generator, even those without a local receiver: FSDP/TP export can contain
        collectives across all training ranks.
        """
        import torch

        from twinkle.sampler.vllm_sampler.weight_transfer import VLLMWeightSender

        device = self.direct_weight_sync_device()
        target = next((row for row in targets if row['device_uuid'] == device), None)
        weights = self._get_weight_generator(
            base_sync_done=base_sync_done, merge_and_sync=merge_and_sync, model_keys=model_keys)
        if target is None:
            for _name, _tensor in weights:
                pass
            return
        senders = getattr(self, '_direct_vllm_senders', None)
        if senders is None:
            senders = self._direct_vllm_senders = {}
        sender = senders.setdefault(channel, VLLMWeightSender())
        transfer_device = torch.device(Platform.device_prefix(), Torch.get_current_device())

        # A Ray actor already has an asyncio loop. Keep the streaming exporter
        # and its bucket handshakes on a dedicated thread, as send_weights does.
        errors = []

        def send():
            try:
                # Accelerator device selection is thread-local, including on Ascend.
                Torch.set_device(transfer_device)
                asyncio.run(sender.update_weights(
                    weights, peft_config=peft_config, base_sync_done=base_sync_done,
                    zmq_handle=target['endpoint'], auth_key=auth_key, device=transfer_device,
                    direct_large_tensors=True))
            except BaseException as error:
                errors.append(error)

        thread = threading.Thread(target=send)
        thread.start()
        thread.join()
        if errors:
            raise errors[0]

    @staticmethod
    def _fingerprint_published(pairs, tag: str = ''):
        """Record each weight's exact fingerprint as it enters the transport, if the probe is on.

        Wrapping the stream here rather than inside an engine is what makes one record cover every
        transport: NCCL, IPC, HCCL and XPU engines all consume the generator this returns, so the
        published side of a reconciliation is instrumented once. Laziness is preserved -- the engine
        still pulls one tensor at a time and peak memory stays at one bucket.
        """
        from twinkle.checkpoint_engine.weight_keys import record_weight_fingerprint
        for seq, (name, tensor) in enumerate(pairs):
            record_weight_fingerprint('engine', 'send', seq, name, tensor, tag=tag)
            yield name, tensor

    @remote_function(dispatch='all', lazy_collect=True)
    def send_weights(
        self,
        adapter_name: str = None,
        base_sync_done: bool = False,
        merge_and_sync: bool = False,
        model_keys: List[str] = None,
        local: bool = False,
        **kwargs,
    ):
        engine = self._get_or_create_checkpoint_engine()
        if local:
            weight_generator = self._get_local_weight_generator()
        else:
            weight_generator = self._get_weight_generator(
                adapter_name=adapter_name,
                base_sync_done=base_sync_done,
                merge_and_sync=merge_and_sync,
                model_keys=model_keys,
                **kwargs,
            )
        weight_generator = self._fingerprint_published(
            weight_generator, tag=f'{type(engine).__name__}.rank{engine.rank}')

        # In local (paired EMA) mode every rank is a sender in its own 2-rank group.
        # In broadcast mode only engine rank 0 actually sends; others consume silently
        # (they still must iterate the generator for TP allgather collectives to complete).
        is_sender = local or (engine.rank is not None and engine.rank == 0)

        if not is_sender:
            for _name, _tensor in weight_generator:
                pass
            return

        # Run async send_weights in a dedicated event loop thread.
        # We cannot use the Ray worker's event loop because it may already
        # be occupied, and send_weights uses run_in_executor internally.
        async def _send():
            await engine.send_weights(weight_generator)

        result_container = {'error': None}

        def _run():
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    loop.run_until_complete(_send())
                finally:
                    loop.close()
            except Exception as e:
                result_container['error'] = e

        thread = threading.Thread(target=_run)
        thread.start()
        thread.join()

        if result_container['error'] is not None:
            raise result_container['error']

    @staticmethod
    def blend_ema(target, tensor, alpha: float) -> None:
        """Blend ``tensor`` into the live parameter ``target``: ``target = a*target + (1-a)*tensor``.

        A DTensor target keeps its placements: a full tensor (the paired-EMA stream) is wrapped
        Replicate on the target's mesh and redistributed to the target's own placements, so the
        slice geometry comes from the parameter itself; a source sharded like the target (the
        in-process EMA) is used as is. The tensor is staged onto the target's device first: it
        rode the transport the pair negotiated, which may be another device.
        """
        if hasattr(target, 'to_local'):  # DTensor
            if hasattr(tensor, 'to_local'):
                recv_local = tensor.to(target.to_local().device).to_local()
            else:
                from torch.distributed.tensor import DTensor, Replicate
                recv = tensor.to(target.to_local().device)
                recv_dt = DTensor.from_local(recv, target.device_mesh, [Replicate()] * len(target.placements),
                                             run_check=False)
                recv_local = recv_dt.redistribute(target.device_mesh, target.placements).to_local()
            target.to_local().mul_(alpha).add_(recv_local, alpha=1.0 - alpha)
        else:
            target.mul_(alpha).add_(tensor.to(target.device), alpha=1.0 - alpha)

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def prepare_ema_sender(self):
        """Prepare this rank's engine as master for a paired 2-rank EMA group.

        Returns this rank's MasterMetadata (unique TCPStore port) so the manager
        can relay it to the paired reference rank.
        """
        engine = self._get_or_create_checkpoint_engine()
        engine.is_master = True
        return engine.prepare()

    @remote_function(dispatch='all', lazy_collect=True)
    @timed
    def receive_weights_ema(self, alpha: float, **kwargs):
        """Receive policy weights via checkpoint-engine and apply EMA to local params.

        Streaming: processes one bucket at a time, so peak memory is one bucket
        (not the full model).  Each received (name, tensor) is matched to the entries of
        ``_get_local_state_dict`` -- the receiver's LIVE local parameters -- by name and blended
        in place, so the update reaches the model; a mismatch raises KeyError immediately.
        """
        engine = self._get_or_create_checkpoint_engine()
        local_state = self._get_local_state_dict()

        async def _receive_and_ema():
            async for name, tensor in engine.receive_weights():
                self.blend_ema(local_state[name], tensor, alpha)

        result_container = {'error': None}

        def _run():
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    loop.run_until_complete(_receive_and_ema())
                finally:
                    loop.close()
            except Exception as e:
                result_container['error'] = e

        thread = threading.Thread(target=_run)
        thread.start()
        thread.join()

        if result_container['error'] is not None:
            raise result_container['error']
