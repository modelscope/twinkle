# Copyright (c) ModelScope Contributors. All rights reserved.
import os
from datetime import timedelta
from typing import Any, Dict, Literal, Mapping, Optional

from twinkle import DeviceMesh
from twinkle.model.state_dict_utils import collect_local_state, key_belongs_to_adapter
from twinkle.utils import get_logger
from .base import (TransformerStrategyBase, enable_moe_unused_param_sync, fsdp_pretrained_load_context,
                   resolve_frozen_towers, settle_frozen_tower)

logger = get_logger()


class AccelerateStrategy(TransformerStrategyBase):
    """A training strategy that uses `accelerate` to wrap models.

    Args:
        device_mesh: The model device mesh.
        mixed_precision: The mixed precision type.
        ddp_config: Any ddp config passed into accelerate.
        fsdp_config: Any fsdp config passed into accelerate.
    """

    def __init__(
        self,
        device_mesh: Optional[DeviceMesh] = None,
        mixed_precision: Literal['no', 'fp8', 'fp16', 'bf16'] = 'bf16',
        ddp_config: Dict[str, Any] = None,
        fsdp_config: Dict[str, Any] = None,
        memory_efficient_init: bool = False,
    ):
        from accelerate import Accelerator
        from accelerate.utils import InitProcessGroupKwargs

        self.device_mesh = device_mesh
        self.mixed_precision = mixed_precision
        self._memory_efficient_init = memory_efficient_init
        # Tensor parallelism state: transformers does the sharding at load time (see init_kwargs);
        # here we only record the degree and reject unsupported mesh shapes.
        self._tp_size = device_mesh.get_dim_size('tp') if (device_mesh is not None and device_mesh.has_dim('tp')) else 1
        self._tp_enabled = self._tp_size > 1
        if self._tp_enabled:
            self._validate_tp_device_mesh(device_mesh)
        parallelism_config = self._parallelism_config_from_device_mesh(device_mesh)
        # Frozen-tower paths the caller passes for the non-FSDP2 settle in wrap_model (FSDP2 reads the plugin).
        self._frozen_tower_paths = [p for p in (fsdp_config or {}).get('ignored_modules', []) if isinstance(p, str)]
        fsdp_plugin = self._fsdp_config_from_device_mesh(device_mesh, fsdp_config, memory_efficient_init)

        kwargs_handlers = [
            InitProcessGroupKwargs(
                timeout=timedelta(seconds=int(os.environ.get('TWINKLE_DIST_TIMEOUT_SECONDS', '7200'))))
        ]
        if ddp_config is not None:
            from accelerate import DistributedDataParallelKwargs
            ddp_config = DistributedDataParallelKwargs(**ddp_config)
            kwargs_handlers.append(ddp_config)

        self.accelerator = Accelerator(
            parallelism_config=parallelism_config,
            mixed_precision=mixed_precision,
            fsdp_plugin=fsdp_plugin,
            kwargs_handlers=kwargs_handlers,
        )

    def pretrained_load_context(self):
        return fsdp_pretrained_load_context(self._memory_efficient_init and self.device_mesh is not None)

    def adjust_gradient_checkpointing_kwargs(self, kwargs):
        # Match v4's trainer default: plain DDP needs non-reentrant checkpointing (reentrant + DDP marks
        # a variable ready twice); FSDP and single-process runs keep the transformers default.
        if (kwargs and 'use_reentrant' in kwargs) or self._get_fsdp_plugin() is not None \
                or self.accelerator.num_processes <= 1:
            return kwargs
        return {**(kwargs or {}), 'use_reentrant': False}

    def uses_dtensor_sharding(self) -> bool:
        return True

    def init_kwargs(self) -> Dict[str, Any]:
        """Extra kwargs the model construction call needs for this strategy.

        For TP, transformers shards the model at load time; accelerate only checks it was already
        sharded. Hand transformers accelerate's own device mesh so sharded and replicated params
        share one mesh (otherwise forward fails with a cross-mesh DTensor error).
        """
        if not self._tp_enabled:
            return {}
        load_kwargs = self._tp_load_config(self._tp_size)
        device_mesh = self.accelerator.torch_device_mesh
        if device_mesh is not None:
            load_kwargs['device_mesh'] = device_mesh
        return load_kwargs

    @staticmethod
    def _tp_load_config(tp_size: int) -> Dict[str, Any]:
        """Version-adaptive native-TP entry for `from_pretrained`.

        transformers >=5.16 shards via `DistributedConfig(tp_size=...)`; <=5.12 via `tp_plan="auto"`
        plus `tp_size`. Tell them apart by whether `DistributedConfig` carries a `tp_size` field.
        """
        try:
            from transformers.distributed import DistributedConfig
            if 'tp_size' in getattr(DistributedConfig, '__dataclass_fields__', {}):
                return {'distributed_config': DistributedConfig(tp_size=tp_size)}
        except ImportError:
            pass
        return {'tp_plan': 'auto', 'tp_size': tp_size}

    @staticmethod
    def _validate_tp_device_mesh(device_mesh) -> None:
        """Fail fast on TP mesh shapes this integration does not yet support: pure TP only
        (``tp_size == world_size``); a TP mesh must not carry any other non-trivial dimension."""
        offending = {}
        for name in (device_mesh.mesh_dim_names or ()):
            if name == 'tp':
                continue
            if device_mesh.get_dim_size(name) > 1:
                offending[name] = device_mesh.get_dim_size(name)
        if offending:
            raise ValueError('Tensor parallelism in the transformers backend currently supports pure TP only '
                             '(composing TP with FSDP/DP is not validated yet), but the device mesh also has '
                             f'non-trivial dimensions {offending}. Use a mesh where only `tp` > 1.')
        tp_size = device_mesh.get_dim_size('tp')
        if tp_size != device_mesh.world_size:
            raise ValueError(f'Pure TP requires tp_size ({tp_size}) to equal the mesh world size '
                             f'({device_mesh.world_size}).')

    @staticmethod
    def _parallelism_config_from_device_mesh(device_mesh: DeviceMesh):
        # TODO should test with transformers v5.0
        from accelerate import ParallelismConfig
        if device_mesh is None:
            return None

        dp_size = device_mesh.get_dim_size('dp') if device_mesh.has_dim('dp') else 1
        fsdp_size = device_mesh.get_dim_size('fsdp') if device_mesh.has_dim('fsdp') else 1
        tp_size = device_mesh.get_dim_size('tp') if device_mesh.has_dim('tp') else 1
        cp_size = device_mesh.get_dim_size('cp') if device_mesh.has_dim('cp') else 1
        sp_size = device_mesh.get_dim_size('sp') if device_mesh.has_dim('sp') else 1

        if tp_size == 1 and cp_size == 1 and sp_size == 1:
            # Only ddp
            return None

        parallelism_config = ParallelismConfig(
            dp_replicate_size=dp_size,
            dp_shard_size=fsdp_size,
            tp_size=tp_size,
            cp_size=cp_size,
            sp_size=sp_size,
        )

        return parallelism_config

    def _fsdp_config_from_device_mesh(self, device_mesh: DeviceMesh, fsdp_config: Dict[str, Any],
                                      memory_efficient: bool):
        from accelerate import FullyShardedDataParallelPlugin
        from torch.distributed.fsdp import BackwardPrefetch
        from torch.distributed.fsdp import ShardingStrategy as FSDPShardingStrategy

        if device_mesh is None:
            return None

        fsdp_size = device_mesh.get_dim_size('fsdp') if device_mesh.has_dim('fsdp') else 1
        dp_size = device_mesh.get_dim_size('dp') if device_mesh.has_dim('dp') else 1

        if fsdp_size == 1:
            return None

        fsdp_config = fsdp_config or {}

        requested_strategy = fsdp_config.pop('sharding_strategy', None)
        if dp_size > 1:
            # HSDP
            hybrid_strategies = (FSDPShardingStrategy.HYBRID_SHARD, FSDPShardingStrategy._HYBRID_SHARD_ZERO2)
            sharding_strategy = requested_strategy if requested_strategy in hybrid_strategies else \
                FSDPShardingStrategy.HYBRID_SHARD
        else:
            # FSDP
            sharding_strategy = FSDPShardingStrategy.FULL_SHARD
        if requested_strategy is not None and requested_strategy is not sharding_strategy:
            logger.warning(
                f'fsdp_config sharding_strategy={requested_strategy} is overridden with {sharding_strategy} to '
                f'match the device mesh (dp={dp_size}, fsdp={fsdp_size}).')

        fsdp_version = fsdp_config.pop('fsdp_config', 2)
        assert fsdp_version == 2, 'Currently only support fsdp_version = 2'
        fsdp_plugin = FullyShardedDataParallelPlugin(
            fsdp_version=fsdp_version,
            sharding_strategy=sharding_strategy,
            backward_prefetch=fsdp_config.pop('backward_prefetch', BackwardPrefetch.BACKWARD_PRE),
            mixed_precision_policy=self.mixed_precision,
            cpu_offload=fsdp_config.pop('cpu_offload', False),
            activation_checkpointing=fsdp_config.pop('activation_checkpointing', False),
            auto_wrap_policy=fsdp_config.pop('auto_wrap_policy', 'transformer_based_wrap'),  # noqa
            reshard_after_forward=fsdp_config.pop('reshard_after_forward', True),
            cpu_ram_efficient_loading=fsdp_config.pop('cpu_ram_efficient_loading', memory_efficient),
            **fsdp_config,
        )
        return fsdp_plugin

    def offload_to_cpu(self, model, optimizer=None, *, offload_model: bool = True) -> None:
        """Move parameters/buffers and/or optimizer state to host memory for colocation.

        ``offload_model=False`` leaves the module resident and moves only ``optimizer``. Only
        placement changes; the device moved off is recorded so the reverse lands exactly there.
        Re-calling either direction is harmless. Passing neither piece still releases the cache.
        """
        import torch

        from twinkle.model.offload import move_optimizer_state, record_offload, release_caching_allocator
        if not offload_model and optimizer is None:
            record_offload(self, model=False, optimizer=False)
            release_caching_allocator()
            return
        if getattr(self, '_offload_device', None) is None:
            self._offload_device = self.accelerator.device
        if offload_model:
            self.unwrap_model(model).to('cpu')
        if optimizer is not None:
            move_optimizer_state(optimizer, torch.device('cpu'))
        record_offload(self, model=offload_model, optimizer=optimizer is not None)
        # Release reserved blocks on every backend before the colocated sampler wakes.
        release_caching_allocator()

    def reload_to_gpu(self, model, optimizer=None) -> None:
        """Bring back what :meth:`offload_to_cpu` handed over, to the device it was moved off."""
        from twinkle.model.offload import clear_offload_record, move_optimizer_state, offload_record
        moved_model, moved_optimizer = offload_record(self)
        if not moved_model and not moved_optimizer:
            return
        device = getattr(self, '_offload_device', None) or self.accelerator.device
        if moved_model:
            self.unwrap_model(model).to(device)
        if moved_optimizer and optimizer is not None:
            move_optimizer_state(optimizer, device)
        clear_offload_record(self)

    @staticmethod
    def _duplicate_names(model):
        """Map each name that shares its parameter object with an earlier name to that earlier name
        (``named_parameters(remove_duplicate=False)`` lists a tied weight under every name)."""
        seen, duplicate = {}, {}
        for fqn, param in model.named_parameters(remove_duplicate=False):
            if id(param) in seen:
                duplicate[fqn] = seen[id(param)]
            else:
                seen[id(param)] = fqn
        return duplicate

    def wrap_model(self, model, *args):
        import torch

        duplicates = self._duplicate_names(model)
        plugin = self._get_fsdp_plugin()
        fsdp2 = plugin is not None and getattr(plugin, 'fsdp_version', 1) == 2
        if duplicates and fsdp2:
            self._untie_shared_weights(model, [obj for obj in args if isinstance(obj, torch.optim.Optimizer)],
                                       duplicates)
        frozen_towers = []
        ignored_modules = getattr(plugin, 'ignored_modules', None) if fsdp2 else None
        if isinstance(ignored_modules, (list, tuple)) and any(isinstance(path, str) for path in ignored_modules):
            # accelerate resolves ignored_modules itself and only accepts modules or a regex over the wrapper's
            # names, which a PEFT prefix shifts; resolve the base-relative paths to modules here.
            frozen_towers = [tower for _, tower in resolve_frozen_towers(model, ignored_modules)]
            plugin.ignored_modules = frozen_towers
        if fsdp2 and self.accelerator.is_fsdp2 and not any(isinstance(obj, torch.optim.Optimizer) for obj in args):
            # A frozen forward-only model never has an optimizer and Accelerator.prepare's FSDP2
            # guard refuses model-only calls; _prepare_fsdp2 handles model-only exactly.
            result = self.accelerator._prepare_fsdp2(model, *args)[0]
            result._is_accelerate_prepared = True
        else:
            result = self.accelerator.prepare(model, *args)
        # ``Accelerator.prepare`` returns a lone argument bare, so the container's type says
        # nothing about what was prepared; do not test for a tuple here.
        prepared = result if isinstance(result, (tuple, list)) else (result, )
        for optimizer in prepared[1:]:
            if isinstance(optimizer, torch.optim.Optimizer):
                # Repair first, then record: the map has to describe an optimizer whose entries are
                # the model's own objects, and an argument would be evaluated before the call.
                self._rebind_unsharded_optimizer_params(prepared[0], optimizer,
                                                        self.__dict__.get('_optimizer_param_names'))
                self._remember_optimizer_params(prepared[0], optimizer)
        self._init_fsdp_dtype_bookkeeping(prepared[0])
        if frozen_towers:
            # FSDP2 leaves ignored params unsharded, unplaced and outside its mixed-precision cast;
            # the same settle native FSDP applies to its frozen towers.
            policy = getattr(plugin, 'mixed_precision_policy', None)
            for tower in frozen_towers:
                settle_frozen_tower(
                    tower, device=self.accelerator.device, param_dtype=getattr(policy, 'param_dtype', None))
        if fsdp2:
            enable_moe_unused_param_sync(prepared[0])
        elif self.__dict__.get('_frozen_tower_paths'):
            # Outside FSDP2 nothing casts frozen (ignored) towers: they keep their loaded fp32 dtype and
            # emit fp32 activations into a bf16 downstream conv, so settle them to the compute dtype.
            param_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(self.__dict__.get('mixed_precision'))
            for _, tower in resolve_frozen_towers(model, self._frozen_tower_paths):
                settle_frozen_tower(tower, device=self.accelerator.device, param_dtype=param_dtype)
        return result

    def readout_forward(self, model, inputs):
        """The forward, with torch DDP's output clone off while no gradient is being taken.

        DDP's ``_post_forward`` clones every output when ``find_unused_parameters=True`` even
        under no_grad, where the clones are discarded -- a wasted vocab-sized copy on forward_only
        passes. Training keeps the clone (the loss may be modified in place).
        """
        import torch

        clone_off = (
            isinstance(model, torch.nn.parallel.DistributedDataParallel) and not torch.is_grad_enabled()
            and getattr(model, '_ddp_sink_clone', False))
        if clone_off:
            model._set_ddp_sink_clone(False)
        try:
            return super().readout_forward(model, inputs)
        finally:
            if clone_off:
                model._set_ddp_sink_clone(True)

    @staticmethod
    def _init_fsdp_dtype_bookkeeping(model):
        """Capture FSDP2 dtype bookkeeping while trainable adapters are ENABLED.

        FSDP2 captures each param group's ``_orig_dtype``/``_reduce_dtype`` once at the first
        forward; if that is a ``disable_adapter()`` reference forward, lora groups capture
        ``_orig_dtype=None`` and the later backward skips the cast back to fp32 storage, which
        torch raises on. Pre-running the ROOT state's ``_lazy_init`` here keeps ``_orig_dtype=fp32``.

        The prepared model may be a wrapper, so locate the outermost FSDP-managed module in the
        tree. No-op for non-FSDP2 models.
        """
        import torch
        from torch.distributed.fsdp import FSDPModule
        if not isinstance(model, torch.nn.Module):
            return
        fsdp_root = model if isinstance(model, FSDPModule) else next(
            (m for m in model.modules() if isinstance(m, FSDPModule)), None)
        if fsdp_root is not None:
            fsdp_root._get_fsdp_state()._lazy_init()

    @staticmethod
    def _untie_shared_weights(model, optimizers, duplicates):
        """Give each name of a tied weight its own parameter, before sharding splits them anyway.

        ``fully_shard`` converts each module's parameters separately, so a shared weight comes out
        of ``prepare`` as two objects; left tied, the optimizer keeps only one and the other stays
        pretrained, and a reload honoring ``tie_word_embeddings`` throws the trained one away.
        Untying up front makes both weights real, trainable and saveable.

        The new parameter joins its partner's group, inheriting its learning rate and weight decay.
        """
        import torch

        groups = []
        for optimizer in optimizers:
            inner = getattr(optimizer, 'optimizer', optimizer)
            groups.extend(getattr(inner, 'param_groups', None) or [])
        by_name = dict(model.named_parameters(remove_duplicate=False))
        for fqn, partner_name in duplicates.items():
            param = by_name.get(fqn)
            if param is None or not param.requires_grad:
                # A frozen duplicate is never stepped and never saved as optimizer state, so leaving
                # it shared costs nothing and splitting it would only spend its memory twice.
                continue
            parent, _, attribute = fqn.rpartition('.')
            module = model.get_submodule(parent) if parent else model
            fresh = torch.nn.Parameter(param.detach().clone(), requires_grad=True)
            setattr(module, attribute, fresh)
            partner = by_name.get(partner_name)
            group = next((group for group in groups if partner is not None and any(item is partner
                                                                                   for item in group['params'])), None)
            if group is None and groups:
                group = groups[0]
            if group is not None:
                group['params'].append(fresh)
                # ``param_names`` is the parallel FQN list the checkpoint mapping is built from;
                # append the name with the parameter or positional pairing misaligns on resume.
                names = group.get('param_names')
                if isinstance(names, list):
                    names.append(fqn)
        config = getattr(model, 'config', None)
        for holder in (config, getattr(config, 'text_config', None)):
            if holder is not None and getattr(holder, 'tie_word_embeddings', False):
                holder.tie_word_embeddings = False

    def _remember_optimizer_params(self, model, optimizer):
        """Record the name each optimizer parameter had while the model and the optimizer agreed.

        A later mixed-precision cast can replace parameter objects (a tied weight becomes one
        fresh object per name, all with the same shape), so shape alone cannot identify a stale
        entry; the recorded name can, which is why the save-time repair is handed this map.
        """
        ids = {id(param) for group in optimizer.param_groups for param in group['params']}
        names = {id(param): fqn for fqn, param in model.named_parameters() if id(param) in ids}
        self.__dict__['_optimizer_param_names'] = names
        return names

    @staticmethod
    def _rebind_unsharded_optimizer_params(model, optimizer, param_names=None) -> None:
        """Point the optimizer at the model's own objects for the parameters FSDP2 left unsharded.

        Mixed-precision casts replace Parameter objects and ``prepare`` rebuilds the optimizer over
        the sharded params, but params outside every ``fully_shard`` unit keep pre-wrap objects in
        ``param_groups``; the identity-based optimizer save then dies. This runs before the first
        step, so no state exists yet and re-pointing an object loses nothing.

        Pairing is taken only when provable, shape bucket by shape bucket: offenders are optimizer
        params the wrapped model does not expose; candidates are the model's plain trainable params
        not already in the optimizer. Within a bucket, pairing is by traversal order; buckets whose
        sides differ in count are left alone for the save-time guard to refuse loudly.
        """
        from torch.distributed.tensor import DTensor

        inner = getattr(optimizer, 'optimizer', optimizer)
        param_groups = getattr(inner, 'param_groups', None)
        if not param_groups:
            return
        model_params = list(model.named_parameters())
        optimizer_ids = {id(param) for group in param_groups for param in group['params']}
        model_ids = {id(owned) for _, owned in model_params}
        stale = [param for group in param_groups for param in group['params'] if id(param) not in model_ids]
        if not stale:
            return
        named = dict(model_params)
        replacement = {}
        for param in stale:
            fqn = (param_names or {}).get(id(param))
            current = named.get(fqn)
            # The recorded name identifies a tied weight exactly where shape cannot; the target
            # must still be a weight the optimizer does not already hold, or the repair duplicates.
            if (current is not None and current.requires_grad and not isinstance(current, DTensor)
                    and id(current) not in optimizer_ids):
                replacement[id(param)] = current

        # Whatever the names did not settle falls back to the shape rule, over the offenders still
        # unmatched and the candidates the names did not consume.
        remaining = [param for param in stale if id(param) not in replacement]
        taken = {id(param) for param in replacement.values()}
        if remaining:
            candidates = [
                param for _, param in model_params if param.requires_grad and not isinstance(param, DTensor)
                and id(param) not in optimizer_ids and id(param) not in taken
            ]

            def buckets(params):
                grouped = {}
                for param in params:
                    grouped.setdefault(tuple(param.shape), []).append(param)
                return grouped

            stale_buckets, candidate_buckets = buckets(remaining), buckets(candidates)
            for shape, group in stale_buckets.items():
                peers = candidate_buckets.get(shape)
                # Only a bucket that matches one-for-one is provable; a partial match would leave some
                # offender pointing at a weight that belongs to another offender.
                if peers is None or len(peers) != len(group):
                    continue
                replacement.update(zip((id(param) for param in group), peers))
        if not replacement:
            return
        for group in param_groups:
            group['params'] = [replacement.get(id(param), param) for param in group['params']]
        # Adam's moments are keyed by parameter OBJECT, so repointing the groups alone orphans them
        # (state_dict() then KeyErrors); migrate the state too -- full-shaped fp32 on both sides.
        state = getattr(inner, 'state', None)
        if state:
            for old in [key for key in list(state) if id(key) in replacement]:
                state[replacement[id(old)]] = state.pop(old)

    def unwrap_model(self, model):
        return self.accelerator.unwrap_model(model, keep_torch_compile=False)

    def load_peft_weights(self, model, adapter_weights: Mapping[str, Any], adapter_name: str) -> None:
        from peft.utils import set_peft_model_state_dict

        # set_peft_model_state_dict copies into the parameters' EXISTING dtype, rounding an fp32
        # checkpoint into bf16; upcast only under the FSDP2 wrap, gated exactly as load_full_state_dict.
        fsdp_plugin = self._get_fsdp_plugin()
        if fsdp_plugin is not None and fsdp_plugin.fsdp_version == 2:
            self._match_master_weight_precision(model)
        self._probe_load_precision(model, adapter_weights, after=False)
        load_result = set_peft_model_state_dict(model, adapter_weights, adapter_name=adapter_name)
        self._probe_load_precision(model, adapter_weights, after=True)
        # peft silently drops keys held by only one side; report rather than discard. For an adapter
        # load, missing base keys are normal -- only absent adapter keys are a defect.
        unexpected = list(getattr(load_result, 'unexpected_keys', []) or [])
        absent = [
            key for key in (getattr(load_result, 'missing_keys', []) or []) if 'lora_' in key or key in adapter_weights
        ]
        logger.info(f'Loaded adapter "{adapter_name}": {len(adapter_weights)} tensors, '
                    f'{len(absent)} adapter keys absent, {len(unexpected)} unexpected.')
        if absent:
            logger.warning(f'Adapter "{adapter_name}" is missing {len(absent)} of its own keys, '
                           f'first few: {absent[:5]}. The resumed adapter will not match its source run.')
        if unexpected:
            logger.warning(f'Adapter "{adapter_name}" checkpoint carries {len(unexpected)} keys the model '
                           f'does not have, first few: {unexpected[:5]}. They were dropped.')

    def _get_fsdp_plugin(self):
        state = self.accelerator.state
        return state.fsdp_plugin if hasattr(state, 'fsdp_plugin') else None

    @staticmethod
    def _prepare_full_optimizer_state_dict_options(*, for_load: bool):
        from torch.distributed.checkpoint.state_dict import StateDictOptions

        return StateDictOptions(
            full_state_dict=True,
            cpu_offload=not for_load,
            broadcast_from_rank0=for_load,
        )

    def needs_wrapped_optimizer_state(self) -> bool:
        fsdp_plugin = self._get_fsdp_plugin()
        return fsdp_plugin is not None and fsdp_plugin.fsdp_version == 2

    @staticmethod
    def _check_optimizer_params_reachable(model, optimizer) -> None:
        """Raise before torch does, naming the parameters its FSDP2 optimizer save cannot map.

        ``get_optimizer_state_dict`` maps optimizer state onto parameter FQNs by object IDENTITY;
        a parameter the wrapped model does not expose (e.g. left unsharded outside accelerate's
        embedding/tail units) makes the save die as a bare ``KeyError: <pid>`` at the very end
        of a run.
        """
        from torch.distributed.tensor import DTensor

        # An optimizer this strategy cannot introspect has nothing to check; the repair tolerates the
        # same shape, and torch's own get_optimizer_state_dict still refuses it in production.
        param_groups = getattr(optimizer, 'param_groups', None)
        if not param_groups:
            return
        params = [param for group in param_groups for param in group['params']]
        model_params = list(model.named_parameters())
        model_ids = {id(param) for _, param in model_params}
        unreachable = [(index, param) for index, param in enumerate(params) if id(param) not in model_ids]
        # The other direction: a moment whose parameter no longer sits in any group; torch's
        # state_dict() remaps state keys through the groups and dies with a bare KeyError.
        group_ids = {id(param) for param in params}
        orphans = [key for key in getattr(optimizer, 'state', {}) if id(key) not in group_ids]
        if not unreachable and not orphans:
            return
        unsharded = [fqn for fqn, param in model_params if not isinstance(param, DTensor)]
        # Also report params the model trains but the optimizer never received: offenders-only
        # means stale objects; offenders plus missing means lost weights (a worse failure).
        optimizer_ids = {id(param) for param in params}
        missing = [fqn for fqn, param in model_params if param.requires_grad and id(param) not in optimizer_ids]
        # Name each offender BY POSITION (i-th optimizer param == i-th trainable FQN) and BY SHAPE
        # (fallback when counts diverged), with dtype/DTensor-ness showing pre-wrap copy vs shard.
        trainable = [fqn for fqn, param in model_params if param.requires_grad]
        by_shape: dict = {}
        for fqn, param in model_params:
            by_shape.setdefault(tuple(param.shape), []).append(fqn)
        offenders = []
        for index, param in unreachable[:8]:
            positional = trainable[index] if index < len(trainable) else '<position past the trainable list>'
            model_param = dict(model_params).get(positional)
            # Per-shape counts: model params sharing the shape vs those the optimizer already names;
            # a bucket is repaired only when offenders and not-yet-named params are equal in number.
            same_shape = [fqn for fqn, other in model_params if tuple(other.shape) == tuple(param.shape)]
            named = sum(1 for fqn, other in model_params
                        if tuple(other.shape) == tuple(param.shape) and id(other) in optimizer_ids)
            exposed = ('nothing under that name'
                       if model_param is None else f'{tuple(model_param.shape)} {model_param.dtype}' +
                       (' (DTensor)' if isinstance(model_param, DTensor) else ' (plain)'))
            offenders.append(f'#{index} {positional}: optimizer holds {tuple(param.shape)} {param.dtype}; '
                             f'model exposes {exposed}'
                             f'; same-shape model params {same_shape or ["<none>"]} '
                             f'({named} of them already named by the optimizer)')
        raise RuntimeError(
            f'{len(orphans)} optimizer state entr(y/ies) belong to a parameter no group holds any '
            f'more, and {len(unreachable)} of {len(params)} optimizer parameter(s) are not reachable '
            f'from the wrapped '
            f'model {type(model).__name__} (which exposes {len(trainable)} trainable parameter(s)), so its '
            f'FSDP2 optimizer state cannot be mapped to parameter names and no resumable checkpoint can be '
            f'written. Offenders: {offenders}. The model trains {len(missing)} parameter(s) the '
            f'optimizer never received: {missing[:12]}. The model still holds '
            f'{len(unsharded)} unsharded parameter(s): {unsharded[:12]}. This is the full-parameter FSDP2 '
            'path; an adapter run (--tuner lora) keeps every optimizer parameter inside a wrapped unit '
            'and saves normally.')

    def save_optimizer_checkpoint(self,
                                  model,
                                  optimizer,
                                  output_path: str,
                                  *,
                                  param_name_mapping=None,
                                  param_state_transform=None):
        import torch

        from twinkle.model.state_dict_utils import remap_optimizer_state_names, transform_optimizer_state_tensors
        fsdp_plugin = self._get_fsdp_plugin()
        if fsdp_plugin is not None and fsdp_plugin.fsdp_version == 2:
            from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict

            # PyTorch initializes Adam state through the native optimizer step.
            # AcceleratedOptimizer may skip that step when gradients are not synchronized.
            inner_optimizer = getattr(optimizer, 'optimizer', optimizer)
            # FSDP2's mixed-precision cast may replace a parameter object after prepare; repair again
            # here, where the divergence is observable, before torch maps state by identity.
            self._rebind_unsharded_optimizer_params(model, inner_optimizer, self.__dict__.get('_optimizer_param_names'))
            self._check_optimizer_params_reachable(model, inner_optimizer)
            optim_state = get_optimizer_state_dict(
                model,
                inner_optimizer,
                options=self._prepare_full_optimizer_state_dict_options(for_load=False),
            )
            if self.accelerator.process_index == 0:
                remap_optimizer_state_names(optim_state, param_name_mapping or {})
                if param_state_transform is not None:
                    transform_optimizer_state_tensors(optim_state, param_state_transform)
                torch.save(optim_state, output_path)
            return

        if self.accelerator.process_index == 0:
            optim_state = optimizer.state_dict()
            remap_optimizer_state_names(optim_state, param_name_mapping or {})
            if param_state_transform is not None:
                transform_optimizer_state_tensors(optim_state, param_state_transform)
            torch.save(optim_state, output_path)

    def load_optimizer_checkpoint(self,
                                  model,
                                  optimizer,
                                  input_path: str,
                                  *,
                                  param_name_mapping=None,
                                  param_state_transform=None):
        import torch

        from twinkle.model.state_dict_utils import remap_optimizer_state_names, transform_optimizer_state_tensors
        fsdp_plugin = self._get_fsdp_plugin()
        if fsdp_plugin is not None and fsdp_plugin.fsdp_version == 2:
            from torch.distributed.checkpoint.state_dict import set_optimizer_state_dict

            inner_optimizer = getattr(optimizer, 'optimizer', optimizer)
            optim_state = {}
            if self.accelerator.process_index == 0:
                optim_state = torch.load(input_path, map_location='cpu', weights_only=True)
                remap_optimizer_state_names(optim_state, param_name_mapping or {})
                if param_state_transform is not None:
                    transform_optimizer_state_tensors(optim_state, param_state_transform)
            set_optimizer_state_dict(
                model,
                inner_optimizer,
                optim_state,
                options=self._prepare_full_optimizer_state_dict_options(for_load=True),
            )
            probe = os.environ.get('TWINKLE_OPT_LOAD_PROBE')
            if probe:
                self._probe_loaded_optimizer_state(
                    model, inner_optimizer, input_path, probe, param_name_mapping=param_name_mapping)
            return

        # weights_only=True: optimizer state is tensors + plain containers (verified), so a
        # hostile checkpoint's pickle payload never reaches an unrestricted unpickler.
        optim_state = torch.load(input_path, map_location='cpu', weights_only=True)
        remap_optimizer_state_names(optim_state, param_name_mapping or {})
        if param_state_transform is not None:
            transform_optimizer_state_tensors(optim_state, param_state_transform)
        optimizer.load_state_dict(optim_state)

    def _probe_loaded_optimizer_state(self, model, optimizer, checkpoint_path, path, param_name_mapping=None) -> None:
        """Compare the moments in the live optimizer against the ones the checkpoint holds.

        The checkpoint is a FULL state dict while FSDP2 moments are DTensor shards: redistribute
        each saved tensor into the live DTensor's own placement and compare shard by shard.
        """
        import json
        import torch
        from torch.distributed.tensor import DTensor, distribute_tensor

        from twinkle.model.state_dict_utils import remap_optimizer_state_names

        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        # Reduce the checkpoint through the SAME name mapping the load path applies, or every
        # renamed parameter misses and the probe reports a vacuous all-clear.
        remap_optimizer_state_names(saved, param_name_mapping or {})
        saved_state = saved.get('state') or {}
        state = getattr(optimizer, 'state', {})
        rank = self.accelerator.process_index
        detail = {}
        worst = {'name': None, 'key': None, 'diff': 0.0}
        checked = 0
        # Model-agnostic: the watched set is probe configuration, not a hard-coded model's names.
        watched = tuple(n for n in os.environ.get('TWINKLE_OPT_LOAD_PROBE_WATCH', '').split(',') if n)
        for name, param in model.named_parameters():
            live, saved_row = state.get(param), saved_state.get(name)
            if live is None or saved_row is None:
                continue
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                live_value, saved_value = live.get(key), saved_row.get(key)
                if live_value is None or saved_value is None:
                    continue
                if isinstance(live_value, DTensor):
                    # Every rank runs this loop over the same names, so the collectives inside
                    # redistribute match up; a rank that skipped one would deadlock the others.
                    target = distribute_tensor(
                        saved_value.to(dtype=live_value.dtype, device=live_value.device), live_value.device_mesh,
                        live_value.placements)
                    diff = float((target.to_local() - live_value.to_local()).abs().max())
                else:
                    diff = float(
                        (saved_value.to(dtype=live_value.dtype, device=live_value.device) - live_value).abs().max())
                checked += 1
                if diff > worst['diff']:
                    worst = {'name': name, 'key': key, 'diff': diff}
                if name in watched:
                    detail[name] = detail.get(name, {})
                    detail[name][key] = {
                        'diff':
                        diff,
                        'live_l1':
                        float(live_value.to_local().abs().sum())
                        if isinstance(live_value, DTensor) else float(live_value.abs().sum()),
                        'saved_l1':
                        float(saved_value.abs().sum()),
                        'is_dtensor':
                        isinstance(live_value, DTensor),
                    }
        payload = {
            'rank':
            rank,
            'group_params':
            sum(len(group['params']) for group in optimizer.param_groups),
            'state_entries':
            len(state),
            'group_params_without_state':
            sum(1 for group in optimizer.param_groups for param in group['params'] if param not in state),
            'saved_state_entries':
            len(saved_state),
            'tensors_compared':
            checked,
            'worst':
            worst,
            # The update also depends on group hyperparameters rebuilt from config on resume;
            # lr is logged but weight_decay/betas/eps are not, so compare them too.
            'groups': [{
                k: v
                for k, v in group.items() if k != 'params'
            } for group in optimizer.param_groups],
            'group_sizes': [len(group['params']) for group in optimizer.param_groups],
            'saved_groups': [{
                k: v
                for k, v in group.items() if k != 'params'
            } for group in (saved.get('param_groups') or [])],
            'saved_group_sizes': [len(group.get('params') or []) for group in (saved.get('param_groups') or [])],
            'detail':
            detail,
        }
        with open(f'{path}.rank{rank}.json', 'w') as handle:
            json.dump(payload, handle, indent=1)

    def get_full_state_dict(self, model) -> dict:
        """Collect full state dict, including persistent buffers."""
        from twinkle.utils import torch_util
        unwrapped = self.unwrap_model(model)
        state = collect_local_state(unwrapped, include_buffers=True)
        return {name: torch_util.to_local_tensor(tensor).cpu() for name, tensor in state.items()}

    def engine_master_digest(self, model, *, stepped: bool = False, step: Optional[int] = None) -> Dict[str, Any]:
        """Per-parameter ``bits`` fingerprint of this rank's FSDP2 shard, plus float statistics.

        Under FSDP2 the float32 master IS the parameter's own local shard (``param_dtype`` supplies
        the bf16 compute copy), so digest that shard. The dtype is recorded alongside to distinguish
        a rounded master from a read of the bf16 compute copy.
        """
        full_step = os.environ.get('TWINKLE_STEP_DELTA_PROBE_FULL_STEP')
        # No engine owns the update on this tier -- the loop applies it -- so there is no counter to
        # read and the caller supplies the step being digested.
        at_full_step = bool(full_step) and step is not None and int(step) == int(full_step)
        out: Dict[str, Any] = {}
        for name, param in self.unwrap_model(model).named_parameters():
            if not param.requires_grad:
                continue
            # This rank's shard, not the gathered parameter: to_local_tensor prefers full_tensor(),
            # an all-gather collective that would materialize the whole parameter on every rank.
            local = param.to_local() if hasattr(param, 'to_local') else param
            if local.numel() == 0 or not local.is_floating_point():
                continue
            flat = local.detach().flatten()
            chunks = self._full_coverage_chunks(flat.numel()) if at_full_step else 64
            out[name] = {
                'agg': self._aggregate(self._chunk_stats(flat, chunks=chunks)),
                'chunks': chunks,
                'covered': at_full_step,
                'bits': self._bits_fingerprint(flat),
                'dtype': str(local.dtype),
                'numel': int(flat.numel()),
            }
        return out

    def engine_optim_moment_digest(self, model, optimizer=None, *, step: Optional[int] = None) -> Dict[str, Any]:
        """Per-parameter ``bits`` fingerprint of the Adam moments this rank's FSDP2 shard holds.

        Moments are keyed by the model parameters directly and sharded exactly like them; read
        this rank's own shard (not ``to_local_tensor``, which would all-gather).
        """
        import torch

        if optimizer is None:
            return {}
        full_step = os.environ.get('TWINKLE_STEP_DELTA_PROBE_FULL_STEP')
        at_full_step = bool(full_step) and step is not None and int(step) == int(full_step)
        chunks_default = int(os.environ.get('TWINKLE_STEP_DELTA_PROBE_CHUNKS', 64))
        out: Dict[str, Any] = {'sources': [], 'chunks': chunks_default}
        for name, param in self.unwrap_model(model).named_parameters():
            if not param.requires_grad:
                continue
            entry = optimizer.state.get(param)
            if not isinstance(entry, dict):
                continue
            counter = entry.get('step')
            out[f'adam_step[{name}]'] = int(counter.item()) if hasattr(
                counter, 'item') else (int(counter) if counter is not None else None)
            # Record the type beside the value: a tensor restored where a fresh run holds an int
            # reaches the kernel differently even when int(...) reports the same number.
            out[f'adam_step_type[{name}]'] = type(counter).__name__
            for moment in ('exp_avg', 'exp_avg_sq'):
                value = entry.get(moment)
                if not torch.is_tensor(value):
                    continue
                local = value.to_local() if hasattr(value, 'to_local') else value
                if local.numel() == 0 or not local.is_floating_point():
                    continue
                flat = local.detach().flatten()
                chunks = self._full_coverage_chunks(flat.numel()) if at_full_step else chunks_default
                key = f'{moment}[{name}]'
                out[key] = {
                    'agg': self._aggregate(self._chunk_stats(flat, chunks=chunks)),
                    'chunks': chunks,
                    'covered': at_full_step,
                    'bits': self._bits_fingerprint(flat),
                    'dtype': str(local.dtype),
                    'numel': int(flat.numel()),
                }
                out['sources'].append(key)
        if not out['sources']:
            out['unreadable'] = ['<loop optimizer>.state[parameter]']
        return out

    def _match_master_weight_precision(self, model) -> None:
        """Put trainable parameters in the dtype the FSDP2 wrap will train them at, before a load.

        accelerate upcasts trainable params to a float32 master inside ``prepare``, which runs
        AFTER this load; loading an fp32 checkpoint into still-bf16 params rounds away trained
        bits and the resume drifts after the first step. Upcasting first makes the copy lossless.

        Mirrors accelerate's quantized guard: never upcast 4-bit parameters.
        """
        import torch

        if self.accelerator.mixed_precision == 'no':
            return
        if any(hasattr(param, 'quant_state') for param in model.parameters()):
            return
        for param in model.parameters():
            if param.requires_grad and param.is_floating_point() and param.dtype != torch.float32:
                param.data = param.data.to(torch.float32)

    def load_full_state_dict(self, model, state_dict) -> None:
        """Load a full (non-sharded) state dict into the model in-place.

        Used by full-parameter training to (re)load base weights, e.g. after a
        tenant releases an exclusive full-parameter deployment.
        """
        fsdp_plugin = self._get_fsdp_plugin()
        if fsdp_plugin is not None and fsdp_plugin.fsdp_version == 2:
            from torch.distributed.checkpoint.state_dict import set_model_state_dict

            from twinkle.model.state_dict_utils import with_tied_weight_aliases
            self._match_master_weight_precision(model)
            self._probe_load_precision(model, state_dict, after=False)
            set_model_state_dict(
                model,
                with_tied_weight_aliases(self.unwrap_model(model), state_dict),
                options=self._prepare_full_optimizer_state_dict_options(for_load=True),
            )
            self._probe_load_precision(model, state_dict, after=True)
            return
        self._probe_load_precision(model, state_dict, after=False)
        unwrapped = self.unwrap_model(model)
        unwrapped.load_state_dict(state_dict, strict=False)
        self._probe_load_precision(model, state_dict, after=True)

    def get_adapter_state_dict(self, model, adapter_name: str) -> dict:
        """Collect LoRA parameters, trained modules_to_save copies, and their buffers."""
        from twinkle.utils import torch_util
        unwrapped = self.unwrap_model(model)
        state = collect_local_state(unwrapped, include_buffers=True)
        return {
            name: torch_util.to_local_tensor(tensor).cpu()
            for name, tensor in state.items() if key_belongs_to_adapter(name, adapter_name)
        }


def _move_optimizer_state(optimizer, device) -> None:
    """Move an optimizer's per-parameter state tensors (Adam moments, etc.) to ``device``."""
    from twinkle.model.offload import move_optimizer_state
    move_optimizer_state(optimizer, device)
