import re
import torch
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import chain
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import Embedding, Linear, LoraLayer
from types import MethodType
from typing import Any, Callable, Dict, List, Optional, Union

from twinkle import Platform, torch_util
from twinkle.data_format import InputFeature
from twinkle.utils import get_logger
from .multi_lora_target_parameters import TargetParameterLoraManager, TargetParameterLoraWrapper

logger = get_logger()


@dataclass
class LoraTenant:

    index: int
    adapter_name: str
    config: LoraConfig
    tenant_adapter_name: Optional[str] = None
    tenant_config: Optional[LoraConfig] = None
    lora_A_weights: Dict[str, torch.Tensor] = field(default_factory=lambda: {})


class MultiLoraTaskHeadSlots:
    """The head-side twin of :class:`MultiLora`'s LoRA slot pool, shared by both multi-LoRA
    backends: ``n_slots`` task heads pre-allocated on the host module BEFORE the DDP/FSDP
    wrap (reducers only discover parameters at wrap time), bound per tenant when the
    adapter is added, and restored in place on release -- a reused slot must not start a
    fresh tenant from the previous tenant's trained weights.

    The two backends supply their own ``host`` (the unwrapped transformers model / the
    last-PP megatron chunk) and their own head build; everything else -- slot naming
    (``task_head_slot_{i}``), the per-adapter routing dictionary (``task_heads``, read
    strictly by ``TaskSpec.head_for``), the deterministic lowest-free-slot choice and the
    in-place weight restore -- lives here once.
    """

    def __init__(self, n_slots: int):
        self.n_slots = n_slots
        #: tenant -> slot index; kept on every rank (deterministic choice), even where the
        #: host carries no slots (non-last-PP megatron stages).
        self.bindings: Dict[str, int] = {}
        self._initial_weights: Dict[int, Dict[str, torch.Tensor]] = {}

    def build(self, host: torch.nn.Module, build_head: Callable[[], torch.nn.Module]) -> None:
        """Pre-allocate the heads on ``host``; call BEFORE the wrap. ``build_head`` returns
        one aligned, on-device head per call."""
        for slot in range(self.n_slots):
            head = build_head()
            setattr(host, f'task_head_slot_{slot}', head)
            self._initial_weights[slot] = {
                name: tensor.detach().clone().cpu()
                for name, tensor in chain(head.named_parameters(), head.named_buffers())}
        host.task_heads = {}

    def bind(self, adapter_name: str, host: torch.nn.Module) -> None:
        """Bind the lowest free slot to a tenant and route it in ``task_heads``.

        The chunk attach runs only where the slots live (a host without ``task_heads`` --
        a non-last-PP megatron stage -- only keeps the bookkeeping, so every rank binds
        the same slot and the optimizer-side filter matches everywhere)."""
        if adapter_name in self.bindings:
            raise ValueError(f'adapter {adapter_name!r} already binds a task head slot.')
        slot = next((s for s in range(self.n_slots) if s not in self.bindings.values()), None)
        if slot is None:
            raise RuntimeError(
                f'no free task head slot for tenant {adapter_name!r}: all {self.n_slots} are bound; '
                'raise max_loras or remove_adapter a tenant first.')
        self.bindings[adapter_name] = slot
        heads = getattr(host, 'task_heads', None)
        if heads is not None:
            heads[adapter_name] = getattr(host, f'task_head_slot_{slot}')

    def release(self, adapter_name: str, host: torch.nn.Module,
                write_param: Callable[[torch.nn.Parameter, torch.Tensor], None]) -> None:
        """Unbind a tenant's slot and restore its build-time weights IN PLACE -- the
        wrapped parameter tensors (DDP buffers, optimizer references) must stay the same
        objects. ``write_param`` handles the sharded (DTensor) parameter case the same way
        the LoRA release does (``MultiLora._write_param_tensor``)."""
        slot = self.bindings.pop(adapter_name, None)
        if slot is None:
            return
        heads = getattr(host, 'task_heads', None)
        if heads is not None:
            heads.pop(adapter_name, None)
        head = getattr(host, f'task_head_slot_{slot}', None)
        if head is None:
            return
        with torch.no_grad():
            # Calibration buffers can be nonpersistent in the family head. They still
            # belong to this tenant and must not leak when the physical slot is reused.
            for name, parameter in chain(head.named_parameters(), head.named_buffers()):
                saved = self._initial_weights.get(slot, {}).get(name)
                if saved is not None:
                    write_param(parameter, saved)

    def optimizer_pattern(self, adapter_name: str) -> Optional['re.Pattern']:
        """The name filter admitting a tenant's bound head into its optimizer parameter
        view (the megatron backend's ``optimizer_context``); None when the tenant binds none."""
        slot = self.bindings.get(adapter_name)
        return re.compile(rf'task_head_slot_{slot}\.') if slot is not None else None

    def export_state(self, adapter_name: str, host: torch.nn.Module,
                     read_param: Callable) -> Dict[str, torch.Tensor]:
        """The bound tenant's head weights under slot-independent ``task_head.`` keys.

        Checkpoints must not encode which physical slot a tenant happened to bind, or a
        re-add after remove() (deterministic lowest-free choice may differ) could not
        restore the saved head. ``read_param`` is the backend's shard-aware reader
        (``MultiLora._read_param_tensor``)."""
        slot = self.bindings.get(adapter_name)
        head = getattr(host, f'task_head_slot_{slot}', None) if slot is not None else None
        if head is None:
            return {}
        return {
            f'task_head.{name}': read_param(parameter).detach().clone().cpu()
            for name, parameter in chain(head.named_parameters(), head.named_buffers())
        }

    def import_state(self, adapter_name: str, host: torch.nn.Module, state: Dict[str, torch.Tensor],
                     write_param: Callable) -> None:
        """Restore ``task_head.`` checkpoint keys into the tenant's CURRENT bound slot, in
        place (the wrapped parameter objects and optimizer references must not change).
        ``write_param`` is the backend's shard-aware writer (``MultiLora._write_param_tensor``)."""
        prefix = 'task_head.'
        head_keys = [key for key in state if key.startswith(prefix)]
        if not head_keys:
            return
        slot = self.bindings.get(adapter_name)
        if slot is None:
            raise ValueError(
                f'checkpoint contains task-head weights ({sorted(head_keys)[:3]}...) but adapter '
                f'{adapter_name!r} binds no task-head slot; the model and the checkpoint disagree '
                'on the head task (task= / task_head_loader=).')
        head = getattr(host, f'task_head_slot_{slot}', None)
        if head is None:
            # Bookkeeping-only rank (a non-last-PP megatron stage): the slot physically
            # lives on the last stage; every rank binds the same slot index.
            return
        parameters = dict(head.named_parameters())
        tensors = {**parameters, **dict(head.named_buffers())}
        covered = {key[len(prefix):] for key in head_keys}
        # Parameter-only checkpoints predate calibration snapshots; keep them loadable.
        if covered not in (set(parameters), set(tensors)):
            raise ValueError(
                f'checkpoint task-head keys {sorted(covered)} do not match the bound head\'s '
                f'tensors {sorted(tensors)}: the head architecture changed since the '
                'checkpoint was written.')
        for key in head_keys:
            tensor = tensors[key[len(prefix):]]
            shapes = {tensor.shape}
            if hasattr(tensor, 'to_local'):
                shapes.add(tensor.to_local().shape)
            if state[key].shape not in shapes:
                raise ValueError(f'task-head shape mismatch for {key}: {state[key].shape} != {tensor.shape}')
        with torch.no_grad():
            for key in head_keys:
                name = key[len(prefix):]
                parameter = tensors[name]
                write_param(parameter, state[key])


class MultiLora:

    def __init__(self, max_loras=5, max_r=32, max_length: int = 8192):
        self.max_loras = max_loras
        self.max_r = max_r
        self.loras: List[LoraTenant] = []
        self.module: PeftModel
        self._active_adapters = []
        self.max_length = max_length
        self.target_parameter_manager = TargetParameterLoraManager(max_loras=max_loras, max_r=max_r)
        self.lora_layer_names: List[str] = []

    def _get_available_lora(self) -> Optional[LoraTenant]:
        for _lora in self.loras:
            if _lora.tenant_adapter_name is None:
                return _lora
        return None

    def _read_param_tensor(self, parameter):
        return torch_util.to_local_tensor(parameter)

    @staticmethod
    def _is_target_parameter_lora_name(name: str) -> bool:
        return '._twinkle_lora_' in name

    def _write_param_tensor(self, parameter, value):
        if value is not None:
            torch_util.copy_tensor_(parameter, value)

    @staticmethod
    def _slice_rank_tensor(name: str, tensor, rank: int):
        if tensor is None:
            return None
        if 'embedding_A' in name:
            return tensor[:, :rank]
        if 'embedding_B' in name:
            return tensor[:rank, :]
        if '_A' in name:
            return tensor[:rank, :]
        if '_B' in name:
            return tensor[:, :rank]
        return tensor

    @staticmethod
    def _copy_rank_tensor(name: str, target, value):
        if target is None or value is None:
            return None
        if 'embedding_A' in name:
            target[:, :value.shape[1]].copy_(value)
        elif 'embedding_B' in name:
            target[:value.shape[0], :].copy_(value)
        elif '_A' in name:
            target[:value.shape[0], :].copy_(value)
        elif '_B' in name:
            target[:, :value.shape[1]].copy_(value)
        else:
            target.copy_(value)
        return target

    def _count_available_loras(self):
        return len([_lora for _lora in self.loras if _lora.tenant_adapter_name is None])

    def reset_adapter_status(self):
        """Make lora_0 the active slot while keeping every preallocated slot trainable.

        ``set_adapter`` follows PEFT's single-adapter semantics and freezes every sibling, but
        DDP/FSDP registered all slots at wrap time, so the all-trainable mask has to be restored
        after it -- the same contract ``activate_adapter`` honours. This path calls PEFT directly
        rather than going through ``activate_adapter``, so it must restore the mask itself;
        otherwise the model is left with frozen siblings from construction onwards, and entering
        the initial tenant's context does not repair it (no switch happens, so the ``switched``
        gate there is False).
        """
        if isinstance(self.module, list):
            for _module in self.module:
                _module.set_adapter('lora_0')
        else:
            self.module.set_adapter('lora_0')
        self.enable_slot_gradients()

    def _named_slot_parameters(self, module):
        """Identify owned adapter parameters through their actual layer containers."""
        slots = {tenant.adapter_name for tenant in self.loras}
        for layer_name, layer in module.named_modules():
            if isinstance(layer, LoraLayer):
                containers = layer.adapter_layer_names
            elif isinstance(layer, TargetParameterLoraWrapper):
                containers = ('lora_A', 'lora_B')
            else:
                continue
            for container_name in containers:
                container = getattr(layer, container_name)
                for slot in slots & container.keys():
                    value = container[slot]
                    prefix = '.'.join(part for part in (layer_name, container_name, slot) if part)
                    if isinstance(value, torch.nn.Parameter):
                        yield prefix, value
                    else:
                        for name, parameter in value.named_parameters():
                            yield prefix + '.' + name, parameter

    def enable_slot_gradients(self):
        """Keep owned adapter slots visible to reducers without unfreezing the base."""
        modules = self.module if isinstance(self.module, list) else [self.module]
        for module in modules:
            for _, parameter in self._named_slot_parameters(module):
                parameter.requires_grad_(True)

    @contextmanager
    def trainable_slots(self):
        """Expose all slots while wrapping DDP/FSDP, then restore the active mask.

        Reducers discover parameters once during wrapping. The mask is restored
        by adapter path because FSDP can replace the Parameter objects themselves.
        """
        modules = self.module if isinstance(self.module, list) else [self.module]
        masks = [{
            name: parameter.requires_grad
            for name, parameter in self._named_slot_parameters(module)
        } for module in modules]
        try:
            self.enable_slot_gradients()
            yield
        finally:
            for module, mask in zip(modules, masks):
                for name, parameter in self._named_slot_parameters(module):
                    parameter.requires_grad_(mask[name])

    def activate_adapter(self, tenant_adapter_name: str, call_enable=False):
        if not self.has_lora(tenant_adapter_name):
            raise ValueError(f'Adapter {tenant_adapter_name} does not exist')
        adapter_name = self.find_lora_by_tenant(tenant_adapter_name).adapter_name
        modules = self.module if isinstance(self.module, list) else [self.module]
        switched = False
        for _module in modules:
            if call_enable:
                # This will cost time
                _module.enable_adapter_layers()
                switched = True
            if _module.active_adapter != adapter_name:
                _module.set_adapter(adapter_name)
                switched = True
        # enable_adapter_layers / set_adapter follow PEFT's single-adapter semantics: only the
        # active adapter keeps requires_grad, every other slot is flipped to False. DDP/FSDP
        # registered all slots at wrap time, so restore the all-trainable mask, but only after a
        # real switch -- the steady state (same tenant) must not walk the module tree again.
        if switched:
            self.enable_slot_gradients()

    def deactivate_adapter(self):
        if isinstance(self.module, list):
            for _module in self.module:
                _module.disable_adapter_layers()
        else:
            self.module.disable_adapter_layers()

    def patch_target_parameters(self, module, target_parameters):
        self.target_parameter_manager.patch(module, target_parameters)

    @staticmethod
    def _autocast_adapter_dtype(peft_model, adapter_name: str) -> None:
        """Apply PEFT's own adapter dtype autocast to one preallocated slot.

        ``PeftModel.__init__`` runs ``_cast_adapter_dtype`` (fp16/bf16 -> fp32) for the
        slot created at construction time, but ``PeftModel.add_adapter`` does not. Calling
        it explicitly keeps every preallocated slot on the same dtype PEFT would produce,
        instead of forcing fp32 ourselves. It is a no-op for an fp32 base.
        """
        base = getattr(peft_model, 'base_model', None)
        if base is not None and hasattr(base, '_cast_adapter_dtype'):
            base._cast_adapter_dtype(adapter_name=adapter_name, autocast_adapter_dtype=True)

    @contextmanager
    def adapter(self, tenant_adapter_name: str, disable_lora: bool = False):
        self.activate_adapter(tenant_adapter_name)
        with self.target_parameter_manager.adapter(tenant_adapter_name, disable_lora=disable_lora):
            if disable_lora:
                # Temporarily disable all adapters while keeping optimizer_group active
                with self._disable_lora_context(tenant_adapter_name):
                    yield self.find_lora_by_tenant(tenant_adapter_name).adapter_name
            else:
                yield self.find_lora_by_tenant(tenant_adapter_name).adapter_name

    @contextmanager
    def _disable_lora_context(self, tenant_adapter_name):
        self.deactivate_adapter()
        # disable_adapter_layers flips every slot to requires_grad=False too; the reference
        # forward must keep the trainable set the wrap registered.
        self.enable_slot_gradients()
        try:
            yield
        finally:
            self.activate_adapter(tenant_adapter_name, call_enable=True)

    @contextmanager
    def save_context(self, tenant_adapter_name: str):
        _lora = self.find_lora_by_tenant(tenant_adapter_name)
        adapter_name = _lora.adapter_name

        def _before(_module):
            peft_config = _module.peft_config
            config_dict = {
                tenant_adapter_name if not isinstance(self.module, list) else adapter_name: _lora.tenant_config
            }
            _module.peft_config = config_dict
            _module._peft_config_origin = peft_config
            active_adapter = _module.active_adapter
            _module._active_adapter_origin = active_adapter
            _module.active_adapter = tenant_adapter_name

        def _after(_module):
            _module.peft_config = _module._peft_config_origin
            _module.active_adapter = _module._active_adapter_origin

        if isinstance(self.module, list):
            for _module in self.module:
                _before(_module)
        else:
            _before(self.module)
        try:
            yield adapter_name
        finally:
            if isinstance(self.module, list):
                for _module in self.module:
                    _after(_module)
            else:
                _after(self.module)
        # self.deactivate_adapter()

    def check_length(
        self,
        inputs: Union[InputFeature, List[InputFeature]],
    ):
        if isinstance(inputs, dict):
            inputs = [inputs]
        for index, item in enumerate(inputs):
            if 'input_ids' not in item:
                continue
            length = len(item['input_ids'])
            if length > self.max_length:
                raise ValueError(f'Input length {length} exceeds max_length {self.max_length} at sample {index}')

    def acquire_lora(self, tenant_adapter_name: str, config: LoraConfig) -> str:
        if self.has_lora(tenant_adapter_name):
            raise ValueError(f'Lora {tenant_adapter_name} already exists')
        _available_lora = self._get_available_lora()
        if _available_lora is None:
            raise RuntimeError(f'No lora available for tenant {tenant_adapter_name}. Max loras: {self.max_loras}')
        if config.r > self.max_r:
            raise RuntimeError(f'Too big rank for lora: {config.r}')
        _available_lora.tenant_config = config
        _available_lora.tenant_adapter_name = tenant_adapter_name
        if getattr(config, 'target_parameters', None):
            self.target_parameter_manager.acquire(
                tenant_adapter_name=tenant_adapter_name,
                slot_name=_available_lora.adapter_name,
                config=config,
            )
        logger.info(f'Lora count: {len(self.loras)}, available lora: {self._count_available_loras()}')
        return _available_lora.adapter_name

    def release_lora(self, tenant_adapter_name: str) -> Optional[str]:
        try:
            _lora = self.find_lora_by_tenant(tenant_adapter_name)
            _lora.tenant_config = None
            _lora.tenant_adapter_name = None
            self._load_initial_weights(_lora.adapter_name)
            self.target_parameter_manager.release(tenant_adapter_name)
            logger.info(f'Lora count: {len(self.loras)}, available lora: {self._count_available_loras()}')
        except ValueError:
            return

    def has_lora(self, adapter_name: str) -> bool:
        return len([_lora for _lora in self.loras if _lora.tenant_adapter_name == adapter_name]) > 0

    def find_lora_by_tenant(self, tenant_adapter_name):
        _loras = [_lora for _lora in self.loras if _lora.tenant_adapter_name == tenant_adapter_name]
        if len(_loras) > 0:
            return _loras[0]
        else:
            raise ValueError(f'No lora found for tenant {tenant_adapter_name}')

    def find_lora(self, adapter_name):
        _loras = [_lora for _lora in self.loras if _lora.adapter_name == adapter_name]
        if len(_loras) > 0:
            return _loras[0]
        else:
            raise ValueError(f'No lora found for real adapter_name {adapter_name}')

    def validate_tenant_target_modules(self, target_modules, target_parameters=None) -> None:
        """Ensure every requested target resolves inside the preallocated LoRA layers."""
        if not target_modules and target_parameters:
            return
        modules = self.module if isinstance(self.module, list) else [self.module]
        layers = [name for module in modules for name, layer in module.named_modules() if isinstance(layer, LoraLayer)]
        if target_modules == 'all-linear' or (isinstance(target_modules,
                                                         (list, set)) and 'all-linear' in target_modules):
            return
        if isinstance(target_modules, (list, set)):
            missing = [target for target in target_modules if not any(name.endswith(target) for name in layers)]
            if missing:
                raise ValueError(f'LoRA target_modules are outside the preallocated range: {sorted(missing)}')
            return
        if isinstance(target_modules, str) and any(self.match_target_modules(name, target_modules) for name in layers):
            return
        raise ValueError(f'LoRA target_modules do not resolve inside the preallocated range: {target_modules!r}')

    @staticmethod
    def match_target_modules(
        module_name: str,
        target_modules: Optional[Union[List[str], str]],
    ) -> bool:
        if target_modules is None:
            return False

        if isinstance(target_modules, (list, set)) and len(target_modules) == 0:
            return False

        if isinstance(target_modules, (list, set)) and 'all-linear' in target_modules:
            return True

        if target_modules == 'all-linear':
            return True

        # Strip LoRA-specific suffixes (e.g. ".lora_A.default.weight") so that
        # a full parameter name like "model.layers.0.attn.proj.lora_A.default.weight"
        # can be matched against target_modules like ["attn.proj"].
        cleaned = module_name.removeprefix('base_model.model.')
        if '.lora_' in cleaned:
            cleaned = re.sub(r'\.lora_\w+(\.[\w-]+)*$', '', cleaned)

        if isinstance(target_modules, str):
            return re.fullmatch(target_modules, cleaned) is not None

        if isinstance(target_modules, (list, set)):
            # resolve_lora_targets stores full prefixed layer names (base_model.model....) back into
            # tenant_config.target_modules, so strip the same prefix from the targets as from the name.
            return any(cleaned.endswith(t.removeprefix('base_model.model.')) for t in target_modules)

        return False

    def _patch_lora_forward(_self, name, base_layer: LoraLayer):
        # Note: The Transformers backend also reaches this point to apply the LoRA forward patch.
        # Megatron is an optional dependency; if megatron-core/megatron is missing,
        # we must not crash the entire service just because we try to import megatron modules.
        try:
            from mcore_bridge import LoraParallelLinear as _LoraParallelLinear
        except Exception:  # broad-except
            _LoraParallelLinear = ()

        if isinstance(base_layer, Linear):

            def _linear_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
                self._check_forward_args(x, *args, **kwargs)

                result = self.base_layer(x, *args, **kwargs)
                torch_result_dtype = result.dtype

                lora_A_keys = self.lora_A.keys()
                for active_adapter in self.active_adapters:
                    if active_adapter not in lora_A_keys or self.disable_adapters:
                        continue
                    _lora = _self.find_lora(active_adapter)
                    target_modules = _lora.tenant_config.target_modules
                    if not _self.match_target_modules(self.layer_name, target_modules):
                        continue

                    lora_A = self.lora_A[active_adapter]
                    lora_B = self.lora_B[active_adapter]
                    dropout = self.lora_dropout[_lora.adapter_name]
                    scaling = _lora.tenant_config.lora_alpha / (
                        _lora.tenant_config.r**0.5 if _lora.tenant_config.use_rslora else _lora.tenant_config.r)
                    x = self._cast_input_dtype(x, lora_A.weight.dtype)
                    dropout_x = dropout(x)
                    lora_A_out = torch.nn.functional.linear(
                        dropout_x, lora_A.weight[:_lora.tenant_config.r, :], bias=None)
                    lora_B_out = torch.nn.functional.linear(
                        lora_A_out, lora_B.weight[:, :_lora.tenant_config.r], bias=None)
                    result = result + lora_B_out * scaling
                result = result.to(torch_result_dtype)
                return result

            base_layer.forward = MethodType(_linear_forward, base_layer)
            base_layer.layer_name = name
        elif isinstance(base_layer, Embedding):

            def _embedding_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
                self._check_forward_args(x, *args, **kwargs)

                result = self.base_layer(x, *args, **kwargs)
                torch_result_dtype = result.dtype

                lora_embedding_A_keys = self.lora_embedding_A.keys()
                for active_adapter in self.active_adapters:
                    if active_adapter not in lora_embedding_A_keys or self.disable_adapters:
                        continue
                    _lora = _self.find_lora(active_adapter)
                    target_modules = _lora.tenant_config.target_modules
                    if not _self.match_target_modules(self.layer_name, target_modules):
                        continue

                    embedding_A = self.lora_embedding_A[active_adapter]
                    embedding_B = self.lora_embedding_B[active_adapter]

                    scaling = _lora.tenant_config.lora_alpha / (
                        _lora.tenant_config.r**0.5 if _lora.tenant_config.use_rslora else _lora.tenant_config.r)

                    embedding_A_T = embedding_A.T[:, :_lora.tenant_config.r]
                    embedding_B_T = embedding_B.T[:_lora.tenant_config.r, :]

                    after_A = self._embed(x, embedding_A_T.T)
                    lora_out = after_A @ embedding_B_T.T

                    result = result + lora_out * scaling

                result = result.to(torch_result_dtype)
                return result

            base_layer.forward = MethodType(_embedding_forward, base_layer)
            base_layer.layer_name = name

        elif isinstance(base_layer, _LoraParallelLinear):

            def _megatron_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any):
                from megatron.core.extensions.transformer_engine import (TEGroupedLinear,
                                                                         TELayerNormColumnParallelLinear, TELinear)
                from megatron.core.transformer.moe.router import TopKRouter

                previous_dtype = x.dtype
                if self.disable_adapters and self.merged:
                    self.unmerge()

                if isinstance(self.base_layer, TELayerNormColumnParallelLinear):
                    if self.disable_adapters or self.merged:
                        self.base_layer.return_layernorm_output = False
                        result, bias = self.base_layer(x, *args, **kwargs)
                    else:
                        self.base_layer.return_layernorm_output = True
                        # On NPU the Megatron adaptor stack (imported and patched under
                        # ``_mindspeed_runtime._is_npu``) makes TELayerNormColumnParallelLinear
                        # return ``(result, bias)`` instead of ``((result, x), bias)``. Test the
                        # platform, not whether torch_npu is installed: a CUDA box with the
                        # package present must take the standard branch.
                        if Platform.device_prefix() == 'npu':
                            result, bias = self.base_layer(x, *args, **kwargs)
                        else:
                            (result, x), bias = self.base_layer(x, *args, **kwargs)
                elif isinstance(self.base_layer, (TELinear, TEGroupedLinear)):
                    result, bias = self.base_layer(x, *args, **kwargs)
                elif isinstance(self.base_layer, TopKRouter):
                    with self._patch_router_gating():
                        result, bias = self.base_layer(x, *args, **kwargs)
                else:
                    raise ValueError(f'Unsupported base layer type: {type(self.base_layer)}')

                if not isinstance(self.base_layer, TopKRouter) and not self.disable_adapters and not self.merged:
                    for active_adapter in self.active_adapters:
                        if active_adapter not in self.lora_A.keys():
                            continue

                        _lora = _self.find_lora(active_adapter)
                        target_modules = _lora.tenant_config.target_modules
                        if not _self.match_target_modules(self.layer_name, target_modules):
                            continue

                        lora_A = self.lora_A[active_adapter]
                        lora_B = self.lora_B[active_adapter]
                        dropout = self.lora_dropout[_lora.adapter_name]
                        scaling = _lora.tenant_config.lora_alpha / (
                            _lora.tenant_config.r**0.5 if _lora.tenant_config.use_rslora else _lora.tenant_config.r)

                        dtype = lora_A.weight0.dtype if isinstance(lora_A, TEGroupedLinear) else lora_A.weight.dtype
                        x = x.to(dtype)

                        fp8_context = nullcontext()
                        if getattr(self.config, 'fp8_param', False):
                            import transformer_engine.pytorch as te
                            fp8_context = te.fp8_autocast(enabled=False)
                        with fp8_context:
                            # Keep the backend layer's TP/SP communication and parameter
                            # identities. Mask inactive ranks between A and B instead of
                            # replacing parallel layers with local linear operations.
                            lora_result = (
                                lora_A(dropout(x), *args, **kwargs) if isinstance(lora_A, TEGroupedLinear) else lora_A(
                                    dropout(x)))
                            if isinstance(lora_result, tuple):
                                lora_result = lora_result[0]
                            lora_result = torch.nn.functional.pad(lora_result[..., :_lora.tenant_config.r],
                                                                  (0, _self.max_r - _lora.tenant_config.r))
                            lora_result = (
                                lora_B(lora_result, *args, **kwargs)
                                if isinstance(lora_B, TEGroupedLinear) else lora_B(lora_result))
                            if isinstance(lora_result, tuple):
                                lora_result = lora_result[0]
                        lora_result = lora_result * scaling

                        result = result + lora_result

                result = result.to(previous_dtype)
                return result, bias

            base_layer.forward = MethodType(_megatron_forward, base_layer)
            base_layer.layer_name = name

    def patch(self,
              module: Union[torch.nn.Module, List[torch.nn.Module]],
              target_modules='all-linear',
              *args,
              **kwargs):
        # ``module`` may be a list of model chunks (Megatron); probe the first
        # chunk for the device in that case.
        first_module = module[0] if isinstance(module, (list, tuple)) else module
        module_device = getattr(first_module, 'device', None)
        if module_device is None:
            module_device = next(first_module.parameters()).device
        low_cpu_mem_usage = module_device.type == 'meta'

        base_config = kwargs.get('lora_config', None)
        megatron_targets = None
        if isinstance(module, list):
            requested = base_config.target_modules if base_config is not None else target_modules
            if requested:
                from .megatron import MegatronModel
                requested = [requested] if isinstance(requested, str) else list(requested)
                # Resolve each pristine chunk once; adding a slot changes its module tree.
                megatron_targets = [MegatronModel.get_target_modules(chunk, requested) for chunk in module]
        for i in range(self.max_loras):
            config = deepcopy(base_config) if base_config is not None else None
            if config is None:
                config = LoraConfig(
                    r=self.max_r,
                    target_modules=target_modules,
                    lora_alpha=32,
                    exclude_modules=['o_a_proj'],
                )
            lora_tenant = LoraTenant(index=i, adapter_name=f'lora_{i}', config=config)
            self.loras.append(lora_tenant)

            def _patch_peft(_module):
                if isinstance(_module, PeftModel):
                    _module.add_adapter(lora_tenant.adapter_name, config, low_cpu_mem_usage=low_cpu_mem_usage)
                    self._autocast_adapter_dtype(_module, lora_tenant.adapter_name)
                else:
                    _peft_model: PeftModel = get_peft_model(
                        _module, config, lora_tenant.adapter_name, low_cpu_mem_usage=low_cpu_mem_usage)
                    _module.active_adapters = _peft_model.active_adapters
                    _module = _peft_model

                for name, submodule in _module.named_modules():
                    if isinstance(submodule, LoraLayer):
                        self._patch_lora_forward(name, submodule)
                return _module

            def _patch_megatron(_module, targets):
                _config = deepcopy(config)
                if targets is not None:
                    _config.target_modules = targets
                if isinstance(_module, PeftModel):
                    _module.add_adapter(lora_tenant.adapter_name, _config, low_cpu_mem_usage=low_cpu_mem_usage)
                    self._autocast_adapter_dtype(_module, lora_tenant.adapter_name)
                else:
                    _module = get_peft_model(
                        _module, _config, lora_tenant.adapter_name, low_cpu_mem_usage=low_cpu_mem_usage)

                for name, submodule in _module.named_modules():
                    if isinstance(submodule, LoraLayer):
                        self._patch_lora_forward(name, submodule)
                return _module

            if isinstance(module, list):
                module = [_patch_megatron(chunk, megatron_targets[index] if megatron_targets is not None else None)
                          for index, chunk in enumerate(module)]
            else:
                module = _patch_peft(module)

        # PEFT's add_adapter calls set_adapter(active_adapters) which only keeps the
        # first adapter's requires_grad=True.  We need ALL LoRA params to be trainable
        # so that MegatronDDP registers them all in its gradient buffers (main_grad).
        self.module = module
        modules = module if isinstance(module, list) else [module]
        for chunk in modules:
            for _, parameter in self._named_slot_parameters(chunk):
                parameter.requires_grad_(True)

        if not isinstance(module, list):
            self.lora_layer_names = [name for name, layer in module.named_modules() if isinstance(layer, Linear)]
        return module

    def save_initial_weights(self):
        for i in range(self.max_loras):
            lora_tenant = self.loras[i]
            pattern = re.compile(rf'\.lora_(?:A|embedding_A)\.{re.escape(lora_tenant.adapter_name)}\.')

            def _store_weights(_module):
                for name, parameter in _module.named_parameters():
                    if self._is_target_parameter_lora_name(name):
                        continue
                    if pattern.search(name):
                        lora_tenant.lora_A_weights[name] = self._read_param_tensor(parameter).clone().to('cpu')

            if isinstance(self.module, list):
                for _module in self.module:
                    _store_weights(_module)
            else:
                _store_weights(self.module)

    def load_lora_converter(self, name, parameter, **kwargs):

        def convert_param(name, parameter):
            if 'embedding_A' in name:
                r_saved = parameter.shape[1]
                parameter = torch.cat(
                    (parameter, torch.zeros(parameter.shape[0], self.max_r - r_saved).to(parameter.dtype)), dim=1)
            elif 'embedding_B' in name:
                r_saved = parameter.shape[0]
                parameter = torch.cat(
                    (parameter, torch.zeros(self.max_r - r_saved, parameter.shape[1]).to(parameter.dtype)), dim=0)
            elif '_A' in name:
                r_saved = parameter.shape[0]
                parameter = torch.cat(
                    (parameter, torch.zeros(self.max_r - r_saved, parameter.shape[1]).to(parameter.dtype)), dim=0)
            elif '_B' in name:
                r_saved = parameter.shape[1]
                parameter = torch.cat(
                    (parameter, torch.zeros(parameter.shape[0], self.max_r - r_saved).to(parameter.dtype)), dim=1)
            return name, parameter

        if isinstance(parameter, torch.Tensor):
            return convert_param(name, parameter)
        elif 'lazytensor' in parameter.__class__.__name__.lower():

            def _loader(self):
                tensor = self.loader_origin()
                return convert_param(name, tensor)[1]

            parameter.loader_origin = parameter.loader
            parameter.loader = MethodType(_loader, parameter)
            return name, parameter

    @contextmanager
    def save_hf_key_context(self, adapter_name):
        """Temporarily mask LoraParallelLinear modules not in target_modules.

        The bridge uses ``isinstance(module, LoraParallelLinear)`` to detect LoRA
        layers during export.  For MultiLora every linear is pre-wrapped in
        LoraParallelLinear (pre-allocated slots), but only a subset defined by
        ``target_modules`` should actually be exported.

        Because the bridge yields HF-format keys while ``target_modules`` uses
        Megatron-format names, post-hoc key matching in ``save_lora_converter``
        fails.  This context manager side-steps the problem by temporarily
        replacing ``__class__`` of non-target modules so that the bridge's
        ``isinstance`` check returns *False* and skips them entirely.
        """
        try:
            from mcore_bridge import LoraParallelLinear as _LoraParallelLinear
        except ImportError:
            yield
            return

        _lora = self.find_lora(adapter_name)
        target_modules = _lora.tenant_config.target_modules

        # 'all-linear' matches everything — no patching needed
        if target_modules == 'all-linear' or (isinstance(target_modules,
                                                         (list, set)) and 'all-linear' in target_modules):
            yield
            return

        # Create a sibling class with compatible memory layout that is NOT
        # recognised as LoraParallelLinear by isinstance.
        _ExcludedLinear = type('_ExcludedLinear', _LoraParallelLinear.__bases__, {})

        patched = []  # (module, original_class)
        modules_list = self.module if isinstance(self.module, list) else [self.module]

        for _module in modules_list:
            for name, sub_module in _module.named_modules():
                if isinstance(sub_module, _LoraParallelLinear):
                    if not self.match_target_modules(name, target_modules):
                        patched.append((sub_module, sub_module.__class__))
                        sub_module.__class__ = _ExcludedLinear

        try:
            yield
        finally:
            for sub_module, original_class in patched:
                sub_module.__class__ = original_class

    def save_lora_converter(self, name, parameter, adapter_name):
        _lora = self.find_lora(adapter_name)
        # Skip weights belonging to OTHER adapters
        if re.search(r'\.lora_\w+\.\w+\.', name) and not re.search(rf'\.lora_\w+\.{adapter_name}\.', name):
            return None
        # target_modules filtering is handled by save_hf_key_context (class
        # patching makes the bridge skip non-target modules entirely), so we
        # only check the adapter-name / weight pattern here.
        if re.search(rf'\.lora_\w+\.({adapter_name}|weight)', name):
            _param = self._slice_rank_tensor(name, self._read_param_tensor(parameter), _lora.tenant_config.r)
            if _param is not None:
                _param = _param.clone()
            name = name.replace(f'.{_lora.adapter_name}.', '.')
            return name, _param
        else:
            return None

    def set_state_dict(self, tenant_adapter_name, state_dict):
        _lora = self.find_lora_by_tenant(tenant_adapter_name)
        pattern = re.compile(rf'\.lora_\w+\.{re.escape(_lora.adapter_name)}\.')

        def _load_weights(_module):
            for name, parameter in _module.named_parameters():
                if self._is_target_parameter_lora_name(name):
                    continue
                if pattern.search(name) and self.match_target_modules(name, _lora.tenant_config.target_modules):
                    state_key = name.replace(f'.{_lora.adapter_name}.', '.')
                    target_tensor = self._read_param_tensor(parameter)
                    if target_tensor is None:
                        continue
                    target_tensor = target_tensor.clone()
                    src_tensor = state_dict[state_key].to(dtype=target_tensor.dtype, device=target_tensor.device)
                    self._copy_rank_tensor(name, target_tensor, src_tensor)
                    self._write_param_tensor(parameter, target_tensor)

        if isinstance(self.module, list):
            for _module in self.module:
                _load_weights(_module)
        else:
            _load_weights(self.module)
        if getattr(_lora.tenant_config, 'target_parameters', None):
            self.target_parameter_manager.set_state_dict(tenant_adapter_name, state_dict)

    def get_state_dict(self, tenant_adapter_name):
        state_dict = {}
        _lora = self.find_lora_by_tenant(tenant_adapter_name)
        pattern = re.compile(rf'\.lora_\w+\.{re.escape(_lora.adapter_name)}\.')

        def _get_weights(_module):
            state_dict = {}
            for name, parameter in _module.named_parameters():
                if self._is_target_parameter_lora_name(name):
                    continue
                if pattern.search(name) and self.match_target_modules(name, _lora.tenant_config.target_modules):
                    _param = self._slice_rank_tensor(name, self._read_param_tensor(parameter), _lora.tenant_config.r)
                    if _param is None:
                        continue
                    name = name.replace(f'.{_lora.adapter_name}.', '.')
                    state_dict[name] = _param
            return state_dict

        if isinstance(self.module, list):
            for _module in self.module:
                state_dict.update(_get_weights(_module))
        else:
            state_dict = _get_weights(self.module)
        if getattr(_lora.tenant_config, 'target_parameters', None):
            target_state_dict = self.target_parameter_manager.get_state_dict(tenant_adapter_name)
            overlap = state_dict.keys() & target_state_dict.keys()
            if overlap:
                raise ValueError(f'Duplicate LoRA state keys: {sorted(overlap)[:5]}')
            state_dict.update(target_state_dict)
        return state_dict

    def _load_initial_weights(self, origin_adapter_name):
        _lora = self.find_lora(origin_adapter_name)
        pattern_A = re.compile(rf'\.lora_(?:A|embedding_A)\.{origin_adapter_name}\.')
        pattern_B = re.compile(rf'\.lora_(?:B|embedding_B)\.{origin_adapter_name}\.')

        def _load_initial_weights(_module):
            for name, parameter in _module.named_parameters():
                if self._is_target_parameter_lora_name(name):
                    continue
                if pattern_A.search(name):
                    local_param = self._read_param_tensor(parameter)
                    if local_param is not None:
                        value = _lora.lora_A_weights[name].to(dtype=parameter.dtype, device=local_param.device)
                        self._write_param_tensor(parameter, value)
                if pattern_B.search(name):
                    local_param = self._read_param_tensor(parameter)
                    if local_param is not None:
                        self._write_param_tensor(parameter, torch.zeros_like(local_param))

        if isinstance(self.module, list):
            for _module in self.module:
                _load_initial_weights(_module)
        else:
            _load_initial_weights(self.module)

    @staticmethod
    def _active_lora_numel(name, parameter, r: int) -> int:
        """Count the active LoRA rank from shape without slicing the tensor."""
        shape = parameter.shape
        if len(shape) != 2:
            return parameter.numel()
        if 'embedding_A' in name:
            rank_dim = 1
        elif 'embedding_B' in name or '_A' in name:
            rank_dim = 0
        elif '_B' in name:
            rank_dim = 1
        else:
            return parameter.numel()

        dims = [int(shape[0]), int(shape[1])]
        dims[rank_dim] = min(r, dims[rank_dim])
        return dims[0] * dims[1]

    def get_nb_trainable_parameters(self, tenant_adapter_name) -> tuple[int, int]:
        r"""
        Returns the number of trainable parameters and the number of all parameters in the model.
        """
        _lora = self.find_lora_by_tenant(tenant_adapter_name)
        adapter_name = _lora.adapter_name
        pattern = re.compile(rf'\.lora_\w+\.{re.escape(adapter_name)}\.')

        def _count_trainable_parameters(_module):
            trainable_params = 0
            all_param = 0
            for name, param in _module.named_parameters():
                if not pattern.search(name) and 'lora_' in name:
                    # Other lora
                    continue
                if pattern.search(name) and not self.match_target_modules(name, _lora.tenant_config.target_modules):
                    # lora not match target_modules
                    continue

                if pattern.search(name):
                    num_params = self._active_lora_numel(name, param, _lora.tenant_config.r)
                else:
                    num_params = param.numel()
                if num_params == 0 and hasattr(param, 'ds_numel'):
                    num_params = param.ds_numel

                if param.__class__.__name__ == 'Params4bit':
                    if hasattr(param, 'element_size'):
                        num_bytes = param.element_size()
                    elif not hasattr(param, 'quant_storage'):
                        num_bytes = 1
                    else:
                        num_bytes = param.quant_storage.itemsize
                    num_params = num_params * 2 * num_bytes

                all_param += num_params
                if param.requires_grad:
                    trainable_params += num_params
            return trainable_params, all_param

        trainable_params = 0
        all_param = 0
        if isinstance(self.module, list):
            for _module in self.module:
                _trainable, _all = _count_trainable_parameters(_module)
                trainable_params += _trainable
                all_param += _all
        else:
            trainable_params, all_param = _count_trainable_parameters(self.module)

        return trainable_params, all_param

    def get_trainable_parameters_example(self, tenant_adapter_name):
        trainable_param_names = []
        _lora = self.find_lora_by_tenant(tenant_adapter_name)
        adapter_name = _lora.adapter_name
        pattern = re.compile(rf'\.lora_\w+\.{re.escape(adapter_name)}\.')

        def _get_parameters(_module):
            for name, parameter in _module.named_parameters():
                if parameter.requires_grad and pattern.search(name) and self.match_target_modules(
                        name, _lora.tenant_config.target_modules):
                    name = name.replace(f'A.{adapter_name}', f'A.{tenant_adapter_name}')
                    name = name.replace(f'B.{adapter_name}', f'B.{tenant_adapter_name}')
                    trainable_param_names.append(name)

        if isinstance(self.module, list):
            for _module in self.module:
                _get_parameters(_module)
        else:
            _get_parameters(self.module)

        trainable_param_names = trainable_param_names[:5] + ['...'] + trainable_param_names[-5:]
        trainable_param_names = '\n'.join(trainable_param_names)
        return trainable_param_names

    def get_target_parameter_trainable_parameters(self, tenant_adapter_name):
        return {
            name: parameter
            for name, parameter in self.target_parameter_manager.named_slot_parameters(tenant_adapter_name)
        }
