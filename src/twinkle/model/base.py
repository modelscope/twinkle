# Copyright (c) ModelScope Contributors. All rights reserved.
import os
import re
import shutil
import torch
from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from itertools import chain
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Protocol, Tuple, Type, Union

from twinkle import Platform, remote_function, torch_util
from twinkle.data_format import InputFeature, ModelOutput
from twinkle.hub import HubOperation
from twinkle.loss.base import Loss
from twinkle.metric import Metric
from twinkle.model.tasks import ALL_HEAD_MODULE_NAMES, get_task_spec_obj, native_classification_head_spec
from twinkle.patch import Patch, apply_patch
from twinkle.perf import timed
from twinkle.processor import InputProcessor
from twinkle.processor.tasks import get_task_spec
from twinkle.template import Template
from twinkle.utils.framework import Framework

if TYPE_CHECKING:
    from torch.optim import Optimizer
    from torch.optim.lr_scheduler import LRScheduler
    from transformers import PreTrainedModel, PretrainedConfig

from twinkle.utils.logger import get_logger as _get_logger
from twinkle.utils.storage import LocalDiskStorage, Storage, WriteLease

_logger = _get_logger()


def warn_cumulative_metric_state_not_restored(optimizer_config, backend: str) -> None:
    """Warn that cumulative metric accumulators are not restored on a full resume.

    Checkpoints persist weights/optimizer/scheduler/scaler/RNG/progress, but registered metrics'
    in-memory accumulators are not saved: a resumed run's cumulative statistics cover only the
    post-resume window (per-step metrics are unaffected).
    """
    from twinkle.utils import get_logger
    names = []
    for status in (getattr(optimizer_config, 'train_status', None), getattr(optimizer_config, 'eval_status', None)):
        names += [type(m).__name__ for m in (getattr(status, 'metrics', None) or [])]
    if names:
        get_logger().warning(
            'Cumulative metric state is not part of the checkpoint (%s backend): registered '
            'metrics %s keep only post-resume accumulation; counters built up before the '
            'checkpoint are not restored. Per-step calculate_metric values are unaffected.', backend,
            sorted(set(names)))


def copy_checkpoint_args(output_dir: str, checkpoint_dir: str) -> None:
    """Copy the run-level CLI metadata into a completed local checkpoint (master rank).

    The local-only form the server-side model classes use: their checkpoints always live
    on the server's local disk, so they never take a write lease (see
    :func:`stage_checkpoint_args` for the lease-based form a training run's save uses).
    """
    if not Platform.is_master():
        return
    LocalDiskStorage().copy_into_local(os.path.join(output_dir, 'args.json'), os.path.join(checkpoint_dir, 'args.json'))


def stage_checkpoint_args(output_dir: str, lease: WriteLease) -> None:
    """Stage the run-level CLI metadata into the checkpoint's write lease on the master rank.

    The lease carries the write: the real checkpoint dir for a local destination,
    the staging copy a remote flush uploads together with the rest of the save.
    """
    if not Platform.is_master():
        return
    lease.storage.copy_into_local(os.path.join(output_dir, 'args.json'), os.path.join(lease.path, 'args.json'))


def set_vision_tower_checkpointing(tower: Any,
                                   tower_name: str,
                                   enabled: bool,
                                   gc_kwargs: Optional[Dict[str, Any]],
                                   *,
                                   input_require_grads: bool = False) -> None:
    """Turn gradient checkpointing on or off on one HF vision tower; warn and skip if it does not support it.

    ``input_require_grads`` (the megatron backend) also calls ``tower.enable_input_require_grads()`` after
    enabling, which keeps gradients flowing through the tower when the input embedding is frozen.
    """
    from twinkle.utils import get_logger
    try:
        if enabled:
            if gc_kwargs:
                tower.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
            else:
                tower.gradient_checkpointing_enable()
            if input_require_grads:
                tower.enable_input_require_grads()
        else:
            tower.gradient_checkpointing_disable()
    except (NotImplementedError, AttributeError, ValueError) as exc:
        get_logger().warning(f'vision-tower gradient checkpointing skipped for {tower_name}: {exc}')


#: A checkpoint is resumable when any of these markers lands (trainer_state.json, the HF-format

#: The family twinkle's and ms-swift's own saves belong to: exactly ``checkpoint-<step>``, ``checkpoint-step-<step>``
#: and ``checkpoint-final`` (user-named dirs such as ``checkpoint-best-50`` are never part of it).
_DEFAULT_FAMILY = re.compile(r'checkpoint-(?:step-)?\d+|checkpoint-final')


def _rotation_family(name: str) -> Optional['re.Pattern']:
    """The directories a save named ``name`` rotates with, or None when it has no family.

    The default family above, else every ``<prefix><step>`` sharing the save's own prefix (``math-grpo-checkpoint-5``
    rotates with ``math-grpo-checkpoint-<n>`` only). A name without a trailing step (``last-checkpoint``) is a single
    fixed directory. The family only scopes what rotation may touch; it never decides order.
    """
    if _DEFAULT_FAMILY.fullmatch(name):
        return _DEFAULT_FAMILY
    match = re.fullmatch(r'(.*\D)\d+', name)
    return re.compile(re.escape(match.group(1)) + r'\d+') if match else None


_unrotated_names: set = set()


def write_task_head_checkpoint(checkpoint_dir: str, state: Dict[str, Any]) -> None:
    """Write an already collected task head using slot-independent checkpoint keys."""
    if not state:
        return
    from safetensors.torch import save_file
    save_file({
        key: value.contiguous()
        for key, value in state.items()
    }, os.path.join(checkpoint_dir, 'task_head.safetensors'))


def split_head_adapter_key(key: str, head_names) -> Optional[Tuple[str, str]]:
    """ ``(head_name, relative_key)`` for a unified head checkpoint key, else None.

    The one save/load convention for heads stored as PEFT modules_to_save keys: the normalized
    on-disk form ``base_model.model.<head>.<weight|bias>`` and the raw wrapper form
    ``...<head>.modules_to_save.<adapter>.<rel...>`` (whole subtree, decision submodules included).
    A wrapper-form key outside ``head_names`` raises -- silently dropping it would lose weights.
    """
    if '.modules_to_save.' in key:
        before, after = key.split('.modules_to_save.', 1)
        head_name = before.split('.')[-1]
        if head_name not in head_names:
            raise ValueError(f'modules_to_save module {head_name!r} (key {key!r}) is not a classification/scoring '
                             'head; only head modules_to_save keys ride the task-head slot.')
        rel = after.split('.', 1)[1] if '.' in after else ''
        if not rel:
            raise ValueError(f'head modules_to_save key {key!r} has no parameter/buffer leaf under the head module.')
        return head_name, rel
    if key.startswith('base_model.model.'):
        parts = key.split('.')
        # The head name sits right after the base_model.model. prefix (parts[2]); the rest is the
        # relative subtree -- a shallow SeqClsHead leaf (score.weight) or a decision head's whole
        # submodule tree (scoring_head.mlp.weight). A LoRA pair on a head-named module is NOT a
        # modules_to_save head key and must stay with the adapter's LoRA weights.
        if len(parts) >= 4:
            head_name, rel = parts[2], '.'.join(parts[3:])
            if head_name in head_names and '.lora_' not in key and 'lora_embedding' not in key:
                return head_name, rel
    return None


def split_head_adapter_state(weights: Dict[str, Any], head_names=ALL_HEAD_MODULE_NAMES) -> Dict[str, Any]:
    """``{relative_key: tensor}`` for the head keys of an adapter state dict (:func:`split_head_adapter_key`
    on every key). The relative keys name the head's own tensors, so one dict restores into an attached
    head or a bound task-head slot alike."""
    lifted = {}
    for key, value in weights.items():
        split = split_head_adapter_key(key, head_names)
        if split is not None:
            lifted[split[1]] = value
    return lifted


def read_head_adapter_state(adapter_dir: str, head_names=ALL_HEAD_MODULE_NAMES) -> Dict[str, Any]:
    """:func:`split_head_adapter_state` of ``<adapter_dir>/adapter_model.safetensors``, reading only the
    head tensors. ``{}`` when the adapter carries no head keys."""
    path = os.path.join(adapter_dir, 'adapter_model.safetensors')
    if not os.path.isfile(path):
        return {}
    from safetensors import safe_open

    lifted = {}
    with safe_open(path, framework='pt') as f:
        for key in f.keys():
            split = split_head_adapter_key(key, head_names)
            if split is not None:
                lifted[split[1]] = f.get_tensor(key)
    return lifted


def accept_head_modules_to_save(config, task: Optional[str]) -> None:
    """Multi-tenant hosts: a LoRA config's ``modules_to_save`` naming only readout heads is accepted on a
    task that binds a head -- the head rides the tenant's task-head slot, so drop the names and let the
    load restore the head weights from the adapter. Any other module, or a head on a head-less task,
    is refused."""
    if not config.modules_to_save:
        return
    other = [name for name in config.modules_to_save if name not in ALL_HEAD_MODULE_NAMES]
    binds_head = task is not None and get_task_spec_obj(task).row().readout
    if other or not binds_head:
        raise ValueError('modules_to_save is not supported for a multi-tenant LoRA adapter.')
    config.modules_to_save = None


def with_head_modules_to_save(config, head_module_names: List[str]):
    """A copy of the PEFT ``config`` whose ``modules_to_save`` also names ``head_module_names`` (the
    attached readout head unified into the adapter's keys); the input config is left untouched."""
    from dataclasses import replace

    existing = list(config.modules_to_save or [])
    return replace(config, modules_to_save=existing + [n for n in head_module_names if n not in existing])


def rotate_checkpoints(output_dir: str, current_checkpoint_dir: str, save_total_limit: Optional[int]) -> None:
    """Retain the newest completed checkpoint directories, always protecting the current save.

    Only the current save's family is touched (see :func:`_rotation_family`). Which directories are complete, in
    what order, and which unfinished ones may go is the storage's call (:meth:`Storage.checkpoint_states`): never
    the names. Unfinished saves that are not provably crashed are left alone.
    """
    if save_total_limit is None:
        return
    if save_total_limit < 1:
        raise ValueError('save_total_limit must be >= 1.')
    if not Platform.is_master():
        return
    current_name = os.path.basename(current_checkpoint_dir.rstrip('/'))
    family = _rotation_family(current_name)
    if family is None:
        if current_name not in _unrotated_names:
            _unrotated_names.add(current_name)
            from twinkle.utils import get_logger
            get_logger().warning(f'save_total_limit rotates saves named <prefix><step> (or checkpoint-final); '
                                 f'{current_name!r} has no step, so nothing is rotated for it.')
        return
    storage = Storage.from_url(output_dir)
    if not storage.is_dir(output_dir):
        return
    checkpoints = []
    for state in storage.checkpoint_states(output_dir, family, current_checkpoint_dir):
        is_current = storage.same_dir(state.path, current_checkpoint_dir)
        if state.crashed and not is_current:
            storage.delete_tree(state.path)
        elif state.complete:
            checkpoints.append((is_current, state.order, state.name, state.path))
    checkpoints.sort()
    for _, _, _, checkpoint_path in checkpoints[:-save_total_limit]:
        storage.delete_tree(checkpoint_path)


# Trajectory fields ``TrainableModel._rollout_features`` lifts into loss kwargs on training calls.
# The names match the loss kwargs exactly; token-level fields are response-framed on both sides.
_LIFTED_TRAJECTORY_FIELDS = (
    'rollout_logps',
    'rollout_topk_ids',
    'rollout_topk_logps',
    'sampling_masks',
    'advantages',
    'returns',
    'ref_logps',
    'teacher_logps',
    'old_logps',
    'old_values',
    'truncated',
)


def _freeze_then_activate(named_params,
                          *,
                          freeze_ratio: float = 0.0,
                          freeze_names=(),
                          freeze_regex: Optional[str] = None,
                          trainable_names=(),
                          trainable_regex: Optional[str] = None) -> None:
    """Mutate ``requires_grad`` on ``(name, param)`` pairs: freeze_* then trainable_*.

    Matching: cumulative-element-count ratio via bisect, name-prefix ``startswith``, regex
    ``search``; an invalid regex raises (a bad pattern must fail the run, not freeze nothing).
    """
    from bisect import bisect_right

    if freeze_ratio > 0:
        cumulative = []
        running = 0
        for _, param in named_params:
            running += param.numel()
            cumulative.append(running)
        n_freeze = int(running * freeze_ratio)
        idx = bisect_right(cumulative, n_freeze)
        for _, param in named_params[:idx]:
            param.requires_grad = False

    if freeze_names:
        for name, param in named_params:
            if any(name.startswith(prefix) for prefix in freeze_names):
                param.requires_grad = False

    if freeze_regex is not None:
        pattern = re.compile(freeze_regex)
        for name, param in named_params:
            if pattern.search(name):
                param.requires_grad = False

    if trainable_names:
        for name, param in named_params:
            if any(name.startswith(prefix) for prefix in trainable_names):
                param.requires_grad = True

    if trainable_regex is not None:
        pattern = re.compile(trainable_regex)
        for name, param in named_params:
            if pattern.search(name):
                param.requires_grad = True


def _tower_freeze_names(tower_prefixes, freeze_towers):
    """Split multimodal tower roles into (freeze_names, trainable_names) for a full-parameter run.

    ``tower_prefixes`` maps each role to module-name prefixes in the CALLING backend's name space;
    ``freeze_towers`` maps role -> bool. A non-frozen aligner is added to trainable_names so it
    survives a later broad freeze/ratio; the generator is always frozen. An empty partition (a
    plain LLM) yields empty lists, leaving the knobs inert.
    """
    freeze_names, trainable_names = [], []
    for role in ('language_model', 'vision_tower', 'aligner'):
        prefixes = list(tower_prefixes.get(role) or [])
        if freeze_towers.get(role):
            freeze_names.extend(prefixes)
        elif role == 'aligner':
            trainable_names.extend(prefixes)
    freeze_names.extend(tower_prefixes.get('generator') or [])
    return freeze_names, trainable_names


class ModelLoaderProtocol(Protocol):
    """The construction hooks twinkle's model backends call on a caller-supplied ``model_loader``.

    transformers: config -> processor -> model, each paired with a ``process_*`` post-hook
    (non-source native FSDP ranks use ``build_model_from_config`` instead of checkpoint loading);
    megatron: only ``build_config`` / ``process_config``. A structural contract, deliberately NOT
    a base class: twinkle never imports or ``isinstance``-checks the concrete loader.
    """

    def prepare(self,
                model_dir: str,
                *,
                trust_remote_code: Optional[bool] = None,
                revision: Optional[str] = None,
                torch_dtype: Optional['torch.dtype'] = None,
                attn_implementation: Optional[str] = None,
                rope_scaling: Optional[Any] = None,
                max_model_len: Optional[int] = None) -> Tuple['PretrainedConfig', Any]:
        """config -> processor as one sequence (``build_config``/``process_config``/``build_processor``/
        ``process_tokenizer`` under the loader's remote-code module lock), with the rope override applied
        to the config before the model builds."""
        ...

    def checkpoint_load_args(self, model_dir: str) -> Dict[str, Any]:
        """The load-affecting keys (new_special_tokens / rope_scaling / max_model_len) a checkpoint
        persisted in its args.json, so the engine reaches prepare/finalize_load with training-side values."""
        ...

    def build_config(self, model_dir: str, **kwargs) -> 'PretrainedConfig':
        ...

    def process_config(self, config: 'PretrainedConfig') -> 'PretrainedConfig':
        ...

    def build_processor(self, model_dir: str, config: 'PretrainedConfig', **kwargs) -> Any:
        ...

    def process_tokenizer(self, tokenizer: Any) -> Any:
        ...

    def build_model(self, model_dir: str, config: 'PretrainedConfig', processor: Any, **kwargs) -> 'PreTrainedModel':
        ...

    def build_model_from_config(self, config: 'PretrainedConfig', processor: Any, **kwargs) -> 'PreTrainedModel':
        """Construct without checkpoint I/O, inside the backend's empty-weight context."""
        ...

    def process_model(self, model: 'PreTrainedModel') -> 'PreTrainedModel':
        ...

    def finalize_load(self,
                      model: Optional['PreTrainedModel'],
                      processor: Any,
                      info: Any,
                      model_dir: str,
                      *,
                      new_special_tokens: Optional[list] = None,
                      pad_token_id: Optional[int] = None) -> int:
        """Post-build steps shared by the training builder and the transformers sampler engine:
        grow the encoding tokenizer with the training new special tokens, normalize pad/eos, attach
        model_info / model_meta / model_dir, initialize generation_config and write pad_token_id.
        ``model=None`` finalizes the processor alone; ``new_special_tokens=None`` resolves them from
        the checkpoint args.json. Returns the resolved pad id. Training-only steps stay in the builder."""
        ...

    def prepare_model_for_training(self, model: 'PreTrainedModel', strategy: Any) -> None:
        """Optional post-tuning hook, executed on the worker before strategy wrapping."""
        ...

    needs_full_params_during_load: bool
    """Optional declaration (default absent = False): the loader must see unpartitioned parameters
    while loading, e.g. to move a frozen table to host before a sharder flattens it. ZeRO-3 then
    defers partitioning until after ``prepare_model_for_training``."""


def _collect_lend_headroom(results, device_mesh=None):
    """The least headroom over the workers; ``None`` when any of them could not measure."""
    values = [value for value in results if value is not None]
    if not results or len(values) != len(results):
        return None
    return min(values)


def _collect_temperatures(results, device_mesh):
    values = [value for value in results if value is not None]
    if not values or any(value != values[0] for value in values[1:]):
        raise ValueError('Expected consistent task-head temperatures on all head ranks.')
    return values[0]


class TrainableModel(ABC):
    """The backend-agnostic training surface.

    The abstract methods below are grouped by lifecycle stage -- read this class
    as the table of contents for a model's life:

    - forward / forward_only / forward_backward / calculate_loss / backward:  compute
    - step / zero_grad / lr_step / clip_grad_norm / clip_grad_and_step:  optimization
    - save / load / get_state_dict / resume_from_checkpoint:  persistence
    - set_template / set_processor / add_adapter_to_model / apply_patch / set_loss
      / set_optimizer / set_lr_scheduler / add_metric:  assembly
    - offload_to_cpu / reload_to_gpu / empty_cache / upload_to_hub:  resource lifecycle

    Weight streaming into a sampler/reference (send_weights and friends) lives on
    CheckpointEngineMixin, not here: it is transport protocol, not model surface.
    """

    _checkpoint_engine = None
    _async_write_executor: Optional[ThreadPoolExecutor] = None
    _async_write_future: Optional[Future] = None
    #: write leases whose save returned but whose seal still waits on every rank's write landing;
    #: run at the next join, which every participating rank enters. None until an async save runs.
    _pending_write_leases: Optional[list] = None

    # -- async checkpoint persistence: stage synchronously (device/collective work), then hand the
    # write closure to submit_async_write; one write in flight, failures re-raised at the next join.

    def _stage(self) -> None:
        """Hook for subclasses needing extra synchronous staging work before a write is submitted."""

    def submit_async_write(self, fn: Callable[[], None]) -> None:
        """Run ``fn`` (pure file I/O over already-staged CPU payloads) on the background writer."""
        executor = self._async_save_executor()
        self._join_async_save()
        self._async_write_future = executor.submit(fn)

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def wait_async_saves(self) -> None:
        """Join and re-raise any failure from the in-flight background write."""
        self._join_async_save()

    def _async_save_executor(self) -> ThreadPoolExecutor:
        # Lazily created so instances that never save asynchronously pay nothing.
        if self._async_write_executor is None:
            self._async_write_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='async-save')
        return self._async_write_executor

    def _join_async_save(self) -> None:
        # The deferred seal runs only here on the main thread (cross-rank exchange), never in the
        # tail; by now every lease's files are uploaded, so the seal is one collective per lease.
        leases, self._pending_write_leases = self._pending_write_leases, None
        future = self._async_write_future
        error = None
        if future is not None:
            self._async_write_future = None
            try:
                future.result()
            except BaseException as e:
                # A failed write must never be sealed: its markers would vouch for files that never
                # landed. Re-raised after the ranks have exchanged outcomes.
                error = e
        for lease in leases or ():
            # Every lease still reaches its seal: a rank that stopped at the first failure
            # would leave its peers waiting in the next collective.
            try:
                lease.seal(error)
            except BaseException as e:
                error = error or e
        # The storage layer's own background uploads (upload_mode='background') seal at the same
        # all-rank points, so the last one is not left unsealed when training ends.
        try:
            Storage.seal_uploads()
        except BaseException as e:
            error = error or e
        if error is not None:
            raise error

    def _join_saves_to(self, checkpoint_dir: str) -> None:
        """Before re-saving ``checkpoint_dir``, finish an earlier save of it that is still in flight.

        Otherwise that save's late seal would publish its manifest over the new save's in-progress marker (and
        the new files), so a failed re-save would look complete. Every rank has the same pending saves.
        """
        pending = {lease.target for lease in (self._pending_write_leases or ())} | Storage.pending_targets()
        if any(Storage.from_url(checkpoint_dir).same_dir(target, checkpoint_dir) for target in pending):
            self._wait_pending_saves()

    def _wait_pending_saves(self) -> None:
        """Join and seal every in-flight save (all ranks); backends with more async channels extend it."""
        self._join_async_save()

    def _open_checkpoint(self, output_dir: str, name: str, *, markers=(), save_total_limit=None) -> WriteLease:
        """The lease a save writes into: the checkpoint directory itself locally, a staging copy remotely.

        An earlier save of the same name that is still in flight is finished first, and the lease rotates the
        checkpoint family once the save is sealed.
        """
        checkpoint_dir = os.path.join(output_dir, name)
        self._join_saves_to(checkpoint_dir)
        lease = Storage.from_url(checkpoint_dir).write_lease(checkpoint_dir, markers=markers)
        lease.rotate = lambda: rotate_checkpoints(output_dir, lease.target, save_total_limit)
        return lease

    def _defer_lease_seal(self, lease: WriteLease) -> None:
        """Queue an async save's lease for the next join's seal; from here the save is written."""
        lease.handed_off = True
        if self._pending_write_leases is None:
            self._pending_write_leases = []
        self._pending_write_leases.append(lease)

    def shutdown_async_saves(self) -> None:
        """Join any in-flight write and retire the writer thread (idempotent)."""
        self._join_async_save()
        executor = self._async_write_executor
        if executor is not None:
            self._async_write_executor = None
            executor.shutdown(wait=True)

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def close(self) -> None:
        """Finish outstanding checkpoint writes before releasing this model's replicas."""
        self.shutdown_async_saves()

    def __del__(self):
        # Garbage collection runs at no point every rank shares, so with several ranks it must not seal (a seal is
        # a collective): it only lets the local writes finish and says what is left unsealed; close() /
        # wait_async_saves() seal. A single process has no peers to wait for, so it still seals.
        # No imports here: a model collected at interpreter shutdown can no longer import anything.
        executor = getattr(self, '_async_write_executor', None)
        pending = getattr(self, '_pending_write_leases', None) or []
        if executor is None and not pending:
            return
        dist = torch.distributed
        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
            self.shutdown_async_saves()
            return
        if executor is not None:
            self._async_write_executor = None
            executor.shutdown(wait=True)
        _logger.warning(f'{type(self).__name__} was collected with checkpoint writes not sealed '
                        f'({len(pending)} pending); call close() or wait_async_saves() before '
                        'dropping the model, or those checkpoints have no completion manifest.')

    @abstractmethod
    def forward(self, *, inputs: Dict[str, Any], **kwargs) -> ModelOutput:
        ...

    @abstractmethod
    def forward_only(self, *, inputs: Dict[str, Any], **kwargs) -> ModelOutput:
        ...

    @abstractmethod
    def calculate_loss(self, **kwargs) -> float:
        ...

    @abstractmethod
    def backward(self, **kwargs) -> None:
        ...

    @abstractmethod
    def forward_backward(self, *, inputs: Dict[str, Any], **kwargs) -> ModelOutput:
        ...

    @abstractmethod
    def clip_grad_norm(self, max_grad_norm: float = 1.0, norm_type=2, **kwargs) -> float:
        ...

    @abstractmethod
    def step(self, **kwargs) -> None:
        ...

    @abstractmethod
    def zero_grad(self, **kwargs) -> None:
        ...

    @abstractmethod
    def lr_step(self, **kwargs) -> None:
        ...

    @abstractmethod
    def clip_grad_and_step(self,
                           max_grad_norm: float = 1.0,
                           norm_type=2,
                           return_metrics: bool = False,
                           **kwargs) -> None:
        ...

    @abstractmethod
    def set_loss(self, loss_cls: Union[Loss, Type[Loss], str, Callable[[InputFeature, ModelOutput, ...],
                                                                       'torch.Tensor']], **kwargs) -> None:
        ...

    @abstractmethod
    def set_optimizer(self, optimizer_cls: Union['Optimizer', Type['Optimizer'], str], **kwargs) -> None:
        ...

    @abstractmethod
    def set_lr_scheduler(self, scheduler_cls: Union['LRScheduler', Type['LRScheduler'], str], **kwargs) -> None:
        ...

    @abstractmethod
    def save(self, name: str, output_dir: Optional[str] = None, **kwargs) -> str:
        ...

    @abstractmethod
    def load(self, name: str, output_dir: Optional[str] = None, **kwargs) -> None:
        ...

    @abstractmethod
    def get_state_dict(self, **kwargs) -> Dict[str, Any]:
        ...

    @abstractmethod
    def resume_from_checkpoint(self,
                               checkpoint_dir: str,
                               *,
                               resume_only_model: bool = False,
                               **kwargs) -> Dict[str, Any]:
        ...

    @remote_function()
    def apply_patch(self, patch_cls: Union[Patch, Type[Patch], str], **kwargs) -> None:
        """Apply a :class:`Patch` to the wrapped module (worker-side; both backends share this)."""
        apply_patch(self.model, patch_cls, **kwargs)

    @abstractmethod
    def add_metric(self, metric_cls: Union[Metric, str], is_training: Optional[bool] = None, **kwargs) -> None:
        ...

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def remove_metric(self, metric_type: type, *, adapter_name: Optional[str] = None) -> None:
        """Strip metrics that are instances of ``metric_type`` from a group's train/eval statuses.

        Runs worker-side (``dispatch='all'``, blocking): under Ray the driver proxy has no
        ``optimizer_group``, so the strip must happen on every rank like :meth:`add_metric`.
        """
        name = adapter_name if adapter_name is not None else self._get_default_group()
        optimizer_config = self.optimizer_group[name]
        for status in (optimizer_config.train_status, optimizer_config.eval_status):
            status.metrics = [m for m in status.metrics if not isinstance(m, metric_type)]

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def perf_on(self, *, profiler_spec=None):
        """Enable profiling on this model's unwrapped modules."""
        from twinkle.perf import Perf
        model = self.strategy.unwrap_model(self.model)
        self._profiler = Perf.enable_process(model=model, profiler_spec=profiler_spec)

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def release_eval_cache(self, *, adapter_name: Optional[str] = None) -> None:
        """Drop the last forward_only outputs and return cached device blocks."""
        name = adapter_name if adapter_name is not None else self._get_default_group()
        status = self.optimizer_group[name].eval_status
        status.inputs = None
        status.outputs = None
        status.forward_kwargs = {}
        torch_util.empty_cache()

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def release_ipc_rows(self, row_keys: List[str]) -> None:
        """Release exported CUDA IPC rows after the receiver has mapped their handles."""
        from twinkle.utils.ipc import release_cuda_ipc_rows

        release_cuda_ipc_rows(row_keys)

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def memory_stats(self, *, synchronize: bool = False) -> dict[str, int]:
        """Raw per-rank allocator peaks and host RAM in bytes; no cross-rank reduction."""
        from twinkle import Platform
        from twinkle.perf.stats import memory_stats

        return memory_stats(synchronize=synchronize, device_prefix=Platform.device_prefix())

    @abstractmethod
    def calculate_metric(self, is_training: bool, **kwargs) -> Dict[str, Any]:
        ...

    @abstractmethod
    def empty_cache(self, **kwargs) -> None:
        ...

    @abstractmethod
    def add_adapter_to_model(self, adapter_name: str, config_or_dir, **kwargs) -> None:
        ...

    # -- attached readout heads: one lifecycle, backend hooks -----------------------
    # Multi-LoRA host defaults kept even by subclasses overriding __init__ wholesale (slot-less host).
    _default_head_task: Optional[str] = None
    _default_num_labels: Optional[int] = None
    task_head_slots: Optional[Any] = None

    def _head_model_path(self) -> str:
        """Where the decision families' loader replays its build from."""
        raise NotImplementedError

    def _task_head_host(self):
        """The module the head hangs off; the single-model state hooks read it."""
        raise NotImplementedError

    def _task_head_is_master(self) -> bool:
        """Which rank writes the head file."""
        raise NotImplementedError

    def _build_task_head(self, task, task_head_loader=None, num_labels=None):
        """Build the readout task's head, the two flavours at twinkle.module.head.

        decision heads are family artifacts -- the loader's (module, class) NAME ships
        from the driver and replays the build here; the seq_cls family builds its
        standard head from the config (+ num_labels). Placement (device / dtype /
        attachment names) stays with the caller -- backend-specific by design."""
        import importlib
        spec_obj = get_task_spec_obj(task)
        if not spec_obj.row().readout:
            raise ValueError(f'task={task!r} carries no readout head; nothing to attach.')
        if task == 'decision':
            if task_head_loader is None:
                raise ValueError("task='decision' needs task_head_loader=(module, class) to rebuild its family head.")
            module_name, loader_name = task_head_loader
            loader_cls = getattr(importlib.import_module(module_name), loader_name)
            processor = self._default_tokenizer
            if processor is None:
                from transformers import AutoTokenizer
                processor = AutoTokenizer.from_pretrained(self.tokenizer_id, trust_remote_code=True)
                self._default_tokenizer = processor
            return loader_cls.build_task_head(self._head_model_path(), self.hf_config, processor)
        if task_head_loader is not None:
            raise ValueError('task_head_loader is the decision families\' head replay; '
                             f'task={task!r} builds its standard head from the config instead.')
        return spec_obj.build_head(self.hf_config, num_labels)

    def _attached_head(self, adapter_name):
        """Resolve an adapter head, or either registered alias on a single-head host."""
        host = self._task_head_host()
        heads = getattr(host, 'task_heads', None)
        if heads is None:
            head = getattr(host, 'task_head', None)
            return head if head is not None else getattr(host, 'scoring_head', None)
        return heads.get(adapter_name)

    def _params_read_scope(self, params):
        """Hold ``params`` fully readable for the reads made inside the block.

        A strategy that partitions parameters (DeepSpeed ZeRO-3) gathers them on entry and re-partitions
        on exit; the default leaves them as they are."""
        return nullcontext()

    def _task_head_state(self, adapter_name: Optional[str]) -> Dict[str, Any]:
        """The head's parameters and calibration buffers under slot-independent keys.

        Default (single-model) form reads the head hanging on the host; MultiLora
        hosts override this with their slot-pool export."""
        head = self._attached_head(adapter_name)
        if head is None:
            return {}
        tensors = list(chain(head.named_parameters(), head.named_buffers()))
        with self._params_read_scope([tensor for _name, tensor in tensors]):
            return {
                f'task_head.{name}': torch_util.to_local_tensor(tensor).detach().clone().cpu()
                for name, tensor in tensors
            }

    def _task_head_carries_on_this_rank(self) -> bool:
        """Whether THIS rank is expected to hold the head at all. True by default;
        the megatron backend overrides it -- only the last pipeline stage carries
        heads, so their absence on earlier stages is the layout, not a mismatch."""
        return True

    def _restore_task_head_state(self, adapter_name: Optional[str], state: Dict[str, Any]) -> None:
        """Write a ``_task_head_state`` snapshot back in place; MultiLora hosts override
        this with their slot-pool import. An empty snapshot passes -- every host checks
        the OTHER side's emptiness, never its own (a rank without slots skips, a
        checkpoint written head-less stays head-less)."""
        head = self._attached_head(adapter_name)
        if head is None:
            if state and self._task_head_carries_on_this_rank():
                raise ValueError(f'task_head checkpoint has keys {sorted(state)} but adapter {adapter_name!r} '
                                 'carries no head to restore them into.')
            return
        params = dict(head.named_parameters())
        tensors = {**params, **dict(head.named_buffers())}
        expected = {f'task_head.{name}' for name in tensors}
        legacy = {f'task_head.{name}' for name in params}
        if set(state) not in (expected, legacy):
            raise ValueError(f'task_head checkpoint keys {sorted(state)} do not match the head it '
                             f'restores: expected {sorted(expected)}.')
        for key, value in state.items():
            tensor = tensors[key[len('task_head.'):]]
            if value.shape != tensor.shape:
                raise ValueError(f'task-head shape mismatch for {key}: {value.shape} != {tensor.shape}')
        for key, value in state.items():
            torch_util.copy_tensor_(tensors[key[len('task_head.'):]], value)

    @remote_function(dispatch='all', collect=_collect_temperatures, lazy_collect=False, sync=True)
    def task_head_temperatures(self, *, adapter_name: str = 'default', update: Optional[dict] = None):
        """Collectively read or replace head temperatures; every rank calls with the same update.

        Local torchrun bypasses the Ray collector, so the model process group also collects
        here. This gives head-less PP stages the same return dict as the head-owning stage
        and checks every rank's validation before any buffer is changed.
        """
        error, values, writes = None, None, []
        try:
            values, writes = self._prepare_task_head_temperatures(adapter_name, update)
        except Exception as exc:
            error = str(exc)
        states = Framework.all_gather_object((error, values), self.device_mesh)
        errors = [message for message, _ in states if message is not None]
        if errors:
            raise ValueError(f'Task-head temperature validation failed: {errors[0]}')
        result = _collect_temperatures([value for _, value in states], self.device_mesh)
        if update is not None:
            for buffer, value in writes:
                torch_util.copy_tensor_(buffer, value)
        return result

    def _prepare_task_head_temperatures(self, adapter_name, update):
        """Validate local buffers and prepare writes without mutating any rank's head."""
        import torch

        if not self._task_head_carries_on_this_rank():
            return None, []
        head = self._attached_head(adapter_name)
        if head is None:
            if update is not None:
                raise ValueError('No task head is attached to this training handle.')
            return {'temperatures': None}, []
        buffers = dict(head.named_buffers(recurse=False))
        kind = buffers.get('temperatures', buffers.get('temps'))
        global_t = buffers.get('head_temperature')
        if kind is None and global_t is None and update is None:
            return {'temperatures': None}, []
        if (kind is None or kind.ndim != 1 or not kind.numel() or not kind.is_floating_point()
                or (global_t is not None and (global_t.ndim != 0 or not global_t.is_floating_point()))):
            raise ValueError('Expected a task-head temperature vector and an optional scalar buffer.')
        names = ('global_temperature', 'kind_temperatures')
        if update is not None and (not isinstance(update, dict) or set(update) != set(names)):
            raise ValueError(f'Temperature updates must contain exactly {names}.')
        values, writes = {}, []
        for name, buffer in zip(names, (global_t, kind)):
            if update is not None and (buffer is None) != (update[name] is None):
                raise ValueError(f'{name} must match the attached head buffer layout.')
            if buffer is None:
                values[name] = None
                continue
            value = (
                torch_util.to_local_tensor(buffer).detach().cpu() if update is None else torch.as_tensor(
                    update[name], dtype=buffer.dtype, device='cpu'))
            if value.shape != buffer.shape or not (value.isfinite() & (value > 0)).all():
                raise ValueError(f'{name} must have shape {tuple(buffer.shape)} and finite positive values.')
            values[name] = value.tolist()
            writes.append((buffer, value))
        return {'temperatures': values}, writes

    def _task_head_adapter_keys(self, adapter_name: Optional[str], head_state: Dict[str, Any]) -> tuple:
        """Convert an attached readout head's ``task_head.*`` snapshot into the PEFT ``modules_to_save``
        keys a native-head adapter stores, so a remote-attached checkpoint is key-identical to the
        local native one. Returns ``(extra_adapter_state, modules_to_save_names)``; ``({}, [])`` for a
        head-less task. Load-side inverse: :func:`split_head_adapter_key`.

        A standard SeqClsHead writes its classifier Linear under the family's native head name
        (``score`` for Qwen3_5), shallow weight/bias leaves. A decision / custom head writes its WHOLE
        subtree (params AND non-persistent calibration buffers) under the canonical ``scoring_head``
        name; the slot export already excludes the ``_output_embeddings`` alias (not a registered
        submodule), so no backbone vocab copy lands here. Both normalize the wrapper segments away,
        exactly as ``normalize_adapter_keys`` renders a native ``modules_to_save`` head."""
        if not head_state:
            return {}, []
        from twinkle.module.head import SeqClsHead
        head = self._attached_head(adapter_name)
        if isinstance(head, SeqClsHead):
            spec = native_classification_head_spec(self.hf_config)
            save_name = spec['name'] if spec is not None else 'classifier'
            extra = {}
            for key, value in head_state.items():
                leaf = key[len('task_head.'):].split('.')[-1]
                extra[f'base_model.model.{save_name}.{leaf}'] = value
            # Register only the head name actually written: vLLM's modules_to_save whitelist is
            # ['classifier', 'score'], so listing every native head name (incl. output_layer) would
            # make the checkpoint unloadable there. The family's own head name is the one that rides.
            return extra, [save_name]
        # decision / custom head: the whole subtree rides under scoring_head (its canonical mount).
        extra = {f'base_model.model.scoring_head.{key[len("task_head."):]}': value for key, value in head_state.items()}
        return extra, ['scoring_head']

    def _restore_head_adapter_keys(self, lifted: Dict[str, Any], adapter_name: Optional[str]) -> bool:
        """Write unified head keys (``{relative_key: tensor}``, :func:`split_head_adapter_state`) into the
        attached head / the adapter's bound task-head slot. False when there is nothing to restore or a
        native-head model owns them (peft / the mcore bridge loads modules_to_save itself); head keys
        on a host that carries no head for the adapter fail loudly."""
        if not lifted:
            return False
        head = self._attached_head(adapter_name)
        slots = self.task_head_slots
        if head is None and slots is not None and adapter_name in slots.bindings:
            head = slots.head_of(adapter_name, self._task_head_host())
        if head is None and (slots is None or adapter_name not in slots.bindings):
            if slots is not None:
                raise ValueError(f'checkpoint contains task-head weights ({sorted(lifted)[:3]}...) but adapter '
                                 f'{adapter_name!r} binds no task-head slot; the model and the checkpoint disagree '
                                 'on the head task.')
            # Single-model native head: peft / the mcore bridge loads modules_to_save itself.
            return False
        from twinkle.module.head import SeqClsHead

        state = {}
        for rel, value in lifted.items():
            # A standard SeqClsHead wraps its Linear under 'classifier' (the disk name is the family's
            # native head, e.g. score.weight -> classifier.weight); a decision head's subtree maps as is.
            name = f'classifier.{rel.split(".")[-1]}' if isinstance(head, SeqClsHead) else rel
            state[f'task_head.{name}'] = value
        self._restore_task_head_state(adapter_name, state)
        return True

    def _load_task_head_from_adapter(self, checkpoint_dir: str, adapter_name: Optional[str]) -> bool:
        """:meth:`_restore_head_adapter_keys` of the unified head keys in ``checkpoint_dir``'s adapter."""
        return self._restore_head_adapter_keys(read_head_adapter_state(checkpoint_dir), adapter_name)

    def _load_task_head(self, checkpoint_dir: str, adapter_name: Optional[str]) -> None:
        """Restore a checkpoint's trained head: unified ``modules_to_save`` keys inside
        adapter_model.safetensors first; a legacy ``task_head.safetensors`` sidecar as the fallback."""
        if not self._load_task_head_from_adapter(checkpoint_dir, adapter_name):
            self._load_task_head_checkpoint(checkpoint_dir, adapter_name)

    def _save_task_head_checkpoint(self, checkpoint_dir: str, adapter_name: Optional[str]) -> None:
        """Gather the attached head on participating ranks and write it on the master."""
        state = self._task_head_state(adapter_name)
        if state and self._task_head_is_master():
            write_task_head_checkpoint(checkpoint_dir, state)

    def _load_task_head_checkpoint(self, checkpoint_dir: str, adapter_name: Optional[str]) -> None:
        """Restore the attached head from task_head.safetensors; head-less legacy
        checkpoints (no file) load unchanged, a head checkpoint on a host without the
        head fails loudly rather than training a random-init one."""
        path = os.path.join(checkpoint_dir, 'task_head.safetensors')
        if not os.path.exists(path):
            return
        from safetensors.torch import load_file
        self._restore_task_head_state(adapter_name, load_file(path))

    @abstractmethod
    def set_template(self, template_cls: Union[Template, Type[Template], str], **kwargs) -> None:
        ...

    @abstractmethod
    def set_processor(self, processor_cls: Union[InputProcessor, Type[InputProcessor], str], **kwargs) -> None:
        ...

    @abstractmethod
    def get_train_configs(self, **kwargs) -> str:
        ...

    @staticmethod
    def _detach_outputs(outputs):
        """Strip the autograd history off the tensors a call returns to its caller.

        DeepSpeed output tensors carry backward-hook state holding the engine's ProcessGroup,
        which cannot pickle for a remote return; backward has already run. Containers are walked
        too. Backends that detach at their loss boundary (Megatron) need this only for misses.
        """
        import torch

        if isinstance(outputs, torch.Tensor):
            return outputs.detach()
        if isinstance(outputs, dict):
            return {key: TrainableModel._detach_outputs(value) for key, value in outputs.items()}
        if isinstance(outputs, (list, tuple)):
            detached = [TrainableModel._detach_outputs(value) for value in outputs]
            return tuple(detached) if isinstance(outputs, tuple) else detached
        return outputs

    @staticmethod
    def _not_encoded(inputs):
        """True when ``inputs`` has not been run through the input processor yet.

        Descends to the first leaf dict so a packed batch (list[list[InputFeature]], flattened
        only later in prepare_inputs) is probed correctly; a no-op for flat dict / list[dict].
        """
        while isinstance(inputs, (list, tuple)):
            if not inputs:
                return False
            inputs = inputs[0]
        assert isinstance(inputs, dict)
        # A row is encoded once it carries ANY *input_ids field: embedding/reranker rows are
        # GROUP-shaped (prefixed keys); a raw Trajectory never carries one, so the suffix test is safe.
        return not any(
            k in ('input_ids', 'input_embedding') or k.endswith('_input_ids') or k.endswith('_input_embedding')
            for k in inputs)

    @staticmethod
    def _rollout_features(inputs, kwargs: Dict[str, Any], *, lift: bool) -> tuple:
        """Split rollout trajectories into model features and the loss's columns.

        Only features go to the processor; with ``lift``, trajectory columns fill the loss kwargs
        (``rollout_logps`` / ``sampling_masks`` / training targets) unless the caller passed the
        same kwarg — then both sides must agree or the call is rejected. Other inputs pass through.
        """
        rows = inputs if isinstance(inputs, list) else [inputs]
        if not rows or not isinstance(rows[0], dict) or 'response_token_ids' not in rows[0]:
            return inputs, kwargs
        if lift:
            from twinkle.utils.torch_utils import values_agree
            kwargs = dict(kwargs)
            for field in _LIFTED_TRAJECTORY_FIELDS:
                row_values = [row.get(field) for row in rows]
                if field == 'truncated':
                    # an untruncated episode carries False and a row without the fact trains
                    # normally too -- only a True flag masks the loss (with overlong_filter on).
                    row_values = [bool(value) for value in row_values]
                if not any(value is not None for value in row_values):
                    continue
                existing = kwargs.get(field)
                if existing is None:
                    kwargs[field] = row_values
                elif not values_agree(existing, row_values):
                    # Both sides present: the explicit kwarg wins only when it repeats the same
                    # values; a silent override would mask a stale parallel list.
                    raise ValueError(f'kwarg {field!r} is also set on the trajectories and disagrees; '
                                     'pass one of them, not two different values')
        # The processor's model view is the text whitelist PLUS the family payload its template
        # staged (decision_meta, target_probs, ...); the text whitelist alone would drop that
        # payload here, before collate can read it, and the readout then sees no meta at all.
        from twinkle.template.contract.encoding import model_payload_keys
        features = []
        for row in rows:
            keys = InputProcessor.FEATURE_KEYS | model_payload_keys(row)
            features.append({key: value for key, value in row.items() if key in keys})
        return (features if isinstance(inputs, list) else features[0]), kwargs

    # -- response-framed forward_only output (shared by both backends) ------------------

    ALLOWED_OUTPUT_FIELDS = frozenset({'logps', 'values', 'entropies', 'logits', 'embeddings', 'routed_experts'})

    @staticmethod
    def resolve_output_frame_request(kwargs: Dict[str, Any]) -> tuple:
        """Validate the ``output_frame`` / ``output_fields`` request riding a forward kwargs dict.

        Returns ``(output_frame, output_fields_or_None, task)`` without popping: the kwargs flow on
        to the single-batch / micro-batch callees, which pop the controls themselves.
        """
        output_frame = kwargs.get('output_frame', 'sequence')
        if output_frame not in ('sequence', 'response'):
            raise ValueError(f'output_frame must be "sequence" or "response", got {output_frame!r}')
        output_fields = kwargs.get('output_fields')
        if output_fields is not None:
            if isinstance(output_fields, str) or not isinstance(output_fields, (list, tuple, set, frozenset)):
                raise TypeError('output_fields must be a sequence of field names, not a bare string')
            unknown = set(output_fields) - TrainableModel.ALLOWED_OUTPUT_FIELDS
            if unknown:
                raise ValueError(f'output_fields names unknown fields {sorted(unknown)}; '
                                 f'allowed: {sorted(TrainableModel.ALLOWED_OUTPUT_FIELDS)}')
        task = kwargs.get('task', 'causal_lm')
        if output_frame == 'response' and not get_task_spec(task).token_level_labels:
            raise ValueError(f'task {task!r} has no token-level labels; output_frame="response" does not apply')
        if output_fields and 'embeddings' in output_fields and task != 'embedding':
            raise ValueError(f'output_fields requested "embeddings" but task {task!r} does not produce them')
        return output_frame, (frozenset(output_fields) if output_fields else None), task

    @staticmethod
    def tokenizer_fingerprint(tokenizer) -> Optional[str]:
        """A comparable identity for the tokenizer whose labels indexed a forward."""
        if tokenizer is None:
            return None
        name = getattr(tokenizer, 'name_or_path', None) or type(tokenizer).__name__
        return f'{name}#{getattr(tokenizer, "vocab_size", "")}'

    @staticmethod
    def _capture_response_rows(inputs) -> Optional[list]:
        """Row identity (episode_id / response_token_ids) captured before feature splitting.

        Returns ``None`` when no row carries identity (plain encoded features); the list stays
        aligned with the input rows so micro-batch slicing and DP dispatch keep it in step.
        """
        rows = inputs if isinstance(inputs, list) else [inputs]
        if not rows or not isinstance(rows[0], dict):
            return None
        if not any('episode_id' in row or 'response_token_ids' in row for row in rows):
            return None
        return [{
            'episode_id': row.get('episode_id'),
            'response_token_ids': row.get('response_token_ids')
        } for row in rows]

    @staticmethod
    def _response_logits_array(row):
        """Transport one response logits row on CPU without losing precision."""
        row = row.detach()
        if row.dtype == torch.bfloat16:
            # fp16 has the same exponent range needed here and more mantissa bits, so normal
            # bfloat16 values round-trip exactly; anything else stays fp32.
            magnitude = row.abs()
            finite = torch.isfinite(row).all()
            in_range = ((magnitude == 0) | ((magnitude >= 2.0**-14) & (magnitude <= 65504))).all()
            safe = bool(finite & in_range)
            if safe:
                return row.to(device='cpu', dtype=torch.float16).numpy()
            return row.to(device='cpu', dtype=torch.float32).numpy()
        if row.dtype in (torch.float16, torch.float32):
            if row.device.type == 'cpu':
                return row.numpy()
            # Pinned D2H is an order of magnitude faster than the pageable path; the caching host
            # allocator reuses the block on later steps.
            pinned = torch.empty(row.shape, dtype=row.dtype, pin_memory=True)
            pinned.copy_(row)
            return pinned.numpy()
        return row.to(device='cpu', dtype=torch.float32).numpy()

    @staticmethod
    def project_response_frame(outputs: Dict[str, Any],
                               *,
                               labels,
                               completion_mask,
                               rows,
                               tokenizer,
                               keep_logits_on_device: bool = False) -> Dict[str, Any]:
        """Project a forward_only public return copy onto per-sample response rows.

        Runs at the public boundary only, on the copied return value. Token-level channels become
        per-sample numeric lists over response positions (``labels != -100`` intersected with
        ``completion_mask`` when present); logits rows are converted to CPU arrays (exact float16
        when a bfloat16 row fits that range, otherwise float32), or kept on the CUDA device when
        ``keep_logits_on_device`` asks for same-GPU IPC transport. Other fields keep their frames
        (``field_frames``).
        Derived response ids are cross-checked against the input row's ``response_token_ids``.
        """
        if labels is None:
            raise ValueError('output_frame="response" requires labels in the forward batch')
        # Labels may be the batched [B, L] tensor (transformers single-batch path) or the per-row
        # list the megatron micro-batch adapter flattens; both index row-wise below.
        batch = len(labels) if isinstance(labels, (list, tuple)) else labels.shape[0]
        if rows is not None and len(rows) != batch:
            raise ValueError(f'response identity rows ({len(rows)}) do not match the forward batch ({batch})')
        positions_rows: list = []
        token_rows: list = []
        for i in range(batch):
            label_row = labels[i]
            mask = label_row != -100
            if completion_mask is not None:
                mask = mask & (completion_mask[i] != 0)
            positions = mask.nonzero(as_tuple=False).squeeze(-1)
            token_ids = label_row[positions].tolist()
            if rows is not None and rows[i].get('response_token_ids') is not None:
                declared = list(rows[i]['response_token_ids'])
                if declared != token_ids:
                    raise ValueError(
                        f'row {i} declared response_token_ids of {len(declared)} entries but the forward labels '
                        f'carry {token_ids}: the rows and this forward are not the same sequences')
            positions_rows.append(positions.tolist())
            token_rows.append(token_ids)
        projected = dict(outputs)
        frames: Dict[str, str] = {}
        for key in ('logps', 'values', 'entropies'):
            channel = outputs.get(key)
            if channel is None:
                continue
            rows_out = []
            for i, positions in enumerate(positions_rows):
                values = channel[i][positions]
                rows_out.append([float(v) for v in (values.tolist() if hasattr(values, 'tolist') else values)])
            projected[key] = rows_out
            frames[key] = 'response'
        logits = outputs.get('logits')
        if logits is not None:
            if isinstance(logits, torch.Tensor):
                if logits.ndim != 3:
                    raise ValueError(f'response-framed logits must be [batch, seq, vocab], got {tuple(logits.shape)}.')
                logits_rows = [
                    logits[i].index_select(0, torch.tensor(positions, device=logits.device, dtype=torch.long))
                    for i, positions in enumerate(positions_rows)
                ]
            elif isinstance(logits, (list, tuple)):
                if len(logits) == batch and all(isinstance(row, torch.Tensor) and row.ndim == 2 for row in logits):
                    logits_rows = [
                        row.index_select(0, torch.tensor(positions, device=row.device, dtype=torch.long))
                        for row, positions in zip(logits, positions_rows)
                    ]
                else:
                    flat = []
                    for item in logits:
                        row = item if isinstance(item, torch.Tensor) else torch.as_tensor(item)
                        if row.ndim == 2:
                            flat.append(row)
                        elif row.ndim == 3:
                            flat.extend(row.unbind(0))
                        else:
                            raise ValueError(f'logits rows must be 2-D or 3-D tensors, got {tuple(row.shape)}.')
                    if len(flat) != batch:
                        raise ValueError(f'logits carry {len(flat)} rows for a {batch}-row forward.')
                    logits_rows = [
                        row.index_select(0, torch.tensor(positions, device=row.device, dtype=torch.long))
                        for row, positions in zip(flat, positions_rows)
                    ]
            else:
                raise ValueError(f'unsupported logits container {type(logits).__name__}.')
            if keep_logits_on_device and all(
                    isinstance(row, torch.Tensor) and row.device.type == 'cuda' for row in logits_rows):
                projected['logits'] = logits_rows
            else:
                projected['logits'] = [TrainableModel._response_logits_array(row) for row in logits_rows]
            frames['logits'] = 'response'
        if outputs.get('embeddings') is not None:
            frames['embeddings'] = 'row'
        if outputs.get('routed_experts') is not None:
            frames['routed_experts'] = 'sequence'
        projected['field_frames'] = frames
        projected['response_token_ids'] = token_rows
        if rows is not None:
            episode_ids = [row.get('episode_id') for row in rows]
            if any(episode_id is not None for episode_id in episode_ids):
                if any(episode_id is None for episode_id in episode_ids):
                    raise ValueError('inconsistent episode_id presence across input rows')
                projected['episode_ids'] = episode_ids
        projected['tokenizer_fingerprint'] = TrainableModel.tokenizer_fingerprint(
            getattr(tokenizer, 'tokenizer', tokenizer) if tokenizer is not None else None)
        return projected

    def upload_to_hub(self,
                      checkpoint_dir: str,
                      hub_model_id: str,
                      hub_token: Optional[str] = None,
                      async_upload: bool = True) -> None:
        """Upload model checkpoint to hub.

        Args:
            checkpoint_dir: The directory path of the checkpoint to upload.
            hub_model_id: The hub model id.
            hub_token: The hub token (optional).
            async_upload: Whether to use async upload (default: True).
        """
        if async_upload:
            HubOperation.async_push_to_hub(
                repo_id=hub_model_id, folder_path=checkpoint_dir, token=hub_token, private=True)
        else:
            HubOperation.push_to_hub(repo_id=hub_model_id, folder_path=checkpoint_dir, token=hub_token, private=True)

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    @timed
    def offload_to_cpu(self,
                       *,
                       offload_model: bool = True,
                       offload_optimizer: bool = True,
                       gc_min_free_fraction: float | None = None) -> None:
        """Hand this rank's training memory back so a colocated process can use the device.

        Driver-facing handle over ``strategy.offload_to_cpu(model, optimizer)``; runs on every
        rank and blocks until finished (the colocated sampler is a separate actor). Optimizer
        state travels with the weights. ``offload_model`` / ``offload_optimizer`` select which
        piece moves (both default on); both false still releases the caching allocator.
        Megatron-FSDP refuses when a piece is requested (its storage is not DDP buckets).
        """
        if not offload_model and not offload_optimizer:
            from twinkle.model.offload import record_offload, release_caching_allocator
            record_offload(self.strategy, model=False, optimizer=False)
            if gc_min_free_fraction is None:
                release_caching_allocator()
            else:
                release_caching_allocator(min_free_fraction=gc_min_free_fraction)
            return
        optimizer = self._colocation_optimizer() if offload_optimizer else None
        if offload_model:
            # Keep the historical positional call so strategies and tests that only accept
            # (model, optimizer) keep working when both pieces move.
            self.strategy.offload_to_cpu(self.model, optimizer)
        else:
            self.strategy.offload_to_cpu(self.model, optimizer, offload_model=False)

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    @timed
    def reload_to_gpu(self) -> None:
        """Bring back what :meth:`offload_to_cpu` released, to the device it was moved off.

        Decorated for the same reason as :meth:`offload_to_cpu`, and blocking so the trainer's next
        step cannot start on weights the workers have not finished moving back.
        """
        self.strategy.reload_to_gpu(self.model, self._colocation_optimizer())

    @remote_function(dispatch='all', collect=_collect_lend_headroom, lazy_collect=False, sync=True)
    def lend_headroom(self, engine_memory_fraction: float) -> Optional[float]:
        """Headroom for lending this rank's device to a colocated engine, as a fraction of the card.

        Called right after :meth:`offload_to_cpu`: releases unused allocator blocks, measures free
        memory and subtracts the engine's reserve (``engine_memory_fraction``). Negative means the
        engine cannot start; the answer is the minimum over ranks, ``None`` when the platform has
        no free-memory query.
        """
        import torch.distributed as dist

        from twinkle.model.offload import release_caching_allocator

        release_caching_allocator()
        memory = Platform.mem_get_info()
        headroom = None if memory is None else memory[0] / memory[1] - float(engine_memory_fraction)
        if dist.is_available() and dist.is_initialized():
            # The platform's object-collective group, as in task_head_temperatures.
            states = Framework.all_gather_object(headroom, self.device_mesh)
            known = [state for state in states if state is not None]
            if len(known) != len(states):
                return None
            headroom = min(known)
        return headroom

    def _colocation_optimizer(self) -> Optional['Optimizer']:
        """The default group's optimizer, or None before one exists.

        Resolved through the group on every call rather than cached: a model offloaded before its
        optimizer is built -- a frozen reference model, or the rollout phase of a colocated step --
        offloads its weights alone and returns None here instead of raising on a missing optimizer.
        """
        group = self.optimizer_group.get(self._get_default_group())
        return group.optimizer if group is not None else None

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def set_eval_mode(self, enabled: bool = True) -> None:
        """Put this rank's module tree in eval (enabled) or train mode, blocking on every rank."""
        model = self.strategy.unwrap_model(self.model)
        modules = model if isinstance(model, (list, tuple)) else [model]
        for module in modules:
            module.train(not enabled)
        wrappers = self.model if isinstance(self.model, (list, tuple)) else [self.model]
        for module in wrappers:
            module.training = not enabled
        self._eval_mode = bool(enabled)

    @remote_function(dispatch='all', collect='none', lazy_collect=False)
    def freeze_parameters(
        self,
        *,
        freeze_ratio: float = 0.0,
        freeze_names=(),
        freeze_regex: Optional[str] = None,
        trainable_names=(),
        trainable_regex: Optional[str] = None,
        freeze_towers: dict[str, bool] | None = None,
    ) -> None:
        """Set ``requires_grad`` on this rank's parameters for full-parameter freeze / activate.

        Runs on every rank and blocks; must be called BEFORE the optimizer is constructed.
        Order is load-bearing: freeze first (ratio, name-prefix, regex), then activate
        (name-prefix, regex), so ``trainable_*`` WINS over ``freeze_*``. Does NOT reset the whole
        model to trainable first, so loader-level freezes survive.

        ``freeze_towers`` (role -> bool) resolves prefixes in THIS backend's name space via
        :meth:`_tower_prefixes` and folds into the same lists; explicit ``trainable_parameters``
        still wins. ``freeze_ratio`` counts by cumulative element count and is only meaningful
        when every rank holds the same slice; pipeline-parallel runs must reject it at the config
        layer.
        """
        self._apply_parameter_freezes(
            freeze_ratio=freeze_ratio,
            freeze_names=freeze_names,
            freeze_regex=freeze_regex,
            trainable_names=trainable_names,
            trainable_regex=trainable_regex,
            freeze_towers=freeze_towers)

    def _apply_parameter_freezes(
        self,
        *,
        freeze_ratio: float = 0.0,
        freeze_names=(),
        freeze_regex: Optional[str] = None,
        trainable_names=(),
        trainable_regex: Optional[str] = None,
        freeze_towers: dict[str, bool] | None = None,
    ) -> None:
        """Shared body of :meth:`freeze_parameters`, also callable during construction."""
        model = self.strategy.unwrap_model(self.model)
        modules = model if isinstance(model, (list, tuple)) else [model]
        named = []
        for module in modules:
            named.extend(module.named_parameters())
        if freeze_towers:
            tower_freeze, tower_trainable = _tower_freeze_names(self._tower_prefixes(), freeze_towers)
            freeze_names = list(freeze_names or ()) + tower_freeze
            trainable_names = list(trainable_names or ()) + tower_trainable
        _freeze_then_activate(
            named,
            freeze_ratio=freeze_ratio,
            freeze_names=freeze_names,
            freeze_regex=freeze_regex,
            trainable_names=trainable_names,
            trainable_regex=trainable_regex)
        # A just-frozen tower must stop building a graph; backends without the helper skip it.
        patch_frozen_towers = getattr(self, '_patch_frozen_towers', None)
        if patch_frozen_towers is not None:
            for module in modules:
                patch_frozen_towers(module)

    def _tower_prefixes(self) -> dict[str, Any]:
        """Multimodal tower role -> module-name prefixes in THIS backend's parameter-name space.

        The base has no partition (empty mapping), so ``freeze_towers`` is inert unless overridden;
        keeping resolution backend-side lets callers pass the same knobs to either backend.
        """
        return {}

    def _should_bind_device_id_for_process_group(self, backend: str) -> bool:
        # Platform hook: CUDA/NPU bind lazily-built communicators to the device;
        # XPU's BKCL crashes on a bound id in later subgroup splits.
        return Platform.get_platform().binds_device_id_to_process_group()

    def _try_init_process_group(self, force: bool = False):
        """Initialise the default process group if nothing has yet.

        ``force`` serves the Megatron backends: mcore's
        ``initialize_model_parallel`` asserts an initialised group even at
        world_size==1, so a single-rank MegatronModel must init unconditionally
        (the ray worker env carries MASTER_ADDR/PORT/RANK/WORLD_SIZE for every
        group size; torchrun does the same locally).
        """
        from twinkle.utils.torch_utils import ensure_default_process_group

        ensure_default_process_group(force=force, should_bind_device_id=self._should_bind_device_id_for_process_group)
