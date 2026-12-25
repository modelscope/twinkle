# Copyright (c) ModelScope Contributors. All rights reserved.
"""Mapping-driven kernel replacement.

``kernelize(model, mapping)`` installs the mapping entry by entry onto the
model: keys are replacement targets (HF class objects or dotted-path
strings), values are direct impls / ``HubRef`` / ``KernelChoice`` (picks an
impl by backend priority, see ``twinkle.kernel.registry``). How each entry
is installed is decided by the installer:
``KernelChoice.installer`` → ``OpDefinition.installer`` → ``default_installer``.

Public API: ``kernelize``, ``hub`` (re-exported from ``twinkle.kernel``).
"""
from __future__ import annotations

import importlib
import logging
import torch.nn as nn
from dataclasses import dataclass
from inspect import getattr_static, isfunction
from types import MethodType
from typing import Any

from twinkle import get_logger
from .registry import KernelChoice, get_op, resolve_impl

logger = get_logger()


@dataclass(frozen=True)
class HubRef:
    """Lightweight reference to a HuggingFace Hub kernel layer.

    Resolved lazily by ``kernelize`` via the optional ``kernels`` package.
    """
    repo_id: str
    layer_name: str
    revision: str | None = None
    version: int | None = None
    backend: str | None = None


def hub(
    ref: str,
    *,
    revision: str | None = None,
    version: int | None = None,
    backend: str | None = None,
) -> HubRef:
    """Build a ``HubRef`` for use as a ``kernelize`` mapping value.

    ``ref`` is ``'<repo_id>:<LayerName>'`` (e.g. ``'org/repo:SiluAndMul'``).
    Exactly one of ``revision`` or ``version`` must be supplied.
    """
    if (revision is None) == (version is None):
        raise ValueError('Exactly one of `revision` or `version` must be specified.')
    if ':' not in ref:
        raise ValueError(f"Hub ref must be 'repo_id:LayerName', got: {ref!r}")
    repo_id, layer_name = ref.rsplit(':', 1)
    return HubRef(repo_id, layer_name, revision, version, backend)


def _local_kernel_target(target: str) -> tuple[type, str | None]:
    """Return the actual class so aliases and Class.forward share one override."""
    from twinkle.utils.transformers_utils import GATED_DELTA_NET_CLASSES

    try:
        owner, name = _resolve_dotted(target)
        obj = getattr(owner, name)
    except (ImportError, AttributeError, ValueError) as error:
        raise ValueError(f'Cannot resolve kernel target {target!r}') from error
    if isinstance(obj, type) and issubclass(obj, nn.Module):
        cls, method = obj, None
    elif isinstance(owner, type) and issubclass(owner, nn.Module) and isfunction(getattr_static(owner, name)):
        if name.startswith('__') and name.endswith('__'):
            raise ValueError(f'{target}: cannot bind a special method on an instance. Use forward instead.')
        cls, method = owner, name
    else:
        raise ValueError(f'{target}: kernels requires an nn.Module class or an instance method. '
                         'Module functions are shared across models.')
    if method in (None, 'forward') and (cls.__module__, cls.__name__) in GATED_DELTA_NET_CLASSES:
        raise ValueError(f'{target}: overriding GatedDeltaNet bypasses packed sequence handling. '
                         'Use TransformersModel(kernels=["fla"]).')
    return cls, method


def resolve_kernel_mapping(mapping: dict,
                           *,
                           base: dict | None = None,
                           protected_methods: dict[tuple[type, str], str] | None = None) -> dict:
    """Resolve trusted, JSON-compatible specs on the worker before changing the model."""
    result = dict(base or {})
    explicit = {}
    replacements = {}
    for target, spec in mapping.items():
        if target in ('sdpa', 'fla'):
            op = 'sdpa_attention' if target == 'sdpa' else 'fla'
            raise ValueError(f'Logical target {target!r} requires TransformersModel(kernels=["{op}"])')
        if not isinstance(target, str) or '.' not in target or not all(p.isidentifier() for p in target.split('.')):
            raise ValueError(f'Expected a dotted kernel target, got {target!r}')
        cls, method = _local_kernel_target(target)
        cls_path = _target_name(cls)
        key = (cls, method or 'forward')
        if protected_methods and key in protected_methods:
            raise ValueError(f'{target}: kernel selection conflicts with {protected_methods[key]}.')
        if isinstance(spec, str):
            module, _, name = spec.partition(':')
            if not name.isidentifier() or not all(p.isidentifier() for p in module.split('.')):
                raise ValueError(f'Expected module:func for {target}, got {spec!r}')
            impl = getattr(importlib.import_module(module), name)
            if not callable(impl):
                raise TypeError(f'Kernel {spec!r} for {target} is not callable')
        elif isinstance(spec, dict) and set(spec) == {'op', 'backends'}:
            op, backends = spec['op'], spec['backends']
            if not isinstance(op, str) or not isinstance(backends, list) or not backends or not all(
                    isinstance(b, str) and b for b in backends):
                raise ValueError(f'Expected an op and non-empty list of backend names for {target}')
            definition = get_op(op)
            if definition.installer is not None:
                raise ValueError(f'{target}: op {op!r} uses its own installer. '
                                 f'Use TransformersModel(kernels=["{op}"]).')
            from .config import DEFAULT_KERNEL_CONFIG
            if op in ('rotary', 'multimodal_rotary'):
                raise ValueError(f'{target}: {op} replaces a module function. Use TransformersModel(kernels=["{op}"]).')
            # Class and forward aliases refer to the same default operation.
            expected = DEFAULT_KERNEL_CONFIG.get(cls_path) or DEFAULT_KERNEL_CONFIG.get(f'{cls_path}.forward')
            if expected and method in (None, 'forward') and expected.op != op:
                raise ValueError(f'{target}: expected op {expected.op!r}, got {op!r}.')
            # Family-specific factories (e.g. Liger RMSNorm) must see the defining class, even via aliases.
            canonical_target = f'{cls_path}.{method}' if method else cls_path
            impl, backend = resolve_impl(definition, tuple(backends), warn=True, target=canonical_target)
            if impl is None:
                _log_all_unavailable(target, KernelChoice(op, tuple(backends)), warn=True)
            else:
                logger.info('[kernelize] selected target=%s op=%s backend=%s', target, op, backend)
        elif isinstance(spec, dict) and 'hub' in spec and set(spec) <= {'hub', 'revision', 'version', 'backend'}:
            ref = spec['hub']
            if not isinstance(ref, str) or not all(ref.split(':')) or ref.count(':') != 1:
                raise ValueError(f'Expected repo_id:LayerName for {target}')
            version = spec.get('version')
            if isinstance(version, str) and version.isdecimal():
                version = int(version)
            if version is not None and type(version) is not int:
                raise ValueError(f'Expected an integer Hub version for {target}')
            for key in ('revision', 'backend'):
                if key in spec and (not isinstance(spec[key], str) or not spec[key]):
                    raise ValueError(f'Expected a non-empty Hub {key} string for {target}')
            reference = hub(ref, revision=spec.get('revision'), version=version, backend=spec.get('backend'))
            impl = _load_hub_ref(reference)
        else:
            raise ValueError(f'Invalid kernel mapping for {target}: expected module:func, op/backends or hub')
        # A Module implementation on .forward replaces the entire layer (e.g. LigerExperts).
        # Check the resolved type before any layer changes, regardless of mapping order.
        if isinstance(impl, type) and issubclass(impl, nn.Module):
            if method not in (None, 'forward'):
                raise ValueError(f'{target}: a class implementation can only replace a layer or its forward.')
            if impl is not cls:
                replacements[cls_path] = _target_name(impl)
            method = None
        elif impl is not None and method is None:
            raise ValueError(f'{target}: a layer requires an nn.Module class implementation.')
        elif impl is not None and (isinstance(impl, type) or not callable(impl)):
            raise ValueError(f'{target}: expected a method implementation.')
        if impl is None:
            result.pop(target, None)  # An unavailable override must not revive the default.
        else:
            result[target] = impl
        methods = explicit.setdefault(cls_path, set())
        if method in methods or None in methods or (method is None and methods):
            raise ValueError(f'Conflicting kernel entries for {cls_path}: specify the class or its methods.')
        methods.add(method)
        # Replacing a class breaks exact-type matches. A bound method shadows a new class.
        if target != cls_path:
            result.pop(cls_path, None)
        if target != f'{cls_path}.forward' and method in (None, 'forward'):
            result.pop(f'{cls_path}.forward', None)
    # A second target would otherwise see layers already converted by an earlier entry.
    for source, dest in replacements.items():
        if dest in explicit or dest in result or f'{dest}.forward' in result:
            raise ValueError(f'Conflicting kernel: {source} replaces layers with another target {dest}.')
    return result


def _check_method_bindings(layers: list[nn.Module], name: str) -> None:
    # Check all matches before changing any of them. A loader or Accelerate may own the current method.
    for layer in layers:
        attrs = vars(layer)
        installed = attrs.get('_twinkle_kernel_methods', {})
        if name in attrs and (name not in installed or attrs[name] is not installed[name]):
            raise ValueError(f'Cannot replace {type(layer).__name__}.{name}: an instance binding already exists.')


def _replace_class(model: nn.Module, target_cls: type, impl_cls: type) -> bool:
    """Rewrite ``__class__`` of every module whose exact type is ``target_cls``.

    Uses ``type(m) is target_cls`` (not ``isinstance``) so user-defined
    subclasses of ``target_cls`` are deliberately left alone.
    """
    layers = [m for m in model.modules() if type(m) is target_cls]
    if impl_cls is target_cls:
        return bool(layers)
    _check_method_bindings(layers, 'forward')
    for layer in layers:
        attrs = vars(layer)
        for name, bound in attrs.pop('_twinkle_kernel_methods', {}).items():
            # Leave methods rebound by the user or another wrapper alone.
            if attrs.get(name) is bound:
                delattr(layer, name)
        layer.__class__ = impl_cls
        layer._twinkle_kernel_class_replaced = True
    return bool(layers)


def _resolve_dotted(dotted_path: str) -> tuple[Any, str]:
    """Resolve ``pkg.mod[.Class].attr`` to ``(owner, final_attr)``.

    The split is found by walking the prefix from the longest importable
    module backwards until ``importlib.import_module`` succeeds; the remaining
    attributes (except the final one) are walked with ``getattr``.
    """
    parts = dotted_path.split('.')
    if len(parts) < 2:
        raise ValueError(f"Expected at least 'pkg.attr', got: {dotted_path!r}")

    # Find the longest prefix that imports as a module.
    last_err: ImportError | None = None
    module = None
    module_depth = 0
    for i in range(len(parts) - 1, 0, -1):
        candidate = '.'.join(parts[:i])
        try:
            module = importlib.import_module(candidate)
            module_depth = i
            break
        except ImportError as e:
            last_err = e
            continue
    if module is None:
        raise ImportError(f'Could not import any prefix of {dotted_path!r}') from last_err

    obj = module
    for attr in parts[module_depth:-1]:
        obj = getattr(obj, attr)
    return obj, parts[-1]


def _load_hub_ref(ref: HubRef):
    """Lazy-load a Hub kernel layer via the optional ``kernels`` package."""
    try:
        from kernels import get_kernel
    except ImportError as e:
        raise ImportError('Loading a Hub kernel requires the `kernels` package. '
                          'Install it with `pip install kernels`.') from e

    kernel = get_kernel(
        ref.repo_id,
        revision=ref.revision,
        version=ref.version,
        backend=ref.backend,
    )
    layers = getattr(kernel, 'layers', None)
    if layers is None:
        raise ValueError(f'Hub repo {ref.repo_id!r} does not define any layers.')
    impl = getattr(layers, ref.layer_name, None)
    if impl is None:
        raise ValueError(f'Layer {ref.layer_name!r} not found in {ref.repo_id!r}.')
    return impl


# ── installer ─────────────────────────────────────────────────────────────


def resolve_direct_value(replacement: Any) -> Any:
    """Non-KernelChoice mapping values: HubRef -> lazy download; anything else passes through unchanged."""
    if isinstance(replacement, HubRef):
        return _load_hub_ref(replacement)
    return replacement


def _install_dotted(model: nn.Module, target: str, impl, *, warn: bool = False) -> bool:
    """Dispatch a dotted-path target. Return False for a missing family or no matching layer.

    - resolves to an ``nn.Module`` subclass -> ``_replace_class(model, cls, impl)``
      (exactly equivalent to a class-object key, exact type match)
    - resolves to a function / class method but the impl is an ``nn.Module``
      subclass (e.g. liger's ``LigerExperts`` on a ``...Experts.forward``
      target) -> ``_replace_class(model, owner_cls, impl)``; setattr'ing a
      class onto ``forward`` would fail on the first call
    - nn.Module method -> bind to matching instances in this model only
    - module function -> process-wide ``setattr``
    - unresolvable ``transformers.*`` family path (missing module/attr) ->
      skip, return False (a missing family is normal). ``warn=False``
      (default config path) -> DEBUG; ``warn=True`` (explicit mapping) ->
      WARNING with a typo hint — explicit entries are the user's
      responsibility and a silent skip would hide spelling mistakes
    - unresolvable non-family string (e.g. a logical target mistakenly
      routed to the default installer) -> explicit error
    """
    try:
        owner, final_attr = _resolve_dotted(target)
        resolved = getattr(owner, final_attr)
    except (ImportError, AttributeError, ValueError) as e:
        if target.startswith('transformers.'):
            level = logging.WARNING if warn else logging.DEBUG
            hint = ' (explicit mapping: check for typos)' if warn else ''
            logger.log(level, '[kernelize] target %r unresolvable (%r); family not installed, skipping%s', target, e,
                       hint)
            return False
        raise ValueError(f'Cannot resolve mapping target {target!r} with the default installer '
                         f'(logical targets require a custom installer): {e!r}') from e
    if isinstance(resolved, type) and issubclass(resolved, nn.Module):
        return _replace_class(model, resolved, impl)
    elif isinstance(impl, type) and issubclass(impl, nn.Module) and isinstance(owner, type):
        # function target (e.g. ``...Experts.forward``) with a Module-class impl
        # (e.g. liger's LigerExperts): setattr'ing a class onto ``forward`` would
        # fail on first call -> replace the owner class instead
        return _replace_class(model, owner, impl)
    elif isinstance(owner, type) and issubclass(owner, nn.Module):
        # Preserve descriptor binding without changing other models sharing this layer type.
        descriptor = getattr_static(owner, final_attr)
        if isinstance(descriptor, (staticmethod, classmethod)) and not isinstance(impl, (staticmethod, classmethod)):
            impl = type(descriptor)(impl)
        layers = [layer for layer in model.modules() if type(layer) is owner]
        _check_method_bindings(layers, final_attr)
        for layer in layers:
            if isinstance(impl, (staticmethod, classmethod)):
                bound = impl.__get__(layer, owner)
            else:
                bound = MethodType(impl, layer)
            setattr(layer, final_attr, bound)
            vars(layer).setdefault('_twinkle_kernel_methods', {})[final_attr] = bound
        return bool(layers)
    else:
        setattr(owner, final_attr, impl)
    return True


def default_installer(model: nn.Module, target: Any, impl, *, warn: bool = False) -> bool:
    """Generic installer: class objects -> ``_replace_class``; dotted-path strings -> ``_install_dotted``.

    ``warn`` is forwarded to ``_install_dotted`` for the family-skip log
    level; custom installers keep the ``(model, target, impl)`` three-arg
    signature, with kernelize dispatching between the two call shapes.
    """
    if isinstance(target, type) and issubclass(target, nn.Module):
        return _replace_class(model, target, impl)
    if isinstance(target, str):
        return _install_dotted(model, target, impl, warn=warn)
    raise TypeError(f'Unsupported mapping target: {target!r}')


# ── kernelize ─────────────────────────────────────────────────────────────


def _target_name(target: Any) -> str:
    if isinstance(target, type):
        return f'{target.__module__}.{target.__qualname__}'
    return str(target)


def _installer_name(installer) -> str:
    if installer is default_installer:
        return 'default'
    return getattr(installer, '__name__', repr(installer))


def _log_all_unavailable(target: Any, choice: KernelChoice, *, warn: bool) -> None:
    level = logging.WARNING if warn else logging.DEBUG
    logger.log(
        level, "[kernelize] target %s: no available backend for op '%s' (tried: %s); "
        'keeping the original implementation', _target_name(target), choice.op, ', '.join(choice.backends))


def kernelize(model: nn.Module, mapping: dict | None = None) -> nn.Module:
    """Apply ``mapping`` to ``model`` and return it (modified in place).

    Keys (targets):
      - ``type[nn.Module]``: replace ``m.__class__`` for every module of the
        exact type (no subclass walking).
      - ``str`` dotted path: resolved by the default installer — an
        ``nn.Module`` subclass resolves to class replacement; a Module-class
        impl on a function target (e.g. ``...Experts.forward``) replaces the
        owner class. Module methods bind to exact-type instances in this model.
        Python module functions remain process-wide. Unresolvable
        ``transformers.*`` family paths are skipped: DEBUG on the default
        path, WARNING (with typo hint) for explicit mappings.

    Values:
      - ``KernelChoice``: pick the first available backend impl for the op
        (see ``twinkle.kernel.registry``); installer priority is
        ``KernelChoice.installer`` → ``OpDefinition.installer`` → default.
      - ``HubRef``: lazy-resolved via the optional ``kernels`` package.
      - anything else: used directly as the impl (default installer).

    ``mapping=None`` applies the built-in ``DEFAULT_KERNEL_CONFIG``; on this
    default path all fallback/skip logs are DEBUG. Passing any explicit
    mapping (even a copy of the default) raises them to WARNING. The mapping
    fully *replaces* the default config — merge with
    ``{**DEFAULT_KERNEL_CONFIG, ...}`` to customize on top of it.
    """
    default_mapping = mapping is None
    if default_mapping:
        from .config import DEFAULT_KERNEL_CONFIG  # in-function import, avoids the core<->config cycle
        mapping = DEFAULT_KERNEL_CONFIG

    if not mapping:
        return model

    warn = not default_mapping
    for target, replacement in mapping.items():
        if isinstance(replacement, KernelChoice):
            op = get_op(replacement.op)  # unregistered -> ValueError
            impl, backend = resolve_impl(op, replacement.backends, warn=warn, target=target)
            if impl is None:
                _log_all_unavailable(target, replacement, warn=warn)
                continue  # keep the original implementation
            installer = replacement.installer or op.installer or default_installer
        else:
            impl = resolve_direct_value(replacement)
            backend = None
            installer = default_installer

        # custom installers keep the three-arg signature; warn is only forwarded to default_installer
        if installer is default_installer:
            installed = installer(model, target, impl, warn=warn)
        else:
            installed = installer(model, target,
                                  impl)  # failures propagate, never swallowed (half-installed state stays visible)
        if installed is False:
            continue
        if isinstance(replacement, KernelChoice):
            logger.info('[kernelize] target=%s op=%s backend=%s installer=%s', _target_name(target), op.name, backend,
                        _installer_name(installer))
        else:
            impl_repr = getattr(impl, '__qualname__', repr(impl))
            logger.info('[kernelize] target=%s impl=%s installer=%s', _target_name(target), impl_repr,
                        _installer_name(installer))
    return model
