# Copyright (c) ModelScope Contributors. All rights reserved.
import hashlib
import importlib
import importlib.util
import inspect
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import TypeVar, Union

from .unsafe import trust_remote_code

T = TypeVar('T')

#: Resolved plugin path (or hub id) -> imported module, so loading the same plugin twice is a no-op
#: rather than a re-import, and two different plugins never collide on a shared module name.
_LOADED_MODULES: dict[str, ModuleType] = {}

#: Comma-separated ``module:attr`` worker-startup hooks, inherited by Ray workers via runtime_env
#: and run once per worker process BEFORE any actor argument is deserialised.
WORKER_SETUP_HOOK_ENV = 'TWINKLE_WORKER_SETUP_HOOK'

#: Dotted import path, not the function itself: Ray serialises runtime_env to JSON and rejects
#: callables.
WORKER_SETUP_HOOK = f'{__name__}.run_worker_setup_hook'


def run_worker_setup_hook() -> None:
    """Ray ``worker_process_setup_hook``: run the driver-registered ``module:attr`` hooks once per worker.

    Executed before tasks/actor arguments are handled, so driver-loaded plugin modules are importable
    (and their registration side effects re-run) in the worker. The HF dynamic-modules cache is
    made importable unconditionally; the registered hooks then run once each.
    """
    # trust_remote_code classes (transformers_modules.*) deserialize in workers only if the HF
    # dynamic-modules cache is importable here, as it is in the driver that loaded the checkpoint.
    # Both Ray setup hooks (twinkle's RayHelper and twinkle-server's launcher) run this function.
    from transformers.dynamic_module_utils import HF_MODULES_CACHE
    if HF_MODULES_CACHE not in sys.path:
        sys.path.insert(0, HF_MODULES_CACHE)
    for target in os.environ.get(WORKER_SETUP_HOOK_ENV, '').split(','):
        module_name, _, attr = target.strip().partition(':')
        if module_name:
            getattr(importlib.import_module(module_name), attr)()


def _unique_module_name(path: Path) -> str:
    """A unique, path-derived module name so distinct plugins never collide and reloads are idempotent."""
    return f'twinkle_plugin_{hashlib.sha1(str(path).encode()).hexdigest()[:8]}_{path.stem}'


def _load_local(path: Path) -> ModuleType:
    """Import a local ``.py`` file, or a folder via its ``__init__.py``, under a unique name.

    The file's directory joins ``sys.path`` and stays there so a folder plugin's siblings remain
    importable for the process lifetime.
    """
    path = path.expanduser().resolve()
    if path.is_dir():
        folder, target = path, path / '__init__.py'
        if not target.is_file():
            raise FileNotFoundError(f'plugin folder {folder} has no __init__.py.')
    elif path.is_file():
        folder, target = path.parent, path
    else:
        raise FileNotFoundError(f'plugin path {path} is neither a file nor a folder.')

    key = str(target)
    if key in _LOADED_MODULES:
        return _LOADED_MODULES[key]
    module_name = _unique_module_name(target)
    if module_name in sys.modules:
        module = sys.modules[module_name]
        _LOADED_MODULES[key] = module
        return module

    parent = str(folder)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(module_name, key)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    _LOADED_MODULES[key] = module
    return module


def _load_hub(plugin_id: str, **kwargs) -> ModuleType:
    """Download a ``hf://`` / ``ms://`` plugin and import it. Refused in safe mode."""
    from ..hub import HubOperation

    if not trust_remote_code():
        raise ValueError('Twinkle does not support plugin in safe mode.')
    if plugin_id.startswith(('hf://', 'ms://')):
        # Route through the one download entry so the FORBID_HF gate and per-rank download lock
        # apply to plugins exactly as to models.
        plugin_dir = HubOperation.download_model(plugin_id, **kwargs)
    else:
        raise ValueError(f'Unknown plugin id {plugin_id}, please use hf:// or ms://')
    return _load_local(Path(plugin_dir))


def load_module(source: str, **kwargs) -> ModuleType:
    """The single plugin-loading entry point: a local file/folder or a hub id -> a module.

    Local paths load WITHOUT the trust_remote_code gate; ``hf://``/``ms://`` ids are downloaded
    first (refused in safe mode). Idempotent: each resolved path is imported once under a unique,
    path-derived name and cached in ``_LOADED_MODULES``.
    """
    if source.startswith('hf://') or source.startswith('ms://'):
        return _load_hub(source, **kwargs)
    return _load_local(Path(source))


class Plugin:
    """Resolve a plugin source to a concrete subclass of a kernel base class."""

    @staticmethod
    def load_plugin(plugin_id: str, plugin_base: type[T], **kwargs) -> type[T]:
        """``plugin_id`` (local file/folder or ``hf://``/``ms://`` id) -> the ``plugin_base`` subclass it defines.

        Only classes defined in the loaded module count (``__module__`` match), so re-exported
        classes are not mistaken for the plugin's own.
        """
        plugin_module = load_module(plugin_id, **kwargs)
        for _, plugin_cls in inspect.getmembers(plugin_module, inspect.isclass):
            if plugin_base in plugin_cls.__mro__[1:] and plugin_cls.__module__ == plugin_module.__name__:
                return plugin_cls
        raise ValueError(f'Cannot find any subclass of {plugin_base.__name__} in {plugin_id}.')


def construct_class(func: str | type[T] | T, class_T: type[T], module_T: list[ModuleType] | ModuleType,
                    **init_args) -> T:
    """Try to load a class.

    Args:
        func: The input class or class name/plugin name to load instance from
        class_T: The base class of the instance
        module_T: The module of the class_T
        **init_args: The args to construct the instruct
    Returns:
        The instance
    """
    if not isinstance(module_T, list):
        module_T = [module_T]
    if isinstance(func, class_T):
        # Already an instance
        return func
    elif isinstance(func, type) and issubclass(func, class_T):
        # Is a subclass type
        return func(**init_args)
    elif isinstance(func, str):
        # Is a subclass name, or a plugin name
        for module in module_T:
            if hasattr(module, func):
                cls = getattr(module, func)
                break
        else:
            cls = Plugin.load_plugin(func, class_T)
        return cls(**init_args)
    else:
        # Do nothing by default
        return func
