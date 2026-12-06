# Copyright (c) ModelScope Contributors. All rights reserved.
"""Control plane for :mod:`twinkle.perf`; imports neither torch nor the model layer.

Configuration is explicit-kwargs-first, with twinkle's ``TWINKLE_PERF*`` env vars as the fallback.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from .recorder import default_recorder, disable_perf, enable_perf

__all__ = ['Perf']

#: ``label -> actor handle``, filled by initialize and drained by shutdown. A module global:
#: the actors are process-wide and loops tick/collect without threading handles through.
_REGISTRY: Dict[str, Any] = {}

#: Namespace every perf key lives under; the per-actor merge swaps it for ``perf/<label>/``.
_PREFIX = 'perf/'


class Perf:
    """Process-wide performance profiling driven by ONE :meth:`initialize` call.

    Static methods over process globals (recorder, profiler, actor registry); no per-object state.
    """

    @staticmethod
    def initialize(actors: Any, *, enabled: Optional[bool] = None,
                   profiler: Optional[Dict[str, Any]] = None) -> bool:
        """Enable per-rank timing (and optionally the module profiler) across ``actors``; return whether perf is on.

        Args:
            actors: a ``dict`` of ``label -> handle`` (preferred: labels namespace the metrics), a single
                handle, or a list of handles (labelled by class name).
            enabled: ``None`` (default) reads the ``TWINKLE_PERF`` env flag.
            profiler: serializable module-profiler spec (``select`` / ``collectors`` must be strings,
                since it crosses the Ray boundary). Independent of ``enabled`` and OFF unless given
                here or via ``TWINKLE_PERF_SPEC`` / ``TWINKLE_PERF_EVERY_N`` (hooks force device syncs).

        Idempotent per actor: already-registered handles are skipped; further actors may be added later.
        """
        if enabled is None:
            enabled = Perf._enabled_from_env()
        if not enabled:
            return False
        if profiler is None:
            profiler = Perf._profiler_from_env()
        for label, handle in Perf._normalize_actors(actors).items():
            if _REGISTRY.get(label) is handle:
                continue
            handle.perf_on(profiler_spec=profiler)
            _REGISTRY[label] = handle
        if not default_recorder.enabled:
            enable_perf()
        return True

    @staticmethod
    def advance_step() -> None:
        """Tick every registered actor's profiler step counter (once per optimizer step).

        Non-blocking: Ray's per-actor FIFO ordering lands the increment before the next forward reads
        the step. A no-op on actors with no profiler attached; the recorder needs no tick.
        """
        for handle in _REGISTRY.values():
            handle.perf_step()

    @staticmethod
    def collect_step_summary() -> Dict[str, float]:
        """Return this window's merged per-rank perf dict (``{}`` when perf is off).

        Snapshots + resets the driver's own recorder (label ``driver``), then merges each registered
        actor's ``perf_dump`` under ``perf/<label>/rank<k>/``. Call on the logging cadence: each call
        returns one window's aggregate. Under local mode everything collapses to the ``driver`` label.
        """
        if not default_recorder.enabled and not _REGISTRY:
            return {}
        driver_flat = Perf.dump_process()
        metrics = Perf.merge_actor_summary('driver', [driver_flat])
        for label, handle in _REGISTRY.items():
            metrics.update(Perf.merge_actor_summary(label, handle.perf_dump()))
        return metrics

    @staticmethod
    def shutdown() -> None:
        """Turn perf off across every registered actor, drop the profiler hooks, and clear the registry."""
        for handle in _REGISTRY.values():
            handle.perf_off()
        _REGISTRY.clear()
        disable_perf()

    # ------------------------------------------------------------------ process-local primitives
    # Run inside ONE process and know nothing about Ray; @remote_class merely wraps them per rank.

    @staticmethod
    def enable_process(*, model: Any = None, profiler_spec: Optional[Dict[str, Any]] = None) -> Any:
        """Turn on this process's recorder; attach a module profiler to ``model`` when a spec is given.

        Returns the attached :class:`ModuleProfiler` (or ``None``) to pass back to step/dump/disable_process:
        it is per-model state, not a process global (one process may host several models).
        """
        enable_perf()
        if profiler_spec is not None and model is not None:
            from .module_profiler import build_module_profiler
            return build_module_profiler(profiler_spec).attach(model)
        return None

    @staticmethod
    def step_process(profiler: Any = None) -> None:
        """Advance ``profiler``'s step counter (a no-op when no profiler is attached)."""
        if profiler is not None:
            profiler.advance_step()

    @staticmethod
    def dump_process(profiler: Any = None) -> Dict[str, float]:
        """Snapshot + reset this process's recorder into the flat ``perf/*`` dict.

        Stage timings under ``perf/stage/`` plus ``_bubble_s``; with a ``profiler``, module stats under
        ``perf/module/``, ``_overhead_s`` and ``perf/stage/_net_wall_s`` (wall minus profiling overhead).
        Both accumulators RESET after the read so each call returns exactly the window since the last
        one; the recorder keeps its (bounded) raw event stream.
        """
        out = default_recorder.flat_summary(prefix=f'{_PREFIX}stage/')
        wall_s = out.get(f'{_PREFIX}stage/wall_s', 0.0)
        out[f'{_PREFIX}stage/_bubble_s'] = default_recorder.bubble_s()
        default_recorder.reset(keep_events=True)
        if profiler is not None:
            overhead_s = profiler.overhead_s()
            out.update(profiler.flat_summary(prefix=f'{_PREFIX}module/'))
            out[f'{_PREFIX}module/_overhead_s'] = overhead_s
            out[f'{_PREFIX}stage/_net_wall_s'] = max(0.0, wall_s - overhead_s)
            profiler.reset()
        return out

    @staticmethod
    def disable_process(profiler: Any = None) -> None:
        """Detach ``profiler`` (if any) and turn off this process's recorder."""
        if profiler is not None:
            profiler.detach()
        disable_perf()

    @staticmethod
    def merge_actor_summary(label: str, summaries: Any, *, prefix: str = _PREFIX) -> Dict[str, float]:
        """Namespace one actor's per-rank flat summaries under ``perf/<label>/rank<k>/`` (pure).

        ``summaries``: one flat dict per rank, or a bare dict for a single rank. Multi-rank keys get a
        ``rank<k>/`` tag; the leading ``perf/`` is swapped for ``perf/<label>/`` so actors never collide;
        every value is coerced to float.
        """
        if not isinstance(summaries, list):
            summaries = [summaries]
        multi_rank = len(summaries) > 1
        metrics: Dict[str, float] = {}
        for rank, summary in enumerate(summaries):
            rank_segment = f'rank{rank}/' if multi_rank else ''
            for key, value in (summary or {}).items():
                rest = key[len(prefix):] if key.startswith(prefix) else key
                metrics[f'{prefix}{label}/{rank_segment}{rest}'] = float(value)
        return metrics

    @staticmethod
    def _normalize_actors(actors: Any) -> Dict[str, Any]:
        """Coerce ``actors`` to a ``label -> handle`` mapping; non-dict inputs are labelled by class name."""
        if actors is None:
            return {}
        if isinstance(actors, dict):
            return dict(actors)
        if isinstance(actors, (list, tuple)):
            return {type(handle).__name__: handle for handle in actors}
        return {type(actors).__name__: actors}

    @staticmethod
    def _enabled_from_env() -> bool:
        """The opt-in gate from twinkle's ``TWINKLE_PERF`` env flag (the fallback for ``enabled=None``)."""
        return os.environ.get('TWINKLE_PERF', '').strip().lower() in ('1', 'true', 'yes', 'on')

    @staticmethod
    def _profiler_from_env() -> Optional[Dict[str, Any]]:
        """Build the module-profiler spec from env, or ``None`` to leave the forward hooks OFF.

        ``TWINKLE_PERF_SPEC`` (a JSON object; ``select``/``collectors`` must be strings) wins; otherwise
        ``TWINKLE_PERF_EVERY_N`` alone enables the profiler at that cadence with built-in activation stats.
        """
        raw = os.environ.get('TWINKLE_PERF_SPEC', '').strip()
        if raw:
            spec = json.loads(raw)
            if not isinstance(spec, dict):
                raise ValueError('TWINKLE_PERF_SPEC must be a JSON object, e.g. \'{"every_n_steps": 20}\'.')
            return spec
        every_n = os.environ.get('TWINKLE_PERF_EVERY_N', '').strip()
        if every_n:
            return {'every_n_steps': int(every_n)}
        return None
