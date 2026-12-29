# Copyright (c) ModelScope Contributors. All rights reserved.
import os

import pytest

from twinkle.model.base import (TrainableModel, rotate_checkpoints, stage_checkpoint_args)
from twinkle.utils.storage import Storage


def _local_lease(path):
    """The lease a local save writes through (path == target for local destinations)."""
    return Storage.from_url(str(path)).write_lease(str(path))


def _mkdirs(root, names):
    """Create sub-directories under root and return {name: path}."""
    paths = {}
    for name in names:
        path = os.path.join(str(root), name)
        os.makedirs(path, exist_ok=True)
        paths[name] = path
    return paths


def _set_mtime_ns(path, ns):
    os.utime(path, ns=(ns, ns))


# ── rotate_checkpoints ──────────────────────────────────────────────────────

class TestRotateCheckpoints:

    def test_none_limit_keeps_everything(self, tmp_path):
        paths = _mkdirs(tmp_path, [f'checkpoint-{i}' for i in range(1, 6)])
        rotate_checkpoints(str(tmp_path), paths['checkpoint-5'], None)
        assert all(os.path.isdir(p) for p in paths.values())

    @pytest.mark.parametrize('limit', [0, -1])
    def test_limit_below_one_raises(self, tmp_path, limit):
        with pytest.raises(ValueError, match='save_total_limit must be'):
            rotate_checkpoints(str(tmp_path), str(tmp_path / 'checkpoint-1'), limit)

    def test_missing_output_dir_is_noop(self, tmp_path):
        # A non-existent output_dir must not raise (master + isdir guard).
        rotate_checkpoints(str(tmp_path / 'does-not-exist'), 'whatever', 2)

    def test_keeps_newest_by_mtime(self, tmp_path):
        paths = _mkdirs(tmp_path, [f'checkpoint-{i}' for i in range(1, 6)])
        for i, name in enumerate([f'checkpoint-{i}' for i in range(1, 6)]):
            _set_mtime_ns(paths[name], (i + 1) * 1_000_000_000)
        rotate_checkpoints(str(tmp_path), paths['checkpoint-5'], 2)
        assert os.path.isdir(paths['checkpoint-4'])
        assert os.path.isdir(paths['checkpoint-5'])
        for gone in ('checkpoint-1', 'checkpoint-2', 'checkpoint-3'):
            assert not os.path.exists(paths[gone])

    def test_current_is_protected_even_when_oldest(self, tmp_path):
        # The running checkpoint sorts last regardless of mtime, so it survives even when
        # it is the oldest directory -- this is the whole point of the is_current key.
        paths = _mkdirs(tmp_path, [f'checkpoint-{i}' for i in range(1, 5)])
        for i, name in enumerate([f'checkpoint-{i}' for i in range(1, 5)]):
            _set_mtime_ns(paths[name], (i + 1) * 1_000_000_000)  # checkpoint-1 oldest
        rotate_checkpoints(str(tmp_path), paths['checkpoint-1'], 2)
        assert os.path.isdir(paths['checkpoint-1'])  # protected current
        assert os.path.isdir(paths['checkpoint-4'])  # newest
        assert not os.path.exists(paths['checkpoint-2'])
        assert not os.path.exists(paths['checkpoint-3'])

    def test_matches_final_and_ignores_non_checkpoint_entries(self, tmp_path):
        paths = _mkdirs(tmp_path, ['checkpoint-1', 'checkpoint-2', 'checkpoint-final', 'checkpoint-abc', 'notes'])
        _set_mtime_ns(paths['checkpoint-1'], 1_000_000_000)
        _set_mtime_ns(paths['checkpoint-2'], 2_000_000_000)
        _set_mtime_ns(paths['checkpoint-final'], 3_000_000_000)
        # A regular file that looks like a checkpoint must also be left alone.
        stray_file = os.path.join(str(tmp_path), 'checkpoint-9')
        with open(stray_file, 'w') as handle:
            handle.write('not a dir')
        rotate_checkpoints(str(tmp_path), paths['checkpoint-final'], 1)
        assert os.path.isdir(paths['checkpoint-final'])  # current, kept
        assert not os.path.exists(paths['checkpoint-1'])
        assert not os.path.exists(paths['checkpoint-2'])
        # Non-matching name, non-numeric suffix, and the stray file are never candidates.
        assert os.path.isdir(paths['checkpoint-abc'])
        assert os.path.isdir(paths['notes'])
        assert os.path.isfile(stray_file)


    def test_rotates_word_step_names_by_mtime(self, tmp_path):
        # e.g. the sentence-transformer recipes save checkpoint-step-<n>: managed too, and ordered by time.
        names = ['checkpoint-step-30', 'checkpoint-step-100', 'checkpoint-step-20']  # oldest first by mtime
        paths = _mkdirs(tmp_path, names)
        for i, name in enumerate(names):
            _set_mtime_ns(paths[name], (i + 1) * 1_000_000_000)
        rotate_checkpoints(str(tmp_path), paths['checkpoint-step-20'], 2)
        assert not os.path.exists(paths['checkpoint-step-30'])
        assert os.path.isdir(paths['checkpoint-step-100']) and os.path.isdir(paths['checkpoint-step-20'])


    def test_rotates_a_custom_prefix_family_only(self, tmp_path):
        # e.g. the GRPO cookbooks save math-grpo-checkpoint-<step>: rotated among themselves, by time.
        names = ['math-grpo-checkpoint-30', 'math-grpo-checkpoint-100', 'math-grpo-checkpoint-20',
                 'checkpoint-5', 'kodcode-grpo-checkpoint-1', 'math-grpo-checkpoint-best']
        paths = _mkdirs(tmp_path, names)
        for i, name in enumerate(names):
            _set_mtime_ns(paths[name], (i + 1) * 1_000_000_000)
        rotate_checkpoints(str(tmp_path), paths['math-grpo-checkpoint-20'], 2)
        assert not os.path.exists(paths['math-grpo-checkpoint-30'])
        for kept in names[1:]:  # the newer family member, the current save, and every other family
            assert os.path.isdir(paths[kept]), kept

    def test_the_default_family_is_exactly_twinkles_own_names(self, tmp_path):
        # User-named dirs that only look alike (checkpoint-best-50, checkpoint-final-merged) are never rotated.
        names = ['checkpoint-best-50', 'checkpoint-final-merged', 'checkpoint-10', 'checkpoint-step-20',
                 'checkpoint-final']
        paths = _mkdirs(tmp_path, names)
        for i, name in enumerate(names):
            _set_mtime_ns(paths[name], (i + 1) * 1_000_000_000)
        rotate_checkpoints(str(tmp_path), paths['checkpoint-final'], 2)
        assert not os.path.exists(paths['checkpoint-10'])
        for kept in ('checkpoint-best-50', 'checkpoint-final-merged', 'checkpoint-step-20', 'checkpoint-final'):
            assert os.path.isdir(paths[kept]), kept

    def test_a_name_without_a_step_rotates_nothing_and_warns_once(self, tmp_path, caplog):
        import logging
        from twinkle.model import base
        paths = _mkdirs(tmp_path, ['checkpoint-1', 'checkpoint-2', 'last-checkpoint'])
        base._unrotated_names.discard('last-checkpoint')
        with caplog.at_level(logging.WARNING):
            rotate_checkpoints(str(tmp_path), paths['last-checkpoint'], 1)
            rotate_checkpoints(str(tmp_path), paths['last-checkpoint'], 1)
        assert all(os.path.isdir(p) for p in paths.values())  # other families are not its to rotate
        assert sum("'last-checkpoint' has no step" in r.getMessage() for r in caplog.records) == 1


# ── stage_checkpoint_args ───────────────────────────────────────────────────

class TestStageCheckpointArgs:

    def test_stages_args_json_into_the_checkpoint_lease(self, tmp_path):
        output_dir = tmp_path / 'output'
        checkpoint_dir = tmp_path / 'output' / 'checkpoint-1'
        output_dir.mkdir()
        checkpoint_dir.mkdir()
        (output_dir / 'args.json').write_text('{"model": "qwen"}')
        stage_checkpoint_args(str(output_dir), _local_lease(checkpoint_dir))
        assert (checkpoint_dir / 'args.json').read_text() == '{"model": "qwen"}'

    def test_missing_source_is_noop(self, tmp_path):
        output_dir = tmp_path / 'output'
        checkpoint_dir = tmp_path / 'output' / 'checkpoint-1'
        output_dir.mkdir()
        checkpoint_dir.mkdir()
        stage_checkpoint_args(str(output_dir), _local_lease(checkpoint_dir))
        assert not (checkpoint_dir / 'args.json').exists()

    def test_same_directory_skips_self_copy(self, tmp_path):
        output_dir = tmp_path / 'output'
        output_dir.mkdir()
        (output_dir / 'args.json').write_text('{"a": 1}')
        # source and target resolve to the same file -> the realpath guard skips the copy
        # (shutil.copy2 onto itself would otherwise raise SameFileError).
        stage_checkpoint_args(str(output_dir), _local_lease(output_dir))
        assert (output_dir / 'args.json').read_text() == '{"a": 1}'


# ── _should_bind_device_id_for_process_group ────────────────────────────────

class TestShouldBindDeviceId:

    @pytest.mark.parametrize('backend', ['nccl', 'hccl', 'gloo', 'cpu', ''])
    @pytest.mark.parametrize('binds', [True, False])
    def test_delegates_to_platform_hook(self, backend, binds, monkeypatch):
        # Every backend must follow the platform hook's answer; the backend argument is
        # not consulted (XPU's BKCL breaks on a bound id in subgroup splits).
        import types

        import twinkle
        stub = types.SimpleNamespace(binds_device_id_to_process_group=lambda: binds)
        monkeypatch.setattr(twinkle.Platform, 'get_platform', lambda: stub)
        assert TrainableModel._should_bind_device_id_for_process_group(None, backend) is binds


# ── _collect_lend_headroom ──────────────────────────────────────────────────

class TestCollectLendHeadroom:
    """``_collect_lend_headroom`` must accept the ``device_mesh`` keyword dispatch passes and
    keep the min/None semantics through the real ``_collect_func`` entry point."""

    def test_accepts_the_device_mesh_keyword_dispatch_passes(self):
        from twinkle.model.base import _collect_lend_headroom
        assert _collect_lend_headroom([3, 1, 2], device_mesh=None) == 1
        assert _collect_lend_headroom([None, 1], device_mesh=None) is None
        assert _collect_lend_headroom([], device_mesh=None) is None

    def test_collects_through_the_dispatch_callable_branch(self):
        from twinkle.infra.dispatch import _collect_func
        from twinkle.model.base import _collect_lend_headroom
        # The exact call shape of dispatch.py's callable branch: method(result, device_mesh=...).
        assert _collect_func(_collect_lend_headroom, [4, 2, 7], device_mesh=None) == 2
        assert _collect_func(_collect_lend_headroom, [4, None], device_mesh=None) is None
        assert _collect_func(_collect_lend_headroom, [], device_mesh=None) is None
