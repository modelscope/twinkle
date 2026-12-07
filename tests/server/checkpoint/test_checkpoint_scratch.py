# Copyright (c) ModelScope Contributors. All rights reserved.
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from twinkle_server.checkpoint import scratch
from twinkle_server.exceptions import CheckpointScratchUnavailableError


@pytest.fixture
def scratch_space(tmp_path, monkeypatch):
    monkeypatch.setenv('TWINKLE_CHECKPOINT_SCRATCH_DIR', str(tmp_path))
    monkeypatch.setattr(scratch, '_MAX_FREE_DISK_HEADROOM', 10)
    monkeypatch.setattr(scratch.shutil, 'disk_usage', lambda _root: SimpleNamespace(total=200, free=100))
    return tmp_path


def test_completed_write_releases_reservation_but_keeps_snapshot(scratch_space):
    with scratch.reserve_checkpoint_scratch(60) as first:
        (first / 'weights').write_bytes(b'snapshot')
        with pytest.raises(CheckpointScratchUnavailableError):
            with scratch.reserve_checkpoint_scratch(31):
                pytest.fail('overcommitted the device')
        scratch.finish_scratch_write(first)
        with scratch.reserve_checkpoint_scratch(60):
            assert (first / 'weights').read_bytes() == b'snapshot'
    assert not first.exists()


def test_cleanup_keeps_an_orphan_while_a_rank_owns_it(scratch_space):
    import select

    owner_code = """
import sys
from types import SimpleNamespace

from twinkle_server.checkpoint import scratch

scratch._MAX_FREE_DISK_HEADROOM = 10
scratch.shutil.disk_usage = lambda _root: SimpleNamespace(total=200, free=100)
with scratch.reserve_checkpoint_scratch(60) as directory:
    (directory / 'weights').write_bytes(b'snapshot')
    print(directory, flush=True)
    sys.stdin.read()
"""
    unrelated = scratch_space / 'checkpoint-unrelated'
    unrelated.mkdir()
    with subprocess.Popen(
            [sys.executable, '-c', owner_code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as owner:
        try:
            assert select.select([owner.stdout], [], [], 15)[0], 'scratch owner did not start'
            output = owner.stdout.readline().strip()
            assert output
            orphan = Path(output)
            with scratch.pin_checkpoint_scratch(orphan):
                owner.kill()
                owner.wait(timeout=10)
                with pytest.raises(CheckpointScratchUnavailableError):
                    with scratch.reserve_checkpoint_scratch(60):
                        pytest.fail('ignored a reservation still pinned by a rank')
                assert (orphan / 'weights').read_bytes() == b'snapshot'

            with scratch.reserve_checkpoint_scratch(60):
                assert not orphan.exists()
                assert unrelated.is_dir()
            with pytest.raises(FileNotFoundError):
                with scratch.pin_checkpoint_scratch(orphan):
                    pytest.fail('a late rank opened a reclaimed checkpoint')
        finally:
            if owner.poll() is None:
                owner.kill()
                owner.wait(timeout=10)
