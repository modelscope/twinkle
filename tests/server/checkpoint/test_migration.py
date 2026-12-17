# Copyright (c) ModelScope Contributors. All rights reserved.
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from twinkle_server.checkpoint import create_checkpoint_manager
from twinkle_server.checkpoint.paths import MODEL_OWNER_HMAC, MODEL_OWNER_SCHEME, _token_fingerprint
from twinkle_server.cli.app import app


def _legacy_checkpoint(manager, save_dir, kind="weights", name="step", *, live=False):
    run = manager.training_run_manager
    published = run.get_model_dir("run", save_dir=str(save_dir) if save_dir else None) / kind / name
    published.mkdir(parents=True)
    (published / "weights").write_text("old weights")
    alias = published.with_name("live_original")
    if live:
        alias.symlink_to(published.name, target_is_directory=True)
    checkpoint_id = f"{kind}/{alias.name if live else name}"
    record = {
        "checkpoint_id": checkpoint_id,
        "checkpoint_type": "training" if kind == "weights" else "sampler",
        "time": "2026-01-01T00:00:00",
        "size_bytes": 11,
        "tinker_path": f"twinkle://run/{checkpoint_id}",
    }
    (published / "checkpoint_metadata.json").write_text(json.dumps(record))
    field = "last_sampler_checkpoint" if kind == "sampler_weights" else "last_checkpoint"
    run._write_info("run", {
        "training_run_id": "run",
        "model_owner": _token_fingerprint(manager.token),
        MODEL_OWNER_SCHEME: MODEL_OWNER_HMAC,
        "base_model": "test-model",
        "save_dir": str(save_dir) if save_dir else None,
        field: record,
    })
    return published, record


@pytest.mark.asyncio
@pytest.mark.parametrize("kind, name, live", [("weights", "step", False), ("sampler_weights", "latest", True)])
async def test_migration_dry_run_resume_and_checkpoint_lifecycle(tmp_path, monkeypatch, kind, name, live):
    root, custom = tmp_path / "default", tmp_path / "custom"
    root.mkdir()
    custom.mkdir()
    monkeypatch.setattr("twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR", str(root))
    native = create_checkpoint_manager("owner")
    public, record = _legacy_checkpoint(native, custom, kind, name, live=live)
    uri = record["tinker_path"]
    checkpoint_id = record["checkpoint_id"]
    runner = CliRunner()
    command = ["migrate-checkpoints", "--save-root", str(root)]
    result = runner.invoke(app, [*command, "--apply"])
    assert result.exit_code != 0
    assert f"Include --save-root {custom}" in result.output
    command += ["--save-root", str(custom)]
    preview = runner.invoke(app, command)
    assert preview.exit_code == 0, preview.output
    assert "1 checkpoint directories and 2 metadata files" in preview.output
    assert not public.is_symlink()
    assert not (public.parent / ".versions").exists()
    assert json.loads((public / "checkpoint_metadata.json").read_text()) == record
    fingerprint = _token_fingerprint(native.token)
    assert native.training_run_manager._read_info("run")["model_owner"] == fingerprint

    replace = Path.replace

    def interrupt(path, target):
        if Path(target) == public:
            raise OSError("injected interruption after directory move")
        return replace(path, target)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "replace", interrupt)
        result = runner.invoke(app, [*command, "--apply"])
        assert result.exit_code != 0
        assert "injected interruption" in result.output
    marker = public.with_name(f".migrating-{public.name}")
    original = marker.resolve(strict=True)
    assert not public.exists() and (original / "weights").read_text() == "old weights"

    result = runner.invoke(app, [*command, "--apply"])
    assert result.exit_code == 0, result.output
    migrated_run = native.training_run_manager.get_with_permission("run")
    assert migrated_run is not None
    assert migrated_run.model_owner == fingerprint
    assert Path(native.resolve_checkpoint_dir(uri)).resolve(strict=True) == original
    if live:
        assert not public.is_symlink()
    assert not marker.is_symlink()
    result = runner.invoke(app, [*command, "--apply"])
    assert result.exit_code == 0
    assert "Migrated 0 checkpoint directories and updated 0 metadata files" in result.output
    assert native.list_checkpoints("run").checkpoints[0].twinkle_path == uri
    assert native.get("run", checkpoint_id).twinkle_path == uri
    assert Path(native.resolve_checkpoint_dir(uri)).resolve() == original
    assert json.loads((original / "checkpoint_metadata.json").read_text())["twinkle_path"] == uri
    assert "tinker_path" not in json.loads((original / "checkpoint_metadata.json").read_text())
    field = "last_sampler_checkpoint" if live else "last_checkpoint"
    assert getattr(native.training_run_manager.get("run"), field)["twinkle_path"] == uri

    async def write(*, name, output_dir):
        path = Path(output_dir) / name
        path.mkdir()
        (path / "weights").write_text("new weights")
        return str(path)

    with native.hold_upload_dir(uri) as folder:
        if live:
            # Publishing another unnamed sampler checkpoint retires the old live URI.
            new_uri, directory = await native.save_sampler("run", None, write)
        else:
            new_uri, directory = await native.save_training("run", name, write)
            assert new_uri == uri
        assert Path(directory, "weights").read_text() == "new weights"
        assert (Path(folder) / "weights").read_text() == "old weights"
        assert native.delete("run", native.parse_path(new_uri).checkpoint_id)
        assert not Path(directory).exists()
    assert not original.exists()


def test_migration_rejects_plaintext_run_owner(tmp_path, monkeypatch):
    root = tmp_path / "save"
    root.mkdir()
    monkeypatch.setattr("twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR", str(root))
    manager = create_checkpoint_manager("owner")
    public, _ = _legacy_checkpoint(manager, None)
    runs = manager.training_run_manager
    data = runs._read_info("run")
    data.pop(MODEL_OWNER_SCHEME)
    runs._write_info("run", {**data, "model_owner": manager.token})
    result = CliRunner().invoke(app, ["migrate-checkpoints", "--save-root", str(root), "--apply"])
    assert result.exit_code != 0
    assert "Invalid run owner format" in result.output
    assert not public.is_symlink()


def test_migration_preserves_current_user_metadata(tmp_path, monkeypatch):
    root = tmp_path / "save"
    root.mkdir()
    monkeypatch.setattr("twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR", str(root))
    manager = create_checkpoint_manager("owner")
    _legacy_checkpoint(manager, None)
    run_dir = manager.training_run_manager.get_model_dir("run")
    info = run_dir / "twinkle_metadata.json"
    stale = json.loads(info.read_text())
    manager.training_run_manager.update_user_metadata("run", {"label": "keep me"})

    import twinkle_server.checkpoint.migration as migration

    monkeypatch.setattr(migration, "_runs", lambda roots: {run_dir: stale})
    result = migration.migrate_checkpoints([root], apply=True)
    assert result[1] == 2
    updated = json.loads(info.read_text())
    assert updated["model_owner"] == stale["model_owner"]
    assert updated["user_metadata"] == {"label": "keep me"}


def test_migration_rejects_link_outside_save_root_before_moving(tmp_path, monkeypatch):
    root = tmp_path / "save"
    root.mkdir()
    monkeypatch.setattr("twinkle_server.checkpoint.training_run_manager.TWINKLE_DEFAULT_SAVE_DIR", str(root))
    manager = create_checkpoint_manager("owner")
    public, _ = _legacy_checkpoint(manager, None)
    outside = tmp_path / "outside"
    outside.mkdir()
    (public.parent / "outside").symlink_to(outside, target_is_directory=True)
    result = CliRunner().invoke(app, ["migrate-checkpoints", "--save-root", str(root), "--apply"])
    assert result.exit_code != 0
    assert "outside its version directory" in result.output
    assert not public.is_symlink()
    assert not (public.parent / ".versions").exists()
    assert list(outside.iterdir()) == []
