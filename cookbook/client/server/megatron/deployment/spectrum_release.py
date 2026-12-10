"""Stage and activate an immutable source and config release for one Spectrum GPU group."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

from spectrum_health import HealthHandler, serve_ready

RANKS = range(3)
POLL_SECONDS = 2
STOP_TIMEOUT = 120


def read_json(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def lock(path):
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another process holds {path.name}') from None
        yield


def release_dir(root, release):
    if not re.fullmatch(r'[0-9a-f]{40}-[0-9a-f]{64}', release):
        raise ValueError('Expected the release ID printed by stage.')
    return root / 'releases' / release


def check_source(source):
    for name in ('src/twinkle/__init__.py', 'twinkle_cs/server/src/twinkle_server/__main__.py',
                 'twinkle_cs/client/src/twinkle_client/__init__.py'):
        if not (source / name).is_file():
            raise ValueError(f'Release is missing {name}. Use a commit with the split Twinkle packages.')


def checked_release(root, release):
    directory = release_dir(root, release)
    config = directory / 'server.yaml'
    if hashlib.sha256(config.read_bytes()).hexdigest() != release.split('-')[1]:
        raise ValueError(f'Configuration digest mismatch for {release}')
    check_source(directory / 'source')
    return directory


def stage(root, repo, commit, config):
    if not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise ValueError('Provide the full reviewed Git commit SHA.')
    config_bytes = config.read_bytes()
    release = f'{commit}-{hashlib.sha256(config_bytes).hexdigest()}'
    directory = release_dir(root, release)
    with lock(root / 'stage.lock'):
        if not directory.exists():
            directory.parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
                pending = Path(temp) / 'release'
                source = pending / 'source'
                source.mkdir(parents=True)
                archive = Path(temp) / 'source.tar'
                subprocess.run(
                    ['git', '-C', str(repo), 'archive', '-o', str(archive), commit],
                    check=True, timeout=120,
                )
                with tarfile.open(archive) as tar:
                    tar.extractall(source, filter='data')
                check_source(source)
                (pending / 'server.yaml').write_bytes(config_bytes)
                pending.rename(directory)
        checked_release(root, release)
    print(release)


def wait_for(root, desired, state, timeout):
    deadline = time.monotonic() + timeout
    waiting = None
    while True:
        head = read_json(root / 'head.json') or {}
        expected = {**desired, 'state': state}
        if state == 'ready':
            expected['epoch'] = head.get('epoch')
        ranks = []
        for rank in RANKS:
            actual = read_json(root / f'rank-{rank}.json') or {}
            if not all(key in actual and actual[key] == value for key, value in expected.items()):
                ranks.append(rank)
        if state == 'ready' and (head.get('generation') != desired['generation'] or
                                 not head.get('epoch') or read_json(root / 'head.json') != head):
            ranks = list(RANKS)
        if not ranks:
            return
        if ranks != waiting:
            print(f'Waiting for {state} on Rank {ranks}', flush=True)
            waiting = ranks
        if time.monotonic() >= deadline:
            raise RuntimeError(f'Timed out waiting for {state} on Rank {ranks}. Run status to inspect.')
        time.sleep(POLL_SECONDS)


def activate(root, release, command, timeout):
    current = root / 'current.json'
    with lock(root / 'publish.lock'):
        old = read_json(current)
        if command == 'init':
            if old:
                raise RuntimeError('Already initialized. Use switch.')
            checked_release(root, release)
            write_json(current, dict(release=release, generation=uuid.uuid4().hex, phase='running', previous=None))
            return
        if old is None:
            raise RuntimeError('Initialize a baseline release first.')
        if command == 'rollback':
            release = old['release'] if old['phase'] == 'stopped' else old['previous']
            if release is None:
                raise RuntimeError('No previous release.')
        if command != 'stop':
            checked_release(root, release)
            if old['phase'] == 'running' and old['release'] == release:
                wait_for(root, old, 'ready', timeout)
                return
        stopped = old
        if old['phase'] == 'running':
            stopped = {**old, 'phase': 'stopped', 'generation': uuid.uuid4().hex}
            write_json(current, stopped)
        wait_for(root, stopped, 'stopped', timeout)
        if command == 'stop':
            print(f'Stopped: {stopped["release"]} ({stopped["generation"]})', flush=True)
            return
        previous = old['previous'] if old['release'] == release else old['release']
        desired = {**stopped, 'release': release, 'phase': 'running', 'previous': previous}
        write_json(current, desired)
        wait_for(root, desired, 'ready', timeout)
        print(f'Ready: {release} ({desired["generation"]})', flush=True)


def stop(child):
    if child is None or child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=STOP_TIMEOUT)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
        raise RuntimeError('Launcher failed to stop gracefully. Let Spectrum restart this container.') from None


def supervise(root, launcher):
    rank = int(os.environ['RANK_ID'])
    if rank not in RANKS:
        raise ValueError('Expecting Rank 0, 1 or 2.')
    child = active = epoch = state = None
    status_path = root / f'rank-{rank}.json'
    last_check = time.monotonic()
    shutting_down = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: shutting_down.set())
    signal.signal(signal.SIGINT, lambda *_: shutting_down.set())

    def report(desired, status):
        nonlocal state
        value = {**desired, 'epoch': epoch, 'state': status}
        if value != state:
            write_json(status_path, value)
            state = value

    class SupervisorHealth(HealthHandler):
        def live(self):
            return time.monotonic() - last_check < STOP_TIMEOUT + 3 * POLL_SECONDS

        def ready(self):
            return bool(state and state['state'] == 'ready' and serve_ready())

    with lock(root / f'rank-{rank}.lock'), ThreadingHTTPServer(
        ('0.0.0.0', int(os.environ.get('PORT', '9000'))), SupervisorHealth
    ) as server:
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        try:
            while not shutting_down.is_set():
                last_check = time.monotonic()
                desired = read_json(root / 'current.json')
                if not desired:
                    raise RuntimeError('Initialize a baseline release first.')
                if desired['phase'] == 'stopped':
                    if child is not None:
                        report(desired, 'stopping')
                        stop(child)
                        child = active = epoch = None
                    report(desired, 'stopped')
                    shutting_down.wait(POLL_SECONDS)
                    continue

                # A fresh head boot invalidates prior worker connections even at the same release.
                if rank == 0 and active != desired:
                    report(desired, 'starting')
                    stop(child)
                    epoch = uuid.uuid4().hex
                    write_json(root / 'head.json', {'generation': desired['generation'], 'epoch': epoch})
                elif rank != 0:
                    head = read_json(root / 'head.json') or {}
                    if head.get('generation') != desired['generation']:
                        report(desired, 'waiting-for-head')
                        shutting_down.wait(POLL_SECONDS)
                        continue
                    if head['epoch'] != epoch:
                        stop(child)
                        child = None
                        epoch = head['epoch']

                if active != desired or child is None:
                    report(desired, 'starting')
                    release = checked_release(root, desired['release'])
                    source = release / 'source'
                    env = {**os.environ, 'TWINKLE_RELEASE_EPOCH': epoch,
                           'TWINKLE_RELEASE_YAML': str(release / 'server.yaml'),
                           'TWINKLE_RELEASE_SOURCE': str(source)}
                    print(f'Rank {rank} launching {desired["release"]} epoch={epoch}', flush=True)
                    child = subprocess.Popen(['bash', str(launcher), 'spectrum-group'], cwd=source,
                                             env=env, start_new_session=True)
                    active = desired

                if child.poll() is not None:
                    report(desired, 'failed')
                    raise RuntimeError(f'Rank {rank} launcher exited with status {child.returncode}.')
                report(desired, 'ready' if rank != 0 or serve_ready() else 'starting')
                shutting_down.wait(POLL_SECONDS)
        finally:
            try:
                stop(child)
            finally:
                if state:
                    report(state, 'offline')
                server.shutdown()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, required=True, help='Dedicated directory on the GPU application NAS')
    commands = cli.add_subparsers(dest='command', required=True)
    stage_cmd = commands.add_parser('stage', help='Publish one reviewed commit and YAML to the release store')
    stage_cmd.add_argument('commit')
    stage_cmd.add_argument('--repo', type=Path, required=True)
    stage_cmd.add_argument('--config', type=Path, required=True)
    commands.add_parser('init', help='Select the baseline before installing the Runtime').add_argument('release')
    for mode in ('stop', 'switch', 'rollback'):
        activate_cmd = commands.add_parser(mode, help=f'{mode.capitalize()} all ranks after draining requests')
        if mode == 'switch':
            activate_cmd.add_argument('release')
        activate_cmd.add_argument('--drained', action='store_true', required=True)
        activate_cmd.add_argument('--timeout', type=int, default=1800, help='Seconds per phase')
    commands.add_parser('status', help='Show desired release and each rank’s last report')
    run = commands.add_parser('run', help='Run the stable Runtime supervisor on this rank')
    run.add_argument('--launcher', type=Path, default=Path(__file__).resolve().parents[2] / 'twinkle-runtime.sh',
                     help='Path to the stable twinkle-runtime.sh shipped with this supervisor')
    args = cli.parse_args()
    root = args.root.resolve()
    try:
        if args.command == 'stage':
            root.mkdir(parents=True, exist_ok=True)
            stage(root, args.repo, args.commit, args.config)
        elif args.command == 'run':
            supervise(root, args.launcher.resolve(strict=True))
        elif args.command == 'status':
            names = ['current', 'head', *(f'rank-{rank}' for rank in RANKS)]
            print(json.dumps({name: read_json(root / f'{name}.json') for name in names}, indent=2))
        else:
            activate(root, getattr(args, 'release', None), args.command,
                     getattr(args, 'timeout', None))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        cli.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
