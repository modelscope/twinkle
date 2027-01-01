# Copyright (c) ModelScope Contributors. All rights reserved.
"""LocalEnv: the training host as an environment (subprocess with a capped address space, no microVM).

There is no filesystem or network isolation; untrusted code belongs in
:class:`~twinkle_agentic.envs.agentenv.AgentEnv` or another sandbox. Each episode gets its own
directory under ``root``; closing it removes the directory and kills its processes.
"""
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple

from twinkle import remote_class, remote_function
from twinkle.data_format.message import Tool as ToolInfo
from twinkle.utils import get_logger
from .base import (DEFAULT_TOOLS, ENV_MAX_CONCURRENCY, TIMEOUT_EXIT_CODE, Env, StepResult, format_command_output,
                   truncate_observation)

logger = get_logger()

# Kept deterministic and single-threaded: a check that changes its answer with
# the machine's core count is not a check. Matches what the sandboxes set.
_SCRIPT_ENVS = {
    'MPLBACKEND': 'Agg',
    'PYTHONHASHSEED': '0',
    'OMP_NUM_THREADS': '1',
    'MKL_NUM_THREADS': '1',
    'TOKENIZERS_PARALLELISM': 'false',
}


class _LocalSession:
    """One episode: its directory and the processes running in it."""

    def __init__(self, workspace: str):
        self.workspace = workspace
        self.procs = set()
        self.lock = threading.Lock()
        self.closed = False


@remote_class(max_concurrency=ENV_MAX_CONCURRENCY)
class LocalEnv(Env):
    """Run scripts and tool calls on this machine. See the module docstring."""

    def __init__(self,
                 root: Optional[str] = None,
                 max_sessions: int = 64,
                 command_timeout: int = 60,
                 memory_limit_gb: Optional[float] = 2.0,
                 envs: Optional[Dict[str, str]] = None,
                 session_wait_timeout: Optional[float] = 600.0):
        """
        Args:
            root: directory holding the episodes' working directories, created if absent; a fresh
                temporary directory when omitted.
            max_sessions: how many episodes this replica runs at once.
            command_timeout: default seconds per call, when the caller does not
                pass one.
            memory_limit_gb: address-space cap per call, so one runaway script
                cannot take the trainer down with it. ``None`` to not cap.
            envs: extra environment variables for the child process.
            session_wait_timeout: default seconds ``reset`` waits for a free session (per-call
                ``wait`` overrides it); ``None`` waits forever, ``0`` returns NoSlot immediately.
        """
        super().__init__(max_sessions, session_wait_timeout=session_wait_timeout)
        self._root = os.path.abspath(root) if root else tempfile.mkdtemp(prefix='twinkle_localenv_')
        os.makedirs(self._root, exist_ok=True)
        self._command_timeout = command_timeout
        self._memory_limit_gb = memory_limit_gb
        self._envs = dict(envs or {})

    # --- Session hooks ---

    def _open(self, trajectory) -> Tuple[_LocalSession, StepResult]:
        workspace = tempfile.mkdtemp(prefix='ep_', dir=self._root)
        return _LocalSession(workspace), StepResult()

    def _close(self, state: _LocalSession) -> None:
        with state.lock:
            state.closed = True
            procs = list(state.procs)
        for proc in procs:
            _kill_group(proc)
        shutil.rmtree(state.workspace, ignore_errors=True)

    def _workspace(self, state: _LocalSession) -> str:
        return state.workspace

    def _run_script(self,
                    state: _LocalSession,
                    source: str,
                    interpreter: str = 'python',
                    timeout: Optional[float] = None,
                    cap_memory: bool = True) -> Tuple[int, str]:
        timeout = self._command_timeout if timeout is None else timeout
        # Keep the script file out of the workspace: snapshots and directory-listing checks would
        # read a stray _script.py as something the episode created.
        holder = tempfile.mkdtemp(prefix='twinkle_local_')
        try:
            if interpreter == 'python':
                path = os.path.join(holder, '_script.py')
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(source + '\n')
                argv = [sys.executable, path]
            elif interpreter in ('shell', 'bash'):
                # Not a login shell: a profile banner would pollute every command's output; PATH
                # and the rest are inherited from the trainer.
                argv = ['/bin/bash', '-c', source]
            else:
                return 1, f'unsupported interpreter {interpreter!r}; use python or shell'
            return self._spawn(state, argv, timeout, cap_memory)
        finally:
            shutil.rmtree(holder, ignore_errors=True)

    def _resolve_script_path(self, state: _LocalSession, code_path: str) -> str:
        workspace = os.path.realpath(state.workspace or '.')
        resolved = os.path.realpath(code_path)
        if resolved == workspace or resolved.startswith(workspace + os.sep):
            raise ValueError(f'check code_path {code_path!r} resolves inside the episode workspace '
                             f'({resolved}); the model could edit its own grader there')
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f'check code_path {code_path!r} does not exist on the env filesystem ({resolved})')
        return resolved

    def _step(self, state: _LocalSession, tool_name: str, arguments: Dict[str, Any]) -> StepResult:
        try:
            if tool_name == 'run_command':
                observation = self.run_command(state, arguments)
            elif tool_name == 'write_file':
                observation = self._write_file(state, arguments)
            elif tool_name == 'read_file':
                observation = self._read_file(state, arguments)
            else:
                available = [t['function']['name'] for t in DEFAULT_TOOLS]
                observation = f'Error: unknown tool {tool_name!r}. Available tools: {available}.'
            return StepResult(observation=observation)
        except Exception as e:  # noqa
            # Same contract as the sandboxed envs: a tool error is an
            # observation, so the rollout loop can let the model recover.
            logger.warning(f'LocalEnv step error (tool={tool_name}): {e}')
            return StepResult(observation=f'Error: {e}', info={'error': str(e)})

    @remote_function(execute='first', collect='first', lazy_collect=False)
    def tools(self) -> List[ToolInfo]:
        return list(DEFAULT_TOOLS)

    # --- Tools ---

    def run_command(self, state: _LocalSession, arguments: Dict[str, Any]) -> str:
        """Run a shell command in the episode; public so custom tool handlers can reuse it."""
        command = arguments.get('command')
        if not command:
            return "Error: 'command' argument is required."
        cwd = arguments.get('cwd')
        if cwd:
            command = f'cd {shlex.quote(str(cwd))} && {command}'
        exit_code, output = self._run_script(state, command, 'shell', timeout=arguments.get('timeout'))
        # stderr is already folded into output by run_script, hence the empty
        # stream here: what this call adds is the exit-code line.
        return format_command_output(output, '', exit_code)

    def _write_file(self, state: _LocalSession, arguments: Dict[str, Any]) -> str:
        path = self._resolve(state, arguments['path'])
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(arguments.get('content', ''))
        return f"File written: {arguments['path']}"

    def _read_file(self, state: _LocalSession, arguments: Dict[str, Any]) -> str:
        with open(self._resolve(state, arguments['path']), encoding='utf-8', errors='replace') as f:
            return truncate_observation(f.read())

    # --- Helpers ---

    @staticmethod
    def _resolve(state: _LocalSession, path: str) -> str:
        """Resolve a tool-supplied path inside the episode's workspace (absolute paths are workspace-rooted).

        An escape raises; this bounds a mistake, not a security boundary -- ``run_command``
        reaches the same filesystem directly.
        """
        root = os.path.realpath(state.workspace)
        target = os.path.realpath(os.path.join(root, str(path).lstrip('/')))
        if target != root and not target.startswith(root + os.sep):
            raise ValueError(f'path {path!r} escapes the workspace')
        return target

    def _spawn(self, state: _LocalSession, argv: List[str], timeout: float, cap_memory: bool = True) -> Tuple[int, str]:
        env = dict(os.environ, **_SCRIPT_ENVS, **self._envs)
        # Inherited from the trainer, and a check that imports torch would
        # otherwise take a share of a GPU that is mid-generation.
        env.pop('CUDA_VISIBLE_DEVICES', None)
        if cap_memory and self._memory_limit_gb:
            # preexec_fn makes the forked child run PyOS_AfterFork_Child, which finalizes objects only
            # another thread referenced (a PyAV reformatter deadlocked here). Cap after exec instead.
            cap_kb = int(self._memory_limit_gb * 1024**2)
            argv = ['/bin/bash', '-c', 'ulimit -v "$1" || exit 1; shift; exec "$@"', 'bash', str(cap_kb), *argv]

        with state.lock:
            if state.closed:
                return 1, 'the episode was closed'
            try:
                proc = subprocess.Popen(
                    argv,
                    cwd=state.workspace,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    errors='replace',
                    start_new_session=True)
            except Exception as e:  # noqa
                # A spawn failure is the host's problem, not the script's, and it
                # comes back as a failed run so one bad call cannot end a whole pass.
                return 1, f'{type(e).__name__}: {e}'
            state.procs.add(proc)
        try:
            out, err = proc.communicate(timeout=timeout)
            out, err = out or '', err or ''
            # A newline between the streams: a stdout line left unterminated
            # swallows the first line of the traceback that follows it.
            if out and err and not out.endswith('\n'):
                out += '\n'
            return proc.returncode, out + err
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            try:
                proc.communicate(timeout=5)
            except Exception:  # noqa # already killed; the output is forfeit
                pass
            # A killed script has no traceback to explain itself with, so the
            # output has to say why it produced nothing.
            return TIMEOUT_EXIT_CODE, f'execution timed out after {timeout}s (possible infinite loop)'
        finally:
            with state.lock:
                state.procs.discard(proc)


def _kill_group(proc: subprocess.Popen) -> None:
    # killpg, not kill: start_new_session gave the script its own process
    # group, so a script that forked cannot leave grandchildren running.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
