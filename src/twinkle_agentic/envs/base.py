# Copyright (c) ModelScope Contributors. All rights reserved.
import shlex
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from twinkle import remote_function
from twinkle.data_format import Trajectory
from twinkle.data_format.message import Tool as ToolInfo
from twinkle.utils import get_logger
from twinkle.utils.probe import append_probe
from .snapshot import list_workspace

logger = get_logger()


def _upsert_tool(tool_infos: List[ToolInfo], handlers: Dict[str, Callable[..., Any]], tool_info: ToolInfo,
                 handler: Callable[..., Any]) -> None:
    """Bind ``handler`` to ``tool_info``'s name, replacing an earlier tool registered under that name."""
    name = tool_info.get('function', {}).get('name')
    if not name:
        raise ValueError(f'tool_info must contain function.name, got: {tool_info!r}')
    tool_infos[:] = [t for t in tool_infos if t['function']['name'] != name]
    tool_infos.append(tool_info)
    handlers[name] = handler


def _record_tool_exec(episode_id: str, n: int) -> None:
    """Count model tool calls actually executed in an episode when ``TWINKLE_ROLLOUT_TRAJ_DUMP`` is set.

    Records what the environment EXECUTED (step/step_batch), joined by episode_id with the
    tool_calls the policy emitted. run_script is not a model tool call and is not counted.
    """
    import os
    root = os.environ.get('TWINKLE_ROLLOUT_TRAJ_DUMP')
    if not root:
        return
    rank = int(os.environ.get('RANK') or os.environ.get('LOCAL_RANK') or 0)
    append_probe('TWINKLE_ROLLOUT_TRAJ_DUMP', f'tool_counts.rank{rank}.jsonl', {
        'episode_id': episode_id,
        'executed': int(n)
    })


# What run_script returns when it had to kill the script; 124 matches GNU ``timeout``.
TIMEOUT_EXIT_CODE = 124

# Truncation guard for anything that becomes an observation: a command that
# dumps a whole file would otherwise spend the episode's context on one turn.
MAX_OBSERVATION_CHARS = 32 * 1024

#: The default ceiling of concurrent method calls on one env replica: its sessions (64 by default)
#: plus room for the calls that wait for one to free up, and for ``close`` to get through meanwhile.
ENV_MAX_CONCURRENCY = 96

# The tools every general-purpose environment advertises; shared so a trajectory built
# against one env replays on another with identical names and argument spellings.
DEFAULT_TOOLS: List[ToolInfo] = [
    {
        'type': 'function',
        'function': {
            'name': 'run_command',
            'description': 'Run a shell command inside the sandbox and return its output.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'command': {
                        'type': 'string',
                        'description': 'The shell command to execute.'
                    },
                    'cwd': {
                        'type': 'string',
                        'description': 'Working directory (optional).'
                    },
                },
                'required': ['command'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'write_file',
            'description': 'Write text content to a file inside the sandbox.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {
                        'type': 'string',
                        'description': 'Absolute file path in the sandbox.'
                    },
                    'content': {
                        'type': 'string',
                        'description': 'Text content to write.'
                    },
                },
                'required': ['path', 'content'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'read_file',
            'description': 'Read a text file from the sandbox.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {
                        'type': 'string',
                        'description': 'Absolute file path in the sandbox.'
                    },
                },
                'required': ['path'],
            },
        },
    },
]


def truncate_observation(text: str, limit: int = MAX_OBSERVATION_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f'\n... [truncated, {len(text) - limit} chars omitted]'


def format_command_output(stdout: str, stderr: str, exit_code: int) -> str:
    """One command's result as the model sees it."""
    parts = []
    if stdout:
        parts.append(stdout)
    if stderr:
        parts.append(f'[stderr]\n{stderr}')
    if exit_code != 0:
        parts.append(f'[exit code: {exit_code}]')
    return truncate_observation('\n'.join(parts)) if parts else '(no output)'


@dataclass
class StepResult:
    """Result returned by :meth:`Env.step`."""
    observation: str = ''
    reward: float = 0.0
    done: bool = False
    info: Dict[str, Any] = field(default_factory=dict)


class SessionNotFound(KeyError):
    """The episode has no open session here: never reset, already closed, or its replica is gone."""


@dataclass(frozen=True)
class NoSlot:
    """``reset`` found every session permit taken and was asked not to wait (``wait=0``).

    A value, not an exception: a full pool is a scheduling delay, so it travels back along the
    normal return channel. Frozen and field-less so it pickles by value across the Ray boundary.
    """


class _Session:
    __slots__ = ('state', 'reward', 'rewarded', 'touched', 'script_inflight', 'env')

    def __init__(self, state: Any, env: Optional[Dict[str, str]] = None):
        self.state = state
        self.reward = 0.0
        #: Whether any step ever carried a reward: ``close`` tells a never-scored session's 0.0
        #: apart from a genuine zero so an absent signal is not folded as a real score.
        self.rewarded = False
        self.touched = time.monotonic()
        #: A whole script is executing in this session; idle reaping must skip it since
        #: ``touched`` only refreshes on env method calls.
        self.script_inflight = False
        #: Environment variables every script of this session sees (see ``run_script``).
        self.env = dict(env or {})


def _exported(source: str, interpreter: str, env: Dict[str, str]) -> str:
    """``source`` behind the session's environment variables, set in the script's own language."""
    if not env:
        return source
    if interpreter == 'python':
        return f'import os\nos.environ.update({env!r})\n{source}'
    return ''.join(f'export {name}={shlex.quote(value)}\n' for name, value in env.items()) + source


def _path_launcher(resolved: str, interpreter: str) -> str:
    """Source that executes a resolved script file as the episode's check, propagating its exit code.

    Python runs the file as ``__main__`` via runpy (its ``sys.exit`` becomes the launcher's exit) under
    the same ``sys.path`` / ``sys.argv`` a direct ``python <file>`` start gives it, so a script importing
    its sibling modules or reading its own arguments behaves as it does outside a session; shell runs
    it in a bash subshell. The file itself stays where it lives -- this launcher is what rides the
    normal script path, so cwd and the session env apply exactly as for inline source.
    """
    if interpreter == 'python':
        return (
            'import os, runpy, sys\n'
            f'sys.path.insert(0, os.path.dirname({resolved!r}) or os.getcwd())\n'
            f'sys.argv = [{resolved!r}]\n'
            f'runpy.run_path({resolved!r}, run_name="__main__")\n')
    return f'bash {shlex.quote(resolved)}\n'


class Env(ABC):
    """Base class for RL execution environments: one component serving many episodes.

    Every episode is a session keyed by ``episode_id`` (reset -> step/run_script -> close);
    calls route to the replica holding the session, and an unknown episode raises
    :class:`SessionNotFound`. Tool-call markup is parsed upstream; this class executes
    already-split ``(tool_name, arguments)`` pairs.

    Subclasses implement ``_open``, ``_step``, ``_run_script``, ``_close``, ``_workspace``
    and :meth:`tools`.
    """
    # ``close(episode_id)`` is a per-episode business call, not teardown; only ``shutdown``
    # releases the owned workers.
    _lifecycle = ('shutdown', )

    #: Snapshot truncation budget (files, per-file bytes, total bytes, skipped dirs); class
    #: attributes so a subclass overrides them once instead of at every construction site.
    snapshot_max_files = 40
    snapshot_per_file = 2000
    snapshot_budget = 20000
    snapshot_skip = ('__pycache__', '.git', '.ipynb_checkpoints')

    #: Seconds a session may go untouched before the next ``reset`` closes it: a caller that died
    #: or never called ``close`` would otherwise hold a sandbox forever.
    session_idle_timeout = 1800.0
    #: Seconds ``reset`` waits for a free session before it gives up with ``TimeoutError``.
    session_wait_timeout = 600.0

    def __init__(self, max_sessions: int = 64, session_wait_timeout: Optional[float] = 600.0):
        self._max_sessions = max(1, int(max_sessions))
        self._session_slots = threading.Semaphore(self._max_sessions)
        self._sessions: Dict[str, _Session] = {}
        self._sessions_lock = threading.Lock()
        #: Default ``reset`` wait; a per-call ``wait`` overrides. Positive = wait then raise;
        #: None = wait forever; 0 = return :class:`NoSlot` immediately.
        self.session_wait_timeout = session_wait_timeout

    # --- Hooks ---

    @abstractmethod
    def _open(self, trajectory: Optional[Trajectory]) -> Tuple[Any, StepResult]:
        """Start one episode; returns its state and the initial observation."""

    @abstractmethod
    def _step(self, state: Any, tool_name: str, arguments: Dict[str, Any]) -> StepResult:
        """Run one tool call in the episode."""

    def _run_script(self,
                    state: Any,
                    source: str,
                    interpreter: str,
                    timeout: Optional[float],
                    cap_memory: bool = True) -> Tuple[int, str]:
        raise NotImplementedError(f'{type(self).__name__} cannot run scripts; act through its tools instead.')

    def _resolve_script_path(self, state: Any, code_path: str) -> str:
        """Resolve a referenced check script on this env's filesystem and return its absolute path.

        Raises ``ValueError`` when the path resolves inside the episode workspace (the model can write
        there, so a script it could edit must not grade it) and ``FileNotFoundError`` when it is missing
        or unreadable -- a referenced check never silently passes.
        """
        raise NotImplementedError(f'{type(self).__name__} cannot resolve script files; act through its tools instead.')

    def _close(self, state: Any) -> None:
        pass

    def _workspace(self, state: Any) -> Optional[str]:
        return None

    # --- Sessions ---

    def _session(self, episode_id: str) -> _Session:
        with self._sessions_lock:
            session = self._sessions.get(episode_id)
        if session is None:
            raise SessionNotFound(f'{type(self).__name__}: no open session for episode {episode_id!r}.')
        session.touched = time.monotonic()
        return session

    def _close_idle_sessions(self) -> None:
        now = time.monotonic()
        with self._sessions_lock:
            idle = [
                eid for eid, session in self._sessions.items()
                if not session.script_inflight and now - session.touched > self.session_idle_timeout
            ]
        for eid in idle:
            logger.warning(f'{type(self).__name__}: closing session {eid!r}, idle for over '
                           f'{self.session_idle_timeout:.0f}s.')
            self.close(eid)

    @remote_function(enable_continous_work=True, sticky_key='episode_id')
    def reset(self,
              episode_id: str,
              traj: Optional[Trajectory] = None,
              wait: Optional[float] = None,
              env: Optional[Dict[str, str]] = None) -> Any:
        """Open the episode's session (closing an earlier one under the same id); returns the first observation.

        ``wait`` overrides :attr:`session_wait_timeout` for this call: a positive number waits
        then raises ``TimeoutError``; ``None`` inherits the instance default (which may wait
        forever); ``0`` returns :class:`NoSlot` immediately when every permit is taken.
        ``env`` names environment variables every script the session runs sees (:meth:`run_script`).
        """
        self._close_idle_sessions()
        if episode_id in self._sessions:
            self.close(episode_id)
        effective = self.session_wait_timeout if wait is None else wait
        if effective is None:
            acquired = self._session_slots.acquire()
        else:
            acquired = self._session_slots.acquire(timeout=effective)
        if not acquired:
            if effective == 0:
                return NoSlot()
            with self._sessions_lock:
                now = time.monotonic()
                holders = sorted((eid, now - session.touched) for eid, session in self._sessions.items())
            detail = ', '.join(f'{eid} idle {age:.0f}s' for eid, age in holders[:8])
            raise TimeoutError(f'{type(self).__name__}: no free session within {effective:.0f}s '
                               f'({self._max_sessions} permits, {len(holders)} sessions registered). '
                               f'Holders: {detail or "none"}. '
                               'Fewer registered sessions than permits means the missing permits are held by resets '
                               'still inside _open, or were stranded by an earlier overwrite.')
        try:
            state, result = self._open(traj)
        except BaseException:
            self._session_slots.release()
            raise
        with self._sessions_lock:
            displaced = self._sessions.get(episode_id)
            self._sessions[episode_id] = _Session(state, env)
        if displaced is not None:
            # The displaced entry holds its own permit; close() only sees the surviving entry,
            # so release here or each concurrent-reset overwrite strands one permit.
            try:
                self._close(displaced.state)
            except Exception:  # noqa
                logger.warning(
                    f'{type(self).__name__}: closing the session displaced by a concurrent '
                    f'reset of episode {episode_id!r} failed.',
                    exc_info=True)
            finally:
                self._session_slots.release()
        return result

    @remote_function(enable_continous_work=True, sticky_key='episode_id')
    def step(self, episode_id: str, tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> StepResult:
        session = self._session(episode_id)
        result = self._step(session.state, tool_name, arguments or {})
        if result.reward is not None:
            session.rewarded = True
            session.reward += float(result.reward)
        _record_tool_exec(episode_id, 1)
        return result

    @remote_function(enable_continous_work=True, sticky_key='episode_id')
    def step_batch(self, episode_id: str, calls: Sequence[Tuple[str, Dict[str, Any]]]) -> List[StepResult]:
        """Execute already-parsed ``(tool_name, arguments)`` pairs in order, in one round trip."""
        session = self._session(episode_id)
        results = []
        for name, args in calls:
            result = self._step(session.state, name, args or {})
            if result.reward is not None:
                session.rewarded = True
                session.reward += float(result.reward)
            results.append(result)
        _record_tool_exec(episode_id, len(results))
        return results

    @remote_function(enable_continous_work=True, sticky_key='episode_id')
    def run_script(self,
                   episode_id: str,
                   source: str,
                   interpreter: str = 'python',
                   timeout: Optional[float] = None,
                   cap_memory: bool = True,
                   code_path: str = '') -> Tuple[int, str]:
        """Run a whole script in the episode's session; returns ``(exit_code, output)``.

        The verifier/agent-program path (vs. :meth:`step` for the model); both land in the same
        place so a check observes the filesystem the episode actually wrote to.

        Args:
            episode_id: the session.
            source: the script, not a path; ignored when ``code_path`` is given.
            interpreter: ``'python'`` or ``'shell'``.
            timeout: seconds; ``None`` means the environment's own default.
            cap_memory: apply the per-call address-space cap; agent programs pass ``False``
                because real third-party runtimes need more address space and are contained by
                the harness timeout instead.
            code_path: run this script FILE from the env filesystem (e.g. a grader preinstalled in
                the image) instead of ``source``. The path is resolved and validated in the episode's
                env (:meth:`_resolve_script_path`); the file is never copied into the workspace, only
                a tiny launcher rides the normal script path, so cwd, the session env and the
                exit/output contract match inline ``source`` exactly.

        Returns:
            ``(exit_code, output)``; output is stdout followed by stderr. A non-zero exit code
            is the only failure signal; a timeout yields :data:`TIMEOUT_EXIT_CODE`. The session's
            environment variables (``reset(env=...)``) are set ahead of the script, in the script's
            own language (so a python script cannot then start with a ``from __future__`` import).
        """
        session = self._session(episode_id)
        if code_path:
            source = _path_launcher(self._resolve_script_path(session.state, code_path), interpreter)
        session.script_inflight = True
        try:
            return self._run_script(session.state, _exported(source, interpreter, session.env), interpreter, timeout,
                                    cap_memory)
        finally:
            session.script_inflight = False

    @remote_function(enable_continous_work=True, sticky_key='episode_id')
    def workspace(self, episode_id: str) -> Optional[str]:
        """The directory the episode works in, or None for an environment that keeps none."""
        return self._workspace(self._session(episode_id).state)

    @remote_function(enable_continous_work=True, sticky_key='episode_id')
    def snapshot(self, episode_id: str) -> Tuple[str, str]:
        """The episode's end state as ``(listing, error)``; both empty when there is none.

        Listing and error are kept apart so "empty" is never confused with "could not look";
        truncation is set by the ``snapshot_*`` class attributes.
        """
        state = self._session(episode_id).state
        return list_workspace(
            self._workspace(state),
            lambda source: self._run_script(state, source, 'python', None),
            max_files=self.snapshot_max_files,
            per_file=self.snapshot_per_file,
            budget=self.snapshot_budget,
            skip=self.snapshot_skip)

    @remote_function(enable_continous_work=True, sticky_key='episode_id')
    def close(self, episode_id: str) -> Optional[float]:
        """End the episode's session and return its reward (the sum of its step rewards).

        ``None`` when the session never scored or did not exist, keeping "no reward" apart from
        a genuine 0.0 score.
        """
        with self._sessions_lock:
            session = self._sessions.pop(episode_id, None)
        if session is None:
            return None
        try:
            self._close(session.state)
        except Exception:  # noqa
            logger.warning(f'{type(self).__name__}: closing session {episode_id!r} failed.', exc_info=True)
        finally:
            self._session_slots.release()
        return session.reward if session.rewarded else None

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def shutdown(self) -> None:
        """Close every open session."""
        with self._sessions_lock:
            episode_ids = list(self._sessions)
        for episode_id in episode_ids:
            self.close(episode_id)

    @remote_function(execute='first', collect='first', lazy_collect=False)
    def tools(self) -> List[ToolInfo]:
        """What the model is told it can call in an episode."""
        return []

    def _pressure(self) -> float:
        with self._sessions_lock:
            return len(self._sessions) / self._max_sessions
