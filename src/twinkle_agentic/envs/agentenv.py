# Copyright (c) ModelScope Contributors. All rights reserved.
"""AgentENV adapter: Env over an AgentENV deployment, one microVM sandbox per episode.

Requires a deployed AgentENV server/gateway, a built template (``aenv pull ... --name ...``),
and ``pip install 'e2b>=2.7'`` on the training side. Finished episodes' sandboxes are emptied
and reused instead of booting a fresh microVM.
"""
import json
import os
import posixpath
import shlex
import threading
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from twinkle import remote_class, remote_function
from twinkle.data_format.message import Tool as ToolInfo
from twinkle.utils import get_logger
from .base import (DEFAULT_TOOLS, ENV_MAX_CONCURRENCY, TIMEOUT_EXIT_CODE, Env, StepResult, _upsert_tool,
                   format_command_output, truncate_observation)

logger = get_logger()

# Uploaded scripts land here, never in the workspace: snapshots and directory-listing checks
# would read a stray _script.py as something the episode created.
_SCRIPT_DIR = '/tmp/twinkle_scripts'


def _as_file_content(content: Any) -> Union[str, bytes]:
    """Coerce a ``write_file`` payload to something the sandbox FS accepts (str/bytes).

    Containers are JSON-encoded and everything else stringified, so a structured payload
    lands instead of failing the step.
    """
    if isinstance(content, (str, bytes)):
        return content
    if isinstance(content, (dict, list)):
        return json.dumps(content, ensure_ascii=False, indent=2)
    return str(content)


# Emptied entry by entry and asserted empty, not `rm -rf`: a silent no-op clear would hand
# the next episode the previous one's files.
_CLEAR_WORKSPACE = '''
import os, shutil
root = {root!r}
os.makedirs(root, exist_ok=True)
for name in os.listdir(root):
    path = os.path.join(root, name)
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    else:
        os.remove(path)
rest = os.listdir(root)
assert not rest, 'workspace not empty after clear: %r' % rest[:10]
'''


def _require_e2b():
    """Import the e2b SDK lazily with an actionable error message."""
    try:
        from e2b import Sandbox
    except ImportError as e:
        raise ImportError('AgentEnv requires the E2B SDK to talk to an AgentENV server:\n'
                          "  pip install 'e2b>=2.7'\n"
                          'Then point it at your deployment via the api_url/api_key/sandbox_url '
                          'arguments, or the E2B_API_URL / E2B_SANDBOX_URL / E2B_API_KEY '
                          'environment variables.') from e
    return Sandbox


def _merge(stdout: Optional[str], stderr: Optional[str]) -> str:
    """stdout then stderr, so a traceback lands at the end rather than inline."""
    out, err = stdout or '', stderr or ''
    # A stdout line left unterminated would otherwise swallow the first line
    # of the traceback that follows it.
    if out and err and not out.endswith('\n'):
        out += '\n'
    return out + err


class AgentSandbox:
    """One episode's sandbox; what a custom tool handler receives.

    ``sandbox`` is the E2B handle; :meth:`run_command` runs a shell command in the workspace. A
    handler may keep its own per-episode values as attributes here.
    """

    def __init__(self, sandbox: Any, workspace: str, command_timeout: int):
        self.sandbox = sandbox
        self.workspace = workspace
        self.command_timeout = command_timeout
        #: Commands running right now; a sandbox closed with one still running is killed, not reused.
        self.running = 0
        self._running_lock = threading.Lock()

    @property
    def sandbox_id(self) -> Optional[str]:
        return getattr(self.sandbox, 'sandbox_id', None)

    def execute(self, command: str, cwd: Optional[str], timeout: float) -> Tuple[int, str]:
        """One command in the sandbox as ``(exit_code, stdout + stderr)``.

        Never raises: every failure is reported as a non-zero exit with explanatory output.
        """
        with self._running_lock:
            self.running += 1
        try:
            result = self.sandbox.commands.run(command, cwd=cwd, timeout=timeout)
            if result.exit_code is None:
                return 1, 'AgentEnv returned no exit code for the command.'
            return int(result.exit_code), _merge(result.stdout, result.stderr)
        except Exception as e:  # noqa
            # The SDK raises on a non-zero exit, carrying the streams on the exception; that is
            # the script's own failure and belongs to the caller.
            exit_code = getattr(e, 'exit_code', None)
            if exit_code is not None:
                return int(exit_code), _merge(getattr(e, 'stdout', ''), getattr(e, 'stderr', ''))
            if 'timeout' in type(e).__name__.lower():
                return TIMEOUT_EXIT_CODE, f'execution timed out after {timeout}s'
            return 1, f'{type(e).__name__}: {e}'
        finally:
            with self._running_lock:
                self.running -= 1

    def run_command(self, arguments: Dict[str, Any]) -> str:
        """Run a shell command in the sandbox; public so custom handlers can reuse it.

        Defaults to the workspace so a command without a path acts on the files the check reads.
        """
        command = arguments.get('command')
        if not command:
            return "Error: 'command' argument is required."
        timeout = int(arguments.get('timeout') or self.command_timeout)
        exit_code, output = self.execute(command, arguments.get('cwd') or self.workspace, timeout)
        # stderr is already folded into output by execute, hence the empty
        # stream here: what this call adds is the exit-code line.
        return format_command_output(output, '', exit_code)

    def resolve(self, path: str) -> str:
        """A tool-supplied path; relative ones are anchored at the workspace, absolute ones left alone."""
        path = str(path)
        return path if path.startswith('/') else posixpath.join(self.workspace, path)


@remote_class(max_concurrency=ENV_MAX_CONCURRENCY)
class AgentEnv(Env):
    """Env backed by one AgentENV sandbox per episode.

    ``reset`` takes an emptied sandbox or creates one from ``template`` and runs
    ``setup_commands``; ``step`` executes a tool inside it; ``close`` empties the workspace and
    keeps the sandbox (or kills it). Everything happens under ``workspace``. Built-in tools:
    run_command / write_file / read_file (disable via ``include_default_tools=False``); add
    tools with :meth:`register_tool` or :meth:`register_command_tool`. Tool errors come back as
    observations, never raise. Rewards are not produced by the sandbox: score trajectories
    separately or override ``_step``.
    """

    def __init__(self,
                 template: str,
                 api_url: Optional[str] = None,
                 api_key: Optional[str] = None,
                 sandbox_url: Optional[str] = None,
                 workspace: str = '/workspace',
                 max_sessions: int = 64,
                 sandbox_timeout: int = 300,
                 command_timeout: int = 120,
                 setup_commands: Optional[List[str]] = None,
                 sandbox_envs: Optional[Dict[str, str]] = None,
                 metadata: Optional[Dict[str, str]] = None,
                 refresh_timeout: bool = True,
                 include_default_tools: bool = True,
                 pre_tool_call: Optional[Callable[[str, Dict[str, Any]], Optional[str]]] = None,
                 session_wait_timeout: Optional[float] = 600.0,
                 **kwargs):
        """
        Args:
            template: AgentENV template name/ID (``aenv pull ... --name <template>``).
            api_url: AgentENV server or gateway base URL, the control plane.
                Omit to leave it to the SDK, which reads ``E2B_API_URL``.
            api_key: API key; AgentENV accepts any non-empty string on a
                trusted network. Omit to read ``E2B_API_KEY``, falling back to
                a placeholder, since the SDK requires a key to be present.
            sandbox_url: the data plane, for a deployment whose sandbox gateway
                answers on a different host than the API. Defaults to
                ``api_url``: one host serves both unless told otherwise.
            workspace: absolute path inside the sandbox that every tool call and
                script runs in, created on reset. One directory, so that what an
                episode writes is what a check reads back.
            max_sessions: how many episodes (sandboxes) this replica runs at once.
            sandbox_timeout: Sandbox idle timeout in seconds. AgentENV pauses
                (not kills) idle sandboxes and auto-resumes them on access.
            command_timeout: Per-command execution timeout in seconds.
            setup_commands: Optional commands run at the start of every episode.
            sandbox_envs: Environment variables injected into the sandbox.
            metadata: Sandbox metadata (visible in list APIs, useful for
                tagging the run name).
            refresh_timeout: Extend the sandbox timeout after every step so
                long multi-turn episodes are not paused mid-flight.
            include_default_tools: Expose the built-in run_command /
                write_file / read_file tools. Set False to expose only
                tools registered via ``register_tool``/``register_command_tool``.
            pre_tool_call: Optional ``(tool_name, arguments) -> Optional[str]``
                gate run before every :meth:`step` dispatch. Return a string to
                refuse the call -- it becomes the tool observation and the tool
                does not run -- or None to let it through. The single choke
                point for a per-run policy (e.g. confining writes to the
                workspace); internal calls (setup, run_script) bypass
                step and are never gated. Off by default.
        """
        if not template:
            raise ValueError("AgentEnv requires 'template'. Build one first, e.g. "
                             '`aenv pull ubuntu:22.04 --name my-env`.')
        super().__init__(max_sessions, session_wait_timeout=session_wait_timeout)
        # Deployment config travels as SDK arguments, not process-global E2B_* env vars, so two
        # AgentEnvs on different deployments do not overwrite each other; omitted keys fall back to env.
        self._api_params: Dict[str, Any] = {
            'api_key': api_key or os.environ.get('E2B_API_KEY') or 'dummy',
            # AgentENV issues no e2b-format keys; older SDKs rejected placeholders like 'dummy'
            # before sending a request.
            'validate_api_key': False,
        }
        if api_url:
            self._api_params['api_url'] = api_url
        if sandbox_url or api_url:
            self._api_params['sandbox_url'] = sandbox_url or api_url

        self._template = template
        self._workspace_dir = workspace
        self._sandbox_timeout = sandbox_timeout
        self._command_timeout = command_timeout
        self._setup_commands = setup_commands or []
        self._sandbox_envs = sandbox_envs
        self._metadata = metadata
        self._refresh_timeout = refresh_timeout
        self._include_default_tools = include_default_tools
        self._pre_tool_call = pre_tool_call
        self._custom_tools: List[ToolInfo] = []
        self._custom_handlers: Dict[str, Callable[[AgentSandbox, Dict[str, Any]], str]] = {}
        # Emptied sandboxes of finished episodes, handed to the next ones.
        self._idle: List[AgentSandbox] = []
        self._idle_lock = threading.Lock()

    # --- Tool registration ---

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def register_tool(self, tool_info: ToolInfo, handler: Callable[[AgentSandbox, Dict[str, Any]], str]) -> None:
        """Register a custom tool on every replica.

        Args:
            tool_info: OpenAI-format tool schema exposed to the model.
            handler: ``handler(sandbox, arguments) -> str`` returning the observation, where
                ``sandbox`` is the episode's :class:`AgentSandbox` (``sandbox.run_command(...)``,
                ``sandbox.sandbox``). Overrides a built-in tool if the name collides.

        Replicas added later are built from constructor arguments only; growing deployments
        should declare tools in a subclass.
        """
        _upsert_tool(self._custom_tools, self._custom_handlers, tool_info, handler)

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def register_command_tool(self, tool_info: ToolInfo, command_template: str) -> None:
        """Register a tool whose handler is a shell command template.

        The template is formatted with the tool arguments,
        e.g. ``'cd /workspace && pytest {test_file} -x -q'``.
        """

        def handler(sandbox: AgentSandbox, arguments: Dict[str, Any]) -> str:
            try:
                command = command_template.format(**arguments)
            except KeyError as e:
                return f'Error: missing required argument {e} for this tool.'
            return sandbox.run_command({'command': command})

        _upsert_tool(self._custom_tools, self._custom_handlers, tool_info, handler)

    # --- Session hooks ---

    def _open(self, trajectory) -> Tuple[AgentSandbox, StepResult]:
        state = self._take_idle() or self._create()
        setup_output = []
        try:
            for cmd in self._setup_commands:
                exit_code, output = state.execute(cmd, self._workspace_dir, self._command_timeout)
                if exit_code != 0:
                    raise RuntimeError(f'sandbox {state.sandbox_id} setup failed: {output}')
                setup_output.append(format_command_output(output, '', exit_code))
        except BaseException:
            self._kill(state)
            raise
        # The setup output is the operator's, not something the model is shown at the start of the episode.
        return state, StepResult(info={'sandbox_id': state.sandbox_id, 'setup_output': '\n'.join(setup_output)})

    def _close(self, state: AgentSandbox) -> None:
        """Empty the workspace and keep the sandbox for the next episode; kill it if that fails.

        A sandbox with a command still running is killed: emptying would not stop the program.
        """
        with self._idle_lock:
            keep = len(self._idle) < self._max_sessions and not state.running
        if keep:
            exit_code, _ = self._run_script(state, _CLEAR_WORKSPACE.format(root=self._workspace_dir), 'python',
                                            self._command_timeout)
            if exit_code == 0:
                with self._idle_lock:
                    self._idle.append(state)
                return
        self._kill(state)

    def _workspace(self, state: AgentSandbox) -> str:
        return self._workspace_dir

    def _step(self, state: AgentSandbox, tool_name: str, arguments: Dict[str, Any]) -> StepResult:
        try:
            if self._pre_tool_call is not None:
                refusal = self._pre_tool_call(tool_name, arguments)
                if refusal is not None:
                    return StepResult(observation=refusal, info={'sandbox_id': state.sandbox_id})
            if tool_name in self._custom_handlers:
                observation = self._custom_handlers[tool_name](state, arguments)
            elif self._include_default_tools and tool_name == 'run_command':
                observation = state.run_command(arguments)
            elif self._include_default_tools and tool_name == 'write_file':
                state.sandbox.files.write(
                    state.resolve(arguments['path']), _as_file_content(arguments.get('content', '')))
                observation = f"File written: {arguments['path']}"
            elif self._include_default_tools and tool_name == 'read_file':
                observation = truncate_observation(str(state.sandbox.files.read(state.resolve(arguments['path']))))
            else:
                available = [t['function']['name'] for t in self._tool_infos()]
                observation = f'Error: unknown tool {tool_name!r}. Available tools: {available}.'
            self._touch(state)
            return StepResult(observation=observation, info={'sandbox_id': state.sandbox_id})
        except Exception as e:  # noqa
            # Keep the episode alive on transient tool errors; the rollout
            # loop (max_turns) bounds retries.
            logger.warning(f'AgentEnv step error (sandbox={state.sandbox_id}): {e}')
            return StepResult(observation=f'Error: {e}', info={'error': str(e)})

    def _run_script(self,
                    state: AgentSandbox,
                    source: str,
                    interpreter: str = 'python',
                    timeout: Optional[float] = None,
                    cap_memory: bool = True) -> Tuple[int, str]:
        """Run a whole script in the workspace; returns ``(exit_code, output)``.

        Python scripts are uploaded and run by path (real traceback line numbers, no shell
        quoting). ``cap_memory`` names LocalEnv's host rlimit; here the sandbox boundary
        contains the program either way.
        """
        timeout = self._command_timeout if timeout is None else timeout
        if interpreter == 'python':
            path = f'{_SCRIPT_DIR}/{uuid.uuid4().hex}.py'
            try:
                state.sandbox.files.write(path, source + '\n')
            except Exception as e:  # noqa
                return 1, f'could not upload the script: {type(e).__name__}: {e}'
            command = f'python3 {shlex.quote(path)}'
        elif interpreter in ('shell', 'bash'):
            command = source
        else:
            return 1, f'unsupported interpreter {interpreter!r}; use python or shell'
        return state.execute(command, self._workspace_dir, timeout)

    def _resolve_script_path(self, state: AgentSandbox, code_path: str) -> str:
        # The driver cannot see the sandbox filesystem: resolve and validate inside the sandbox, then
        # run the resolved file. The resolver prints one marker line; anything else is a resolver failure.
        resolver = ('import os, sys\n'
                    'p = os.path.realpath(sys.argv[1])\n'
                    'w = os.path.realpath(sys.argv[2])\n'
                    'if p == w or p.startswith(w + os.sep):\n'
                    '    print("INSIDE:" + p)\n'
                    'elif not os.path.isfile(p):\n'
                    '    print("MISSING:" + p)\n'
                    'else:\n'
                    '    print("OK:" + p)\n')
        command = (f'python3 -c {shlex.quote(resolver)} {shlex.quote(code_path)} '
                   f'{shlex.quote(self._workspace_dir)}')
        exit_code, output = state.execute(command, '/', self._command_timeout)
        marker = next(
            (line for line in reversed((output or '').splitlines()) if line.startswith(('OK:', 'INSIDE:', 'MISSING:'))),
            '')
        if exit_code != 0 or not marker:
            raise RuntimeError(f'could not resolve check code_path {code_path!r} in the sandbox: '
                               f'exit {exit_code}; output: {(output or "")[-300:]}')
        if marker.startswith('INSIDE:'):
            raise ValueError(f'check code_path {code_path!r} resolves inside the episode workspace '
                             f'({marker[7:]}); the model could edit its own grader there')
        if marker.startswith('MISSING:'):
            raise FileNotFoundError(f'check code_path {code_path!r} does not exist on the env filesystem '
                                    f'({marker[8:]})')
        return marker[3:]

    @remote_function(execute='first', collect='first', lazy_collect=False)
    def tools(self) -> List[ToolInfo]:
        return self._tool_infos()

    def _tool_infos(self) -> List[ToolInfo]:
        """What the model is told it can call here; registered handlers take precedence over defaults."""
        tools: List[ToolInfo] = []
        if self._include_default_tools:
            custom_names = set(self._custom_handlers)
            tools.extend(t for t in DEFAULT_TOOLS if t['function']['name'] not in custom_names)
        tools.extend(self._custom_tools)
        return tools

    @remote_function(dispatch='all', collect='first', lazy_collect=False)
    def shutdown(self) -> None:
        """Close every open session and kill the kept sandboxes."""
        super().shutdown()
        with self._idle_lock:
            idle, self._idle = self._idle, []
        for state in idle:
            self._kill(state)

    # --- Sandboxes ---

    def _create(self) -> AgentSandbox:
        sandbox_cls = _require_e2b()
        sandbox = sandbox_cls.create(
            self._template,
            timeout=self._sandbox_timeout,
            envs=self._sandbox_envs,
            metadata=self._metadata,
            **self._api_params,
        )
        state = AgentSandbox(sandbox, self._workspace_dir, self._command_timeout)
        # Before the setup commands: they are written against the workspace, and
        # commands.run(cwd=...) fails outright on a missing directory.
        exit_code, output = state.execute(f'mkdir -p {shlex.quote(self._workspace_dir)} {shlex.quote(_SCRIPT_DIR)}',
                                          '/', self._command_timeout)
        if exit_code != 0:
            self._kill(state)
            raise RuntimeError(f'could not initialize sandbox {state.sandbox_id}: {output}')
        logger.info(f'AgentEnv sandbox created: {state.sandbox_id} (template={self._template})')
        return state

    def _take_idle(self) -> Optional[AgentSandbox]:
        """A kept sandbox that still answers, or None.

        Probed with a command: AgentENV pauses idle sandboxes and resumes them on access.
        """
        while True:
            with self._idle_lock:
                if not self._idle:
                    return None
                state = self._idle.pop()
            exit_code, _ = state.execute('true', None, timeout=10)
            if exit_code == 0:
                self._touch(state)
                return state
            logger.warning(f'AgentEnv kept sandbox {state.sandbox_id} no longer answers; dropping it')
            self._kill(state)

    def _touch(self, state: AgentSandbox) -> None:
        """Push the sandbox's expiry back, best effort, after tool work rather than on a timer."""
        if not self._refresh_timeout:
            return
        try:
            state.sandbox.set_timeout(self._sandbox_timeout)
        except Exception:  # noqa # best-effort keepalive
            pass

    @staticmethod
    def _kill(state: AgentSandbox) -> None:
        try:
            state.sandbox.kill()
        except Exception:  # noqa
            logger.warning(f'AgentEnv could not kill sandbox {state.sandbox_id}.', exc_info=True)
