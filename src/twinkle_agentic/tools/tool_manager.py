# Copyright (c) ModelScope Contributors. All rights reserved.
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from twinkle.data_format import ToolCall
from twinkle.data_format.message import Tool as ToolInfo
from twinkle.utils import get_logger
from twinkle_agentic.tools.base import Tool, ToolExecutionResult

logger = get_logger()


def _extract_name(info: Any) -> Optional[str]:
    """Read ``function.name`` from an OpenAI-shaped tool / tool-call dict."""
    if not isinstance(info, dict):
        return None
    fn = info.get('function')
    if isinstance(fn, dict):
        name = fn.get('name')
        if isinstance(name, str) and name:
            return name
    return None


def _unpack_tool_call(tool_call: Any) -> Tuple[Optional[str], Dict[str, Any], Optional[str]]:
    """Split an OpenAI-shaped tool_call into ``(name, args, error)``.

    These dicts come from :meth:`twinkle.template.base.Template.parse_tool_call`.
    ``error`` is set when the payload cannot be executed.
    """
    if not isinstance(tool_call, dict):
        return None, {}, f'Error: tool_call must be an object, got {type(tool_call).__name__}.'
    fn = tool_call.get('function')
    if not isinstance(fn, dict):
        return None, {}, 'Error: tool_call missing "function" object.'
    name = fn.get('name')
    if not name:
        return None, {}, 'Error: tool_call missing "function.name".'
    raw_args = fn.get('arguments')
    if raw_args is None:
        return str(name), {}, None
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError as e:
            return str(name), {}, f'Error: invalid JSON in arguments: {e}'
        if not isinstance(args, dict):
            return str(name), {}, 'Error: "arguments" JSON must be an object.'
        return str(name), args, None
    if isinstance(raw_args, dict):
        return str(name), raw_args, None
    return None, {}, (f'Error: "arguments" must be a JSON string or object, '
                      f'got {type(raw_args).__name__}.')


def _suggest(name: str, available: Iterable[str]) -> Optional[str]:
    """The registered tool ``name`` was probably meant to be, if there is one.

    Only one mistake is guessed at: a name given without its namespace, or under
    the wrong one. Agent frameworks hand out qualified names -- ms-agent's are
    ``{server}---{tool}`` -- and a model that has seen the bare verb in a
    docstring writes ``shell_executor``, or files it under the server it was last
    using. Measured over 5793 calls: 201 bare ``shell_executor`` and 30
    ``file_system---shell_executor``, all for one tool that does exist.

    Deliberately only a suggestion: the call is still refused. Resolving it
    silently would train the policy to emit a name that no serving deployment
    accepts, and the unqualified form is ambiguous the moment two servers export
    the same verb -- which is why a suffix shared by several tools yields nothing.
    """
    wanted = name.rsplit('---', 1)[-1]
    if not wanted:
        return None
    matches = [n for n in available if n != name and n.rsplit('---', 1)[-1] == wanted]
    return matches[0] if len(matches) == 1 else None


class ToolManager:

    def __init__(
        self,
        tools: Optional[Union[Dict[str, Tool], Iterable[Tool]]] = None,
    ):
        if tools is None:
            self._tools: Dict[str, Tool] = {}
            return
        if isinstance(tools, dict):
            self._tools = dict(tools)
            return
        if isinstance(tools, (list, tuple)):
            self._tools = {}
            for t in tools:
                info = t.tool_info() if hasattr(t, 'tool_info') else None
                name = _extract_name(info)
                if not name:
                    raise ValueError(f'tool {type(t).__name__} must expose a non-empty '
                                     f'tool_info()["function"]["name"]')
                self._tools[name] = t
            return
        raise TypeError(f'ToolManager expects dict | Iterable[Tool] | None; '
                        f'got {type(tools).__name__}')

    def register(self, tool: Tool):
        info = tool.tool_info() if hasattr(tool, 'tool_info') else None
        name = _extract_name(info)
        if not name:
            raise ValueError(f'tool {type(tool).__name__} must expose a non-empty '
                             f'tool_info()["function"]["name"]')
        self._tools[name] = tool

    def unregister(self, name: str) -> Optional[Tool]:
        return self._tools.pop(name, None)

    def names(self) -> List[str]:
        return list(self._tools)

    def copy(self) -> 'ToolManager':
        return ToolManager(dict(self._tools))

    def tool_infos(self) -> List[ToolInfo]:
        return [t.tool_info() for t in self._tools.values()]

    def __call__(self, tool_call: Union[ToolCall, Dict[str, Any]]) -> str:
        return self.call_result(tool_call).observation

    def call_result(self, tool_call: Union[ToolCall, Dict[str, Any]]) -> ToolExecutionResult:
        """Execute one call and retain its observation, reward, and terminal flag."""
        name, args, err = _unpack_tool_call(tool_call)
        if err:
            return ToolExecutionResult(observation=err)
        if (tool := self._tools.get(name)) is None:
            available = ', '.join(sorted(self._tools)) or '(none)'
            hint = ''
            if (suggestion := _suggest(name, self._tools)) is not None:
                hint = (f' Did you mean {suggestion!r}? Tool names must be given in '
                        f'full, including the part before "---".')
            return ToolExecutionResult(observation=f'Error: unknown tool {name!r}.{hint} Available: {available}.')
        try:
            return self._as_result(tool(name, args))
        except Exception as e:  # noqa
            return ToolExecutionResult(observation=f'Error: tool {name!r} raised {type(e).__name__}: {e}')

    def call_many_results(
        self,
        tool_calls: Iterable[Union[ToolCall, Dict[str, Any]]],
        max_workers: Optional[int] = None,
    ) -> List[ToolExecutionResult]:
        """Execute many tool calls and preserve each call's full result."""
        calls = list(tool_calls)
        if not calls:
            return []
        if len(calls) == 1:
            return [self.call_result(calls[0])]

        unpacked = [_unpack_tool_call(tc) for tc in calls]
        env = self._shared_env()
        if env is not None:
            out: List[Optional[ToolExecutionResult]] = [None] * len(calls)
            batched: List[Tuple[int, str, Dict[str, Any]]] = []
            for index, (name, args, err) in enumerate(unpacked):
                if err is None and name in self._tools:
                    batched.append((index, name, args))
                else:
                    out[index] = self.call_result(calls[index])
            try:
                results = env.step_batch([(name, args) for _i, name, args in batched])
            except Exception as e:  # noqa
                logger.warning(f'{type(env).__name__}.step_batch raised '
                               f'{type(e).__name__}: {e}')
                failure = ToolExecutionResult(observation=f'Error: tool batch did not run: {type(e).__name__}: {e}')
                for index, _name, _args in batched:
                    out[index] = failure
                return [self._as_result(result) for result in out]
            if len(results) != len(batched):
                logger.warning(f'{type(env).__name__}.step_batch returned '
                               f'{len(results)} results for {len(batched)} calls')
                failure = ToolExecutionResult(observation=f'Error: tool batch did not run: the environment returned '
                                              f'{len(results)} results for {len(batched)} calls.')
                for index, _name, _args in batched:
                    out[index] = failure
                return [self._as_result(result) for result in out]
            for (index, _name, _args), result in zip(batched, results):
                out[index] = self._as_result(result)
            return [self._as_result(result) for result in out]

        workers = max_workers or min(32, len(calls))
        out = [None] * len(calls)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self.call_result, call): index for index, call in enumerate(calls)}
            for future in as_completed(futures):
                out[futures[future]] = future.result()
        return [self._as_result(result) for result in out]

    def call_many(
        self,
        tool_calls: Iterable[Union[ToolCall, Dict[str, Any]]],
        max_workers: Optional[int] = None,
    ) -> List[str]:
        """Execute many calls through the legacy observation-only interface."""
        return [result.observation for result in self.call_many_results(tool_calls, max_workers=max_workers)]

    @staticmethod
    def _as_result(value) -> ToolExecutionResult:
        if isinstance(value, ToolExecutionResult):
            return value
        return ToolExecutionResult(observation='' if value is None else str(value))

    def _shared_env(self):
        """Return the Env shared by every registered EnvTool, else None."""
        env = None
        for tool in self._tools.values():
            wrapped = getattr(tool, '_env', None)
            if wrapped is None:
                return None
            if env is None:
                env = wrapped
            elif wrapped is not env:
                return None
        return env
