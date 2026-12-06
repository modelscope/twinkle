# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from twinkle.data_format import ToolCall
from twinkle.data_format.message import Tool as ToolInfo
from twinkle.utils import get_logger
from twinkle_agentic.tools.base import Tool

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
    """Split an OpenAI-shaped tool_call into ``(name, args, error)``; ``error`` is set when the payload cannot be executed."""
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
    """The registered tool ``name`` was probably meant to be (namespace missing or wrong).

    Only a suggestion: the call is still refused, and a suffix shared by several
    tools yields nothing (resolving silently would train unaccepted names).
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
        # Stateful tools expose ``last_result``. Serialize only those calls: plain
        # sessionless tools keep the existing thread-pool behaviour, while a stateful
        # tool can no longer publish one call's result under another call.
        self._stateful_call_lock = threading.Lock()
        if tools is None:
            self._tools: Dict[str, Tool] = {}
            self.last_results: List[Any] = []
            return
        if isinstance(tools, dict):
            self._tools = dict(tools)
            self.last_results = []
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
            self.last_results = []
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
        observation, result = self._call_one(tool_call)
        self.last_results = [result]
        return observation

    def _call_one(self, tool_call: Union[ToolCall, Dict[str, Any]]) -> Tuple[str, Any]:
        """Run one call and capture its result without touching manager-level state."""
        name, args, err = _unpack_tool_call(tool_call)
        if err:
            return err, None
        if (tool := self._tools.get(name)) is None:
            available = ', '.join(sorted(self._tools)) or '(none)'
            hint = ''
            if (suggestion := _suggest(name, self._tools)) is not None:
                hint = (f' Did you mean {suggestion!r}? Tool names must be given in '
                        f'full, including the part before "---".')
            return f'Error: unknown tool {name!r}.{hint} Available: {available}.', None
        try:
            if hasattr(tool, 'last_result'):
                with self._stateful_call_lock:
                    observation = str(tool(name, args))
                    return observation, self._latest_step_result(tool)
            return str(tool(name, args)), None
        except Exception as e:  # noqa
            return f'Error: tool {name!r} raised {type(e).__name__}: {e}', None

    @staticmethod
    def _latest_step_result(tool: Any) -> Any:
        """Return an env-style StepResult, or None for a plain string tool."""
        result = getattr(tool, 'last_result', None)
        if result is None or not hasattr(result, 'reward') or not hasattr(result, 'done'):
            return None
        return result

    def call_many(
        self,
        tool_calls: Iterable[Union[ToolCall, Dict[str, Any]]],
        max_workers: Optional[int] = None,
    ) -> List[str]:
        """Execute many tool calls, preserving input order.

        Calls bound to the same env session (``tool.session``) run as one
        ``Env.step_batch``, in order; the rest go through a thread pool. Unknown
        names / malformed payloads are answered here and excluded from the batch.
        A session batch that raises or returns a short result list fails those
        calls; it is never retried down the thread pool.
        """
        calls = list(tool_calls)
        if not calls:
            self.last_results = []
            return []
        step_results: List[Any] = [None] * len(calls)
        if len(calls) == 1:
            observation = self(calls[0])
            step_results[0] = self.last_results[0]
            self.last_results = step_results
            return [observation]

        out: List[Optional[str]] = [None] * len(calls)
        batches: Dict[Tuple[int, str], List[Tuple[int, str, Dict[str, Any]]]] = {}
        rest: List[int] = []
        for i, (name, args, err) in enumerate(_unpack_tool_call(tc) for tc in calls):
            session = getattr(self._tools.get(name), 'session', None) if err is None else None
            if session is None:
                rest.append(i)
            else:
                batches.setdefault((id(session[0]), session[1]), []).append((i, name, args))
        for batched in batches.values():
            self._run_batch(batched, out, step_results)
        if len(rest) == 1:
            index = rest[0]
            out[index] = self(calls[index])
            step_results[index] = self.last_results[0]
        elif rest:
            with ThreadPoolExecutor(max_workers=max_workers or min(32, len(rest))) as pool:
                futs = {pool.submit(self._call_one, calls[i]): i for i in rest}
                for fut in as_completed(futs):
                    index = futs[fut]
                    out[index], step_results[index] = fut.result()
        self.last_results = step_results
        return ['' if x is None else x for x in out]

    def _run_batch(self, batched: List[Tuple[int, str, Dict[str, Any]]], out: List[Optional[str]],
                   step_results: List[Any]) -> None:
        """Run the calls bound to one env session as one ``step_batch``, writing observations into ``out``."""
        tool = self._tools[batched[0][1]]
        env, episode_id = tool.session
        try:
            results = env.step_batch(episode_id, [(name, args) for _i, name, args in batched])
        except Exception as e:  # noqa
            # The exception text goes back as the result of every call in the batch;
            # retrying down the thread pool would take the unsafe concurrent path.
            logger.warning(f'{type(env).__name__}.step_batch raised '
                           f'{type(e).__name__}: {e}')
            failure = f'Error: tool batch did not run: {type(e).__name__}: {e}'
            for i, _name, _args in batched:
                out[i] = failure
            return
        if len(results) != len(batched):
            # A short result list means the calls did not all run; pairing by position
            # would report one call's result under another's name.
            logger.warning(f'{type(env).__name__}.step_batch returned '
                           f'{len(results)} results for {len(batched)} calls')
            failure = (f'Error: tool batch did not run: the environment returned '
                       f'{len(results)} results for {len(batched)} calls.')
            for i, _name, _args in batched:
                out[i] = failure
            return
        for (i, name, _args), r in zip(batched, results, strict=True):
            self._tools[name].last_result = r
            self._tools[name].last_results = [r]
            step_results[i] = r
            out[i] = r.observation if hasattr(r, 'observation') else str(r)
