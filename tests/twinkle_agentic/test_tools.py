# Copyright (c) ModelScope Contributors. All rights reserved.

import time
import pytest

from types import SimpleNamespace

from twinkle.data_format import ToolCall
from twinkle.data_format.message import Tool as ToolInfo
from twinkle_agentic.envs.base import Env, StepResult
from twinkle_agentic.envs.env_tool import EnvTool
from twinkle_agentic.tools.base import Tool
from twinkle_agentic.tools.tool_manager import ToolManager, _extract_name


# Mock tools

class MockTool(Tool):

    def __init__(self, name='mock_tool'):
        self._name = name

    def __call__(self, tool_name: str, arguments: dict) -> str:
        return f'executed {tool_name} with {arguments}'

    def tool_info(self) -> ToolInfo:
        return {'function': {'name': self._name, 'description': 'A mock tool.'}}


class CalculatorTool(Tool):

    def __call__(self, tool_name: str, arguments: dict) -> str:
        op = arguments.get('operation', 'add')
        a = arguments.get('a', 0)
        b = arguments.get('b', 0)
        if op == 'add':
            return str(a + b)
        if op == 'subtract':
            return str(a - b)
        return 'unknown operation'

    def tool_info(self) -> ToolInfo:
        return {'function': {'name': 'calculator', 'description': 'Basic calculator.'}}


class FailingTool(Tool):

    def __call__(self, tool_name: str, arguments: dict) -> str:
        raise RuntimeError('intentional failure')

    def tool_info(self) -> ToolInfo:
        return {'function': {'name': 'failing_tool', 'description': 'Always fails.'}}


# _extract_name

class TestExtractName:

    def test_valid_dict(self):
        info = {'function': {'name': 'test_tool'}}
        assert _extract_name(info) == 'test_tool'

    def test_missing_function(self):
        assert _extract_name({'name': 'test_tool'}) is None

    def test_non_dict(self):
        assert _extract_name('not a dict') is None

    def test_empty_name(self):
        assert _extract_name({'function': {'name': ''}}) is None

    def test_none_name(self):
        assert _extract_name({'function': {'name': None}}) is None


# ToolManager

class TestToolManager:

    def test_empty_constructor(self):
        tm = ToolManager()
        assert tm.names() == []

    def test_from_dict(self):
        mock = MockTool()
        tm = ToolManager({'mock_tool': mock})
        assert tm.names() == ['mock_tool']

    def test_from_list(self):
        mock = MockTool()
        calc = CalculatorTool()
        tm = ToolManager([mock, calc])
        assert sorted(tm.names()) == ['calculator', 'mock_tool']

    def test_from_none(self):
        tm = ToolManager(None)
        assert tm.names() == []

    def test_invalid_type_raises(self):
        with pytest.raises(TypeError, match='ToolManager expects dict'):
            ToolManager(42)

    def test_register(self):
        tm = ToolManager()
        mock = MockTool()
        tm.register(mock)
        assert 'mock_tool' in tm.names()

    def test_register_missing_name_raises(self):
        tm = ToolManager()
        with pytest.raises(ValueError, match='non-empty'):
            tm.register(object())  # object has no tool_info

    def test_unregister(self):
        mock = MockTool()
        tm = ToolManager({'mock_tool': mock})
        removed = tm.unregister('mock_tool')
        assert removed is mock
        assert 'mock_tool' not in tm.names()

    def test_unregister_missing(self):
        tm = ToolManager()
        assert tm.unregister('nonexistent') is None

    def test_copy(self):
        mock = MockTool()
        tm = ToolManager({'mock_tool': mock})
        copied = tm.copy()
        assert copied.names() == ['mock_tool']
        assert copied is not tm

    def test_tool_infos(self):
        mock = MockTool()
        tm = ToolManager({'mock_tool': mock})
        infos = tm.tool_infos()
        assert len(infos) == 1
        assert infos[0]['function']['name'] == 'mock_tool'

    def test_call_with_dict(self):
        calc = CalculatorTool()
        tm = ToolManager({'calculator': calc})
        result = tm({'function': {'name': 'calculator', 'arguments': {'a': 3, 'b': 4, 'operation': 'add'}}})
        assert result == '7'

    def test_call_with_tool_call(self):
        calc = CalculatorTool()
        tm = ToolManager({'calculator': calc})
        tc = ToolCall(**{'function': {'name': 'calculator', 'arguments': {'a': 10, 'b': 2, 'operation': 'subtract'}}})
        result = tm(tc)
        assert result == '8'

    def test_call_missing_tool(self):
        tm = ToolManager()
        result = tm({'function': {'name': 'missing', 'arguments': {}}})
        assert 'unknown tool' in result
        assert 'Available:' in result

    def test_unqualified_name_is_refused_with_the_qualified_one(self):
        # A bare or wrong-server name for an existing tool still fails (silently resolving it would
        # train a name no serving deployment accepts), but the reply says which name to use.
        tm = ToolManager({'code_executor---shell_executor': MockTool()})
        for wrong in ('shell_executor', 'file_system---shell_executor'):
            result = tm({'function': {'name': wrong, 'arguments': {}}})
            assert 'unknown tool' in result
            assert "Did you mean 'code_executor---shell_executor'" in result

    def test_no_guess_when_the_bare_name_is_ambiguous(self):
        # Two servers exporting the same verb: any guess would be a coin toss.
        tm = ToolManager({
            'a---read_file': MockTool('a---read_file'),
            'b---read_file': MockTool('b---read_file'),
        })
        result = tm({'function': {'name': 'read_file', 'arguments': {}}})
        assert 'Did you mean' not in result

    def test_no_guess_when_nothing_resembles_the_name(self):
        # The model wants a tool this line-up does not have; the available list is the only useful answer.
        tm = ToolManager({'file_system---glob': MockTool('file_system---glob')})
        result = tm({'function': {'name': 'file_system---list_directory', 'arguments': {}}})
        assert 'Did you mean' not in result
        assert 'file_system---glob' in result
        assert 'Available:' in result

    def test_call_missing_function(self):
        tm = ToolManager({'mock': MockTool()})
        result = tm({})
        assert 'missing "function"' in result

    def test_call_missing_name(self):
        tm = ToolManager({'mock': MockTool()})
        result = tm({'function': {}})
        assert 'missing "function.name"' in result

    def test_call_string_arguments(self):
        calc = CalculatorTool()
        tm = ToolManager({'calculator': calc})
        result = tm({'function': {'name': 'calculator', 'arguments': '{"a": 5, "b": 3, "operation": "add"}'}})
        assert result == '8'

    def test_call_invalid_json_string(self):
        calc = CalculatorTool()
        tm = ToolManager({'calculator': calc})
        result = tm({'function': {'name': 'calculator', 'arguments': 'not json'}})
        assert 'invalid JSON' in result

    def test_call_empty_json_string(self):
        calc = CalculatorTool()
        tm = ToolManager({'calculator': calc})
        result = tm({'function': {'name': 'calculator', 'arguments': '   '}})
        assert result == '0'  # default values

    def test_call_invalid_argument_type(self):
        tm = ToolManager({'mock': MockTool()})
        result = tm({'function': {'name': 'mock', 'arguments': 42}})
        assert 'must be a JSON string or object' in result

    def test_call_tool_exception(self):
        fail = FailingTool()
        tm = ToolManager({'failing_tool': fail})
        result = tm({'function': {'name': 'failing_tool', 'arguments': {}}})
        assert 'Error' in result
        assert 'intentional failure' in result

    def test_call_none_arguments(self):
        mock = MockTool()
        tm = ToolManager({'mock': mock})
        result = tm({'function': {'name': 'mock', 'arguments': None}})
        assert 'executed mock with {}' == result

    def test_call_tool_call_is_not_dict(self):
        tm = ToolManager()
        result = tm('not a dict')
        assert 'tool_call must be an object' in result

    def test_from_list_tool_without_tool_info(self):
        class BadTool(Tool):
            def __call__(self, *args, **kwargs):
                return ''
            def tool_info(self):
                return {}  # missing function.name
        with pytest.raises(ValueError, match='non-empty'):
            ToolManager([BadTool()])

    def test_call_many_keeps_distinct_envs_apart_under_one_episode(self):
        # call_many must group on env identity too, not just episode_id, or two environments
        # sharing an episode id would have their calls merged onto one of them.
        env_a, env_b = RecordingEnv(), RecordingEnv()
        env_a.reset('ep1')
        env_b.reset('ep1')
        manager = ToolManager([
            EnvTool(env_a, 'ep1', tool_name='a1'),
            EnvTool(env_a, 'ep1', tool_name='a2'),
            EnvTool(env_b, 'ep1', tool_name='b1'),
        ])
        out = manager.call_many([
            {'function': {'name': name, 'arguments': {}}} for name in ('a1', 'a2', 'b1')
        ])
        assert env_a.batches == [('ep1', [('a1', {}), ('a2', {})])]
        assert env_b.batches == [('ep1', [('b1', {})])]
        assert out == ['ran a1', 'ran a2', 'ran b1']

    def test_call_many_keeps_distinct_episodes_apart_on_one_env(self):
        env = RecordingEnv()
        env.reset('ep1')
        env.reset('ep2')
        manager = ToolManager([EnvTool(env, 'ep1', tool_name='a1'), EnvTool(env, 'ep2', tool_name='a2')])
        manager.call_many([{'function': {'name': name, 'arguments': {}}} for name in ('a1', 'a2')])
        assert env.batches == [('ep1', [('a1', {})]), ('ep2', [('a2', {})])]

    def test_call_many_does_not_drag_sessionless_tools_into_a_batch(self):
        env = RecordingEnv()
        env.reset('ep1')
        manager = ToolManager([EnvTool(env, 'ep1', tool_name='a1'), MockTool('stateless')])
        out = manager.call_many([
            {'function': {'name': 'a1', 'arguments': {}}},
            {'function': {'name': 'stateless', 'arguments': {}}},
        ])
        assert env.batches == [('ep1', [('a1', {})])]
        assert out == ['ran a1', 'executed stateless with {}']

    def test_threaded_stateful_tool_keeps_each_calls_result(self):
        class StatefulTool(Tool):

            def __init__(self):
                self.last_result = None

            def __call__(self, tool_name, arguments):
                self.last_result = SimpleNamespace(
                    reward=float(arguments['reward']),
                    done=bool(arguments['done']),
                )
                time.sleep(float(arguments['delay']))
                return str(arguments['reward'])

            def tool_info(self):
                return {'function': {'name': 'stateful'}}

        manager = ToolManager([StatefulTool()])
        out = manager.call_many([
            {'function': {'name': 'stateful', 'arguments': {'reward': 1, 'done': False, 'delay': 0.03}}},
            {'function': {'name': 'stateful', 'arguments': {'reward': 2, 'done': True, 'delay': 0.06}}},
            {'function': {'name': 'stateful', 'arguments': {'reward': 3, 'done': False, 'delay': 0.09}}},
        ], max_workers=3)
        assert out == ['1', '2', '3']
        assert [result.reward for result in manager.last_results] == [1.0, 2.0, 3.0]
        assert [result.done for result in manager.last_results] == [False, True, False]


class RecordingEnv(Env):
    """Records each ``step_batch`` dispatch as ``(episode_id, calls)``; the grouping under test
    is invisible from the observations alone."""

    def __init__(self):
        super().__init__()
        self.batches = []

    def _open(self, trajectory):
        return None, StepResult()

    def _step(self, state, tool_name, arguments):
        return StepResult(observation=f'ran {tool_name}')

    def step_batch(self, episode_id, calls):
        calls = [(name, args or {}) for name, args in calls]
        self.batches.append((episode_id, calls))
        return [StepResult(observation=f'ran {name}') for name, _ in calls]
