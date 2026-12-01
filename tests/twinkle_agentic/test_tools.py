# Copyright (c) ModelScope Contributors. All rights reserved.
"""Tests for twinkle_agentic.tools: base Tool and ToolManager."""

import pytest

from twinkle.data_format import ToolCall
from twinkle.data_format.message import Tool as ToolInfo
from twinkle_agentic.envs.base import Env, StepResult
from twinkle_agentic.tools.base import Tool, ToolExecutionResult
from twinkle_agentic.tools.tool_manager import ToolManager, _extract_name


# ---------------------------------------------------------------------------
# Mock tools
# ---------------------------------------------------------------------------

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


class ResultTool(Tool):

    def __call__(self, tool_name: str, arguments: dict) -> ToolExecutionResult:
        return ToolExecutionResult(
            observation=f'result:{tool_name}',
            reward=float(arguments.get('reward', 0.0)),
            done=bool(arguments.get('done', False)),
            info={'arguments': arguments},
        )

    def tool_info(self) -> ToolInfo:
        return {'function': {'name': 'result_tool', 'description': 'Returns a full result.'}}


class RecordingEnv(Env):

    def __init__(self):
        self.batch_calls = []

    def step(self, tool_name: str, arguments: dict) -> StepResult:
        return StepResult(
            observation=f'{tool_name}:{arguments.get("index", 0)}',
            reward=float(arguments.get('index', 0)),
            done=bool(arguments.get('done', False)),
            info={'source': 'step'},
        )

    def step_batch(self, calls):
        self.batch_calls.append(list(calls))
        return [
            StepResult(
                observation=f'{name}:{arguments.get("index", 0)}',
                reward=float(arguments.get('index', 0)),
                done=bool(arguments.get('done', False)),
                info={'source': 'step_batch'},
            ) for name, arguments in calls
        ]

    def tools(self):
        return [
            {
                'type': 'function',
                'function': {
                    'name': name,
                    'description': name,
                    'parameters': {
                        'type': 'object',
                        'properties': {}
                    },
                },
            } for name in ('first', 'second')
        ]


class RaisingBatchEnv(RecordingEnv):

    def step_batch(self, calls):
        raise RuntimeError('batch unavailable')


class ShortBatchEnv(RecordingEnv):

    def step_batch(self, calls):
        return super().step_batch(calls)[:-1]


# ---------------------------------------------------------------------------
# _extract_name
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# ToolManager
# ---------------------------------------------------------------------------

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
        # Measured over 5793 RSI calls: 201 bare 'shell_executor' and 30 filed
        # under the wrong server, all naming a tool that does exist. The call
        # still fails -- silently resolving it would train a name that no serving
        # deployment accepts -- but the reply says which name to use.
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
        # file_system---list_directory, 107 times: the model wants a tool this
        # line-up does not have. The available list is the only useful answer.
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

    def test_step_result_reuses_the_common_result_model(self):
        result = StepResult(observation='done', reward=1.5, done=True, info={'kind': 'env'})

        assert isinstance(result, ToolExecutionResult)
        assert result.observation == 'done'
        assert result.reward == 1.5
        assert result.done is True
        assert result.info == {'kind': 'env'}

    def test_call_result_wraps_legacy_string_tools(self):
        tm = ToolManager({'calculator': CalculatorTool()})

        result = tm.call_result({
            'function': {
                'name': 'calculator',
                'arguments': {
                    'a': 3,
                    'b': 4
                }
            }
        })

        assert result == ToolExecutionResult(observation='7')
        assert tm({'function': {'name': 'calculator', 'arguments': {'a': 3, 'b': 4}}}) == '7'

    def test_call_result_preserves_full_tool_results(self):
        tm = ToolManager({'result_tool': ResultTool()})

        result = tm.call_result({
            'function': {
                'name': 'result_tool',
                'arguments': {
                    'reward': 2.5,
                    'done': True
                }
            }
        })

        assert result.observation == 'result:result_tool'
        assert result.reward == 2.5
        assert result.done is True
        assert result.info['arguments']['reward'] == 2.5

    def test_call_many_results_wraps_parallel_tools_in_input_order(self):
        tm = ToolManager({'result_tool': ResultTool()})
        calls = [
            {'function': {'name': 'result_tool', 'arguments': {'reward': 1.0}}},
            {'function': {'name': 'result_tool', 'arguments': {'reward': 2.0}}},
        ]

        results = tm.call_many_results(calls)

        assert [result.reward for result in results] == [1.0, 2.0]
        assert tm.call_many(calls) == ['result:result_tool', 'result:result_tool']

    def test_shared_env_uses_one_step_batch_and_preserves_results(self):
        env = RecordingEnv()
        tm = env.tool_manager()
        calls = [
            {'function': {'name': 'first', 'arguments': {'index': 1, 'done': False}}},
            {'function': {'name': 'second', 'arguments': {'index': 2, 'done': True}}},
        ]

        results = tm.call_many_results(calls)

        assert env.batch_calls == [[('first', {
            'index': 1,
            'done': False
        }), ('second', {
            'index': 2,
            'done': True
        })]]
        assert [result.observation for result in results] == ['first:1', 'second:2']
        assert [result.reward for result in results] == [1.0, 2.0]
        assert [result.done for result in results] == [False, True]
        assert all(result.info['source'] == 'step_batch' for result in results)

    def test_malformed_and_unknown_calls_return_unified_error_results(self):
        tm = ToolManager({'mock': MockTool()})

        results = tm.call_many_results([
            {},
            {'function': {
                'name': 'missing',
                'arguments': {}
            }},
        ])

        assert all(isinstance(result, ToolExecutionResult) for result in results)
        assert 'missing "function"' in results[0].observation
        assert 'unknown tool' in results[1].observation
        assert [result.reward for result in results] == [0.0, 0.0]
        assert [result.done for result in results] == [False, False]

    @pytest.mark.parametrize('env_type', [RaisingBatchEnv, ShortBatchEnv])
    def test_step_batch_errors_fail_every_batched_call_closed(self, env_type):
        env = env_type()
        tm = env.tool_manager()
        calls = [
            {'function': {'name': 'first', 'arguments': {}}},
            {'function': {'name': 'second', 'arguments': {}}},
        ]

        results = tm.call_many_results(calls)

        assert len(results) == 2
        assert all('Error: tool batch did not run' in result.observation for result in results)
        assert all(result.reward == 0.0 for result in results)
        assert all(result.done is False for result in results)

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
