# Copyright (c) ModelScope Contributors. All rights reserved.
from twinkle_agentic.envs import Env, EnvTool, StepResult
from twinkle_agentic.rollout.multi_turn import MultiTurnRollout
from twinkle_agentic.tools.base import Tool
from twinkle_agentic.tools.tool_manager import ToolManager


def test_batched_env_tools_retain_their_own_last_result():
    class Game(Env):
        def _open(self, trajectory):
            return None, StepResult()

        def _step(self, state, name, arguments):
            return StepResult(observation=name, reward=arguments['reward'], done=bool(arguments['reward']))

    env = Game()
    env.reset('game')
    hit = EnvTool(env, 'game', tool_name='hit')
    stand = EnvTool(env, 'game', tool_name='stand')
    manager = ToolManager([hit, stand])
    results = manager.call_many([
        {'function': {'name': name, 'arguments': {'reward': reward}}}
        for name, reward in [('hit', 0), ('stand', -1), ('stand', 0)]
    ])
    assert results == ['hit', 'stand', 'stand']
    assert hit.last_result.observation == 'hit'
    assert stand.last_result.observation == 'stand'
    assert not stand.last_result.done
    assert not hit.done and hit.last_result.reward == 0
    assert stand.last_result.reward == 0
    assert manager.call_many([{'function': {'name': 'stand', 'arguments': {'reward': 1}}}]) == ['stand']
    assert stand.done and stand.last_result.reward == 1
    assert env.close('game') == 0


def test_tool_manager_retains_one_step_result_per_call_for_turn_aggregation():
    class Game(Env):
        def _open(self, trajectory):
            return None, StepResult()

        def _step(self, state, name, arguments):
            return StepResult(
                observation=name,
                reward=float(arguments.get('reward', 0.0)),
                done=bool(arguments.get('done', False)),
            )

    env = Game()
    env.reset('game')
    hit = EnvTool(env, 'game', tool_name='hit')
    stand = EnvTool(env, 'game', tool_name='stand')
    manager = ToolManager([hit, stand])
    manager.call_many([
        {'function': {'name': 'hit', 'arguments': {'reward': 0.5}}},
        {'function': {'name': 'stand', 'arguments': {'reward': -0.25, 'done': True}}},
    ])
    assert [result.reward for result in manager.last_results] == [0.5, -0.25]
    assert [result.done for result in manager.last_results] == [False, True]
    assert hit.last_results[0].reward == 0.5
    assert stand.last_results[0].done


def test_run_tools_aggregates_env_and_sessionless_rewards_in_call_order():
    class Game(Env):
        def _open(self, trajectory):
            return None, StepResult()

        def _step(self, state, name, arguments):
            return StepResult(observation='env', reward=0.5, done=False)

    class ScoredTool(Tool):

        def __init__(self):
            self.last_result = None

        def __call__(self, tool_name, arguments):
            self.last_result = StepResult(observation='plain', reward=-0.25, done=True)
            return self.last_result.observation

        def tool_info(self):
            return {'function': {'name': 'score'}}

    env = Game()
    env.reset('game')
    manager = ToolManager([EnvTool(env, 'game', tool_name='act'), ScoredTool()])
    observations, results = MultiTurnRollout._run_tools(manager, [
        {'function': {'name': 'act', 'arguments': {}}},
        {'function': {'name': 'score', 'arguments': {}}},
    ])
    assert observations == ['env', 'plain']
    assert [result.reward for result in results] == [0.5, -0.25]
    assert [result.done for result in results] == [False, True]
    assert sum(result.reward for result in results) == 0.25
    assert any(result.done for result in results)
    assert env.close('game') == 0.5
