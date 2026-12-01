# Copyright (c) ModelScope Contributors. All rights reserved.
"""Minimal multi-turn environment with one reward per tool action."""

import re

from twinkle_agentic.envs.base import Env, StepResult
from twinkle_agentic.rollout.multi_turn import MultiTurnRollout


class ArithmeticChainEnv(Env):
    """Expect two intermediate products before the model writes the final sum."""

    def __init__(self, values):
        self.a, self.b, self.c, self.d = values
        self.expected = [self.a * self.b, self.c * self.d]
        self.calls = 0

    def tools(self):
        return [{
            'type': 'function',
            'function': {
                'name': 'calc',
                'description': 'Submit one intermediate arithmetic product.',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'value': {
                            'type': 'string',
                            'description': 'The computed intermediate value.'
                        }
                    },
                    'required': ['value'],
                },
            },
        }]

    @staticmethod
    def _number(arguments):
        match = re.fullmatch(
            r'\s*(-?\d+(?:\.\d+)?)\s*(?:\*\s*(-?\d+(?:\.\d+)?)\s*)?',
            str(arguments.get('value', '')),
        )
        if match is None:
            return None
        left = float(match.group(1))
        return left if match.group(2) is None else left * float(match.group(2))

    def step(self, tool_name, arguments):
        if tool_name != 'calc' or self.calls >= len(self.expected):
            return StepResult(
                observation='Error: no further arithmetic call is expected',
                reward=0.0,
                done=False,
            )
        value = self._number(arguments)
        expected = self.expected[self.calls]
        self.calls += 1
        correct = value is not None and abs(value - expected) < 1e-6
        # The observation does not reveal correctness; reward is training-only.
        return StepResult(observation='done', reward=1.0 if correct else 0.0, done=False)


def make_episode(
    *,
    source,
    template,
    sampling_params,
    response_callback,
    track_step_returns,
    max_turns=3,
    **_kwargs,
):
    """Create one isolated rollout and environment for a generation."""
    text = '\n'.join(message.get('content', '') for message in source.get('messages', []))
    match = re.search(r'A=(\d+),\s*B=(\d+),\s*C=(\d+),\s*D=(\d+)', text)
    if match is None:
        raise ValueError('the arithmetic task must contain A=<n>, B=<n>, C=<n>, D=<n>')
    env = ArithmeticChainEnv([int(value) for value in match.groups()])
    rollout = MultiTurnRollout(
        sampler=None,
        template=template,
        tool_manager=env.tool_manager(),
        sampling_params=sampling_params,
        response_callback=response_callback,
        max_turns=max_turns,
        track_step_returns=track_step_returns,
        stop_after_stuck_turns=0,
        max_malformed_retries=0,
    )
    return rollout, env.close
