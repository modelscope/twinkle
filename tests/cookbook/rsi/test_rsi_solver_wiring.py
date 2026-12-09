# Copyright (c) ModelScope Contributors. All rights reserved.
"""The agentic solver must run in an env session and grade every attempt."""
import pytest

_CONFIG_ENV = ('RSI_AGENT_CONFIG', 'RSI_AGENT_RUNNER', 'SANDBOX_TEMPLATE')


@pytest.fixture()
def entry(monkeypatch):
    # The entry point validates this configuration at import time; a developer's
    # environment must not decide whether the tests can import it.
    for name in _CONFIG_ENV:
        monkeypatch.delenv(name, raising=False)
    import cookbook.rsi.rsi_grpo as module
    return module


def test_solver_rollout_wires_env_and_grading(entry, monkeypatch, tmp_path):
    captured = {}

    class FakeRollout:

        def __init__(self, sampler, template, **kwargs):
            captured.update(kwargs)
            captured['sampler'] = sampler
            captured['template'] = template

    monkeypatch.setattr(entry, 'MultiTurnRollout', FakeRollout)
    sampler, template, env = object(), object(), object()
    config = tmp_path / 'agent.yaml'
    config.write_text('llm:\n  service: openai\n', encoding='utf-8')

    entry.build_solver_rollout(
        sampler=sampler,
        template=template,
        sampling_params=None,
        env=env,
        curriculum={
            'stop_after_stuck_turns': 4,
            'max_trajectory_tokens': 4096,
            'novelty_source': 'off',
        },
        agent_config=str(config))

    assert captured['sampler'] is sampler
    assert captured['template'] is template
    assert captured['env'] is env
    assert isinstance(captured['harness'], entry.MsAgent)
    assert captured['harness'].config == '/tmp/twinkle-rsi-agent.yaml'
    assert captured['harness'].install
    assert captured['harness'].timeout == entry.AGENT_TIMEOUT
    assert captured['on_episode_end'] is not None
    assert captured['max_turns'] == entry.MAX_TURNS
    assert captured['stop_after_stuck_turns'] == 4
    assert captured['max_trajectory_tokens'] == 4096
    # Only the rollout's own curriculum keys are forwarded; challenger options stay out.
    assert 'novelty_source' not in captured


def test_retired_external_runner_fails_only_when_agent_enabled(entry):
    # No agent configured: the retired name is inert, not a startup failure.
    entry.validate_agent_runner('', 'external')
    entry.validate_agent_runner('agent.yaml', 'harness')
    with pytest.raises(SystemExit, match='RSI_AGENT_RUNNER=external was retired'):
        entry.validate_agent_runner('agent.yaml', ' External ')
