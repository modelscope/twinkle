# Copyright (c) ModelScope Contributors. All rights reserved.
"""Unit tests for ``cookbook/rsi/rsi_grpo.py`` v5 API wiring and platform detection."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from twinkle.data_format import attach_user_data
from twinkle_agentic.challenger import AgenticChallenger, ChallengeBatch
from twinkle_agentic.envs import LocalEnv
from twinkle_agentic.harness import MsAgent
from twinkle_agentic.protocol.api_sampler import APISampler
from twinkle_agentic.protocol.openai import OpenAI

RSI_GRPO_PATH = Path(__file__).resolve().parents[3] / 'cookbook' / 'rsi' / 'rsi_grpo.py'


def test_rsi_grpo_has_no_removed_twinkle_agentic_imports():
    tree = ast.parse(RSI_GRPO_PATH.read_text(encoding='utf-8'), filename=str(RSI_GRPO_PATH))
    imported_modules = set()
    imported_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
            for alias in node.names:
                imported_names.add((node.module, alias.name))

    assert 'twinkle_agentic.agents' not in imported_modules
    assert ('twinkle.advantage', 'compute_advantages') in imported_names
    assert ('twinkle.advantage', 'GRPOAdvantage') not in imported_names
    assert ('twinkle_agentic.harness', 'MsAgent') in imported_names
    assert ('twinkle_agentic.harness', 'HarnessLeases') not in imported_names
    assert ('twinkle_agentic.harness', 'MsAgentHarness') not in imported_names
    assert ('twinkle_agentic.protocol.api_sampler', 'APISampler') in imported_names
    assert ('twinkle_agentic.rollout', 'ExternalRollout') not in imported_names
    assert ('twinkle_agentic.rollout', 'MultiTurnRollout') in imported_names
    assert ('twinkle_agentic.challenger', 'check_script_judge') in imported_names


def test_build_device_groups_uses_detected_platform(monkeypatch):
    from cookbook.rsi import rsi_grpo

    fake_npu = type('NPU', (), {})
    monkeypatch.setattr(rsi_grpo.Platform, 'get_platform', staticmethod(lambda: fake_npu))

    groups = rsi_grpo.build_device_groups(model_gpus=4, sampler_gpus=2, ref_gpus=2)
    assert [(g.name, g.ranks, g.device_type) for g in groups] == [
        ('model', [0, 1, 2, 3], 'NPU'),
        ('sampler', [4, 5], 'NPU'),
        ('ref', [6, 7], 'NPU'),
    ]

    model_only = rsi_grpo.build_device_groups(model_gpus=1, sampler_gpus=0, ref_gpus=0)
    assert [(g.name, g.ranks, g.device_type) for g in model_only] == [
        ('model', [0], 'NPU'),
    ]


def test_build_solver_rollout_uses_msagent_harness_and_judge(monkeypatch):
    from cookbook.rsi import rsi_grpo

    captured = {}

    def fake_rollout(*args, **kwargs):
        captured['args'] = args
        captured['kwargs'] = kwargs
        return 'fake-rollout'

    monkeypatch.setattr(rsi_grpo, 'MultiTurnRollout', fake_rollout)

    assert rsi_grpo.build_solver_rollout(
        object(), object(), object(), env=object(), agent_config=''
    ) is None

    env = object()
    result = rsi_grpo.build_solver_rollout(
        'sampler',
        'template',
        'params',
        env=env,
        agent_config='cookbook/rsi/agentic/rsi_agent.yaml',
        agent_timeout=600,
        curriculum={'stop_after_stuck_turns': 3, 'max_trajectory_tokens': 4096, 'ignored': 1},
    )
    assert result == 'fake-rollout'
    assert captured['args'] == ('sampler', 'template')
    kwargs = captured['kwargs']
    assert kwargs['env'] is env
    assert isinstance(kwargs['harness'], MsAgent)
    assert kwargs['harness'].config == 'cookbook/rsi/agentic/rsi_agent.yaml'
    assert kwargs['harness'].timeout == 600
    assert callable(kwargs['on_episode_end'])
    assert kwargs['stop_after_stuck_turns'] == 3
    assert kwargs['max_trajectory_tokens'] == 4096
    assert 'ignored' not in kwargs


def test_training_batch_computes_grpo_advantages():
    from cookbook.rsi import rsi_grpo

    def make_traj(reward: float, side: str, group_id: str, logps: list[float]):
        return attach_user_data(
            {
                'input_ids': [1, 2, 3],
                'labels': [-100, 2, 3],
                'logprobs': [[(token, lp)] for token, lp in zip([2, 3], logps)],
                'rewards': reward,
            },
            side=side,
            group_id=group_id,
        )

    batch = ChallengeBatch(
        challenger=[[
            make_traj(0.0, 'propose', 'g0', [-0.5, -0.25]),
            make_traj(1.0, 'propose', 'g0', [-0.4, -0.1]),
        ]],
        solver=[[
            make_traj(1.0, 'solve', 'g0:0', [-0.2, -0.3]),
            make_traj(1.0, 'solve', 'g0:0', [-0.2, -0.3]),
        ]],
    )

    data = rsi_grpo.TrainingBatch(batch)
    expected_scale = 0.5 / (math.sqrt(0.5) + 1e-8)
    assert len(data) == 2
    assert data.rewards == [0.0, 1.0]
    assert data.advantages == pytest.approx([-expected_scale, expected_scale], rel=1e-5)
    assert data.old_logps == [[-0.5, -0.25], [-0.4, -0.1]]
    assert data.lengths == [2, 2]
    assert dict(data.sides) == {'propose': 2}
    assert data.skipped['solve: group with no spread'] == 1


def test_build_backup_api_wires_api_sampler_into_challengers(tmp_path):
    from cookbook.rsi import rsi_grpo
    from cookbook.rsi.agentic.challenger import RsiChallenger

    template = SimpleNamespace(truncation_strategy='delete')
    assert rsi_grpo.build_backup_api(template, api_model='') == (None, None)

    api_no_budget, kwargs_no_budget = rsi_grpo.build_backup_api(
        template,
        api_model='demo-model',
        api_key='test-key',
        api_base='http://127.0.0.1:8000/v1',
        api_concurrency=4,
        api_thinking_budget=0,
    )
    assert isinstance(api_no_budget, APISampler)
    assert kwargs_no_budget is None
    assert api_no_budget.api_kwargs == {}

    api, api_kwargs = rsi_grpo.build_backup_api(
        template,
        api_model='demo-model',
        api_key='test-key',
        api_base='http://127.0.0.1:8000/v1',
        api_concurrency=4,
        api_thinking_budget=256,
    )
    assert isinstance(api, APISampler)
    assert isinstance(api.api, OpenAI)
    assert api.template is template
    assert api.appended_as == 'context'
    assert api_kwargs == {'extra_body': {'thinking_budget': 256}}
    assert api.api_kwargs == {'extra_body': {'thinking_budget': 256}}

    base_challenger = AgenticChallenger(
        None,
        env=LocalEnv(root=str(tmp_path / 'agentic')),
        api=api,
        template=template,
        num_solver_rollouts=0,
    )
    try:
        assert base_challenger._api is api
        assert base_challenger._api.appended_as == 'context'
    finally:
        base_challenger.close()

    rsi_challenger = RsiChallenger(
        None,
        env=LocalEnv(root=str(tmp_path / 'rsi')),
        api=api,
        api_kwargs=api_kwargs,
        template=template,
        num_solver_rollouts=0,
        novelty_source='off',
    )
    try:
        assert rsi_challenger._api is api
        assert rsi_challenger._api.appended_as == 'context'
        assert rsi_challenger._api.api_kwargs == {'extra_body': {'thinking_budget': 256}}
        assert rsi_challenger._novelty_extra_body == {'thinking_budget': 256}
    finally:
        rsi_challenger.close()
