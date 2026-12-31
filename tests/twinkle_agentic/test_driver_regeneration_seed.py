# Copyright (c) ModelScope Contributors. All rights reserved.
"""dynamic_sample regeneration must resample with NEW per-member seeds: group_attempt is part
of the seed identity, so a regenerated group differs from the rejected one."""
import concurrent.futures as cf

from twinkle.data_format.sampling import SamplingParams
from twinkle_agentic.async_rl.streaming_driver import StreamingDriver
from twinkle_agentic.rollout.multi_turn import MultiTurnRollout, RolloutStatus


def _completed(value):
    future = cf.Future()
    future.set_result(value)
    return future


class _RecordingRollout:
    """The engine step is faked; the seed stamping read here is the real rollout's."""

    def __init__(self, seed):
        self._rollout = MultiTurnRollout(response_callback=lambda *a: None, template=None,
                                         sampling_params=SamplingParams(), seed=seed)
        self.records = []

    def step(self, traj, episode_id=None, session_wait=None):
        params = self._rollout._episode_params(traj)
        self.records.append({
            'group_key': traj['group_key'],
            'sample_index': traj['sample_index'],
            'group_attempt': traj['group_attempt'],
            'seed': params.seed,
        })
        sample = RolloutStatus(episode_id=episode_id, done=True, turns=1, token_lengths=(4, 6))
        return _completed(([dict(traj)], sample))

    def stop(self, traj, episode_id=None):
        pass


def test_driver_regeneration_resamples_with_new_seed():
    rollout = _RecordingRollout(seed=42)
    seen_attempts = []

    def on_group(row, samples, attempt):
        seen_attempts.append(attempt)
        if attempt == 0:
            # dynamic_sample's verdict: zero-variance group -> replace it with a fresh attempt.
            return [dict(row) for _ in range(4)]
        return []  # accept the regenerated group

    driver = StreamingDriver([[{'prompt': 0}]], rollout, batch_size=4, num_generations=4,
                             orms=[lambda trajs: _completed([1.0] * len(trajs))],
                             on_group=on_group, max_group_regenerations=1, max_staleness=0)
    try:
        rows = [row for batch, _facts in driver for row in batch]
    finally:
        driver.close()

    assert seen_attempts == [0, 1], f'on_group saw attempts {seen_attempts}'
    assert len(rollout.records) == 8, f'expected 4 members x 2 attempts, got {len(rollout.records)}'
    assert sorted(r['group_attempt'] for r in rollout.records) == [0] * 4 + [1] * 4
    for attempt in (0, 1):
        indices = sorted(r['sample_index'] for r in rollout.records if r['group_attempt'] == attempt)
        assert indices == [0, 1, 2, 3]
    seeds = [r['seed'] for r in rollout.records]
    assert all(s is not None for s in seeds), 'a stamped identity went unseeded'
    assert len(set(seeds)) == 8, (
        f'regeneration re-drew seeds: {len(set(seeds))} distinct of 8 -- the regenerated group '
        f'repeats the rejected trajectories: {sorted(seeds)}')
    assert len(rows) == 4  # only the accepted attempt is delivered
