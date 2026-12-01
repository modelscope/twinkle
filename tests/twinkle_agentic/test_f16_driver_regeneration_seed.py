# Copyright (c) ModelScope Contributors. All rights reserved.
"""F16(d) / T16-2: a dynamic_sample regeneration must resample with NEW per-member seeds.

U4_report.md T16-2 (gap_20261129): ``group_attempt`` was missing from the seed identity, so when
the driver regenerated a rejected group (the ``dynamic_sample`` / ``on_group`` seam), the new
attempt drew the SAME per-sample seeds as the trajectories it had just rejected -- the replacement
group was identical to the rejected one and the resample budget was wasted.

Oracle (injectivity, a property -- not a recomputation of the crc32 formula): one group of
``num_generations=4`` regenerated once produces 8 episode records (4 members x 2 attempts) whose
request seeds are PAIRWISE DISTINCT. The seeds are the ones the REAL ``MultiTurnRollout``
``_episode_params`` stamps on ``SamplingParams``; the driver fan-out / attempt stamping /
``on_group`` regeneration are all real product code (only the engine step is the row-prescribed
fake, as in the sibling ``test_rollout_seed_derivation.py``).

Reverse control: drop ``group_attempt`` from the identity string in ``_derive_seed`` -> the second
attempt re-draws the first attempt's 4 seeds -> only 4 distinct of 8 -> RED; restore -> GREEN.
"""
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
